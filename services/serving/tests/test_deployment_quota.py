from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient
import pytest

from api.main import app
from auth.ownership import record_registered_model_ownership
from db.base import Base
from db.session import build_engine, reset_engine, session_scope
from serving.models import DeploymentInfo
from serving.quota import (
    DeploymentQuotaExceededError,
    get_user_active_deployment_count,
    reserve_deployment_slot,
)


@pytest.fixture
def quota_client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'quota_test.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        yield client

    reset_engine()


def _setup_user_with_model(client: TestClient, email: str, project_name: str, model_name: str):
    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "Password123!"},
    )
    assert reg.status_code == 201
    user_id = reg.json()["user"]["id"]
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    proj = client.post(
        "/api/projects",
        headers=headers,
        json={"name": project_name},
    )
    assert proj.status_code == 201
    project_id = proj.json()["id"]

    with session_scope() as db:
        model = record_registered_model_ownership(
            db,
            user_id=user_id,
            project_id=project_id,
            mlflow_model_name=model_name,
            description="Test model",
            version=1,
            source_run_id=f"run-{uuid.uuid4().hex[:8]}",
        )
        model_id = model.id

    return user_id, headers, project_id, model_id


def _fake_deployment(name: str, model_name: str, status: str = "PENDING") -> DeploymentInfo:
    return DeploymentInfo(
        deployment_id=str(uuid.uuid4()),
        deployment_name=name,
        namespace="default",
        model_name=model_name,
        model_version=1,
        model_uri=f"models:/{model_name}/1",
        storage_uri="",
        status=status,
    )


def test_quota_allows_two_active_rejects_third_and_releases_on_delete(quota_client):
    _, alice_headers, _, _ = _setup_user_with_model(
        quota_client, "alice@quota.dev", "Proj A", "alice-quota-model"
    )
    _, bob_headers, _, _ = _setup_user_with_model(
        quota_client, "bob@quota.dev", "Proj B", "bob-quota-model"
    )

    with patch(
        "api.routes.deploy_registered_model",
        side_effect=[
            _fake_deployment("dep-1", "alice-quota-model", "PENDING"),
            _fake_deployment("dep-2", "alice-quota-model", "READY"),
        ],
    ):
        r1 = quota_client.post(
            "/api/models/deploy",
            headers=alice_headers,
            json={"model_name": "alice-quota-model", "version": 1, "deployment_name": "dep-1"},
        )
        r2 = quota_client.post(
            "/api/models/deploy",
            headers=alice_headers,
            json={"model_name": "alice-quota-model", "version": 1, "deployment_name": "dep-2"},
        )

    assert r1.status_code == 202
    assert r2.status_code == 202

    q = quota_client.get("/api/deployments/quota", headers=alice_headers)
    assert q.status_code == 200
    assert q.json() == {"limit": 2, "active_count": 2, "remaining": 0}

    # Third active deployment is rejected with 429
    r3 = quota_client.post(
        "/api/models/deploy",
        headers=alice_headers,
        json={"model_name": "alice-quota-model", "version": 1, "deployment_name": "dep-3"},
    )
    assert r3.status_code == 429
    detail = r3.json()["detail"]
    assert detail["code"] == "DEPLOYMENT_QUOTA_EXCEEDED"
    assert "limit of 2" in detail["message"]

    # Bob cannot delete Alice's deployment
    assert quota_client.delete("/api/deployments/dep-1", headers=bob_headers).status_code == 404

    # Alice deletes dep-1 -> releases slot
    with patch("api.routes.delete_model_deployment"):
        d = quota_client.delete("/api/deployments/dep-1", headers=alice_headers)
    assert d.status_code == 200

    # Alice can now create dep-3
    with patch(
        "api.routes.deploy_registered_model",
        return_value=_fake_deployment("dep-3", "alice-quota-model", "PENDING"),
    ):
        r3_retry = quota_client.post(
            "/api/models/deploy",
            headers=alice_headers,
            json={"model_name": "alice-quota-model", "version": 1, "deployment_name": "dep-3"},
        )
    assert r3_retry.status_code == 202


def test_failed_deployment_does_not_consume_quota(quota_client):
    _, headers, _, _ = _setup_user_with_model(
        quota_client, "fail@quota.dev", "Proj F", "fail-quota-model"
    )

    with patch(
        "api.routes.deploy_registered_model",
        side_effect=RuntimeError("Insufficient memory"),
    ):
        res = quota_client.post(
            "/api/models/deploy",
            headers=headers,
            json={"model_name": "fail-quota-model", "version": 1, "deployment_name": "dep-fail-1"},
        )
    assert res.status_code == 500

    q = quota_client.get("/api/deployments/quota", headers=headers)
    assert q.json() == {"limit": 2, "active_count": 0, "remaining": 2}


def test_concurrent_reservations_cannot_bypass_quota(quota_client):
    user_id, _, project_id, model_id = _setup_user_with_model(
        quota_client, "race@quota.dev", "Proj R", "race-model"
    )

    # Occupy 1 of 2 slots first
    with session_scope() as db:
        reserve_deployment_slot(
            db,
            user_id=user_id,
            project_id=project_id,
            registered_model_id=model_id,
            model_version=1,
            kserve_deployment_name="slot-1",
            namespace="default",
            limit=2,
        )

    def attempt(name: str) -> str:
        try:
            with session_scope() as db:
                reserve_deployment_slot(
                    db,
                    user_id=user_id,
                    project_id=project_id,
                    registered_model_id=model_id,
                    model_version=1,
                    kserve_deployment_name=name,
                    namespace="default",
                    limit=2,
                )
            return "ok"
        except DeploymentQuotaExceededError:
            return "quota"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, ["slot-2a", "slot-2b"]))

    assert sorted(results) == ["ok", "quota"]
    with session_scope() as db:
        assert get_user_active_deployment_count(db, user_id) == 2


def test_quota_is_configurable_via_env(quota_client, monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "3")
    user_id, headers, project_id, model_id = _setup_user_with_model(
        quota_client, "three@quota.dev", "Proj 3", "three-model"
    )

    with session_scope() as db:
        for idx in range(3):
            reserve_deployment_slot(
                db,
                user_id=user_id,
                project_id=project_id,
                registered_model_id=model_id,
                model_version=1,
                kserve_deployment_name=f"dep-{idx}",
                namespace="default",
            )

    q = quota_client.get("/api/deployments/quota", headers=headers)
    assert q.json() == {"limit": 3, "active_count": 3, "remaining": 0}

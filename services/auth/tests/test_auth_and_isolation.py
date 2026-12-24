from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient
import pytest

from api.main import app
from auth.ownership import (
    get_owned_project_or_default,
    record_deployment_ownership,
    record_registered_model_ownership,
    record_training_run_ownership,
)
from db.base import Base
from db.models import User
from db.session import build_engine, reset_engine, session_scope
from serving.models import DeploymentInfo


@pytest.fixture
def auth_client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'auth_test.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        yield client

    reset_engine()


def _register_and_headers(client: TestClient, email: str, password: str = "StrongPass123!") -> tuple[dict, dict]:
    resp = client.post(
        "/api/auth/register",
        json={"email": email, "password": password},
    )
    assert resp.status_code == 201
    body = resp.json()
    return body, {"Authorization": f"Bearer {body['access_token']}"}


def test_register_login_me_and_logout_flow(auth_client):
    reg_body, headers = _register_and_headers(auth_client, "Alice@Example.com")
    assert reg_body["user"]["email"] == "alice@example.com"
    assert "password_hash" not in reg_body["user"]

    # Password is hashed with Argon2 in DB
    with session_scope() as db:
        user = db.query(User).filter_by(email="alice@example.com").one()
        assert user.password_hash != "StrongPass123!"
        assert user.password_hash.startswith("$argon2")

    # Duplicate email returns 409
    dup = auth_client.post(
        "/api/auth/register",
        json={"email": "alice@example.com", "password": "AnotherPassword1!"},
    )
    assert dup.status_code == 409

    # Wrong password returns 401
    bad_login = auth_client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    # Valid login returns token
    login = auth_client.post(
        "/api/auth/login",
        json={"email": "alice@example.com", "password": "StrongPass123!"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    login_headers = {"Authorization": f"Bearer {token}"}

    me = auth_client.get("/api/auth/me", headers=login_headers)
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    # Logout revokes current token
    out = auth_client.post("/api/auth/logout", headers=login_headers)
    assert out.status_code == 200
    after_logout = auth_client.get("/api/auth/me", headers=login_headers)
    assert after_logout.status_code == 401


def test_protected_endpoints_reject_missing_or_invalid_tokens(auth_client):
    endpoints = [
        ("GET", "/api/auth/me"),
        ("GET", "/api/experiments/runs"),
        ("GET", "/api/models"),
        ("GET", "/api/deployments/some-dep"),
        ("POST", "/api/pipeline/validate"),
        ("POST", "/api/models/deploy"),
    ]
    for method, path in endpoints:
        res = auth_client.request(method, path)
        assert res.status_code == 401, f"Expected 401 for {method} {path}, got {res.status_code}"

    bad = auth_client.get(
        "/api/models",
        headers={"Authorization": "Bearer not-a-valid-jwt"},
    )
    assert bad.status_code == 401


def test_cross_user_resource_isolation(auth_client):
    alice_auth, alice_headers = _register_and_headers(auth_client, "alice@test.dev")
    _, bob_headers = _register_and_headers(auth_client, "bob@test.dev")

    alice_id = alice_auth["user"]["id"]
    dep_id = str(uuid.uuid4())

    with session_scope() as db:
        project = get_owned_project_or_default(db, alice_id)
        record_training_run_ownership(
            db,
            user_id=alice_id,
            project_id=project.id,
            mlflow_run_id="alice-run-1",
            experiment_id="1",
            status="FINISHED",
        )
        model = record_registered_model_ownership(
            db,
            user_id=alice_id,
            project_id=project.id,
            mlflow_model_name="alice-model",
            description="Alice private model",
            version=1,
            source_run_id="alice-run-1",
        )
        record_deployment_ownership(
            db,
            deployment_id=dep_id,
            user_id=alice_id,
            project_id=project.id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="alice-dep",
            namespace="default",
            status="READY",
            endpoint="http://alice-dep.default.example.com",
        )

    # Bob cannot access Alice's run, model, or deployment
    assert auth_client.get("/api/experiments/runs/alice-run-1", headers=bob_headers).status_code == 404
    assert auth_client.get("/api/models/alice-model", headers=bob_headers).status_code == 404
    assert auth_client.post(
        "/api/models/register",
        headers=bob_headers,
        json={"run_id": "alice-run-1", "model_name": "hijack"},
    ).status_code == 404
    assert auth_client.post(
        "/api/models/deploy",
        headers=bob_headers,
        json={
            "model_name": "alice-model",
            "version": 1,
            "deployment_name": "hijack-dep",
            "namespace": "default",
        },
    ).status_code == 404
    assert auth_client.get("/api/deployments/alice-dep", headers=bob_headers).status_code == 404
    assert auth_client.get(f"/api/deployments/by-id/{dep_id}", headers=bob_headers).status_code == 404
    assert auth_client.delete("/api/deployments/alice-dep", headers=bob_headers).status_code == 404

    # Bob's model list is empty while Alice sees her deployment
    with patch("api.routes.list_registered_models", return_value=[]):
        assert auth_client.get("/api/models", headers=bob_headers).json()["count"] == 0

    expected_dep = DeploymentInfo(
        deployment_id=dep_id,
        deployment_name="alice-dep",
        namespace="default",
        model_name="alice-model",
        model_version=1,
        model_uri="models:/alice-model/1",
        storage_uri="pvc://aiforge-model-artifacts/alice-dep",
        status="READY",
        endpoint="http://alice-dep.default.example.com",
    )
    with patch("api.routes.get_model_deployment", return_value=expected_dep):
        alice_resp = auth_client.get("/api/deployments/alice-dep", headers=alice_headers)
    assert alice_resp.status_code == 200
    assert alice_resp.json()["deployment_id"] == dep_id

from datetime import datetime, timezone
import uuid

from fastapi.testclient import TestClient
import pytest

from api.main import app
from auth.ownership import (
    record_deployment_ownership,
    record_registered_model_ownership,
    record_training_run_ownership,
)
from db.base import Base
from db.models import DeploymentRecord
from db.session import build_engine, reset_engine, session_scope


@pytest.fixture
def project_client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'projects_test.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        yield client

    reset_engine()


def _register(client: TestClient, email: str) -> tuple[str, dict]:
    resp = client.post(
        "/api/auth/register",
        json={"email": email, "password": "Password123!"},
    )
    assert resp.status_code == 201
    body = resp.json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['access_token']}"}


def test_project_crud_and_user_isolation(project_client):
    assert project_client.get("/api/projects").status_code == 401

    alice_id, alice_headers = _register(project_client, "alice@proj.dev")
    _, bob_headers = _register(project_client, "bob@proj.dev")

    # Alice creates project
    created = project_client.post(
        "/api/projects",
        headers=alice_headers,
        json={"name": "Churn ML", "description": "Predict customer churn"},
    )
    assert created.status_code == 201
    alice_project = created.json()
    project_id = alice_project["id"]
    assert alice_project["user_id"] == alice_id

    # Duplicate project name for Alice returns 409
    dup = project_client.post(
        "/api/projects",
        headers=alice_headers,
        json={"name": "Churn ML"},
    )
    assert dup.status_code == 409

    # Bob can create a project with the same name
    bob_created = project_client.post(
        "/api/projects",
        headers=bob_headers,
        json={"name": "Churn ML"},
    )
    assert bob_created.status_code == 201
    assert len(project_client.get("/api/projects", headers=bob_headers).json()) == 1

    # Bob cannot access or delete Alice's project
    assert project_client.get(f"/api/projects/{project_id}", headers=bob_headers).status_code == 404
    assert project_client.get(f"/api/projects/{project_id}/dashboard", headers=bob_headers).status_code == 404
    assert project_client.delete(f"/api/projects/{project_id}", headers=bob_headers).status_code == 404


def test_project_dashboard_returns_accurate_counts_and_records(project_client):
    alice_id, alice_headers = _register(project_client, "owner@proj.dev")

    resp = project_client.post(
        "/api/projects",
        headers=alice_headers,
        json={"name": "Pricing", "description": "Dynamic pricing"},
    )
    assert resp.status_code == 201
    project_id = resp.json()["id"]

    with session_scope() as db:
        record_training_run_ownership(
            db,
            user_id=alice_id,
            project_id=project_id,
            mlflow_run_id="run-price-1",
            experiment_id="1",
            status="FINISHED",
        )
        model = record_registered_model_ownership(
            db,
            user_id=alice_id,
            project_id=project_id,
            mlflow_model_name="pricing-model",
            description="v1 regressor",
            version=1,
            source_run_id="run-price-1",
        )
        record_deployment_ownership(
            db,
            deployment_id=str(uuid.uuid4()),
            user_id=alice_id,
            project_id=project_id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="pricing-live",
            namespace="default",
            status="READY",
            endpoint="http://pricing-live.default.example.com",
        )
        record_deployment_ownership(
            db,
            deployment_id=str(uuid.uuid4()),
            user_id=alice_id,
            project_id=project_id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="pricing-failed",
            namespace="default",
            status="FAILED",
            failure_reason="Insufficient memory",
        )
        deleted_id = str(uuid.uuid4())
        db.add(
            DeploymentRecord(
                id=deleted_id,
                project_id=project_id,
                user_id=alice_id,
                registered_model_id=model.id,
                model_version=1,
                kserve_deployment_name="pricing-old",
                namespace="default",
                status="DELETED",
                deleted_at=datetime.now(timezone.utc),
            )
        )

    dash_resp = project_client.get(
        f"/api/projects/{project_id}/dashboard",
        headers=alice_headers,
    )
    assert dash_resp.status_code == 200
    dash = dash_resp.json()
    assert dash["overview"] == {
        "training_runs": 1,
        "registered_models": 1,
        "active_deployments": 1,
        "failed_deployments": 1,
    }
    assert len(dash["training_runs"]) == 1
    assert len(dash["registered_models"]) == 1
    assert dash["registered_models"][0]["versions"][0]["version"] == 1
    assert len(dash["deployments"]) == 2

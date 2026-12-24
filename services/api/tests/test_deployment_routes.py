from unittest.mock import patch
import uuid

from fastapi.testclient import TestClient
import pytest

from api.main import app
from auth.ownership import (
    get_owned_project_or_default,
    record_deployment_ownership,
    record_registered_model_ownership,
)
from db.base import Base
from db.session import build_engine, reset_engine, session_scope
from serving.models import DeploymentInfo


@pytest.fixture
def authed_deployment_client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'deploy_routes.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "deployer@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        user_id = reg.json()["user"]["id"]
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        with session_scope() as db:
            project = get_owned_project_or_default(db, user_id)
            record_registered_model_ownership(
                db,
                user_id=user_id,
                project_id=project.id,
                mlflow_model_name="demo-model",
                description="Demo",
                version=1,
                source_run_id="run-demo",
            )

        yield client, headers, user_id, project.id

    reset_engine()


def test_deploy_model_returns_accepted_with_deployment_id(authed_deployment_client):
    client, headers, _, _ = authed_deployment_client
    dep_id = str(uuid.uuid4())
    expected = DeploymentInfo(
        deployment_id=dep_id,
        deployment_name="aiforge-demo",
        namespace="default",
        model_name="demo-model",
        model_version=1,
        model_uri="models:/demo-model/1",
        storage_uri="",
        status="PENDING",
        status_message="Deployment queued.",
    )

    with patch("api.routes.deploy_registered_model", return_value=expected):
        response = client.post(
            "/api/models/deploy",
            headers=headers,
            json={
                "model_name": "demo-model",
                "version": 1,
                "deployment_name": "aiforge-demo",
                "namespace": "default",
            },
        )

    assert response.status_code == 202
    body = response.json()
    assert body["deployment_id"] == dep_id
    assert body["status"] == "PENDING"


def test_get_deployment_returns_failure_reason(authed_deployment_client):
    client, headers, user_id, project_id = authed_deployment_client
    dep_id = str(uuid.uuid4())
    with session_scope() as db:
        model = record_registered_model_ownership(
            db,
            user_id=user_id,
            project_id=project_id,
            mlflow_model_name="demo-model",
            description="Demo",
            version=1,
            source_run_id="run-demo",
        )
        record_deployment_ownership(
            db,
            deployment_id=dep_id,
            user_id=user_id,
            project_id=project_id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="aiforge-demo",
            namespace="default",
            status="FAILED",
        )

    expected = DeploymentInfo(
        deployment_id=dep_id,
        deployment_name="aiforge-demo",
        namespace="default",
        model_name="demo-model",
        model_version=1,
        model_uri="models:/demo-model/1",
        storage_uri="pvc://aiforge-model-artifacts/aiforge-demo",
        status="FAILED",
        failure_reason="Insufficient memory: 0/1 nodes are available: 1 Insufficient memory.",
    )

    with patch("api.routes.get_model_deployment", return_value=expected):
        response = client.get(
            "/api/deployments/aiforge-demo?namespace=default",
            headers=headers,
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "FAILED"
    assert "Insufficient memory" in body["failure_reason"]


def test_get_deployment_by_id(authed_deployment_client):
    client, headers, user_id, project_id = authed_deployment_client
    dep_id = str(uuid.uuid4())
    with session_scope() as db:
        model = record_registered_model_ownership(
            db,
            user_id=user_id,
            project_id=project_id,
            mlflow_model_name="demo-model",
            description="Demo",
            version=1,
            source_run_id="run-demo",
        )
        record_deployment_ownership(
            db,
            deployment_id=dep_id,
            user_id=user_id,
            project_id=project_id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="aiforge-demo",
            namespace="default",
            status="READY",
        )

    expected = DeploymentInfo(
        deployment_id=dep_id,
        deployment_name="aiforge-demo",
        namespace="default",
        model_name="demo-model",
        model_version=1,
        model_uri="models:/demo-model/1",
        storage_uri="pvc://aiforge-model-artifacts/aiforge-demo",
        status="READY",
        endpoint="http://aiforge-demo.default.example.com",
    )

    with patch("api.routes.get_model_deployment_by_id", return_value=expected):
        response = client.get(f"/api/deployments/by-id/{dep_id}", headers=headers)

    assert response.status_code == 200
    assert response.json()["endpoint"] == "http://aiforge-demo.default.example.com"


def test_deploy_duplicate_returns_409(authed_deployment_client):
    client, headers, _, _ = authed_deployment_client
    with patch(
        "api.routes.deploy_registered_model",
        side_effect=FileExistsError("Deployment already exists."),
    ):
        response = client.post(
            "/api/models/deploy",
            headers=headers,
            json={
                "model_name": "demo-model",
                "version": 1,
                "deployment_name": "aiforge-demo",
                "namespace": "default",
            },
        )

    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]

"""Phase O4 tests for reference dataset management.

Covers registration, SHA-256 fingerprinting, duplicate-version prevention,
ownership isolation, and retrieval via the reference-dataset service and
``/api/monitoring/deployments/{id}/reference-dataset`` routes.
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from api.main import app
from db.base import Base
from db.models import (
    DeploymentRecord,
    Project,
    RegisteredModelRecord,
)
from db.session import build_engine, reset_engine, session_scope
from monitoring.reference_service import ReferenceService

# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_env(tmp_path, monkeypatch):
    """Isolated AIForge DB + MLflow tracking URI for the test."""
    db_url = f"sqlite:///{(tmp_path / 'reference.db').as_posix()}"
    mlflow_url = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_MLFLOW_TRACKING_URI", mlflow_url)
    monkeypatch.setenv(
        "AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long"
    )
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    yield {"db_url": db_url, "mlflow_url": mlflow_url}
    reset_engine()


@pytest.fixture
def authed_deployment(tmp_path, monkeypatch):
    """Registered user + owned project + deployment, with auth headers."""
    db_url = f"sqlite:///{(tmp_path / 'reference.db').as_posix()}"
    mlflow_url = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_MLFLOW_TRACKING_URI", mlflow_url)
    monkeypatch.setenv(
        "AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long"
    )
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "deployer@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201, reg.text
        token = reg.json()["access_token"]
        user_id = reg.json()["user"]["id"]
        headers = {"Authorization": f"Bearer {token}"}

        with session_scope() as db:
            project = Project(
                user_id=user_id, name="churn-prediction"
            )
            db.add(project)
            db.flush()

            model = RegisteredModelRecord(
                project_id=project.id,
                user_id=user_id,
                mlflow_model_name="aiforge-churn-model",
            )
            db.add(model)
            db.flush()

            deployment = DeploymentRecord(
                project_id=project.id,
                user_id=user_id,
                registered_model_id=model.id,
                model_version=1,
                kserve_deployment_name="aiforge-churn-v1",
                namespace="default",
                status="READY",
            )
            db.add(deployment)
            db.flush()
            deployment_id = deployment.id
            project_id = project.id

        yield {
            "client": client,
            "headers": headers,
            "user_id": user_id,
            "project_id": project_id,
            "deployment_id": deployment_id,
        }

    reset_engine()


# ---------------------------------------------------------------------------
# service-level tests
# ---------------------------------------------------------------------------

def _write_csv(path: Path) -> None:
    pd.DataFrame({"feature": [1.0, 2.0, 3.0], "target": [0, 1, 0]}).to_csv(
        path, index=False
    )


def test_service_registers_reference_dataset(db_env, tmp_path):
    service = ReferenceService()
    csv_path = tmp_path / "baseline.csv"
    _write_csv(csv_path)
    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    dataset = service.register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        name="training-baseline",
        version=1,
        source_type="training_snapshot",
        file_path=csv_path,
        target_column="target",
        task_type="classification",
    )

    assert dataset.id is not None
    assert dataset.name == "training-baseline"
    assert dataset.version == 1
    assert dataset.fingerprint_sha256 == _fingerprint_of(csv_path)
    assert dataset.row_count == 3
    assert dataset.target_column == "target"
    assert dataset.task_type == "classification"
    assert dataset.schema_json == {"feature": "float64", "target": "int64"}
    assert dataset.artifact_uri.startswith("runs:/")
    assert "monitoring/reference/training-baseline/v1/baseline.csv" in (
        dataset.artifact_uri
    )


def test_service_fingerprint_changes_with_content(db_env, tmp_path):
    service = ReferenceService()
    path_a = tmp_path / "a.csv"
    path_b = tmp_path / "b.csv"
    pd.DataFrame({"feature": [1.0, 2.0]}).to_csv(path_a, index=False)
    pd.DataFrame({"feature": [1.0, 2.0, 3.0]}).to_csv(path_b, index=False)
    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    fa = service.register_reference_dataset(
        project_id=project_id, user_id=user_id, name="ds", version=1,
        file_path=path_a,
    )
    fb = service.register_reference_dataset(
        project_id=project_id, user_id=user_id, name="ds", version=2,
        file_path=path_b,
    )
    assert fa.fingerprint_sha256 != fb.fingerprint_sha256


def test_service_prevents_duplicate_version(db_env, tmp_path):
    service = ReferenceService()
    csv_path = tmp_path / "dup.csv"
    _write_csv(csv_path)
    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    service.register_reference_dataset(
        project_id=project_id, user_id=user_id, name="dup-ds", version=1,
        file_path=csv_path,
    )
    with pytest.raises(IntegrityError):
        service.register_reference_dataset(
            project_id=project_id, user_id=user_id, name="dup-ds", version=1,
            file_path=csv_path,
        )


def test_service_parquet_support(db_env, tmp_path):
    service = ReferenceService()
    parquet_path = tmp_path / "baseline.parquet"
    pd.DataFrame({"feature": [1.0, 2.0]}).to_parquet(parquet_path, index=False)
    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    dataset = service.register_reference_dataset(
        project_id=project_id, user_id=user_id, name="parquet-ds", version=1,
        file_path=parquet_path,
    )
    assert dataset.row_count == 2
    assert "feature" in dataset.schema_json


def _fingerprint_of(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# route tests
# ---------------------------------------------------------------------------

def _upload_csv_file() -> tuple[str, bytes]:
    df = pd.DataFrame({"feature": [1.0, 2.0, 3.0], "target": [0, 1, 0]})
    buffer = io.BytesIO()
    df.to_csv(buffer, index=False)
    return "baseline.csv", buffer.getvalue()


def test_route_register_and_list_reference_dataset(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    project_id = authed_deployment["project_id"]

    filename, contents = _upload_csv_file()
    response = client.post(
        f"/api/monitoring/deployments/{deployment_id}/reference-dataset",
        headers=headers,
        files={"file": (filename, contents, "text/csv")},
        data={"name": "baseline", "version": 1, "target_column": "target"},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["name"] == "baseline"
    assert body["version"] == 1
    assert body["project_id"] == project_id
    assert body["fingerprint_sha256"]
    assert body["row_count"] == 3
    assert body["target_column"] == "target"
    assert body["artifact_uri"].startswith("runs:/")

    # List returns the registered dataset.
    list_response = client.get(
        f"/api/monitoring/deployments/{deployment_id}/reference-datasets",
        headers=headers,
    )
    assert list_response.status_code == 200, list_response.text
    listed = list_response.json()
    assert len(listed) == 1
    assert listed[0]["id"] == body["id"]


def test_route_duplicate_version_returns_409(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    filename, contents = _upload_csv_file()
    client.post(
        f"/api/monitoring/deployments/{deployment_id}/reference-dataset",
        headers=headers,
        files={"file": (filename, contents, "text/csv")},
        data={"name": "baseline", "version": 1},
    )
    response = client.post(
        f"/api/monitoring/deployments/{deployment_id}/reference-dataset",
        headers=headers,
        files={"file": (filename, contents, "text/csv")},
        data={"name": "baseline", "version": 1},
    )
    assert response.status_code == 409, response.text


def test_route_cross_user_isolation(authed_deployment, db_env, monkeypatch):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    # Register a second user with their own deployment.
    reg2 = client.post(
        "/api/auth/register",
        json={"email": "bob@example.com", "password": "Password123!"},
    )
    assert reg2.status_code == 201, reg2.text
    headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

    filename, contents = _upload_csv_file()
    client.post(
        f"/api/monitoring/deployments/{deployment_id}/reference-dataset",
        headers=headers,
        files={"file": (filename, contents, "text/csv")},
        data={"name": "baseline", "version": 1},
    )

    # Bob cannot see Alice's dataset (404 since Bob has no such deployment).
    list_response = client.get(
        f"/api/monitoring/deployments/{deployment_id}/reference-datasets",
        headers=headers2,
    )
    assert list_response.status_code == 404, list_response.text

    # Bob cannot register on Alice's deployment.
    upload_response = client.post(
        f"/api/monitoring/deployments/{deployment_id}/reference-dataset",
        headers=headers2,
        files={"file": (filename, contents, "text/csv")},
        data={"name": "baseline", "version": 1},
    )
    assert upload_response.status_code == 404, upload_response.text


def test_route_nonexistent_deployment_returns_404(db_env, monkeypatch):
    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "owner@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        filename, contents = _upload_csv_file()
        response = client.post(
            f"/api/monitoring/deployments/{uuid.uuid4()}/reference-dataset",
            headers=headers,
            files={"file": (filename, contents, "text/csv")},
            data={"name": "baseline", "version": 1},
        )
        assert response.status_code == 404, response.text

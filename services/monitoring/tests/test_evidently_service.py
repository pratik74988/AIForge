"""Phase O6 tests for Evidently drift evaluation.

Tests that on-demand Evidently evaluation correctly:
- Detects drift when reference and current data differ
- Reports no drift when datasets are identical
- Handles insufficient data gracefully
- Stores reports in PostgreSQL with ownership enforcement
- Enforces cross-user isolation (404)
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from db.base import Base
from db.models import (
    DeploymentRecord,
    GroundTruthRecord,
    MonitoringConfig,
    MonitoringReport,
    PredictionRecord,
    Project,
    ReferenceDataset,
    RegisteredModelRecord,
    User,
)
from db.session import build_engine, reset_engine, session_scope


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_env(tmp_path, monkeypatch):
    """Isolated AIForge DB + MLflow tracking URI for the test."""
    db_url = f"sqlite:///{(tmp_path / 'drift.db').as_posix()}"
    mlflow_url = f"sqlite:///{(tmp_path / 'drift_mlflow.db').as_posix()}"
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
def authed_deployment(db_env, tmp_path):
    """Registered user + owned project + deployment with monitoring config."""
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

            config = MonitoringConfig(
                deployment_id=deployment.id,
                project_id=project.id,
                user_id=user_id,
                enabled=True,
                capture_enabled=True,
                capture_sampling_rate=1.0,
                excluded_columns=[],
                capture_features=True,
                schedule_interval_minutes=60,
                capture_retention_days=30,
                report_retention_days=90,
            )
            raw_token = "raw-ingest-token-test-123"
            config.ingest_token_hash = hashlib.sha256(
                raw_token.encode("utf-8")
            ).hexdigest()
            db.add(config)
            db.flush()
            deployment_id = deployment.id
            project_id = project.id

        yield {
            "client": client,
            "headers": headers,
            "user_id": user_id,
            "project_id": project_id,
            "deployment_id": deployment_id,
            "raw_token": raw_token,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_reference_dataset(df: pd.DataFrame, tmp_path) -> str:
    """Save a DataFrame as CSV and return the path."""
    path = tmp_path / "reference.csv"
    df.to_csv(path, index=False)
    return str(path)


def _make_current_df(n: int, drift: bool = False) -> pd.DataFrame:
    """Create a current data DataFrame with optional drift."""
    np.random.seed(42)
    if drift:
        # Shift the distribution to create drift
        data = {
            "feature1": np.random.normal(5.0, 1.0, n),
            "feature2": np.random.normal(10.0, 2.0, n),
        }
    else:
        data = {
            "feature1": np.random.normal(0.0, 1.0, n),
            "feature2": np.random.normal(0.0, 1.0, n),
        }
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Evidently service tests
# ---------------------------------------------------------------------------

def test_evidently_detects_drift(db_env, tmp_path):
    """Evidently should detect drift when reference and current differ."""
    from monitoring.drift_service import DriftService
    from monitoring.reference_service import ReferenceService

    # Create reference dataset (no drift distribution)
    ref_df = _make_current_df(200, drift=False)
    ref_path = _make_reference_dataset(ref_df, tmp_path)

    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    # Register reference dataset
    service = ReferenceService()
    ref_dataset = service.register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
        target_column="target",
        task_type="classification",
    )

    # Create current data WITH drift
    current_df = _make_current_df(200, drift=True)

    # Temporarily monkeypatch _prediction_records_to_dataframe to use our DF
    import monitoring.drift_service as ds_mod
    original = ds_mod.DriftService._prediction_records_to_dataframe
    ds_mod.DriftService._prediction_records_to_dataframe = lambda self, deployment_id: current_df

    try:
        result = DriftService().evaluate_drift(
            deployment_id=str(uuid.uuid4()),
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=ref_dataset.id,
            reference_dataset=ref_dataset,
        )
    finally:
        ds_mod.DriftService._prediction_records_to_dataframe = original

    assert result["drift_detected"] is True
    assert result["drift_share"] > 0
    assert result["reference_rows"] == 200
    assert result["current_rows"] == 200


def test_evidently_no_drift_when_identical(db_env, tmp_path):
    """Evidently should NOT detect drift when datasets are identical."""
    from monitoring.drift_service import DriftService
    from monitoring.reference_service import ReferenceService

    # Create reference dataset
    ref_df = _make_current_df(200, drift=False)
    ref_path = _make_reference_dataset(ref_df, tmp_path)

    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    service = ReferenceService()
    ref_dataset = service.register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    # Current data identical to reference
    current_df = _make_current_df(200, drift=False)

    import monitoring.drift_service as ds_mod
    original = ds_mod.DriftService._prediction_records_to_dataframe
    ds_mod.DriftService._prediction_records_to_dataframe = lambda self, deployment_id: current_df

    try:
        result = DriftService().evaluate_drift(
            deployment_id=str(uuid.uuid4()),
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=ref_dataset.id,
            reference_dataset=ref_dataset,
        )
    finally:
        ds_mod.DriftService._prediction_records_to_dataframe = original

    assert result["drift_detected"] is False
    assert result["drift_share"] == 0.0


def test_evidently_insufficient_data(db_env, tmp_path):
    """Evidently should handle insufficient data gracefully."""
    from monitoring.drift_service import DriftService
    from monitoring.reference_service import ReferenceService

    ref_df = _make_current_df(5, drift=False)
    ref_path = _make_reference_dataset(ref_df, tmp_path)

    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    service = ReferenceService()
    ref_dataset = service.register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    current_df = _make_current_df(2, drift=False)

    import monitoring.drift_service as ds_mod
    original = ds_mod.DriftService._prediction_records_to_dataframe
    ds_mod.DriftService._prediction_records_to_dataframe = lambda self, deployment_id: current_df

    try:
        result = DriftService().evaluate_drift(
            deployment_id=str(uuid.uuid4()),
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=ref_dataset.id,
            reference_dataset=ref_dataset,
        )
    finally:
        ds_mod.DriftService._prediction_records_to_dataframe = original

    assert result["drift_detected"] is None
    assert result["drift_share"] is None
    assert result["summary_json"]["inconclusive"] is True
    assert result["summary_json"]["status_reason"] == "insufficient_data"
    assert "error" in result["summary_json"]


def test_evidently_no_common_columns(db_env, tmp_path):
    """Missing common columns should produce an explicit inconclusive result."""
    from monitoring.drift_service import DriftService
    from monitoring.reference_service import ReferenceService

    ref_df = _make_current_df(20, drift=False)
    ref_path = _make_reference_dataset(ref_df, tmp_path)

    project_id = str(uuid.uuid4())
    user_id = str(uuid.uuid4())

    service = ReferenceService()
    ref_dataset = service.register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    current_df = pd.DataFrame(
        {"unrelated_a": np.arange(20, dtype=float), "unrelated_b": np.arange(20, dtype=float)}
    )

    import monitoring.drift_service as ds_mod
    original = ds_mod.DriftService._prediction_records_to_dataframe
    ds_mod.DriftService._prediction_records_to_dataframe = lambda self, deployment_id: current_df

    try:
        result = DriftService().evaluate_drift(
            deployment_id=str(uuid.uuid4()),
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=ref_dataset.id,
            reference_dataset=ref_dataset,
        )
    finally:
        ds_mod.DriftService._prediction_records_to_dataframe = original

    assert result["drift_detected"] is None
    assert result["drift_share"] is None
    assert result["summary_json"]["inconclusive"] is True
    assert result["summary_json"]["status_reason"] == "no_common_columns"
    assert "error" in result["summary_json"]


# ---------------------------------------------------------------------------
# API route tests
# ---------------------------------------------------------------------------

def test_end_to_end_capture_and_evaluate(authed_deployment):
    """Full flow: capture predictions, then run drift evaluation."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    project_id = authed_deployment["project_id"]
    raw_token = authed_deployment["raw_token"]

    # Enable capture and capture_features
    client.put(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
        data={
            "capture_enabled": "true",
            "capture_features": "true",
            "excluded_columns": "",
        },
    )

    # Capture some predictions with drifted data
    import numpy as np
    np.random.seed(42)
    records = []
    for i in range(100):
        records.append({
            "prediction_id": f"pred-e2e-{i}",
            "model_version": 1,
            "protocol": "v2",
            "features": {
                "feature1": float(np.random.normal(5.0, 1.0)),
                "feature2": float(np.random.normal(10.0, 2.0)),
            },
            "prediction": {"label": i % 2},
            "predicted_at": datetime.now(timezone.utc).isoformat(),
        })

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    ingest_resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json={"deployment_id": deployment_id, "records": records},
    )
    assert ingest_resp.status_code == 200, ingest_resp.text
    assert ingest_resp.json()["ingested"] == 100

    # Register a reference dataset (non-drifted distribution)
    ref_df = pd.DataFrame({
        "feature1": np.random.normal(0.0, 1.0, 200),
        "feature2": np.random.normal(0.0, 1.0, 200),
    })
    import tempfile
    ref_path = tmp_path = None
    import os
    ref_path = os.path.join(tempfile.mkdtemp(), "ref.csv")
    ref_df.to_csv(ref_path, index=False)

    from monitoring.reference_service import ReferenceService
    ref_service = ReferenceService()
    ref_dataset = ref_service.register_reference_dataset(
        project_id=project_id,
        user_id=authed_deployment["user_id"],
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    # Trigger drift evaluation
    eval_resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate",
        params={"reference_dataset_id": ref_dataset.id},
        headers=headers,
    )
    assert eval_resp.status_code == 202, eval_resp.text
    body = eval_resp.json()
    assert body["drift_detected"] is True
    assert body["drift_share"] > 0
    assert body["reference_rows"] == 200
    assert body["current_rows"] == 100
    assert body["report_type"] == "data_drift"
    assert body["trigger"] == "manual"
    assert body["status"] == "COMPLETED"
    assert body["completed_at"] is not None

    # Verify report can be retrieved
    report_resp = client.get(
        f"/api/monitoring/reports/{body['id']}",
        headers=headers,
    )
    assert report_resp.status_code == 200
    report_body = report_resp.json()
    assert report_body["id"] == body["id"]
    assert report_body["drift_detected"] is True
    assert report_body["completed_at"] is not None

    # Verify HTML artifact download
    html_resp = client.get(
        f"/api/monitoring/reports/{body['id']}/artifact",
        params={"format": "html"},
        headers=headers,
    )
    assert html_resp.status_code == 200, html_resp.text
    assert "text/html" in html_resp.headers["content-type"]
    assert len(html_resp.content) > 0
    assert "<html" in html_resp.text.lower() or "<!doctype html" in html_resp.text.lower()

    # Verify JSON artifact download
    json_resp = client.get(
        f"/api/monitoring/reports/{body['id']}/artifact",
        params={"format": "json"},
        headers=headers,
    )
    assert json_resp.status_code == 200, json_resp.text
    assert "application/json" in json_resp.headers["content-type"]
    parsed_json = json_resp.json()
    assert "metrics" in parsed_json


def test_cross_user_evaluate_404(authed_deployment):
    """Bob cannot trigger evaluation on Alice's deployment."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    # Register Bob
    reg2 = client.post(
        "/api/auth/register",
        json={"email": "bob@example.com", "password": "Password123!"},
    )
    assert reg2.status_code == 201, reg2.text
    headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate?reference_dataset_id=some-id",
        headers=headers2,
    )
    assert resp.status_code == 404, resp.text


def test_end_to_end_reports_list(authed_deployment):
    """Reports can be listed after evaluation."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Enable capture
    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = {
        "deployment_id": deployment_id,
        "records": [
            {
                "prediction_id": "pred-list-1",
                "model_version": 1,
                "protocol": "v2",
                "features": {"feature1": 1.0, "feature2": 2.0},
                "prediction": {"label": 0},
                "predicted_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    }
    client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )

    # Register reference dataset
    import tempfile
    import pandas as pd
    import numpy as np
    ref_df = pd.DataFrame({
        "feature1": np.random.normal(0.0, 1.0, 100),
        "feature2": np.random.normal(0.0, 1.0, 100),
    })
    ref_path = os.path.join(tempfile.mkdtemp(), "ref.csv")
    ref_df.to_csv(ref_path, index=False)

    from monitoring.reference_service import ReferenceService
    ref_service = ReferenceService()
    ref_dataset = ref_service.register_reference_dataset(
        project_id=authed_deployment["project_id"],
        user_id=authed_deployment["user_id"],
        name="baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    # Trigger evaluation
    eval_resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate",
        params={"reference_dataset_id": ref_dataset.id},
        headers=headers,
    )
    assert eval_resp.status_code == 202

    # List reports
    list_resp = client.get(
        f"/api/monitoring/deployments/{deployment_id}/reports",
        headers=headers,
    )
    assert list_resp.status_code == 200
    reports = list_resp.json()
    assert len(reports) == 1
    assert reports[0]["status"] == "COMPLETED"
    assert reports[0]["completed_at"] is not None
    assert reports[0]["drift_detected"] is None
    assert reports[0]["drift_share"] is None
    assert reports[0]["summary_json"]["inconclusive"] is True
    assert reports[0]["summary_json"]["status_reason"] == "insufficient_data"

    with session_scope() as db:
        dep = db.get(DeploymentRecord, deployment_id)
        assert dep is not None
        assert dep.drift_status == "insufficient_data"
        assert dep.drift_status != "no_drift"


def test_missing_reference_dataset_returns_404(authed_deployment):
    """Evaluating with a nonexistent reference dataset returns HTTP 404."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate",
        params={"reference_dataset_id": str(uuid.uuid4())},
        headers=headers,
    )
    assert resp.status_code == 404, resp.text


def test_cross_project_reference_dataset_returns_404(authed_deployment, tmp_path):
    """Evaluating with a reference dataset from another project returns HTTP 404."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    user_id = authed_deployment["user_id"]

    with session_scope() as db:
        other_project = Project(user_id=user_id, name="other-project")
        db.add(other_project)
        db.flush()
        other_project_id = other_project.id

    ref_path = _make_reference_dataset(_make_current_df(50, drift=False), tmp_path)
    from monitoring.reference_service import ReferenceService
    ref_dataset = ReferenceService().register_reference_dataset(
        project_id=other_project_id,
        user_id=user_id,
        name="other-baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate",
        params={"reference_dataset_id": ref_dataset.id},
        headers=headers,
    )
    assert resp.status_code == 404, resp.text


def test_cross_deployment_reference_dataset_returns_404(authed_deployment, tmp_path):
    """Evaluating with a reference dataset bound to another deployment returns HTTP 404."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    project_id = authed_deployment["project_id"]
    user_id = authed_deployment["user_id"]

    with session_scope() as db:
        other_model = RegisteredModelRecord(
            project_id=project_id,
            user_id=user_id,
            mlflow_model_name="aiforge-other-model",
        )
        db.add(other_model)
        db.flush()
        other_deployment = DeploymentRecord(
            project_id=project_id,
            user_id=user_id,
            registered_model_id=other_model.id,
            model_version=1,
            kserve_deployment_name="aiforge-other-v1",
            namespace="default",
            status="READY",
        )
        db.add(other_deployment)
        db.flush()
        other_deployment_id = other_deployment.id

    ref_path = _make_reference_dataset(_make_current_df(50, drift=False), tmp_path)
    from monitoring.reference_service import ReferenceService
    ref_dataset = ReferenceService().register_reference_dataset(
        project_id=project_id,
        user_id=user_id,
        deployment_id=other_deployment_id,
        name="other-dep-baseline",
        version=1,
        source_type="training_snapshot",
        file_path=ref_path,
    )

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/evaluate",
        params={"reference_dataset_id": ref_dataset.id},
        headers=headers,
    )
    assert resp.status_code == 404, resp.text


def test_drift_service_lazy_initialization():
    """drift_service module must not eagerly instantiate DriftService at import time."""
    import monitoring.drift_service as ds_mod

    assert not hasattr(ds_mod, "drift_service")
    assert callable(ds_mod.get_drift_service)
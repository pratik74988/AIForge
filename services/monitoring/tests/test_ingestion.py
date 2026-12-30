"""Phase O5 tests for prediction capture & ground-truth ingestion.

Covers:
- Ingest endpoint with valid token (records stored, sampling applied)
- Ingest endpoint with invalid/missing token (401)
- Ground-truth submission matched by prediction_id
- Ground-truth double-label prevention (404)
- Cross-user access (404)
- Config GET/PUT and ingest-token rotation
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
import pytest

from api.main import app
from db.base import Base
from db.models import (
    DeploymentRecord,
    GroundTruthRecord,
    MonitoringConfig,
    PredictionRecord,
    Project,
    RegisteredModelRecord,
    User,
)
from db.session import build_engine, reset_engine, session_scope


def _utcnow():
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def authed_deployment(tmp_path, monkeypatch):
    """Registered user + owned project + deployment with monitoring config."""
    db_url = f"sqlite:///{(tmp_path / 'ingest.db').as_posix()}"
    mlflow_url = f"sqlite:///{(tmp_path / 'ingest_mlflow.db').as_posix()}"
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

            config = MonitoringConfig(
                deployment_id=deployment.id,
                project_id=project.id,
                user_id=user_id,
                enabled=True,
                capture_enabled=True,
                capture_sampling_rate=1.0,
                excluded_columns=["email", "phone"],
                schedule_interval_minutes=60,
                capture_retention_days=30,
                report_retention_days=90,
            )
            db.add(config)
            db.flush()
            deployment_id = deployment.id
            project_id = project.id
            raw_token = "raw-ingest-token-test-123"
            config.ingest_token_hash = hashlib.sha256(
                raw_token.encode("utf-8")
            ).hexdigest()

        yield {
            "client": client,
            "headers": headers,
            "user_id": user_id,
            "project_id": project_id,
            "deployment_id": deployment_id,
            "raw_token": raw_token,
        }

    reset_engine()


# ---------------------------------------------------------------------------
# config tests
# ---------------------------------------------------------------------------

def test_config_get_and_put(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    resp = client.get(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["enabled"] is True
    assert body["capture_enabled"] is True
    assert body["capture_sampling_rate"] == 1.0
    # ingest_token_hash must never be returned
    assert "ingest_token_hash" not in body

    resp = client.put(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
        data={
            "enabled": "true",
            "capture_enabled": "false",
            "capture_sampling_rate": "0.5",
            "excluded_columns": "email,phone",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["enabled"] is True
    assert body["capture_enabled"] is False
    assert body["capture_sampling_rate"] == 0.5
    assert body["excluded_columns"] == ["email", "phone"]


def test_ingest_token_rotate(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ingest-token/rotate",
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "token" in body
    assert len(body["token"]) > 0

    # Second rotate returns a different token.
    resp2 = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ingest-token/rotate",
        headers=headers,
    )
    assert resp2.status_code == 200, resp2.text
    assert resp2.json()["token"] != body["token"]


# ---------------------------------------------------------------------------
# ingest tests
# ---------------------------------------------------------------------------

def _ingest_payload(num_records: int = 2, deployment_id=None):
    records = []
    for i in range(num_records):
        records.append({
            "prediction_id": f"pred-{i}",
            "model_version": 1,
            "protocol": "v2",
            "features": {"feature": float(i), "email": f"user{i}@example.com"},
            "prediction": {"label": i % 2},
            "predicted_at": _utcnow().isoformat(),
        })
    return {"deployment_id": deployment_id, "records": records}


def test_ingest_valid_token_stores_records(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(2, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ingested"] == 2
    assert body["dropped"] == 0

    # Verify records in DB.
    with session_scope() as db:
        from sqlalchemy import select
        preds = db.execute(
            select(PredictionRecord).where(
                PredictionRecord.deployment_id == deployment_id
            )
        ).scalars().all()
        assert len(preds) == 2
        # PII column stripped.
        for p in preds:
            assert "email" not in (p.features_json or {})


def test_ingest_invalid_token_401(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": "wrong-token",
    }
    payload = _ingest_payload(1, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 401, resp.text


def test_ingest_missing_token_401(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    payload = _ingest_payload(1, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=headers,
        json=payload,
    )
    assert resp.status_code == 401, resp.text


def test_ingest_sampling_drops_records(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Set sampling rate to 0 so everything is dropped.
    with session_scope() as db:
        from sqlalchemy import select
        config = db.execute(
            select(MonitoringConfig).where(
                MonitoringConfig.deployment_id == deployment_id
            )
        ).scalar_one()
        config.capture_sampling_rate = 0.0

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(3, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ingested"] == 0
    assert body["dropped"] == 3


def test_ingest_capture_disabled_drops_all(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Disable capture.
    with session_scope() as db:
        from sqlalchemy import select
        config = db.execute(
            select(MonitoringConfig).where(
                MonitoringConfig.deployment_id == deployment_id
            )
        ).scalar_one()
        config.capture_enabled = False

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(2, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ingested"] == 0
    assert body["dropped"] == 2


# ---------------------------------------------------------------------------
# ground-truth tests
# ---------------------------------------------------------------------------

def test_ground_truth_submit_and_match(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    # First capture a prediction.
    raw_token = authed_deployment["raw_token"]
    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(1, deployment_id)
    payload["records"][0]["prediction_id"] = "pred-match-1"
    ingest_resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert ingest_resp.status_code == 200, ingest_resp.text

    # Submit ground truth.
    gt_resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ground-truth",
        headers=headers,
        json={
            "prediction_id": "pred-match-1",
            "actual_value": {"label": 1},
        },
    )
    assert gt_resp.status_code == 200, gt_resp.text
    gt_body = gt_resp.json()
    assert gt_body["prediction_id"] == "pred-match-1"
    assert gt_body["actual_value"] == {"label": 1}

    # Verify ground truth in DB.
    with session_scope() as db:
        from sqlalchemy import select
        gts = db.execute(
            select(GroundTruthRecord).where(
                GroundTruthRecord.deployment_id == deployment_id
            )
        ).scalars().all()
        assert len(gts) == 1
        assert gts[0].actual_value == {"label": 1}


def test_ground_truth_double_label_prevention(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(1, deployment_id)
    payload["records"][0]["prediction_id"] = "pred-double-1"
    ingest_resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert ingest_resp.status_code == 200, ingest_resp.text

    # First label succeeds.
    gt_resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ground-truth",
        headers=headers,
        json={
            "prediction_id": "pred-double-1",
            "actual_value": {"label": 1},
        },
    )
    assert gt_resp.status_code == 200, gt_resp.text

    # Second label on same prediction_id -> 404.
    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ground-truth",
        headers=headers,
        json={
            "prediction_id": "pred-double-1",
            "actual_value": {"label": 0},
        },
    )
    assert resp.status_code == 404, resp.text


def test_ground_truth_unknown_prediction_404(authed_deployment):
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ground-truth",
        headers=headers,
        json={
            "prediction_id": "pred-nonexistent",
            "actual_value": {"label": 1},
        },
    )
    assert resp.status_code == 404, resp.text


def test_cross_user_ingest_wrong_token_401(authed_deployment):
    """Bob with a wrong token cannot ingest for Alice's deployment."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    # Register Bob (separate user).
    reg2 = client.post(
        "/api/auth/register",
        json={"email": "bob@example.com", "password": "Password123!"},
    )
    assert reg2.status_code == 201, reg2.text
    headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

    # Bob uses a wrong token with Alice's deployment.
    ingest_headers = {
        **headers2,
        "X-AIForge-Ingest-Token": "bob-wrong-token",
    }
    payload = _ingest_payload(1, deployment_id)

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 401, resp.text


def test_cross_user_ground_truth_404(authed_deployment):
    """Bob cannot submit ground truth for Alice's deployment."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    # Register Bob.
    reg2 = client.post(
        "/api/auth/register",
        json={"email": "bob2@example.com", "password": "Password123!"},
    )
    assert reg2.status_code == 201, reg2.text
    headers2 = {"Authorization": f"Bearer {reg2.json()['access_token']}"}

    resp = client.post(
        f"/api/monitoring/deployments/{deployment_id}/ground-truth",
        headers=headers2,
        json={
            "prediction_id": "pred-any",
            "actual_value": {"label": 1},
        },
    )
    assert resp.status_code == 404, resp.text


def test_end_to_end_capture_enabled_records_predictions(authed_deployment):
    """End-to-end: capture enabled -> prediction_records written to PostgreSQL."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Verify capture_enabled is true (fixture enables it)
    config_resp = client.get(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
    )
    assert config_resp.status_code == 200
    assert config_resp.json()["capture_enabled"] is True

    # Enable capture_features
    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    client.put(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
        data={
            "capture_enabled": "true",
            "capture_features": "true",
            "excluded_columns": "",  # capture all features
        },
    )

    # Record a prediction via ingest
    payload = _ingest_payload(1, deployment_id)
    payload["records"][0]["prediction_id"] = "pred-e2e-1"
    payload["records"][0]["features"] = {"feature1": 42.0, "feature2": "secret"}
    ingest_resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert ingest_resp.status_code == 200, ingest_resp.text
    assert ingest_resp.json()["ingested"] == 1

    # Verify prediction_records in PostgreSQL
    with session_scope() as db:
        from sqlalchemy import select
        preds = db.execute(
            select(PredictionRecord).where(
                PredictionRecord.deployment_id == deployment_id,
                PredictionRecord.prediction_id == "pred-e2e-1",
            )
        ).scalars().all()
        assert len(preds) == 1
        assert preds[0].features_json == {"feature1": 42.0, "feature2": "secret"}
        assert preds[0].prediction_value == {"label": 0}
        assert preds[0].protocol == "v2"


def test_end_to_end_capture_disabled_records_nothing(authed_deployment):
    """Capture disabled: nothing recorded even if ingest called."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Ensure capture disabled
    with session_scope() as db:
        from sqlalchemy import select
        config = db.execute(
            select(MonitoringConfig).where(
                MonitoringConfig.deployment_id == deployment_id
            )
        ).scalar_one()
        config.capture_enabled = False

    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    payload = _ingest_payload(1, deployment_id)
    payload["records"][0]["prediction_id"] = "pred-disabled-1"

    resp = client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ingested"] == 0
    assert resp.json()["dropped"] == 1

    # Verify nothing recorded
    with session_scope() as db:
        from sqlalchemy import select
        preds = db.execute(
            select(PredictionRecord).where(
                PredictionRecord.deployment_id == deployment_id,
                PredictionRecord.prediction_id == "pred-disabled-1",
            )
        ).scalars().all()
        assert len(preds) == 0


def test_end_to_end_capture_features_disabled_strips_features(authed_deployment):
    """Capture enabled but capture_features disabled: no raw features stored."""
    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]
    raw_token = authed_deployment["raw_token"]

    # Enable capture but NOT capture_features
    ingest_headers = {
        **headers,
        "X-AIForge-Ingest-Token": raw_token,
    }
    client.put(
        f"/api/monitoring/deployments/{deployment_id}/config",
        headers=headers,
        data={
            "capture_enabled": "true",
            "capture_features": "false",
            "excluded_columns": "",
        },
    )

    payload = _ingest_payload(1, deployment_id)
    payload["records"][0]["prediction_id"] = "pred-no-features-1"
    payload["records"][0]["features"] = {"feature1": 42.0, "feature2": "secret"}
    client.post(
        "/api/monitoring/ingest",
        headers=ingest_headers,
        json=payload,
    )

    # Verify features_json is None (features not captured)
    with session_scope() as db:
        from sqlalchemy import select
        preds = db.execute(
            select(PredictionRecord).where(
                PredictionRecord.deployment_id == deployment_id,
                PredictionRecord.prediction_id == "pred-no-features-1",
            )
        ).scalars().all()
        assert len(preds) == 1
        assert preds[0].features_json is None


def _predictor_k8s_mock():
    from unittest.mock import MagicMock

    mock_custom_api = MagicMock()
    mock_custom_api.list_cluster_custom_object.return_value = {
        "items": [
            {
                "metadata": {
                    "name": "aiforge-dep-123",
                    "namespace": "default",
                }
            }
        ]
    }
    mock_custom_api.get_namespaced_custom_object.return_value = {
        "metadata": {"name": "aiforge-dep-123", "namespace": "default"},
        "spec": {
            "predictor": {
                "annotations": {},
                "containers": [{"name": "kserve-container", "env": []}],
            }
        },
    }
    mock_k8s_client = MagicMock()
    mock_k8s_client.CustomObjectsApi.return_value = mock_custom_api
    mock_k8s_client.CoreV1Api.return_value = MagicMock()
    return mock_k8s_client, mock_custom_api


def test_token_rotation_triggers_predictor_restart():
    """Rotating an ingest token patches the InferenceService pod template
    annotation to trigger a controlled predictor restart."""
    from unittest.mock import patch

    from monitoring.routes import _trigger_predictor_restart

    mock_k8s_client, mock_custom_api = _predictor_k8s_mock()

    with patch("monitoring.routes._K8S_AVAILABLE", True), patch(
        "monitoring.routes.k8s_client", mock_k8s_client
    ), patch("monitoring.routes.load_incluster_config"), patch(
        "monitoring.routes.load_kube_config"
    ):
        _trigger_predictor_restart("dep-123")

    mock_custom_api.patch_namespaced_custom_object.assert_called_once()
    call_args = mock_custom_api.patch_namespaced_custom_object.call_args
    assert call_args[1]["name"] == "aiforge-dep-123"
    assert call_args[1]["namespace"] == "default"
    annotations = call_args[1]["body"]["spec"]["predictor"]["annotations"]
    assert "aiforge.io/ingest-token-rotated-at" in annotations


def test_config_update_updates_predictor_env_and_restarts(authed_deployment):
    """Updating capture settings pushes env vars to the predictor and
    triggers a controlled restart."""
    from unittest.mock import patch

    client = authed_deployment["client"]
    headers = authed_deployment["headers"]
    deployment_id = authed_deployment["deployment_id"]

    mock_k8s_client, mock_custom_api = _predictor_k8s_mock()
    with patch("monitoring.routes._K8S_AVAILABLE", True), patch(
        "monitoring.routes.k8s_client", mock_k8s_client
    ), patch("monitoring.routes.load_incluster_config"), patch(
        "monitoring.routes.load_kube_config"
    ):
        resp = client.put(
            f"/api/monitoring/deployments/{deployment_id}/config",
            headers=headers,
            data={
                "capture_enabled": "true",
                "capture_features": "true",
                "excluded_columns": "email,phone",
            },
        )
        assert resp.status_code == 200, resp.text

    mock_custom_api.patch_namespaced_custom_object.assert_called_once()
    body = mock_custom_api.patch_namespaced_custom_object.call_args[1]["body"]
    predictor = body["spec"]["predictor"]
    assert "aiforge.io/monitoring-config-updated-at" in predictor["annotations"]
    env = {e["name"]: e["value"] for e in predictor["containers"][0]["env"]}
    assert env["AIFORGE_CAPTURE_ENABLED"] == "true"
    assert env["AIFORGE_CAPTURE_FEATURES_ENABLED"] == "true"
    assert env["AIFORGE_EXCLUDED_COLUMNS"] == '["email", "phone"]'


def test_token_rotation_no_k8s_is_noop():
    """Without kubernetes client, token rotation is a no-op (no crash)."""
    from monitoring.routes import _trigger_predictor_restart

    # Should not raise even without kubernetes available
    _trigger_predictor_restart("dep-123")

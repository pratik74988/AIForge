"""Phase O7 route tests: auth, multi-tenant isolation, metrics proxy, and headers."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from db.base import Base
from db.models import (
    DeploymentRecord,
    MonitoringConfig,
    MonitoringReport,
    Project,
    RegisteredModelRecord,
)
from db.session import build_engine, reset_engine, session_scope


@pytest.fixture
def env_with_two_users(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'o7.db').as_posix()}"
    mlflow_url = f"sqlite:///{(tmp_path / 'o7_mlflow.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_MLFLOW_TRACKING_URI", mlflow_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        alice_reg = client.post(
            "/api/auth/register",
            json={"email": "alice@example.com", "password": "Password123!"},
        )
        assert alice_reg.status_code == 201, alice_reg.text
        alice_headers = {"Authorization": f"Bearer {alice_reg.json()['access_token']}"}
        alice_id = alice_reg.json()["user"]["id"]

        bob_reg = client.post(
            "/api/auth/register",
            json={"email": "bob@example.com", "password": "Password123!"},
        )
        assert bob_reg.status_code == 201, bob_reg.text
        bob_headers = {"Authorization": f"Bearer {bob_reg.json()['access_token']}"}

        with session_scope() as db:
            project = Project(user_id=alice_id, name="alice-project")
            db.add(project)
            db.flush()

            model = RegisteredModelRecord(
                project_id=project.id,
                user_id=alice_id,
                mlflow_model_name="alice-model",
            )
            db.add(model)
            db.flush()

            dep = DeploymentRecord(
                project_id=project.id,
                user_id=alice_id,
                registered_model_id=model.id,
                model_version=1,
                kserve_deployment_name="alice-dep-v1",
                namespace="default",
                status="READY",
            )
            db.add(dep)
            db.flush()

            cfg = MonitoringConfig(
                deployment_id=dep.id,
                project_id=project.id,
                user_id=alice_id,
                enabled=True,
                capture_enabled=True,
            )
            db.add(cfg)
            db.flush()

            report_ids = []
            for i in range(3):
                report = MonitoringReport(
                    deployment_id=dep.id,
                    project_id=project.id,
                    user_id=alice_id,
                    report_type="data_drift",
                    status="COMPLETED",
                    trigger="manual",
                    html_artifact_uri=f"runs:/run-{i}/monitoring/drift.html",
                    json_artifact_uri=f"runs:/run-{i}/monitoring/drift.json",
                    completed_at=datetime.now(timezone.utc),
                )
                db.add(report)
                db.flush()
                report_ids.append(report.id)

            deployment_id = dep.id
            project_id = project.id

        yield {
            "client": client,
            "alice_headers": alice_headers,
            "bob_headers": bob_headers,
            "deployment_id": deployment_id,
            "project_id": project_id,
            "report_ids": report_ids,
        }

    reset_engine()


def test_monitoring_endpoints_require_auth(env_with_two_users):
    client = env_with_two_users["client"]
    dep_id = env_with_two_users["deployment_id"]
    report_id = env_with_two_users["report_ids"][0]

    checks = [
        ("GET", f"/api/monitoring/deployments/{dep_id}/metrics"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/config"),
        ("PUT", f"/api/monitoring/deployments/{dep_id}/config"),
        ("POST", f"/api/monitoring/deployments/{dep_id}/ingest-token/rotate"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/reference-datasets"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/reports"),
        ("GET", f"/api/monitoring/reports/{report_id}"),
        ("GET", f"/api/monitoring/reports/{report_id}/artifact"),
        ("POST", f"/api/monitoring/deployments/{dep_id}/evaluate?reference_dataset_id=x"),
    ]
    for method, path in checks:
        resp = client.request(method, path)
        assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}"


def test_monitoring_endpoints_cross_user_isolation_404(env_with_two_users):
    client = env_with_two_users["client"]
    bob_headers = env_with_two_users["bob_headers"]
    dep_id = env_with_two_users["deployment_id"]
    report_id = env_with_two_users["report_ids"][0]

    checks = [
        ("GET", f"/api/monitoring/deployments/{dep_id}/metrics"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/config"),
        ("PUT", f"/api/monitoring/deployments/{dep_id}/config"),
        ("POST", f"/api/monitoring/deployments/{dep_id}/ingest-token/rotate"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/reference-datasets"),
        ("GET", f"/api/monitoring/deployments/{dep_id}/reports"),
        ("GET", f"/api/monitoring/reports/{report_id}"),
        ("GET", f"/api/monitoring/reports/{report_id}/artifact"),
        ("POST", f"/api/monitoring/deployments/{dep_id}/evaluate?reference_dataset_id=x"),
    ]
    for method, path in checks:
        resp = client.request(method, path, headers=bob_headers)
        assert resp.status_code == 404, f"{method} {path} returned {resp.status_code}"


def test_metrics_proxy_returns_scoped_data_and_rejects_injection(env_with_two_users):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    dep_id = env_with_two_users["deployment_id"]

    # Reject PromQL injection / non-allowlisted range values
    bad_resp = client.get(
        f"/api/monitoring/deployments/{dep_id}/metrics",
        params={"range": '1h"}) or sum(up) #'},
        headers=alice_headers,
    )
    assert bad_resp.status_code == 422

    fake_prom = MagicMock()
    fake_prom.get_deployment_metrics.return_value = {
        "deployment_id": dep_id,
        "range": "6h",
        "prometheus_available": True,
        "error": None,
        "request_rate": 4.2,
        "error_rate": 0.01,
        "latency_p50": 0.02,
        "latency_p95": 0.05,
        "latency_p99": 0.09,
        "cpu_usage": 0.15,
        "memory_bytes": 128000000.0,
        "pod_status": "READY",
        "series": {"request_rate": [{"timestamp": 1700000000.0, "value": 4.2}]},
    }
    with patch("monitoring.routes.get_prometheus_client", return_value=fake_prom):
        ok_resp = client.get(
            f"/api/monitoring/deployments/{dep_id}/metrics",
            params={"range": "6h"},
            headers=alice_headers,
        )

    assert ok_resp.status_code == 200, ok_resp.text
    body = ok_resp.json()
    assert body["deployment_id"] == dep_id
    assert body["request_rate"] == 4.2
    fake_prom.get_deployment_metrics.assert_called_once_with(
        dep_id, time_range="6h", pod_status_fallback="READY"
    )


def test_reports_pagination(env_with_two_users):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    dep_id = env_with_two_users["deployment_id"]

    page1 = client.get(
        f"/api/monitoring/deployments/{dep_id}/reports",
        params={"limit": 2, "offset": 0},
        headers=alice_headers,
    )
    page2 = client.get(
        f"/api/monitoring/deployments/{dep_id}/reports",
        params={"limit": 2, "offset": 2},
        headers=alice_headers,
    )

    assert page1.status_code == 200
    assert page2.status_code == 200
    assert len(page1.json()) == 2
    assert len(page2.json()) == 1


def test_artifact_download_sets_security_headers(env_with_two_users, tmp_path):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    report_id = env_with_two_users["report_ids"][0]

    html_file = tmp_path / "drift.html"
    html_file.write_text("<html><body>drift</body></html>", encoding="utf-8")

    fake_service = MagicMock()
    fake_service.tracking_service.backend.client.download_artifacts.return_value = str(
        html_file
    )
    with patch("monitoring.routes.get_drift_service", return_value=fake_service):
        resp = client.get(
            f"/api/monitoring/reports/{report_id}/artifact",
            params={"format": "html"},
            headers=alice_headers,
        )

    assert resp.status_code == 200, resp.text
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert "attachment" in resp.headers.get("content-disposition", "")
    assert "text/html" in resp.headers.get("content-type", "")
    assert "<html>" in resp.text


def test_artifact_malformed_uri_returns_400(env_with_two_users):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    dep_id = env_with_two_users["deployment_id"]

    with session_scope() as db:
        dep = db.get(DeploymentRecord, dep_id)
        bad_report = MonitoringReport(
            deployment_id=dep.id,
            project_id=dep.project_id,
            user_id=dep.user_id,
            report_type="data_drift",
            status="COMPLETED",
            trigger="manual",
            html_artifact_uri="runs:/missing-slash",
        )
        db.add(bad_report)
        db.flush()
        bad_report_id = bad_report.id

    with patch("monitoring.routes.get_drift_service", return_value=MagicMock()):
        resp = client.get(
            f"/api/monitoring/reports/{bad_report_id}/artifact",
            params={"format": "html"},
            headers=alice_headers,
        )

    assert resp.status_code == 400


def test_summary_requires_auth_and_enforces_cross_user_404(env_with_two_users):
    client = env_with_two_users["client"]
    dep_id = env_with_two_users["deployment_id"]
    bob_headers = env_with_two_users["bob_headers"]

    assert client.get(f"/api/monitoring/deployments/{dep_id}/summary").status_code == 401
    assert (
        client.get(
            f"/api/monitoring/deployments/{dep_id}/summary", headers=bob_headers
        ).status_code
        == 404
    )


def test_summary_missing_reports(env_with_two_users):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    dep_id = env_with_two_users["deployment_id"]

    with session_scope() as db:
        db.query(MonitoringReport).filter(
            MonitoringReport.deployment_id == dep_id
        ).delete()

    resp = client.get(
        f"/api/monitoring/deployments/{dep_id}/summary", headers=alice_headers
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["deployment_id"] == dep_id
    assert body["deployment_status"] == "READY"
    assert body["drift_state"] == "not_evaluated"
    assert body["monitoring_config"] is not None
    assert "ingest_token_hash" not in body["monitoring_config"]
    assert body["latest_report_id"] is None
    assert body["latest_report_at"] is None
    assert body["latest_report_completed_at"] is None
    assert body["latest_report_summary"] is None


@pytest.mark.parametrize(
    "drift_detected,summary_json,expected_state",
    [
        (True, {"drift_detected": True, "drift_share": 0.5}, "drift_detected"),
        (False, {"drift_detected": False, "drift_share": 0.0}, "no_drift"),
        (None, {"inconclusive": True, "status_reason": "insufficient_data"}, "inconclusive"),
    ],
)
def test_summary_distinguishes_drift_states(
    env_with_two_users, drift_detected, summary_json, expected_state
):
    client = env_with_two_users["client"]
    alice_headers = env_with_two_users["alice_headers"]
    dep_id = env_with_two_users["deployment_id"]

    with session_scope() as db:
        dep = db.get(DeploymentRecord, dep_id)
        dep.drift_status = (
            summary_json.get("status_reason")
            if summary_json.get("inconclusive")
            else expected_state
        )
        db.query(MonitoringReport).filter(
            MonitoringReport.deployment_id == dep_id
        ).delete()
        db.add(
            MonitoringReport(
                deployment_id=dep.id,
                project_id=dep.project_id,
                user_id=dep.user_id,
                report_type="data_drift",
                status="COMPLETED",
                trigger="manual",
                drift_detected=drift_detected,
                summary_json=summary_json,
                completed_at=datetime.now(timezone.utc),
            )
        )

    resp = client.get(
        f"/api/monitoring/deployments/{dep_id}/summary", headers=alice_headers
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["drift_state"] == expected_state
    assert body["latest_report_id"] is not None
    assert body["latest_report_at"] is not None
    assert body["latest_report_completed_at"] is not None
    assert body["latest_report_summary"] == summary_json

from unittest.mock import patch

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from api.main import app
from dataset_analyzer.analyzer import DatasetAnalyzer
from db.base import Base
from db.session import build_engine, reset_engine
from orchestration.planning_orchestrator import (
    OrchestratedPlanResult,
    PlanningAttemptRecord,
    PlanningProgress,
    WorkflowStage,
)
from planner.models.training_spec import TrainingSpec
from policy.compliance import check_compliance


@pytest.fixture
def authed_plan_client(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'plan_routes.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={"email": "planner@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
        yield client, headers

    reset_engine()


def _valid_profile() -> dict:
    df = pd.DataFrame(
        {
            "age": [25, 32, 47, 51],
            "city": ["NYC", "SF", "NYC", "LA"],
            "churn": [0, 1, 0, 1],
        }
    )
    return DatasetAnalyzer(df, target="churn").analyze().model_dump(mode="json")


def _make_spec(algorithm: str = "logistic_regression", cpu: int | None = None) -> TrainingSpec:
    return TrainingSpec.model_validate(
        {
            "spec_version": "1.0",
            "task": {"type": "classification", "target": "churn"},
            "features": {
                "include": None,
                "exclude": [],
                "numerical": ["age"],
                "categorical": ["city"],
            },
            "preprocessing": {"steps": []},
            "split": {"strategy": "random", "test_size": 0.2, "validation_size": 0.1},
            "model": {"template": "sklearn", "algorithm": algorithm, "hyperparameters": {}},
            "evaluation": {"primary_metric": "accuracy", "metrics": ["accuracy"]},
            "resources": {"cpu": cpu, "memory": None, "gpu": False, "max_runtime_minutes": None},
            "reproducibility": {"random_seed": 42},
        }
    )


def test_plan_route_returns_orchestrated_result(authed_plan_client):
    client, headers = authed_plan_client
    spec = _make_spec()
    compliance = check_compliance(spec)
    orchestrated = OrchestratedPlanResult(
        status=WorkflowStage.COMPLIANT,
        attempts_used=1,
        max_attempts=2,
        proposed_spec=spec,
        recommendations=[],
        requires_approval=True,
        compliance=compliance,
        original_spec=spec,
        revised_spec=None,
        attempts=[
            PlanningAttemptRecord(
                attempt_number=1,
                proposed_spec=spec,
                recommendations=[],
                requires_approval=True,
                compliance=compliance,
                feedback_sent=[],
            )
        ],
        remaining_errors=[],
        remaining_warnings=[],
    )

    with patch("api.routes.plan_pipeline", return_value=orchestrated):
        response = client.post(
            "/api/pipeline/plan",
            headers=headers,
            json={
                "dataset_profile": _valid_profile(),
                "user_requirement": "Predict churn.",
                "request_id": "plan-req-1",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "COMPLIANT"
    assert body["attempts_used"] == 1
    assert body["compliance"]["approved"] is True


def test_plan_status_route_returns_progress(authed_plan_client):
    client, headers = authed_plan_client
    progress = PlanningProgress(
        request_id="plan-req-2",
        stage=WorkflowStage.REVISING_PLAN,
        attempt_number=2,
        max_attempts=2,
        message="Revising TrainingSpec.",
    )
    with patch("api.routes.get_plan_progress", return_value=progress):
        response = client.get("/api/pipeline/plan/status/plan-req-2", headers=headers)

    assert response.status_code == 200
    assert response.json()["stage"] == "REVISING_PLAN"


def test_compile_still_blocks_rejected_or_approval_required_specs(authed_plan_client):
    client, headers = authed_plan_client
    rejected_spec = _make_spec(algorithm="bad_algo")
    resp_rejected = client.post(
        "/api/pipeline/compile",
        headers=headers,
        json={"spec": rejected_spec.model_dump(mode="json"), "user_approved": True},
    )
    assert resp_rejected.status_code == 422

    approval_spec = _make_spec(cpu=12)
    resp_approval = client.post(
        "/api/pipeline/compile",
        headers=headers,
        json={"spec": approval_spec.model_dump(mode="json"), "user_approved": True},
    )
    assert resp_approval.status_code == 403

from unittest.mock import Mock

import pandas as pd
import pytest

from dataset_analyzer.analyzer import DatasetAnalyzer
from dataset_analyzer.profile.models import DatasetProfile
from orchestration.planning_orchestrator import (
    PlanningOrchestrator,
    PlanningProgressTracker,
    WorkflowStage,
)
from planner.models.planner_result import PlannerResult
from planner.models.training_spec import TrainingSpec
from policy.compliance import check_compliance


def make_profile() -> DatasetProfile:
    df = pd.DataFrame(
        {
            "age": [25, 32, 47, 51],
            "city": ["NYC", "SF", "NYC", "LA"],
            "churn": [0, 1, 0, 1],
        }
    )
    return DatasetAnalyzer(df, target="churn").analyze()


def make_spec(
    *,
    algorithm: str = "logistic_regression",
    cpu: int | None = None,
    primary_metric: str = "accuracy",
) -> TrainingSpec:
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
            "model": {
                "template": "sklearn",
                "algorithm": algorithm,
                "hyperparameters": {},
            },
            "evaluation": {
                "primary_metric": primary_metric,
                "metrics": [primary_metric],
            },
            "resources": {
                "cpu": cpu,
                "memory": None,
                "gpu": False,
                "max_runtime_minutes": None,
            },
            "reproducibility": {"random_seed": 42},
        }
    )


def test_compliant_first_attempt_stops_without_retry():
    planner = Mock()
    planner.plan.return_value = PlannerResult(
        proposed_spec=make_spec(),
        recommendations=[],
        requires_approval=True,
    )
    tracker = PlanningProgressTracker()
    orchestrator = PlanningOrchestrator(
        planner=planner,
        compliance_checker=check_compliance,
        progress_tracker=tracker,
    )

    result = orchestrator.plan(
        profile=make_profile(),
        user_requirement="Predict churn.",
        request_id="req-1",
    )

    assert result.status == WorkflowStage.COMPLIANT
    assert result.attempts_used == 1
    assert result.revised_spec is None
    assert result.compliance.approved is True
    assert result.remaining_errors == []
    assert planner.plan.call_count == 1
    assert tracker.get("req-1").stage == WorkflowStage.COMPLIANT


def test_compliance_failure_triggers_single_structured_revision_and_passes():
    bad_spec = make_spec(algorithm="invalid_algo", primary_metric="wrong_metric")
    fixed_spec = make_spec(algorithm="logistic_regression", primary_metric="accuracy")

    planner = Mock()
    planner.plan.side_effect = [
        PlannerResult(proposed_spec=bad_spec, recommendations=[], requires_approval=False),
        PlannerResult(proposed_spec=fixed_spec, recommendations=[], requires_approval=False),
    ]

    orchestrator = PlanningOrchestrator(
        planner=planner,
        compliance_checker=check_compliance,
    )

    result = orchestrator.plan(
        profile=make_profile(),
        user_requirement="Predict churn.",
    )

    assert planner.plan.call_count == 2
    second_context = planner.plan.call_args_list[1].args[0]
    assert second_context.attempt_number == 2
    assert second_context.previous_spec["model"]["algorithm"] == "invalid_algo"
    rules_sent = {item["rule_id"]: item for item in second_context.compliance_feedback}
    assert "UNSUPPORTED_ALGORITHM" in rules_sent
    assert rules_sent["UNSUPPORTED_ALGORITHM"]["category"] == "model"
    assert rules_sent["UNSUPPORTED_ALGORITHM"]["relevant_field"] == "model.algorithm"
    assert "INVALID_PRIMARY_METRIC" in rules_sent

    assert result.status == WorkflowStage.COMPLIANT
    assert result.attempts_used == 2
    assert result.original_spec.model.algorithm == "invalid_algo"
    assert result.revised_spec.model.algorithm == "logistic_regression"
    assert result.proposed_spec.model.algorithm == "logistic_regression"
    assert len(result.attempts) == 2
    assert result.attempts[0].compliance.approved is False
    assert result.attempts[1].compliance.approved is True
    assert result.remaining_errors == []


def test_second_compliance_failure_rejects_without_third_attempt():
    bad_spec_1 = make_spec(algorithm="bad_algo_1")
    bad_spec_2 = make_spec(algorithm="bad_algo_2")

    planner = Mock()
    planner.plan.side_effect = [
        PlannerResult(proposed_spec=bad_spec_1, recommendations=[], requires_approval=False),
        PlannerResult(proposed_spec=bad_spec_2, recommendations=[], requires_approval=False),
    ]

    orchestrator = PlanningOrchestrator(
        planner=planner,
        compliance_checker=check_compliance,
    )

    result = orchestrator.plan(
        profile=make_profile(),
        user_requirement="Predict churn.",
    )

    assert planner.plan.call_count == 2
    assert result.status == WorkflowStage.REJECTED
    assert result.attempts_used == 2
    assert result.compliance.approved is False
    assert len(result.remaining_errors) == 1
    assert result.remaining_errors[0].code == "UNSUPPORTED_ALGORITHM"


def test_human_approval_required_cannot_be_bypassed_by_planner():
    high_cpu_spec = make_spec(cpu=12)

    planner = Mock()
    planner.plan.return_value = PlannerResult(
        proposed_spec=high_cpu_spec,
        recommendations=[],
        requires_approval=False,  # Planner tries to claim no approval needed
    )

    orchestrator = PlanningOrchestrator(
        planner=planner,
        compliance_checker=check_compliance,
    )

    result = orchestrator.plan(
        profile=make_profile(),
        user_requirement="Predict churn.",
    )

    assert planner.plan.call_count == 1
    assert result.status == WorkflowStage.REQUIRES_APPROVAL
    assert result.compliance.requires_human_approval is True
    assert result.requires_approval is True
    assert len(result.remaining_warnings) == 1
    assert result.remaining_warnings[0].code == "CPU_HUMAN_APPROVAL_REQUIRED"


def test_orchestrator_rejects_unlimited_retries():
    with pytest.raises(ValueError, match="max_attempts"):
        PlanningOrchestrator(planner=Mock(), max_attempts=3)

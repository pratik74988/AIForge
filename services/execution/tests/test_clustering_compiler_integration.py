
import pandas as pd
import pytest

from compiler.compiler import PipelineCompiler
from execution.execution_service import ExecutionService
from planner.models.training_spec import TrainingSpec
from policy.compliance import check_compliance
from policy.models.compliance_result import ComplianceResult


def _make_clustering_spec(algorithm: str, hyperparameters: dict) -> TrainingSpec:
    return TrainingSpec.model_validate({
        "task": {
            "type": "clustering",
        },
        "features": {
            "numerical": ["x", "y"],
            "categorical": [],
        },
        "preprocessing": {
            "steps": [],
        },
        "split": {
            "strategy": "random",
            "test_size": 0.2,
            "validation_size": 0.0,
        },
        "model": {
            "template": "sklearn",
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
        },
        "evaluation": {
            "primary_metric": "silhouette_score",
            "metrics": ["silhouette_score"],
        },
    })


@pytest.mark.parametrize(
    ("algorithm", "hyperparameters"),
    [
        ("kmeans", {"n_clusters": 2, "random_state": 42, "n_init": 10}),
        ("dbscan", {"eps": 1.0, "min_samples": 2}),
    ],
)
def test_lower_level_compiler_to_clustering_execution(algorithm, hyperparameters):
    """Capability-only coverage: bypasses governance with a synthetic approved
    ComplianceResult. Clustering is rejected by policy; see
    test_clustering_spec_is_rejected_by_governance.
    """
    spec = _make_clustering_spec(algorithm, hyperparameters)

    compliance = ComplianceResult(approved=True)

    compiled = PipelineCompiler().compile(spec, compliance)

    X = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 0.3, 10.0, 10.1, 10.2, 10.3],
        "y": [0.0, 0.2, 0.1, 0.3, 10.0, 10.2, 10.1, 10.3],
    })

    run = ExecutionService().execute(
        X=X,
        spec=spec,
        compiled_pipeline=compiled,
    )

    assert run.split is None
    assert run.result.fitted_pipeline is compiled.pipeline
    assert "silhouette_score" in run.result.metrics
    assert run.result.execution_time_seconds >= 0


def test_clustering_spec_is_rejected_by_governance():
    spec = _make_clustering_spec(
        "kmeans", {"n_clusters": 2, "random_state": 42, "n_init": 10}
    )

    compliance = check_compliance(spec)

    assert compliance.approved is False
    assert compliance.requires_human_approval is False
    assert any(
        error.code == "UNSUPPORTED_TASK" for error in compliance.errors
    )

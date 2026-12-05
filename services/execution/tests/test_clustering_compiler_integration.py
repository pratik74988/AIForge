
import pandas as pd
import pytest

from compiler.compiler import PipelineCompiler
from execution.execution_service import ExecutionService
from planner.models.training_spec import TrainingSpec
from policy.models.compliance_result import ComplianceResult


@pytest.mark.parametrize(
    ("algorithm", "hyperparameters"),
    [
        ("kmeans", {"n_clusters": 2, "random_state": 42, "n_init": 10}),
        ("dbscan", {"eps": 1.0, "min_samples": 2}),
    ],
)
def test_compiler_to_clustering_execution(algorithm, hyperparameters):
    spec = TrainingSpec.model_validate({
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

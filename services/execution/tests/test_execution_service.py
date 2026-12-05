
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
import pytest

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.execution_service import ExecutionService
from planner.models.training_spec import TrainingSpec


def test_service_splits_and_executes_regression():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([2 * value + 1 for value in range(100)])

    spec = TrainingSpec.model_validate({
        "task": {
            "type": "regression",
            "target": "target",
        },
        "split": {
            "strategy": "random",
            "test_size": 0.2,
            "validation_size": 0.1,
        },
        "model": {
            "template": "sklearn",
            "algorithm": "linear_regression",
        },
        "evaluation": {
            "primary_metric": "r2",
            "metrics": ["mae", "r2"],
        },
    })

    pipeline = Pipeline([("model", LinearRegression())])
    compiled = CompiledPipeline(
        template="sklearn",
        algorithm="linear_regression",
        evaluation_metrics=["mae", "r2"],
        primary_metric="r2",
        template_class=type(pipeline),
        pipeline=pipeline,
    )

    run = ExecutionService().execute(X, y, spec, compiled)

    assert len(run.split.X_train) == 70
    assert len(run.split.X_validation) == 10
    assert len(run.split.X_test) == 20
    assert run.result.metrics["mae"] < 1e-8
    assert run.result.metrics["r2"] > 0.999




def test_service_rejects_mismatched_algorithm():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series([2 * value + 1 for value in range(100)])

    spec = TrainingSpec.model_validate({
        "task": {"type": "regression", "target": "target"},
        "split": {"strategy": "random", "test_size": 0.2},
        "model": {
            "template": "sklearn",
            "algorithm": "linear_regression",
        },
        "evaluation": {
            "primary_metric": "r2",
            "metrics": ["mae", "r2"],
        },
    })

    pipeline = Pipeline([("model", LinearRegression())])
    compiled = CompiledPipeline(
        template="sklearn",
        algorithm="random_forest",
        evaluation_metrics=["mae", "r2"],
        primary_metric="r2",
        template_class=type(pipeline),
        pipeline=pipeline,
    )

    with pytest.raises(ValueError, match="algorithm"):
        ExecutionService().execute(X, y, spec, compiled)

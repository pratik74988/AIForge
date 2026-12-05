
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.executor import LocalExecutor


@pytest.fixture
def executor():
    return LocalExecutor()


def make_compiled_pipeline(
    pipeline,
    metrics,
    primary_metric,
):
    return CompiledPipeline(
        template="sklearn",
        algorithm="test_model",
        evaluation_metrics=metrics,
        primary_metric=primary_metric,
        template_class=type(pipeline),
        pipeline=pipeline,
    )


def test_executes_regression_pipeline(executor):
    X_train = pd.DataFrame({"x": [1, 2, 3, 4, 5]})
    y_train = np.array([2, 4, 6, 8, 10])

    X_test = pd.DataFrame({"x": [6, 7]})
    y_test = np.array([12, 14])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ])

    compiled = make_compiled_pipeline(
        pipeline,
        ["mae", "mse", "rmse", "r2"],
        "r2",
    )

    result = executor.execute(
        compiled, X_train, y_train, X_test, y_test
    )

    assert result.metrics["mae"] == pytest.approx(0.0, abs=1e-8)
    assert result.metrics["mse"] == pytest.approx(0.0, abs=1e-8)
    assert result.metrics["rmse"] == pytest.approx(0.0, abs=1e-8)
    assert result.metrics["r2"] == pytest.approx(1.0)
    assert result.execution_time_seconds >= 0
    assert result.fitted_pipeline is pipeline


def test_executes_classification_pipeline(executor):
    X_train = pd.DataFrame({
        "x": [0, 1, 2, 3, 4, 5, 6, 7],
    })
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    X_test = pd.DataFrame({"x": [1.5, 5.5]})
    y_test = np.array([0, 1])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression()),
    ])

    compiled = make_compiled_pipeline(
        pipeline,
        ["accuracy", "precision", "recall", "f1"],
        "accuracy",
    )

    result = executor.execute(
        compiled, X_train, y_train, X_test, y_test
    )

    assert result.metrics["accuracy"] == pytest.approx(1.0)
    assert result.metrics["precision"] == pytest.approx(1.0)
    assert result.metrics["recall"] == pytest.approx(1.0)
    assert result.metrics["f1"] == pytest.approx(1.0)


def test_rejects_missing_pipeline(executor):
    compiled = make_compiled_pipeline(
        pipeline=None,
        metrics=["accuracy"],
        primary_metric="accuracy",
    )

    with pytest.raises(ValueError, match="without a pipeline"):
        executor.execute(
            compiled,
            pd.DataFrame({"x": [1, 2]}),
            np.array([0, 1]),
            pd.DataFrame({"x": [3]}),
            np.array([0]),
        )


def test_rejects_unsupported_metric(executor):
    pipeline = Pipeline([
        ("model", LinearRegression()),
    ])

    compiled = make_compiled_pipeline(
        pipeline,
        ["unknown_metric"],
        "unknown_metric",
    )

    with pytest.raises(ValueError, match="Unsupported evaluation metrics"):
        executor.execute(
            compiled,
            pd.DataFrame({"x": [1, 2, 3]}),
            np.array([2, 4, 6]),
            pd.DataFrame({"x": [4]}),
            np.array([8]),
        )


def test_returns_empty_metrics_when_none_requested(executor):
    pipeline = Pipeline([
        ("model", LinearRegression()),
    ])

    compiled = make_compiled_pipeline(
        pipeline,
        [],
        "r2",
    )

    result = executor.execute(
        compiled,
        pd.DataFrame({"x": [1, 2, 3]}),
        np.array([2, 4, 6]),
        pd.DataFrame({"x": [4]}),
        np.array([8]),
    )

    assert result.metrics == {}

# def test_rejects_empty_metrics(executor):
#     pipeline = Pipeline([("model", LinearRegression())])
#     compiled = make_compiled_pipeline(pipeline, [], "r2")

#     with pytest.raises(ValueError, match="At least one"):
#         executor.execute(
#             compiled,
#             pd.DataFrame({"x": [1, 2, 3]}),
#             np.array([2, 4, 6]),
#             pd.DataFrame({"x": [4]}),
#             np.array([8]),
#         )


def test_rejects_mixed_classification_and_regression_metrics(executor):
    pipeline = Pipeline([("model", LinearRegression())])
    compiled = make_compiled_pipeline(
        pipeline, ["accuracy", "mae"], "accuracy"
    )

    with pytest.raises(ValueError, match="cannot be mixed"):
        executor.execute(
            compiled,
            pd.DataFrame({"x": [1, 2, 3]}),
            np.array([2, 4, 6]),
            pd.DataFrame({"x": [4]}),
            np.array([8]),
        )


def test_rejects_primary_metric_not_requested(executor):
    pipeline = Pipeline([("model", LinearRegression())])
    compiled = make_compiled_pipeline(
        pipeline, ["mae"], "r2"
    )

    with pytest.raises(ValueError, match="primary metric"):
        executor.execute(
            compiled,
            pd.DataFrame({"x": [1, 2, 3]}),
            np.array([2, 4, 6]),
            pd.DataFrame({"x": [4]}),
            np.array([8]),
        )


def test_calculates_binary_roc_auc(executor):
    X_train = pd.DataFrame({"x": [0, 1, 2, 3, 4, 5, 6, 7]})
    y_train = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    X_test = pd.DataFrame({"x": [1, 2, 5, 6]})
    y_test = np.array([0, 0, 1, 1])

    pipeline = Pipeline([("model", LogisticRegression())])
    compiled = make_compiled_pipeline(
        pipeline, ["accuracy", "roc_auc"], "roc_auc"
    )

    result = executor.execute(
        compiled, X_train, y_train, X_test, y_test
    )

    assert result.metrics["roc_auc"] == pytest.approx(1.0)

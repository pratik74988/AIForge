
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.data_splitter import DatasetSplitter
from execution.executor import LocalExecutor
from planner.models.training_spec import SplitSpec, TaskType


def test_splitter_output_can_be_executed():
    X = pd.DataFrame({
        "feature": range(100),
    })
    y = pd.Series([2 * value + 1 for value in range(100)])

    split = DatasetSplitter().split(
        X=X,
        y=y,
        spec=SplitSpec(strategy="random", test_size=0.2),
        task_type=TaskType.REGRESSION,
        random_seed=42,
    )

    pipeline = Pipeline([
        ("model", LinearRegression()),
    ])

    compiled = CompiledPipeline(
        template="sklearn",
        algorithm="linear_regression",
        evaluation_metrics=["mae", "r2"],
        primary_metric="r2",
        template_class=type(pipeline),
        pipeline=pipeline,
    )

    result = LocalExecutor().execute(
        compiled_pipeline=compiled,
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
        y_test=split.y_test,
    )

    assert result.metrics["mae"] < 1e-8
    assert result.metrics["r2"] > 0.999
    assert result.execution_time_seconds >= 0

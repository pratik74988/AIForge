
"""Local execution engine for compiled sklearn pipelines."""
import pandas as pd
from time import perf_counter
from typing import Any, Callable
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.models.execution_result import ExecutionResult


CLASSIFICATION_METRICS: dict[str, Callable[..., float]] = {
    "accuracy": accuracy_score,
    "precision": lambda y, p: precision_score(
        y, p, average="weighted", zero_division=0
    ),
    "recall": lambda y, p: recall_score(
        y, p, average="weighted", zero_division=0
    ),
    "f1": lambda y, p: f1_score(
        y, p, average="weighted", zero_division=0
    ),
    "f1_macro": lambda y, p: f1_score(
        y, p, average="macro", zero_division=0
    ),
}

REGRESSION_METRICS: dict[str, Callable[..., float]] = {
    "mae": mean_absolute_error,
    "mse": mean_squared_error,
    "rmse": lambda y, p: mean_squared_error(y, p) ** 0.5,
    "r2": r2_score,
}


class LocalExecutor:
    """Fit and evaluate a compiled sklearn pipeline locally."""

    def execute(
        self,
        compiled_pipeline: CompiledPipeline,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
    ) -> ExecutionResult:
        """Fit the pipeline and calculate its requested metrics."""

        pipeline = compiled_pipeline.pipeline

        if pipeline is None:
            raise ValueError(
                "Cannot execute a CompiledPipeline without a pipeline."
            )

        metrics_requested = compiled_pipeline.evaluation_metrics
        primary_metric = compiled_pipeline.primary_metric

        if metrics_requested and primary_metric not in metrics_requested:
             raise ValueError(
                 "The primary metric must be included in evaluation_metrics."
            )

        classification = set(metrics_requested) & set(
            CLASSIFICATION_METRICS
        )
        regression = set(metrics_requested) & set(REGRESSION_METRICS)

        if classification and regression:
            raise ValueError(
                "Classification and regression metrics cannot be mixed."
            )

        supported = classification | regression
        unsupported = set(metrics_requested) - supported - {"roc_auc"}

        if unsupported:
            raise ValueError(
                f"Unsupported evaluation metrics: {sorted(unsupported)}"
            )

        if "roc_auc" in metrics_requested and regression:
            raise ValueError(
                "ROC AUC cannot be combined with regression metrics."
            )

        if "roc_auc" in metrics_requested and not (
            classification or "roc_auc" in metrics_requested
        ):
            raise ValueError("ROC AUC requires classification.")

        start_time = perf_counter()

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        metrics: dict[str, float] = {}

        for metric in metrics_requested:
            if metric == "roc_auc":
                if hasattr(pipeline, "predict_proba"):
                    scores = pipeline.predict_proba(X_test)

                    if scores.shape[1] == 2:
                        value = roc_auc_score(y_test, scores[:, 1])
                    else:
                        value = roc_auc_score(
                            y_test,
                            scores,
                            multi_class="ovr",
                            average="weighted",
                        )

                elif hasattr(pipeline, "decision_function"):
                    scores = pipeline.decision_function(X_test)

                    if np.ndim(scores) != 1:
                        raise ValueError(
                            "Multiclass ROC AUC requires predict_proba "
                            "support in this execution version."
                        )

                    value = roc_auc_score(y_test, scores)

                else:
                    raise ValueError(
                        "ROC AUC requires predict_proba or "
                        "decision_function support."
                    )

            elif metric in CLASSIFICATION_METRICS:
                value = CLASSIFICATION_METRICS[metric](
                    y_test, predictions
                )
            else:
                value = REGRESSION_METRICS[metric](
                    y_test, predictions
                )

            metrics[metric] = float(value)

        return ExecutionResult(
            metrics=metrics,
            execution_time_seconds=perf_counter() - start_time,
            fitted_pipeline=pipeline,
            predictions=pd.Series(
                predictions,
                index=X_test.index,
                name="prediction",
            ),
)

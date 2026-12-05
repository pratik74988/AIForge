
"""Local execution engine for compiled sklearn clustering pipelines."""

from time import perf_counter
from typing import Any
import pandas as pd
import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.models.execution_result import ExecutionResult


CLUSTERING_METRICS = {
    "silhouette_score": silhouette_score,
    "davies_bouldin_score": davies_bouldin_score,
    "calinski_harabasz_score": calinski_harabasz_score,
}


class ClusteringExecutor:
    """Fit and evaluate an unsupervised clustering pipeline."""

    
    def execute(
        self,
        compiled_pipeline: CompiledPipeline,
        X: Any,
    ) -> ExecutionResult:
        """Fit clustering pipeline and calculate requested metrics."""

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

        unsupported = set(metrics_requested) - set(CLUSTERING_METRICS)
        if unsupported:
            raise ValueError(
                f"Unsupported clustering metrics: {sorted(unsupported)}"
            )

        if len(X) < 3 and metrics_requested:
            raise ValueError(
                "At least three samples are required for clustering metrics."
            )

        if not hasattr(pipeline, "steps") or not pipeline.steps:
            raise ValueError(
                "The compiled clustering pipeline must contain pipeline steps."
            )

        start_time = perf_counter()

        # Fit all preprocessing steps without fitting the final estimator.
        if len(pipeline.steps) > 1:
            preprocessing = pipeline[:-1]
            transformed_X = preprocessing.fit_transform(X)
        else:
            transformed_X = X

        # Fit the clustering estimator directly. This works for both K-Means
        # and DBSCAN, whose fit_predict behavior differs from predict behavior.
        estimator = pipeline.steps[-1][1]

        if not hasattr(estimator, "fit_predict"):
            raise ValueError(
                "The final clustering estimator must support fit_predict."
            )

        labels = np.asarray(estimator.fit_predict(transformed_X))

        metrics: dict[str, float] = {}

        if metrics_requested:
            valid = labels != -1
            valid_labels = labels[valid]
            cluster_count = len(np.unique(valid_labels))

            if len(valid_labels) < 3:
                raise ValueError(
                    "Not enough non-noise samples to calculate clustering metrics."
                )

            if cluster_count < 2 or cluster_count >= len(valid_labels):
                raise ValueError(
                    "Clustering metrics require at least two clusters "
                    "and fewer clusters than evaluated samples."
                )

            evaluated_X = transformed_X[valid]

            for metric in metrics_requested:
                metrics[metric] = float(
                    CLUSTERING_METRICS[metric](evaluated_X, valid_labels)
                )

        return ExecutionResult(
            metrics=metrics,
            execution_time_seconds=perf_counter() - start_time,
            fitted_pipeline=pipeline,
            labels=pd.Series(
                labels,
                index=X.index,
                name="cluster",
            ),
        )
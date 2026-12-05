
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans, DBSCAN
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.clustering_executor import ClusteringExecutor


def make_compiled(pipeline, metrics=None, primary_metric="silhouette_score"):
    metrics = metrics or []
    return CompiledPipeline(
        template="sklearn",
        algorithm="kmeans",
        preprocessing_steps=[],
        hyperparameters={},
        evaluation_metrics=metrics,
        primary_metric=primary_metric,
        template_class=type(pipeline),
        pipeline=pipeline,
    )


def sample_data():
    return pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.0, 0.2, 0.1, 10.0, 10.2, 10.1],
    })


def test_kmeans_executes_and_returns_metrics():
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", KMeans(n_clusters=2, random_state=42, n_init=10)),
    ])
    compiled = make_compiled(
        pipeline,
        ["silhouette_score"],
    )

    result = ClusteringExecutor().execute(compiled, sample_data())

    assert "silhouette_score" in result.metrics
    assert result.metrics["silhouette_score"] > 0
    assert result.execution_time_seconds >= 0
    assert result.fitted_pipeline is pipeline


def test_clustering_allows_no_metrics():
    compiled = make_compiled(
        Pipeline([("model", KMeans(n_clusters=2, random_state=42, n_init=10))])
    )

    result = ClusteringExecutor().execute(compiled, sample_data())

    assert result.metrics == {}


def test_rejects_unsupported_metric():
    compiled = make_compiled(
        Pipeline([("model", KMeans(n_clusters=2, random_state=42, n_init=10))]),
        ["accuracy"],
        primary_metric="accuracy",
    )

    with pytest.raises(ValueError, match="Unsupported clustering metrics"):
        ClusteringExecutor().execute(compiled, sample_data())


def test_dbscan_executes_without_predict():
    pipeline = Pipeline([
        ("model", DBSCAN(eps=1.0, min_samples=2)),
    ])
    compiled = make_compiled(pipeline)

    result = ClusteringExecutor().execute(compiled, sample_data())

    assert result.fitted_pipeline is pipeline


def test_rejects_missing_pipeline():
    compiled = make_compiled(None)

    with pytest.raises(ValueError, match="without a pipeline"):
        ClusteringExecutor().execute(compiled, sample_data())

def test_preprocessing_is_fitted_before_clustering():
    from sklearn.preprocessing import StandardScaler

    X = sample_data()
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("model", KMeans(n_clusters=2, random_state=42, n_init=10)),
    ])

    compiled = make_compiled(pipeline)

    result = ClusteringExecutor().execute(compiled, X)

    assert result.fitted_pipeline.named_steps["scale"].mean_ is not None
    assert result.fitted_pipeline.named_steps["model"].labels_.shape[0] == len(X)


def test_rejects_single_cluster_when_metrics_requested():
    X = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 0.3, 0.4],
        "y": [0.0, 0.1, 0.2, 0.3, 0.4],
    })
    pipeline = Pipeline([
        ("model", KMeans(n_clusters=1, random_state=42, n_init=10)),
    ])
    compiled = make_compiled(pipeline, ["silhouette_score"])

    with pytest.raises(ValueError, match="at least two clusters"):
        ClusteringExecutor().execute(compiled, X)


def test_rejects_all_noise_when_metrics_requested():
    X = pd.DataFrame({
        "x": [0.0, 10.0, 20.0, 30.0],
        "y": [0.0, 10.0, 20.0, 30.0],
    })
    pipeline = Pipeline([
        ("model", DBSCAN(eps=0.01, min_samples=2)),
    ])
    compiled = make_compiled(pipeline, ["silhouette_score"])

    with pytest.raises(ValueError, match="non-noise samples"):
        ClusteringExecutor().execute(compiled, X)

import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.execution_service import ExecutionService
from planner.models.training_spec import TrainingSpec


def test_service_executes_clustering_without_supervised_split():
    spec = TrainingSpec.model_validate({
        "task": {
            "type": "clustering",
            # "target": "unused",  # Clustering should not need a target.
        },
        "split": {
            "strategy": "random",
            "test_size": 0.2,
            "validation_size": 0.0,
        },
        "model": {
            "template": "sklearn",
            "algorithm": "kmeans",
        },
        "evaluation": {
            "primary_metric": "silhouette_score",
            "metrics": ["silhouette_score"],
        },
    })

    X = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.0, 0.2, 0.1, 10.0, 10.2, 10.1],
    })

    pipeline = Pipeline([
        ("model", KMeans(n_clusters=2, random_state=42, n_init=10)),
    ])

    compiled = CompiledPipeline(
        template="sklearn",
        algorithm="kmeans",
        evaluation_metrics=["silhouette_score"],
        primary_metric="silhouette_score",
        template_class=type(pipeline),
        pipeline=pipeline,
    )

    run = ExecutionService().execute(
        X=X,
        # y=pd.Series(dtype=float),  # Clustering must not need a target.
        spec=spec,
        compiled_pipeline=compiled,
    )

    assert run.split is None
    assert "silhouette_score" in run.result.metrics
    assert run.result.metrics["silhouette_score"] > 0
    assert run.result.fitted_pipeline is pipeline


def test_service_rejects_clustering_spec_with_wrong_algorithm():
    spec = TrainingSpec.model_validate({
        "task": {"type": "clustering",},
        "split": {
            "strategy": "random",
            "test_size": 0.2,
            "validation_size": 0.0,
        },
        "model": {
            "template": "sklearn",
            "algorithm": "kmeans",
        },
        "evaluation": {
            "primary_metric": "silhouette_score",
            "metrics": ["silhouette_score"],
        },
    })

    pipeline = Pipeline([
        ("model", KMeans(n_clusters=2, random_state=42, n_init=10)),
    ])

    compiled = CompiledPipeline(
        template="sklearn",
        algorithm="dbscan",
        evaluation_metrics=["silhouette_score"],
        primary_metric="silhouette_score",
        template_class=type(pipeline),
        pipeline=pipeline,
    )

    X = pd.DataFrame({
        "x": [0.0, 0.1, 0.2, 10.0, 10.1, 10.2],
        "y": [0.0, 0.2, 0.1, 10.0, 10.2, 10.1],
    })

    with pytest.raises(ValueError, match="algorithm"):
        ExecutionService().execute(
            X=X,
            y=pd.Series(dtype=float),
            spec=spec,
            compiled_pipeline=compiled,
        )

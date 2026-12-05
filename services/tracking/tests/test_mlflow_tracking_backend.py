import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import numpy as np

from planner.models.training_spec import (
    EvaluationSpec,
    FeatureSpec,
    ModelSpec,
    PreprocessingSpec,
    ReproducibilitySpec,
    ResourceSpec,
    SplitSpec,
    TaskSpec,
    TaskType,
    TrainingSpec,
)
from execution.models.execution_result import ExecutionResult
from tracking.adapters.mlflow import MLflowTrackingBackend
from tracking.models import TrackingRequest
import mlflow
from mlflow import MlflowClient


@pytest.fixture
def tracking_request(fitted_pipeline, training_spec):
    predictions = pd.Series(
        [0, 1, 0, 1],
        index=[0, 1, 2, 3],
        name="prediction",
    )

    return TrackingRequest(
        execution_result=ExecutionResult(
            metrics={"accuracy": 0.9},
            execution_time_seconds=0.1,
            fitted_pipeline=fitted_pipeline,
            predictions=predictions,
        ),
        training_spec=training_spec,
    )


@pytest.fixture
def fitted_pipeline():
    X = pd.DataFrame({"feature": [1, 2, 3, 4, 5, 6]})
    y = pd.Series([0, 0, 0, 1, 1, 1])

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression()),
    ])
    pipeline.fit(X, y)

    return pipeline


# @pytest.fixture
# def training_spec():
#     return TrainingSpec(
#         task=TaskSpec(
#             type=TaskType.CLASSIFICATION,
#             target="target",
#         ),
#         features=FeatureSpec(),
#         preprocessing=PreprocessingSpec(),
#         split=SplitSpec(
#             strategy="random",
#             test_size=0.2,
#         ),
#         model=ModelSpec(
#             template="classification",
#             algorithm="logistic_regression",
#         ),
#         evaluation=EvaluationSpec(
#             primary_metric="accuracy",
#             metrics=["accuracy"],
#         ),
#         resources=ResourceSpec(),
#         reproducibility=ReproducibilitySpec(
#             random_seed=42,
#         ),
#     )

@pytest.fixture
def backend(tmp_path):
    return MLflowTrackingBackend(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}"
    )
    


def test_tracks_run_and_model(
    backend, fitted_pipeline, training_spec
):
    result = ExecutionResult(
        metrics={"accuracy": 0.95},
        execution_time_seconds=1.5,
        fitted_pipeline=fitted_pipeline,
    )

    request = TrackingRequest(
        execution_result=result,
        training_spec=training_spec,
        experiment_name="test-experiment",
    )

    tracked = backend.track_run(request)

    assert tracked.run_id
    assert tracked.experiment_id
    assert tracked.status == "FINISHED"
    assert tracked.metrics["accuracy"] == 0.95

    artifact_names = {artifact.name for artifact in tracked.artifacts}
    assert "model" in artifact_names
    assert "training_spec" in artifact_names


def test_tracks_prediction_artifact(
    backend, fitted_pipeline, training_spec
):
    predictions = pd.Series(
        [0, 1, 1],
        index=[10, 11, 12],
        name="prediction",
    )

    result = ExecutionResult(
        metrics={"accuracy": 0.95},
        execution_time_seconds=1.5,
        fitted_pipeline=fitted_pipeline,
        predictions=predictions,
    )

    request = TrackingRequest(
        execution_result=result,
        training_spec=training_spec,
    )

    tracked = backend.track_run(request)

    prediction_artifact = next(
        artifact
        for artifact in tracked.artifacts
        if artifact.name == "predictions"
    )

    assert prediction_artifact.format == "csv"


def test_tracks_clustering_labels(
    backend, fitted_pipeline, training_spec
):
    labels = pd.Series(
        [0, 0, 1, 1, -1],
        index=[10, 11, 12, 13, 14],
        name="cluster",
    )

    result = ExecutionResult(
        metrics={"silhouette_score": 0.75},
        execution_time_seconds=1.5,
        fitted_pipeline=fitted_pipeline,
        labels=labels,
    )

    request = TrackingRequest(
        execution_result=result,
        training_spec=training_spec,
    )

    tracked = backend.track_run(request)

    label_artifact = next(
        artifact
        for artifact in tracked.artifacts
        if artifact.name == "cluster_labels"
    )

    assert label_artifact.format == "csv"

@staticmethod
def _log_params(client, run_id: str, params: dict[str, str]) -> None:
    for key, value in params.items():
        client.log_param(run_id, key, value)


@staticmethod
def _log_metrics(
    client,
    run_id: str,
    metrics: dict[str, float],
) -> None:
    for key, value in metrics.items():
        client.log_metric(run_id, key, value)


def test_saved_model_can_be_loaded(
    backend, fitted_pipeline, training_spec, tmp_path
):
    request = TrackingRequest(
        execution_result=ExecutionResult(
            metrics={"accuracy": 0.95},
            execution_time_seconds=1.5,
            fitted_pipeline=fitted_pipeline,
        ),
        training_spec=training_spec,
    )

    tracked = backend.track_run(request)

    model_path = backend.client.download_artifacts(
        tracked.run_id,
        "model",
        str(tmp_path),
    )

    loaded_model = mlflow.sklearn.load_model(model_path)

    X = pd.DataFrame({"feature": [2, 5]})

    assert (
        loaded_model.predict(X).tolist()
        == fitted_pipeline.predict(X).tolist()
    )


def test_prediction_artifact_preserves_indices(
    backend, fitted_pipeline, training_spec, tmp_path
):
    predictions = pd.Series(
        [0, 1, 1],
        index=[10, 11, 12],
        name="prediction",
    )

    request = TrackingRequest(
        execution_result=ExecutionResult(
            metrics={"accuracy": 0.95},
            execution_time_seconds=1.5,
            fitted_pipeline=fitted_pipeline,
            predictions=predictions,
        ),
        training_spec=training_spec,
    )

    tracked = backend.track_run(request)

    client = MlflowClient(
        tracking_uri=backend.client.tracking_uri
    )

    artifact_path = client.download_artifacts(
        tracked.run_id,
        "outputs/predictions.csv",
        str(tmp_path),
    )

    saved = pd.read_csv(artifact_path, index_col=0)

    assert saved.index.tolist() == [10, 11, 12]
    assert saved["prediction"].tolist() == [0, 1, 1]


def test_clustering_artifact_preserves_noise_labels(
    backend, fitted_pipeline, training_spec, tmp_path
):
    labels = pd.Series(
        [0, 0, 1, 1, -1],
        index=[10, 11, 12, 13, 14],
        name="cluster",
    )

    request = TrackingRequest(
        execution_result=ExecutionResult(
            metrics={"silhouette_score": 0.75},
            execution_time_seconds=1.5,
            fitted_pipeline=fitted_pipeline,
            labels=labels,
        ),
        training_spec=training_spec,
    )

    tracked = backend.track_run(request)

    client = MlflowClient(
        tracking_uri=backend.client.tracking_uri
    )

    artifact_path = client.download_artifacts(
        tracked.run_id,
        "outputs/cluster_labels.csv",
        str(tmp_path),
    )

    saved = pd.read_csv(artifact_path, index_col=0)

    assert saved.index.tolist() == [10, 11, 12, 13, 14]
    assert saved["cluster"].tolist() == [0, 0, 1, 1, -1]


def test_retrieves_tracked_run(backend, tracking_request):
    tracked = backend.track_run(tracking_request)

    retrieved = backend.get_run(tracked.run_id)

    assert retrieved.run_id == tracked.run_id
    assert retrieved.experiment_id == tracked.experiment_id
    assert retrieved.status == "FINISHED"
    assert retrieved.metrics["accuracy"] == tracked.metrics["accuracy"]

    
    assert any(
    artifact.uri == f"runs:/{tracked.run_id}/model/MLmodel"
    for artifact in retrieved.artifacts
    )
    

def test_downloads_saved_model(backend, tracking_request, tmp_path):
    tracked = backend.track_run(tracking_request)

    model_path = backend.download_artifact(
        run_id=tracked.run_id,
        artifact_path="model",
        dst_path=tmp_path / "downloaded",
    )

    loaded_model = mlflow.sklearn.load_model(str(model_path))

    sample = pd.DataFrame({"feature": [2, 5]})

    original_predictions = (
        tracking_request.execution_result.fitted_pipeline.predict(sample)
    )
    loaded_predictions = loaded_model.predict(sample)

    np.testing.assert_array_equal(
        loaded_predictions,
        original_predictions,
    )

def test_retrieves_nested_artifacts(backend, tracking_request):
    tracked = backend.track_run(tracking_request)

    retrieved = backend.get_run(tracked.run_id)

    artifact_uris = {artifact.uri for artifact in retrieved.artifacts}

    assert f"runs:/{tracked.run_id}/metadata/training_spec.json" in artifact_uris
    assert f"runs:/{tracked.run_id}/model/MLmodel" in artifact_uris
    assert f"runs:/{tracked.run_id}/outputs/predictions.csv" in artifact_uris
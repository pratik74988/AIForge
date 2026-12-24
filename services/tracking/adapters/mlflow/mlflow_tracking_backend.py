import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
# from typing import Any
import os
import mlflow
import pandas as pd
from mlflow import MlflowClient

from tracking.models import ArtifactInfo, TrackingRequest, TrackingResult
from tracking.interfaces.tracking_backend import TrackingBackend

class MLflowTrackingBackend(TrackingBackend):
    """MLflow implementation of the AIForge tracking backend."""

    # def __init__(self, tracking_uri: str = "file:./mlruns") -> None:
    #     self.client = MlflowClient(tracking_uri=tracking_uri)
    

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = (
            tracking_uri
            or os.getenv(
                "MLFLOW_TRACKING_URI",
                "http://127.0.0.1:5000",
            )
        )
        self.client = MlflowClient(tracking_uri=self.tracking_uri)

    def _get_or_create_experiment(self, name: str) -> str:
        experiment = self.client.get_experiment_by_name(name)

        if experiment is not None:
            return experiment.experiment_id

        return self.client.create_experiment(name)
    def get_run(self, run_id: str) -> TrackingResult:
        run = self.client.get_run(run_id)

        artifact_infos = self._list_artifacts_recursive(run_id)

        return TrackingResult(
            experiment_id=run.info.experiment_id,
            run_id=run.info.run_id,
            run_name=run.data.tags.get("mlflow.runName"),
            status=run.info.status,
            metrics=run.data.metrics,
            artifacts=artifact_infos,
            started_at=(
                datetime.fromtimestamp(
                    run.info.start_time / 1000,
                    tz=timezone.utc,
                )
                if run.info.start_time is not None
                else None
            ),
            finished_at=(
                datetime.fromtimestamp(
                    run.info.end_time / 1000,
                    tz=timezone.utc,
                )
                if run.info.end_time is not None
                else None
            ),
        )


    def download_artifact(
        self,
        run_id: str,
        artifact_path: str,
        dst_path: str | Path,
    ) -> Path:
        downloaded_path = self.client.download_artifacts(
            run_id=run_id,
            path=artifact_path,
            dst_path=str(dst_path),
        )
        return Path(downloaded_path)
    @staticmethod
    def _build_params(request: TrackingRequest) -> dict[str, str]:
        spec = request.training_spec

        params = {
            "task_type": spec.task.type.value,
            "model_template": spec.model.template,
            "model_algorithm": spec.model.algorithm,
            "primary_metric": spec.evaluation.primary_metric,
            "random_seed": str(spec.reproducibility.random_seed),
        }

        for key, value in spec.model.hyperparameters.items():
            params[f"hyperparameter.{key}"] = json.dumps(
                value, sort_keys=True, default=str
            )

        return params

    @staticmethod
    def _build_tags(request: TrackingRequest) -> dict[str, str]:
        tags: dict[str, str] = {
            "aiforge.source": "AIForge",
        }

        if request.user_id:
            tags["aiforge.user_id"] = request.user_id

        if request.project_id:
            tags["aiforge.project_id"] = request.project_id

        for key, value in request.metadata.items():
            tags[f"aiforge.metadata.{key}"] = json.dumps(
                value, sort_keys=True, default=str
            )

        return tags

    def track_run(self, request: TrackingRequest) -> TrackingResult:
        
        """Record a successful execution and persist its artifacts."""

        experiment_id = self._get_or_create_experiment(
            request.experiment_name
        )

        run = self.client.create_run(
            experiment_id=experiment_id,
            tags=self._build_tags(request),
        )
        run_id = run.info.run_id

        artifacts: list[ArtifactInfo] = []

        try:
            for key, value in self._build_params(request).items():
                self.client.log_param(run_id, key, value)

            for key, value in request.execution_result.metrics.items():
                 self.client.log_metric(run_id, key, value)

            # Persist the complete TrainingSpec snapshot.
            self.client.log_dict(
                run_id,
                request.training_spec.model_dump(mode="json"),
                "metadata/training_spec.json",
            )

            artifacts.append(
                ArtifactInfo(
                    name="training_spec",
                    artifact_type="metadata",
                    uri=f"runs:/{run_id}/metadata/training_spec.json",
                    format="json",
                )
            )

            # Persist dataset reference when supplied.
            if request.dataset_reference is not None:
                self.client.log_dict(
                    run_id,
                    request.dataset_reference.model_dump(
                        mode="json", exclude_none=True
                    ),
                    "metadata/dataset_reference.json",
                )

                artifacts.append(
                    ArtifactInfo(
                        name="dataset_reference",
                        artifact_type="metadata",
                        uri=f"runs:/{run_id}/metadata/dataset_reference.json",
                        format="json",
                    )
                )

            # Save and log the complete fitted sklearn pipeline.
            with tempfile.TemporaryDirectory() as temp_dir:
                model_path = Path(temp_dir) / "model"

                mlflow.sklearn.save_model(
                    request.execution_result.fitted_pipeline,
                    path=str(model_path),
                    skops_trusted_types=["numpy.dtype"],
                )

                self.client.log_artifacts(
                    run_id,
                    str(model_path),
                    artifact_path="model",
                )

            artifacts.append(
                ArtifactInfo(
                    name="model",
                    artifact_type="model",
                    uri=f"runs:/{run_id}/model",
                    format="mlflow-sklearn",
                )
            )

            # Persist supervised predictions when available.
            if request.execution_result.predictions is not None:
                with tempfile.TemporaryDirectory() as temp_dir:
                    prediction_path = Path(temp_dir) / "predictions.csv"

                    predictions = request.execution_result.predictions
                    if isinstance(predictions, pd.Series):
                        predictions = predictions.to_frame()

                    predictions.to_csv(prediction_path, index=True)

                    self.client.log_artifact(
                        run_id,
                        str(prediction_path),
                        artifact_path="outputs",
                    )

                artifacts.append(
                    ArtifactInfo(
                        name="predictions",
                        artifact_type="prediction",
                        uri=f"runs:/{run_id}/outputs/predictions.csv",
                        format="csv",
                    )
                )

            # Persist clustering labels when available.
            if request.execution_result.labels is not None:
                with tempfile.TemporaryDirectory() as temp_dir:
                    labels_path = Path(temp_dir) / "cluster_labels.csv"

                    labels = request.execution_result.labels
                    if isinstance(labels, pd.Series):
                        labels = labels.to_frame()

                    labels.to_csv(labels_path, index=True)

                    self.client.log_artifact(
                        run_id,
                        str(labels_path),
                        artifact_path="outputs",
                    )

                artifacts.append(
                    ArtifactInfo(
                        name="cluster_labels",
                        artifact_type="prediction",
                        uri=f"runs:/{run_id}/outputs/cluster_labels.csv",
                        format="csv",
                    )
                )

            self.client.set_terminated(run_id, status="FINISHED")

        except Exception:
            self.client.set_terminated(run_id, status="FAILED")
            raise

        completed_run = self.client.get_run(run_id)

        return TrackingResult(
            experiment_id=experiment_id,
            run_id=run_id,
            run_name=completed_run.data.tags.get("mlflow.runName"),
            status=completed_run.info.status,
            metrics=request.execution_result.metrics,
            artifacts=artifacts,
            started_at=datetime.fromtimestamp(
                completed_run.info.start_time / 1000,
                tz=timezone.utc,
            ),
            finished_at=(
                datetime.fromtimestamp(
                    completed_run.info.end_time / 1000,
                    tz=timezone.utc,
                )
                if completed_run.info.end_time is not None
                else None
            ),
        )
    
    def _list_artifacts_recursive(self, run_id: str, path: str = ""):
        artifacts = []

        for item in self.client.list_artifacts(run_id, path):
            if item.is_dir:
                artifacts.extend(
                    self._list_artifacts_recursive(run_id, item.path)
                )
            else:
                suffix = Path(item.path).suffix.lstrip(".")

                artifacts.append(
                    ArtifactInfo(
                        name=Path(item.path).name,
                        artifact_type=Path(item.path).parent.name,
                        uri=f"runs:/{run_id}/{item.path}",
                        format=suffix or None,
                    )
                )

        return artifacts
    def list_runs(
        self,
        experiment_name: str = "aiforge",
        max_results: int = 100,
    ) -> list[TrackingResult]:
        experiment = self.client.get_experiment_by_name(experiment_name)

        if experiment is None:
            return []

        runs = self.client.search_runs(
            experiment_ids=[experiment.experiment_id],
            max_results=max_results,
            order_by=["attributes.start_time DESC"],
        )

        return [
            TrackingResult(
                experiment_id=run.info.experiment_id,
                run_id=run.info.run_id,
                run_name=run.data.tags.get("mlflow.runName"),
                status=run.info.status,
                metrics=run.data.metrics,
                artifacts=self._list_artifacts_recursive(run.info.run_id),
                started_at=(
                    datetime.fromtimestamp(
                        run.info.start_time / 1000,
                        tz=timezone.utc,
                    )
                    if run.info.start_time is not None else None
                ),
                finished_at=(
                    datetime.fromtimestamp(
                        run.info.end_time / 1000,
                        tz=timezone.utc,
                    )
                    if run.info.end_time is not None else None
                ),
            )
            for run in runs
        ]
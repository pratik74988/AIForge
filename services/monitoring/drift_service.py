"""Phase O6: Evidently AI drift evaluation service.

Provides on-demand data drift evaluation by comparing a versioned reference
dataset (stored in MLflow) against captured inference data (stored in
PostgreSQL). Uses Evidently for feature-level and dataset-level drift analysis.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from db.models import MonitoringConfig, PredictionRecord, ReferenceDataset
from db.session import session_scope
from monitoring.schemas import ReportStatus, ReportTrigger, ReportType
from monitoring.repository import MonitoringRepository
from orchestration.bootstrap import create_tracking_service

_MONITORING_ARTIFACT_PREFIX = "monitoring"
_MIN_ROWS_REQUIRED = 10


def _is_column_drifted(metric_config: dict[str, Any], value: float) -> bool:
    """Determine column drift from an Evidently v0.7 ValueDrift metric entry."""
    method = str(metric_config.get("method", "")).lower()
    threshold = float(metric_config.get("threshold", 0.05))
    if "p_value" in method or "p-value" in method:
        return value < threshold
    return value >= threshold


class DriftService:
    """Orchestrates Evidently drift evaluations.

    Reference datasets are stored as MLflow artifacts; captured inference
    data lives in PostgreSQL prediction_records. Each evaluation produces
    a MonitoringReport with drift_detected, drift_share, and an optional
    full Evidently HTML/JSON artifact.
    """

    def __init__(self, tracking_service=None) -> None:
        self.tracking_service = tracking_service or create_tracking_service()

    def _get_or_create_run(self) -> str:
        """Create an MLflow run in the drift-reports experiment."""
        backend = self.tracking_service.backend
        client = backend.client
        experiment = client.get_experiment_by_name("aiforge-monitoring-reports")
        experiment_id = (
            experiment.experiment_id if experiment is not None
            else client.create_experiment("aiforge-monitoring-reports")
        )
        run = client.create_run(experiment_id)
        return run.info.run_id

    def _reference_dataset_to_dataframe(
        self, reference_dataset: ReferenceDataset
    ) -> pd.DataFrame:
        """Load a reference dataset artifact from MLflow into a DataFrame."""
        backend = self.tracking_service.backend
        client = backend.client

        # Parse artifact_uri like "runs:/<run_id>/<path>"
        uri = reference_dataset.artifact_uri
        if uri.startswith("runs:/"):
            rest = uri[len("runs:/"):]
            slash_idx = rest.index("/")
            run_id = rest[:slash_idx]
            artifact_path = rest[slash_idx + 1:]
        else:
            raise ValueError(f"Unsupported artifact URI: {uri}")

        with tempfile.TemporaryDirectory() as tmp_dir:
            downloaded = client.download_artifacts(
                run_id=run_id,
                path=artifact_path,
                dst_path=tmp_dir,
            )
            downloaded_path = Path(downloaded)
            if downloaded_path.is_dir():
                csv_files = list(downloaded_path.glob("*.csv"))
                parquet_files = list(downloaded_path.glob("*.parquet"))
                if csv_files:
                    target = csv_files[0]
                elif parquet_files:
                    target = parquet_files[0]
                else:
                    raise ValueError("No CSV or Parquet file found in artifact")
            else:
                target = downloaded_path

            if target.suffix.lower() == ".parquet":
                return pd.read_parquet(target)
            return pd.read_csv(target)

    def _prediction_records_to_dataframe(
        self, deployment_id: str, limit: int = 5000
    ) -> pd.DataFrame:
        """Load captured prediction features from PostgreSQL into a DataFrame."""
        with session_scope() as session:
            records = (
                session.query(PredictionRecord)
                .where(PredictionRecord.deployment_id == deployment_id)
                .where(PredictionRecord.features_json.is_not(None))
                .order_by(PredictionRecord.predicted_at.desc())
                .limit(limit)
                .all()
            )

        if not records:
            return pd.DataFrame()

        rows = []
        for record in records:
            if record.features_json:
                row = dict(record.features_json)
                row["prediction_value"] = record.prediction_value
                row["predicted_at"] = record.predicted_at.isoformat()
                rows.append(row)

        return pd.DataFrame(rows)

    def evaluate_drift(
        self,
        *,
        deployment_id: str,
        project_id: str,
        user_id: str,
        reference_dataset_id: str,
        reference_dataset: ReferenceDataset,
    ) -> dict:
        """Run an Evidently data drift evaluation.

        Returns a dict with keys:
            drift_detected, drift_share, summary_json,
            html_artifact_uri, json_artifact_uri, reference_rows,
            current_rows
        """
        # Load reference dataset from MLflow
        reference_df = self._reference_dataset_to_dataframe(reference_dataset)

        # Load captured inference data from PostgreSQL
        current_df = self._prediction_records_to_dataframe(deployment_id)

        current_rows = len(current_df)
        reference_rows = len(reference_df)

        # Handle insufficient data
        if (
            current_df.empty
            or reference_df.empty
            or reference_rows < _MIN_ROWS_REQUIRED
            or current_rows < _MIN_ROWS_REQUIRED
        ):
            return {
                "drift_detected": None,
                "drift_share": None,
                "summary_json": {
                    "inconclusive": True,
                    "status_reason": "insufficient_data",
                    "error": "Insufficient data for drift evaluation",
                    "reference_rows": reference_rows,
                    "current_rows": current_rows,
                    "minimum_rows_required": _MIN_ROWS_REQUIRED,
                },
                "html_artifact_uri": None,
                "json_artifact_uri": None,
                "reference_rows": reference_rows,
                "current_rows": current_rows,
            }

        # Align columns: only compare columns present in both
        common_cols = [
            c for c in reference_df.columns if c in current_df.columns
        ]
        if not common_cols:
            return {
                "drift_detected": None,
                "drift_share": None,
                "summary_json": {
                    "inconclusive": True,
                    "status_reason": "no_common_columns",
                    "error": "No common columns between reference and current data",
                    "reference_columns": list(reference_df.columns),
                    "current_columns": list(current_df.columns),
                },
                "html_artifact_uri": None,
                "json_artifact_uri": None,
                "reference_rows": reference_rows,
                "current_rows": current_rows,
            }

        ref_df = reference_df[common_cols]
        curr_df = current_df[common_cols]

        # Run Evidently (v0.7+ API)
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset
        except ImportError as exc:
            raise RuntimeError(
                "Evidently AI is not installed. Install it with: uv add evidently"
            ) from exc

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=ref_df, current_data=curr_df)
        result = snapshot.dict()

        # Extract dataset-level and per-column drift metrics
        now_iso = datetime.now(timezone.utc).isoformat()
        drift_detected = False
        drift_share = 0.0
        drifted_columns: list[dict[str, Any]] = []
        column_metrics: dict[str, dict[str, Any]] = {}

        for metric in result.get("metrics", []):
            config = metric.get("config", {})
            metric_type = str(config.get("type", ""))
            metric_value = metric.get("value")

            if metric_type.endswith("DriftedColumnsCount") and isinstance(metric_value, dict):
                drift_share = float(metric_value.get("share", 0.0))
                share_threshold = float(config.get("drift_share", 0.5))
                drift_detected = drift_share >= share_threshold
            elif metric_type.endswith("ValueDrift"):
                col_name = str(config.get("column", ""))
                try:
                    col_score = float(metric_value)
                except (TypeError, ValueError):
                    col_score = 0.0
                col_drifted = _is_column_drifted(config, col_score)
                col_entry = {
                    "column": col_name,
                    "drift_detected": col_drifted,
                    "drift_score": col_score,
                    "method": config.get("method"),
                    "threshold": config.get("threshold"),
                }
                drifted_columns.append(col_entry)
                if col_name:
                    column_metrics[col_name] = {
                        "drift_detected": col_drifted,
                        "drift_score": col_score,
                    }

        # Build summary JSON
        summary_json = {
            "report_type": "data_drift",
            "trigger": "manual",
            "window_start": now_iso,
            "window_end": now_iso,
            "drift_detected": drift_detected,
            "drift_share": drift_share,
            "reference_rows": reference_rows,
            "current_rows": current_rows,
            "drifted_columns": drifted_columns,
            "column_metrics": column_metrics,
        }

        # Generate artifact URIs
        run_id = self._get_or_create_run()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        artifact_base = f"{_MONITORING_ARTIFACT_PREFIX}/reports/{deployment_id}/{timestamp}"

        # Serialize report to HTML and JSON (explicit UTF-8 for Windows)
        json_content = json.dumps(result, default=str, indent=2)

        # Upload artifacts to MLflow
        backend = self.tracking_service.backend
        client = backend.client
        with tempfile.TemporaryDirectory() as tmp_dir:
            html_path = Path(tmp_dir) / "drift_report.html"
            json_path = Path(tmp_dir) / "drift_report.json"
            snapshot.save_html(str(html_path))
            json_path.write_text(json_content, encoding="utf-8")

            client.log_artifact(run_id, str(html_path), artifact_base)
            client.log_artifact(run_id, str(json_path), artifact_base)

        html_artifact_uri = f"runs:/{run_id}/{artifact_base}/drift_report.html"
        json_artifact_uri = f"runs:/{run_id}/{artifact_base}/drift_report.json"

        return {
            "drift_detected": drift_detected,
            "drift_share": drift_share,
            "summary_json": summary_json,
            "html_artifact_uri": html_artifact_uri,
            "json_artifact_uri": json_artifact_uri,
            "reference_rows": reference_rows,
            "current_rows": current_rows,
        }


def get_drift_service() -> DriftService:
    """Lazily instantiate DriftService when evaluation or artifact access runs."""
    return DriftService()


def run_drift_evaluation(
    *,
    deployment_id: str,
    project_id: str,
    user_id: str,
    reference_dataset_id: str,
) -> dict:
    """Run an Evidently drift evaluation and persist results to PostgreSQL.

    Returns the created MonitoringReport dict.
    """
    from db.session import session_scope

    with session_scope() as session:
        repo = MonitoringRepository(session)

        # Verify deployment ownership
        from auth.ownership import require_owned_deployment_by_id
        deployment = require_owned_deployment_by_id(
            session, user_id, deployment_id
        )

        # Verify reference dataset ownership, project match, and deployment scope
        ref_dataset = repo.get_reference_dataset(reference_dataset_id, user_id)
        if ref_dataset is None:
            raise LookupError(f"Reference dataset '{reference_dataset_id}' not found.")
        if ref_dataset.project_id != deployment.project_id:
            raise LookupError(f"Reference dataset '{reference_dataset_id}' not found.")
        if (
            ref_dataset.deployment_id is not None
            and ref_dataset.deployment_id != deployment.id
        ):
            raise LookupError(f"Reference dataset '{reference_dataset_id}' not found.")

        window_start = datetime.now(timezone.utc)

        # Run Evidently evaluation lazily so the service reads current config
        result = get_drift_service().evaluate_drift(
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=reference_dataset_id,
            reference_dataset=ref_dataset,
        )

        completed_at = datetime.now(timezone.utc)

        # Create monitoring report
        report = repo.create_report(
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=reference_dataset_id,
            report_type=ReportType.data_drift.value,
            trigger=ReportTrigger.manual.value,
            status=ReportStatus.COMPLETED.value,
            window_start=window_start,
            window_end=completed_at,
            completed_at=completed_at,
            reference_rows=result["reference_rows"],
            current_rows=result["current_rows"],
            drift_detected=result["drift_detected"],
            drift_share=result["drift_share"],
            summary_json=result["summary_json"],
            html_artifact_uri=result["html_artifact_uri"],
            json_artifact_uri=result["json_artifact_uri"],
        )

        # Update denormalized deployment status without mislabeling
        # inconclusive evaluations as no_drift.
        from db.models import DeploymentRecord
        deployment_record = session.get(DeploymentRecord, deployment_id)
        if deployment_record:
            summary = result.get("summary_json") or {}
            if summary.get("inconclusive"):
                deployment_record.drift_status = str(
                    summary.get("status_reason") or "inconclusive"
                )
            elif result["drift_detected"]:
                deployment_record.drift_status = "drift_detected"
            else:
                deployment_record.drift_status = "no_drift"
            session.add(deployment_record)

        session.commit()
        session.refresh(report)

        return {
            "id": report.id,
            "deployment_id": report.deployment_id,
            "project_id": report.project_id,
            "user_id": report.user_id,
            "reference_dataset_id": report.reference_dataset_id,
            "report_type": report.report_type,
            "status": report.status,
            "trigger": report.trigger,
            "window_start": report.window_start,
            "window_end": report.window_end,
            "reference_rows": report.reference_rows,
            "current_rows": report.current_rows,
            "ground_truth_rows": report.ground_truth_rows,
            "drift_detected": report.drift_detected,
            "drift_share": report.drift_share,
            "performance_degraded": report.performance_degraded,
            "summary_json": report.summary_json,
            "html_artifact_uri": report.html_artifact_uri,
            "json_artifact_uri": report.json_artifact_uri,
            "error_message": report.error_message,
            "created_at": report.created_at,
            "completed_at": report.completed_at,
        }
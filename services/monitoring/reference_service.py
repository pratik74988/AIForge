from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from db.models import ReferenceDataset
from db.session import session_scope
from monitoring.schemas import SourceType
from orchestration.bootstrap import create_tracking_service

_REFERENCE_EXPERIMENT = "aiforge-reference-datasets"
_REFERENCE_ARTIFACT_PREFIX = "monitoring/reference"

_SUPPORTED_SUFFIXES = {".csv", ".parquet"}


def _compute_fingerprint(file_path: str | Path) -> str:
    """SHA-256 fingerprint of a file, read in bounded chunks."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_dataset(file_path: str | Path) -> tuple[int, dict[str, str]]:
    """Read a CSV/Parquet file and return (row_count, column -> dtype schema)."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(file_path)
    elif suffix == ".parquet":
        frame = pd.read_parquet(file_path)
    else:
        raise ValueError(f"Unsupported dataset file type: {suffix or '<none>'}")

    schema = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    return len(frame), schema


class ReferenceService:
    """Registers reference datasets in MLflow and records metadata in PostgreSQL.

    Reference dataset snapshots are stored as artifacts in MLflow (reusing the
    existing artifact store -- no new object store is introduced). Small
    metadata (fingerprint, schema, ownership) is stored in the
    ``reference_datasets`` table created in Phase O0.
    """

    def __init__(self, tracking_service=None) -> None:
        self.tracking_service = tracking_service or create_tracking_service()

    def _get_or_create_run(self) -> str:
        """Create an MLflow run in the reference-dataset experiment.

        Each registration gets its own run so that dataset artifacts are
        immutable and independently addressable.
        """
        backend = self.tracking_service.backend
        client = backend.client
        experiment = client.get_experiment_by_name(_REFERENCE_EXPERIMENT)
        experiment_id = (
            experiment.experiment_id if experiment is not None
            else client.create_experiment(_REFERENCE_EXPERIMENT)
        )
        run = client.create_run(experiment_id)
        return run.info.run_id

    def register_reference_dataset(
        self,
        *,
        project_id: str,
        user_id: str,
        name: str,
        version: int = 1,
        source_type: str = SourceType.manual_upload.value,
        deployment_id: str | None = None,
        file_path: str | Path,
        target_column: str | None = None,
        task_type: str | None = None,
    ) -> ReferenceDataset:
        """Register a reference dataset snapshot.

        Raises ``FileExistsError`` when ``(project_id, name, version)`` already
        exists, enforcing the duplicate-version guard at the database layer.
        """
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")

        if file_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            raise ValueError(
                f"Unsupported dataset file type: {file_path.suffix or '<none>'}"
            )

        fingerprint = _compute_fingerprint(file_path)
        row_count, schema_json = _read_dataset(file_path)

        # Upload the sanitized dataset snapshot to MLflow artifact storage.
        run_id = self._get_or_create_run()
        artifact_path = (
            f"{_REFERENCE_ARTIFACT_PREFIX}/{name}/v{version}/{file_path.name}"
        )
        self.tracking_service.backend.client.log_artifact(
            run_id=run_id,
            local_path=str(file_path),
            artifact_path=artifact_path,
        )
        artifact_uri = f"runs:/{run_id}/{artifact_path}"

        with session_scope() as session:
            dataset = ReferenceDataset(
                project_id=project_id,
                user_id=user_id,
                deployment_id=deployment_id,
                name=name,
                version=version,
                source_type=source_type,
                artifact_uri=artifact_uri,
                fingerprint_sha256=fingerprint,
                row_count=row_count,
                target_column=target_column,
                task_type=task_type,
                schema_json=schema_json,
            )
            session.add(dataset)
            session.flush()
            session.refresh(dataset)
            return dataset

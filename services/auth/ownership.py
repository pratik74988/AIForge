from __future__ import annotations

from datetime import datetime, timezone
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from db.models import (
    DeploymentRecord,
    ModelVersionRecord,
    Project,
    ProjectTrainingRun,
    RegisteredModelRecord,
)

DEFAULT_PROJECT_NAME = "Default Workspace"


def get_owned_project_or_default(
    db: Session,
    user_id: str,
    project_id: str | None = None,
) -> Project:
    """Fetch an owned project, or get/create the user's default workspace."""
    if project_id is not None:
        project = db.scalar(
            select(Project).where(
                Project.id == project_id,
                Project.user_id == user_id,
            )
        )
        if project is None:
            raise LookupError(f"Project '{project_id}' not found.")
        return project

    project = db.scalar(
        select(Project)
        .where(
            Project.user_id == user_id,
            Project.name == DEFAULT_PROJECT_NAME,
        )
        .order_by(Project.created_at.asc())
    )
    if project is not None:
        return project

    project = Project(
        user_id=user_id,
        name=DEFAULT_PROJECT_NAME,
        description="Default project workspace.",
    )
    db.add(project)
    db.commit()
    db.refresh(project)
    return project


def record_training_run_ownership(
    db: Session,
    *,
    user_id: str,
    project_id: str,
    mlflow_run_id: str,
    experiment_id: str,
    status: str = "FINISHED",
) -> ProjectTrainingRun:
    existing = db.scalar(
        select(ProjectTrainingRun).where(
            ProjectTrainingRun.mlflow_run_id == mlflow_run_id
        )
    )
    if existing is not None:
        if existing.user_id != user_id:
            raise PermissionError("Training run belongs to another user.")
        return existing

    record = ProjectTrainingRun(
        project_id=project_id,
        user_id=user_id,
        mlflow_run_id=mlflow_run_id,
        experiment_id=experiment_id,
        status=status,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def get_owned_run_ids(db: Session, user_id: str, project_id: str | None = None) -> set[str]:
    stmt = select(ProjectTrainingRun.mlflow_run_id).where(
        ProjectTrainingRun.user_id == user_id
    )
    if project_id is not None:
        stmt = stmt.where(ProjectTrainingRun.project_id == project_id)
    return set(db.scalars(stmt).all())


def require_owned_run(
    db: Session,
    user_id: str,
    mlflow_run_id: str,
) -> ProjectTrainingRun:
    record = db.scalar(
        select(ProjectTrainingRun).where(
            ProjectTrainingRun.mlflow_run_id == mlflow_run_id,
            ProjectTrainingRun.user_id == user_id,
        )
    )
    if record is None:
        raise LookupError(f"Experiment run not found: {mlflow_run_id}")
    return record


def record_registered_model_ownership(
    db: Session,
    *,
    user_id: str,
    project_id: str,
    mlflow_model_name: str,
    description: str | None,
    version: int,
    source_run_id: str,
) -> RegisteredModelRecord:
    model = db.scalar(
        select(RegisteredModelRecord).where(
            RegisteredModelRecord.mlflow_model_name == mlflow_model_name
        )
    )
    if model is not None:
        if model.user_id != user_id:
            raise LookupError(f"Registered model not found: {mlflow_model_name}")
    else:
        model = RegisteredModelRecord(
            project_id=project_id,
            user_id=user_id,
            mlflow_model_name=mlflow_model_name,
            description=description,
        )
        db.add(model)
        db.flush()

    existing_version = db.scalar(
        select(ModelVersionRecord).where(
            ModelVersionRecord.registered_model_id == model.id,
            ModelVersionRecord.version == version,
        )
    )
    if existing_version is None:
        db.add(
            ModelVersionRecord(
                registered_model_id=model.id,
                version=version,
                source_run_id=source_run_id,
            )
        )

    db.commit()
    db.refresh(model)
    return model


def get_owned_model_names(
    db: Session,
    user_id: str,
    project_id: str | None = None,
) -> set[str]:
    stmt = select(RegisteredModelRecord.mlflow_model_name).where(
        RegisteredModelRecord.user_id == user_id
    )
    if project_id is not None:
        stmt = stmt.where(RegisteredModelRecord.project_id == project_id)
    return set(db.scalars(stmt).all())


def require_owned_model(
    db: Session,
    user_id: str,
    mlflow_model_name: str,
) -> RegisteredModelRecord:
    model = db.scalar(
        select(RegisteredModelRecord).where(
            RegisteredModelRecord.mlflow_model_name == mlflow_model_name,
            RegisteredModelRecord.user_id == user_id,
        )
    )
    if model is None:
        raise LookupError(f"Registered model not found: {mlflow_model_name}")
    return model


def record_deployment_ownership(
    db: Session,
    *,
    deployment_id: str | None,
    user_id: str,
    project_id: str,
    registered_model_id: str,
    model_version: int,
    kserve_deployment_name: str,
    namespace: str,
    status: str,
    endpoint: str | None = None,
    failure_reason: str | None = None,
) -> DeploymentRecord:
    existing = db.scalar(
        select(DeploymentRecord).where(
            DeploymentRecord.namespace == namespace,
            DeploymentRecord.kserve_deployment_name == kserve_deployment_name,
            DeploymentRecord.deleted_at.is_(None),
        )
    )
    if existing is not None:
        if existing.user_id != user_id:
            raise LookupError(
                f"Deployment '{kserve_deployment_name}' not found in namespace '{namespace}'."
            )
        existing.status = status
        existing.endpoint = endpoint
        existing.failure_reason = failure_reason
        db.commit()
        db.refresh(existing)
        return existing

    normalized_id: str | None = None
    if deployment_id:
        try:
            normalized_id = str(uuid.UUID(deployment_id))
        except ValueError:
            normalized_id = None

    record = DeploymentRecord(
        id=normalized_id or str(uuid.uuid4()),
        project_id=project_id,
        user_id=user_id,
        registered_model_id=registered_model_id,
        model_version=model_version,
        kserve_deployment_name=kserve_deployment_name,
        namespace=namespace,
        status=status,
        endpoint=endpoint,
        failure_reason=failure_reason,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def require_owned_deployment(
    db: Session,
    user_id: str,
    deployment_name: str,
    namespace: str,
) -> DeploymentRecord:
    record = db.scalar(
        select(DeploymentRecord).where(
            DeploymentRecord.kserve_deployment_name == deployment_name,
            DeploymentRecord.namespace == namespace,
            DeploymentRecord.user_id == user_id,
            DeploymentRecord.deleted_at.is_(None),
        )
    )
    if record is None:
        raise LookupError(
            f"Deployment '{deployment_name}' not found in namespace '{namespace}'."
        )
    return record


def require_owned_deployment_by_id(
    db: Session,
    user_id: str,
    deployment_id: str,
) -> DeploymentRecord:
    try:
        normalized_id = str(uuid.UUID(deployment_id))
    except ValueError as exc:
        raise LookupError(f"Deployment '{deployment_id}' not found.") from exc

    record = db.scalar(
        select(DeploymentRecord).where(
            DeploymentRecord.id == normalized_id,
            DeploymentRecord.user_id == user_id,
            DeploymentRecord.deleted_at.is_(None),
        )
    )
    if record is None:
        raise LookupError(f"Deployment '{deployment_id}' not found.")
    return record


def sync_deployment_record(
    db: Session,
    record: DeploymentRecord,
    *,
    status: str,
    endpoint: str | None = None,
    failure_reason: str | None = None,
) -> None:
    if (
        record.status == status
        and record.endpoint == endpoint
        and record.failure_reason == failure_reason
    ):
        return
    record.status = status
    record.endpoint = endpoint
    record.failure_reason = failure_reason
    db.commit()


def mark_deployment_deleted(db: Session, record: DeploymentRecord) -> None:
    record.status = "DELETED"
    record.deleted_at = datetime.now(timezone.utc)
    db.commit()

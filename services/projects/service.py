from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from db.models import (
    DeploymentRecord,
    Project,
    ProjectTrainingRun,
    RegisteredModelRecord,
)
from projects.schemas import (
    ProjectDashboardResponse,
    ProjectDeploymentItem,
    ProjectModelItem,
    ProjectModelVersionItem,
    ProjectOverviewStats,
    ProjectResponse,
    ProjectRunItem,
)

ACTIVE_DEPLOYMENT_STATUSES = ("PENDING", "STAGING", "DEPLOYING", "READY")
FAILED_DEPLOYMENT_STATUSES = ("FAILED", "TIMEOUT")


def _compute_stats(db: Session, project_id: str) -> ProjectOverviewStats:
    run_count = (
        db.scalar(
            select(func.count(ProjectTrainingRun.id)).where(
                ProjectTrainingRun.project_id == project_id
            )
        )
        or 0
    )
    model_count = (
        db.scalar(
            select(func.count(RegisteredModelRecord.id)).where(
                RegisteredModelRecord.project_id == project_id
            )
        )
        or 0
    )
    active_count = (
        db.scalar(
            select(func.count(DeploymentRecord.id)).where(
                DeploymentRecord.project_id == project_id,
                DeploymentRecord.deleted_at.is_(None),
                DeploymentRecord.status.in_(ACTIVE_DEPLOYMENT_STATUSES),
            )
        )
        or 0
    )
    failed_count = (
        db.scalar(
            select(func.count(DeploymentRecord.id)).where(
                DeploymentRecord.project_id == project_id,
                DeploymentRecord.deleted_at.is_(None),
                DeploymentRecord.status.in_(FAILED_DEPLOYMENT_STATUSES),
            )
        )
        or 0
    )
    return ProjectOverviewStats(
        training_runs=int(run_count),
        registered_models=int(model_count),
        active_deployments=int(active_count),
        failed_deployments=int(failed_count),
    )


def _to_project_response(db: Session, project: Project) -> ProjectResponse:
    return ProjectResponse(
        id=project.id,
        name=project.name,
        description=project.description,
        created_at=project.created_at,
        updated_at=project.updated_at,
        stats=_compute_stats(db, project.id),
    )


def create_project(
    db: Session,
    *,
    user_id: str,
    name: str,
    description: str | None = None,
) -> ProjectResponse:
    cleaned_name = name.strip()
    if not cleaned_name:
        raise ValueError("Project name cannot be empty.")

    cleaned_description = description.strip() if description and description.strip() else None

    existing = db.scalar(
        select(Project).where(
            Project.user_id == user_id,
            Project.name == cleaned_name,
        )
    )
    if existing is not None:
        raise FileExistsError(f"Project '{cleaned_name}' already exists.")

    project = Project(
        user_id=user_id,
        name=cleaned_name,
        description=cleaned_description,
    )
    db.add(project)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise FileExistsError(f"Project '{cleaned_name}' already exists.") from exc

    db.refresh(project)
    return _to_project_response(db, project)


def list_user_projects(db: Session, user_id: str) -> list[ProjectResponse]:
    projects = db.scalars(
        select(Project)
        .where(Project.user_id == user_id)
        .order_by(Project.updated_at.desc(), Project.created_at.desc())
    ).all()
    return [_to_project_response(db, project) for project in projects]


def get_owned_project(db: Session, user_id: str, project_id: str) -> Project:
    project = db.scalar(
        select(Project).where(
            Project.id == project_id,
            Project.user_id == user_id,
        )
    )
    if project is None:
        raise LookupError(f"Project '{project_id}' not found.")
    return project


def list_project_deployments(
    db: Session,
    user_id: str,
    project_id: str,
) -> list[ProjectDeploymentItem]:
    get_owned_project(db, user_id, project_id)
    records = db.scalars(
        select(DeploymentRecord)
        .options(selectinload(DeploymentRecord.registered_model))
        .where(
            DeploymentRecord.project_id == project_id,
            DeploymentRecord.user_id == user_id,
            DeploymentRecord.deleted_at.is_(None),
        )
        .order_by(DeploymentRecord.updated_at.desc())
    ).all()

    return [
        ProjectDeploymentItem(
            id=dep.id,
            registered_model_id=dep.registered_model_id,
            model_name=(
                dep.registered_model.mlflow_model_name
                if dep.registered_model
                else ""
            ),
            model_version=dep.model_version,
            kserve_deployment_name=dep.kserve_deployment_name,
            namespace=dep.namespace,
            endpoint=dep.endpoint,
            status=dep.status,
            failure_reason=dep.failure_reason,
            created_at=dep.created_at,
            updated_at=dep.updated_at,
        )
        for dep in records
    ]


def get_project_dashboard(
    db: Session,
    user_id: str,
    project_id: str,
) -> ProjectDashboardResponse:
    project = get_owned_project(db, user_id, project_id)

    runs = db.scalars(
        select(ProjectTrainingRun)
        .where(
            ProjectTrainingRun.project_id == project_id,
            ProjectTrainingRun.user_id == user_id,
        )
        .order_by(ProjectTrainingRun.created_at.desc())
    ).all()

    models = db.scalars(
        select(RegisteredModelRecord)
        .options(selectinload(RegisteredModelRecord.versions))
        .where(
            RegisteredModelRecord.project_id == project_id,
            RegisteredModelRecord.user_id == user_id,
        )
        .order_by(RegisteredModelRecord.created_at.desc())
    ).all()

    deployments = list_project_deployments(db, user_id, project_id)

    return ProjectDashboardResponse(
        project=_to_project_response(db, project),
        training_runs=[
            ProjectRunItem(
                id=run.id,
                mlflow_run_id=run.mlflow_run_id,
                experiment_id=run.experiment_id,
                status=run.status,
                created_at=run.created_at,
            )
            for run in runs
        ],
        registered_models=[
            ProjectModelItem(
                id=model.id,
                mlflow_model_name=model.mlflow_model_name,
                description=model.description,
                created_at=model.created_at,
                versions=[
                    ProjectModelVersionItem(
                        id=v.id,
                        version=v.version,
                        source_run_id=v.source_run_id,
                        created_at=v.created_at,
                    )
                    for v in sorted(model.versions, key=lambda item: item.version, reverse=True)
                ],
            )
            for model in models
        ],
        deployments=deployments,
    )

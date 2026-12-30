from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, selectinload

from auth.dependencies import get_current_user
from db.models import (
    DeploymentRecord,
    Project,
    ProjectTrainingRun,
    RegisteredModelRecord,
    User,
)
from db.session import get_db
from projects.schemas import (
    CreateProjectRequest,
    ProjectDashboardResponse,
    ProjectDeploymentSummary,
    ProjectModelSummary,
    ProjectModelVersionSummary,
    ProjectRunSummary,
    ProjectSummary,
)

ACTIVE_DEPLOYMENT_STATUSES = ("PENDING", "STAGING", "DEPLOYING", "READY")

router = APIRouter(prefix="/api/projects", tags=["projects"])


def _require_owned_project(db: Session, user_id: str, project_id: str) -> Project:
    import uuid

    try:
        normalized_id = str(uuid.UUID(project_id))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        ) from exc

    project = db.scalar(
        select(Project).where(
            Project.id == normalized_id,
            Project.user_id == user_id,
        )
    )
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{project_id}' not found.",
        )
    return project


def _build_project_summary(db: Session, project: Project) -> ProjectSummary:
    runs_count = (
        db.scalar(
            select(func.count(ProjectTrainingRun.id)).where(
                ProjectTrainingRun.project_id == project.id,
                ProjectTrainingRun.user_id == project.user_id,
            )
        )
        or 0
    )
    models_count = (
        db.scalar(
            select(func.count(RegisteredModelRecord.id)).where(
                RegisteredModelRecord.project_id == project.id,
                RegisteredModelRecord.user_id == project.user_id,
            )
        )
        or 0
    )
    active_deployments_count = (
        db.scalar(
            select(func.count(DeploymentRecord.id)).where(
                DeploymentRecord.project_id == project.id,
                DeploymentRecord.user_id == project.user_id,
                DeploymentRecord.deleted_at.is_(None),
                DeploymentRecord.status.in_(ACTIVE_DEPLOYMENT_STATUSES),
            )
        )
        or 0
    )
    failed_deployments_count = (
        db.scalar(
            select(func.count(DeploymentRecord.id)).where(
                DeploymentRecord.project_id == project.id,
                DeploymentRecord.user_id == project.user_id,
                DeploymentRecord.deleted_at.is_(None),
                DeploymentRecord.status == "FAILED",
            )
        )
        or 0
    )

    return ProjectSummary(
        id=project.id,
        user_id=project.user_id,
        name=project.name,
        description=project.description,
        created_at=project.created_at,
        updated_at=project.updated_at,
        training_runs_count=int(runs_count),
        registered_models_count=int(models_count),
        active_deployments_count=int(active_deployments_count),
        failed_deployments_count=int(failed_deployments_count),
    )


@router.post("", response_model=ProjectSummary, status_code=status.HTTP_201_CREATED)
def create_project(
    request: CreateProjectRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    existing = db.scalar(
        select(Project).where(
            Project.user_id == current_user.id,
            Project.name == request.name,
        )
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"You already have a project named '{request.name}'.",
        )

    project = Project(
        user_id=current_user.id,
        name=request.name,
        description=request.description,
    )
    db.add(project)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"You already have a project named '{request.name}'.",
        ) from exc

    db.refresh(project)
    return _build_project_summary(db, project)


@router.get("", response_model=list[ProjectSummary])
def list_projects(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    projects = db.scalars(
        select(Project)
        .where(Project.user_id == current_user.id)
        .order_by(Project.updated_at.desc(), Project.created_at.desc())
    ).all()
    return [_build_project_summary(db, project) for project in projects]


@router.get("/{project_id}", response_model=ProjectSummary)
def get_project(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _require_owned_project(db, current_user.id, project_id)
    return _build_project_summary(db, project)


@router.get("/{project_id}/dashboard", response_model=ProjectDashboardResponse)
def get_project_dashboard(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _require_owned_project(db, current_user.id, project_id)
    summary = _build_project_summary(db, project)

    runs = db.scalars(
        select(ProjectTrainingRun)
        .where(
            ProjectTrainingRun.project_id == project.id,
            ProjectTrainingRun.user_id == current_user.id,
        )
        .order_by(ProjectTrainingRun.created_at.desc())
    ).all()

    models = db.scalars(
        select(RegisteredModelRecord)
        .options(selectinload(RegisteredModelRecord.versions))
        .where(
            RegisteredModelRecord.project_id == project.id,
            RegisteredModelRecord.user_id == current_user.id,
        )
        .order_by(RegisteredModelRecord.created_at.desc())
    ).all()

    deployments = db.scalars(
        select(DeploymentRecord)
        .options(selectinload(DeploymentRecord.registered_model))
        .where(
            DeploymentRecord.project_id == project.id,
            DeploymentRecord.user_id == current_user.id,
            DeploymentRecord.deleted_at.is_(None),
        )
        .order_by(DeploymentRecord.updated_at.desc())
    ).all()

    return ProjectDashboardResponse(
        project=summary,
        overview={
            "training_runs": summary.training_runs_count,
            "registered_models": summary.registered_models_count,
            "active_deployments": summary.active_deployments_count,
            "failed_deployments": summary.failed_deployments_count,
        },
        training_runs=[ProjectRunSummary.model_validate(r) for r in runs],
        registered_models=[
            ProjectModelSummary(
                id=m.id,
                mlflow_model_name=m.mlflow_model_name,
                description=m.description,
                created_at=m.created_at,
                versions=[
                    ProjectModelVersionSummary.model_validate(v)
                    for v in sorted(m.versions, key=lambda item: item.version, reverse=True)
                ],
            )
            for m in models
        ],
        deployments=[
            ProjectDeploymentSummary(
                id=d.id,
                registered_model_id=d.registered_model_id,
                model_name=(
                    d.registered_model.mlflow_model_name
                    if d.registered_model is not None
                    else None
                ),
                model_version=d.model_version,
                kserve_deployment_name=d.kserve_deployment_name,
                namespace=d.namespace,
                endpoint=d.endpoint,
                status=d.status,
                failure_reason=d.failure_reason,
                monitoring_enabled=d.monitoring_enabled,
                reference_dataset_uri=d.reference_dataset_uri,
                drift_status=d.drift_status,
                performance_status=d.performance_status,
                created_at=d.created_at,
                updated_at=d.updated_at,
            )
            for d in deployments
        ],
    )


@router.delete("/{project_id}")
def delete_project(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    project = _require_owned_project(db, current_user.id, project_id)
    db.delete(project)
    db.commit()
    return {"status": "deleted", "project_id": project_id}

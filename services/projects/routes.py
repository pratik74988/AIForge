from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from auth.dependencies import get_current_user
from db.models import User
from db.session import get_db
from projects.schemas import (
    ProjectCreateRequest,
    ProjectDashboardResponse,
    ProjectDeploymentItem,
    ProjectResponse,
)
from projects.service import (
    _to_project_response,
    create_project,
    get_owned_project,
    get_project_dashboard,
    list_project_deployments,
    list_user_projects,
)

router = APIRouter(prefix="/api/projects", tags=["projects"])


@router.get("")
def list_projects(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    projects = list_user_projects(db, current_user.id)
    return {
        "count": len(projects),
        "projects": [project.model_dump(mode="json") for project in projects],
    }


@router.post("", response_model=ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_new_project(
    request: ProjectCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        return create_project(
            db,
            user_id=current_user.id,
            name=request.name,
            description=request.description,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        project = get_owned_project(db, current_user.id, project_id)
        return _to_project_response(db, project)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{project_id}/dashboard", response_model=ProjectDashboardResponse)
def project_dashboard(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        return get_project_dashboard(db, current_user.id, project_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{project_id}/deployments")
def project_deployments(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        deployments: list[ProjectDeploymentItem] = list_project_deployments(
            db,
            current_user.id,
            project_id,
        )
        return {
            "count": len(deployments),
            "deployments": [d.model_dump(mode="json") for d in deployments],
        }
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

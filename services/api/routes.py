
from __future__ import annotations
from kubernetes.client.exceptions import ApiException
from serving.models import DeploymentRequest
from typing import Any
import json
import pandas as pd
import shutil
import tempfile

from pathlib import Path, PurePosixPath

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    Query,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask
from mlflow.exceptions import MlflowException

from auth.dependencies import get_current_user
from auth.ownership import (
    get_owned_model_names,
    get_owned_project_or_default,
    get_owned_run_ids,
    mark_deployment_deleted,
    record_registered_model_ownership,
    record_training_run_ownership,
    require_owned_deployment,
    require_owned_deployment_by_id,
    require_owned_model,
    require_owned_run,
    sync_deployment_record,
)
from serving.quota import (
    DeploymentNameConflictError,
    DeploymentQuotaExceededError,
    get_max_active_deployments_per_user,
    get_user_active_deployment_count,
    release_deployment_reservation,
    reserve_deployment_slot,
)
from dataset_analyzer.profile.models import DatasetProfile
from db.models import User
from db.session import get_db
from planner.models.training_spec import TrainingSpec

from .orchestrator import (
    analyze_dataframe,
    compile_spec,
    get_plan_progress,
    plan_pipeline,
    train_dataframe,
    validate_spec,
    get_experiment_run,
    list_experiment_runs,
    register_model,
    list_registered_models,
    get_registered_model,
    get_registered_model_version,
    set_model_alias,
    delete_model_alias,
    deploy_registered_model,
    get_model_deployment,
    get_model_deployment_by_id,
    delete_model_deployment,
)


router = APIRouter(prefix="/api")


class PlanRequest(BaseModel):
    dataset_profile: dict[str, Any]
    user_requirement: str = Field(min_length=1)
    request_id: str | None = None


class ValidateRequest(BaseModel):
    spec: dict[str, Any]


class CompileRequest(BaseModel):
    spec: dict[str, Any]
    user_approved: bool = False


class RegisterModelRequest(BaseModel):
    run_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1, max_length=255)
    description: str | None = None


class ModelAliasRequest(BaseModel):
    alias: str = Field(min_length=1, max_length=255)


def _parse_spec(raw_spec: dict[str, Any]) -> TrainingSpec:
    try:
        return TrainingSpec.model_validate(raw_spec)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_url=False),
        ) from exc


@router.get("/health")
def health():
    from db.session import check_database_connection

    db_status = "ok"
    try:
        check_database_connection()
    except Exception:
        db_status = "unavailable"

    return {
        "status": "ok",
        "service": "aiforge-api",
        "database": db_status,
    }


@router.post("/analyze")
async def analyze_csv(
    file: UploadFile = File(...),
    target: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    try:
        contents = await file.read()
        from io import BytesIO

        dataframe = pd.read_csv(BytesIO(contents))

        if dataframe.empty:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV contains no data rows.",
            )

        profile = analyze_dataframe(dataframe, target=target)
        return profile.model_dump(mode="json")

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not analyze CSV: {exc}",
        ) from exc


@router.post("/pipeline/plan")
def create_plan(
    request: PlanRequest,
    current_user: User = Depends(get_current_user),
):
    try:
        profile = DatasetProfile.model_validate(
            request.dataset_profile
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=exc.errors(include_url=False),
        ) from exc

    try:
        result = plan_pipeline(
            profile=profile,
            user_requirement=request.user_requirement,
            request_id=request.request_id,
        )
        return result.model_dump(mode="json")

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Planning failed: {exc}",
        ) from exc


@router.get("/pipeline/plan/status/{request_id}")
def get_plan_status(
    request_id: str,
    current_user: User = Depends(get_current_user),
):
    progress = get_plan_progress(request_id)
    if progress is None:
        raise HTTPException(
            status_code=404,
            detail=f"Planning request '{request_id}' not found.",
        )
    return progress.model_dump(mode="json")


@router.post("/pipeline/validate")
def validate_plan(
    request: ValidateRequest,
    current_user: User = Depends(get_current_user),
):
    spec = _parse_spec(request.spec)

    try:
        result = validate_spec(spec)
        return result.model_dump(mode="json")

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Compliance validation failed: {exc}",
        ) from exc


@router.post("/pipeline/compile")
def compile_plan(
    request: CompileRequest,
    current_user: User = Depends(get_current_user),
):
    spec = _parse_spec(request.spec)

    try:
        return compile_spec(
            spec=spec,
            user_approved=request.user_approved,
        )

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Compilation failed: {exc}",
        ) from exc


@router.post("/pipeline/train")
async def train_model(
    file: UploadFile = File(...),
    spec: str = Form(...),
    user_approved: bool = Form(default=False),
    experiment_name: str = Form(default="aiforge"),
    project_id: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a CSV file.",
        )

    try:
        project = get_owned_project_or_default(
            db,
            user_id=current_user.id,
            project_id=project_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Parse and validate TrainingSpec.
    try:
        raw_spec = json.loads(spec)

        if not isinstance(raw_spec, dict):
            raise ValueError("Training specification must be a JSON object.")

        training_spec = _parse_spec(raw_spec)

    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=422,
            detail="Invalid JSON in training specification.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Read uploaded dataset.
    try:
        from io import BytesIO

        contents = await file.read()
        dataframe = pd.read_csv(BytesIO(contents))

        if dataframe.empty:
            raise HTTPException(
                status_code=400,
                detail="The uploaded CSV contains no data rows.",
            )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read CSV: {exc}",
        ) from exc

    # Execute training and tracking.
    try:
        result = train_dataframe(
            dataframe=dataframe,
            spec=training_spec,
            user_approved=user_approved,
            experiment_name=experiment_name,
            user_id=current_user.id,
            project_id=project.id,
        )
        tracking = result.get("tracking") or {}
        if tracking.get("run_id"):
            record_training_run_ownership(
                db,
                user_id=current_user.id,
                project_id=project.id,
                mlflow_run_id=tracking["run_id"],
                experiment_id=str(tracking.get("experiment_id") or ""),
                status=str(tracking.get("status") or "FINISHED"),
            )
        return result

    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Training failed: {exc}",
        ) from exc


@router.get("/experiments/runs")
def get_experiment_runs(
    experiment_name: str = Query(default="aiforge", min_length=1),
    max_results: int = Query(default=100, ge=1, le=500),
    project_id: str | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        if project_id is not None:
            get_owned_project_or_default(db, current_user.id, project_id)

        owned_run_ids = get_owned_run_ids(
            db,
            user_id=current_user.id,
            project_id=project_id,
        )
        runs = [
            run
            for run in list_experiment_runs(
                experiment_name=experiment_name,
                max_results=max_results,
            )
            if run.run_id in owned_run_ids
        ]

        return {
            "count": len(runs),
            "runs": [
                run.model_dump(mode="json")
                for run in runs
            ],
        }

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve experiment runs: {exc}",
        ) from exc


@router.get("/experiments/runs/{run_id}")
def get_experiment_run_details(
    run_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_run(db, current_user.id, run_id)
        run = get_experiment_run(run_id)
        return run.model_dump(mode="json")

    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Experiment run not found: {run_id}",
        ) from exc


@router.get("/experiments/runs/{run_id}/artifacts/{artifact_path:path}")
def download_experiment_artifact(
    run_id: str,
    artifact_path: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_run(db, current_user.id, run_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Reject unsafe artifact paths.
    relative_path = PurePosixPath(artifact_path)

    if (
        not artifact_path
        or "\\" in artifact_path
        or relative_path.is_absolute()
        or ".." in relative_path.parts
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid artifact path.",
        )

    temp_dir = tempfile.mkdtemp(prefix="aiforge-artifact-")

    try:
        from orchestration.bootstrap import create_tracking_service

        downloaded_path = create_tracking_service().download_artifact(
            run_id=run_id,
            artifact_path=artifact_path,
            dst_path=temp_dir,
        )

        downloaded_path = Path(downloaded_path)

        if not downloaded_path.is_file():
            raise FileNotFoundError("Requested artifact was not found.")

        return FileResponse(
            path=downloaded_path,
            filename=downloaded_path.name,
            background=BackgroundTask(
                shutil.rmtree,
                temp_dir,
                ignore_errors=True,
            ),
        )

    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)

        raise HTTPException(
            status_code=404,
            detail=f"Could not retrieve artifact: {exc}",
        ) from exc


# -------------------------------------------------------------------
# Model Registry Endpoints
# -------------------------------------------------------------------

@router.post("/models/register")
def register_trained_model(
    request: RegisterModelRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        owned_run = require_owned_run(db, current_user.id, request.run_id)
        result = register_model(
            run_id=request.run_id,
            model_name=request.model_name,
            description=request.description,
        )
        record_registered_model_ownership(
            db,
            user_id=current_user.id,
            project_id=owned_run.project_id,
            mlflow_model_name=result.name,
            description=request.description,
            version=int(result.version),
            source_run_id=request.run_id,
        )
        return result.model_dump(mode="json")

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MlflowException as exc:
        raise HTTPException(
            status_code=500,
            detail=f"MLflow registration error: {exc}",
        ) from exc


@router.get("/models")
def get_registered_models(
    project_id: str | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        if project_id is not None:
            get_owned_project_or_default(db, current_user.id, project_id)

        owned_names = get_owned_model_names(
            db,
            user_id=current_user.id,
            project_id=project_id,
        )
        models = [
            model
            for model in list_registered_models()
            if model.name in owned_names
        ]
        return {
            "count": len(models),
            "models": [model.model_dump(mode="json") for model in models],
        }
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MlflowException as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve registered models: {exc}",
        ) from exc


@router.get("/models/{model_name}")
def get_registered_model_details(
    model_name: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_model(db, current_user.id, model_name)
        return get_registered_model(model_name).model_dump(mode="json")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise HTTPException(
                status_code=404,
                detail=f"Registered model not found: {model_name}",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve registered model: {exc}",
        ) from exc


@router.get("/models/{model_name}/versions/{version}")
def get_registered_version(
    model_name: str,
    version: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_model(db, current_user.id, model_name)
        result = get_registered_model_version(model_name, version)
        return result.model_dump(mode="json")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MlflowException as exc:
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise HTTPException(
                status_code=404,
                detail=f"Model version not found: {model_name} v{version}",
            ) from exc
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve model version: {exc}",
        ) from exc


@router.put("/models/{model_name}/versions/{version}/alias")
def assign_model_alias(
    model_name: str,
    version: int,
    request: ModelAliasRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_model(db, current_user.id, model_name)
        set_model_alias(model_name, version, request.alias)
        return {
            "status": "success",
            "model_name": model_name,
            "version": version,
            "alias": request.alias,
        }
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MlflowException as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not assign model alias: {exc}",
        ) from exc


@router.delete("/models/{model_name}/aliases/{alias}")
def remove_model_alias(
    model_name: str,
    alias: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        require_owned_model(db, current_user.id, model_name)
        delete_model_alias(model_name, alias)
        return {
            "status": "success",
            "model_name": model_name,
            "alias": alias,
        }
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MlflowException as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not remove model alias: {exc}",
        ) from exc

# -------------------------------------------------------------------
# Model Serving Endpoints
# -------------------------------------------------------------------

def _format_k8s_error(exc: ApiException, fallback: str) -> str:
    detail = exc.reason or fallback
    if exc.body:
        try:
            parsed = json.loads(exc.body) if isinstance(exc.body, str) else exc.body
            if isinstance(parsed, dict) and parsed.get("message"):
                detail = parsed["message"]
        except Exception:
            pass
    return detail


@router.get("/deployments/quota")
def get_deployment_quota(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    limit = get_max_active_deployments_per_user()
    active_count = get_user_active_deployment_count(db, current_user.id)
    return {
        "limit": limit,
        "active_count": active_count,
        "remaining": max(0, limit - active_count),
    }


@router.post("/models/deploy", status_code=202)
def deploy_model(
    request: DeploymentRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    reservation = None
    try:
        owned_model = require_owned_model(db, current_user.id, request.model_name)
        reservation = reserve_deployment_slot(
            db,
            user_id=current_user.id,
            project_id=owned_model.project_id,
            registered_model_id=owned_model.id,
            model_version=int(request.version or 1),
            kserve_deployment_name=request.deployment_name,
            namespace=request.namespace,
        )
        # Tie the KServe predictor to the reserved DeploymentRecord so
        # monitoring configs, ingest tokens, and metrics share one stable ID.
        request.deployment_id = reservation.id
        result = deploy_registered_model(request)
        if request.version is None:
            reservation.model_version = int(result.model_version)
        sync_deployment_record(
            db,
            reservation,
            status=result.status,
            endpoint=result.endpoint,
            failure_reason=result.failure_reason,
        )
        return result.model_dump(mode="json")

    except DeploymentQuotaExceededError as exc:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "DEPLOYMENT_QUOTA_EXCEEDED",
                "message": exc.message,
                "limit": exc.limit,
                "active_count": exc.active_count,
            },
        ) from exc

    except DeploymentNameConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "DEPLOYMENT_NAME_CONFLICT",
                "message": exc.message,
                "deployment_name": exc.deployment_name,
                "namespace": exc.namespace,
            },
        ) from exc

    except LookupError as exc:
        if reservation is not None:
            release_deployment_reservation(db, reservation, failure_reason=str(exc))
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except FileExistsError as exc:
        if reservation is not None:
            release_deployment_reservation(db, reservation, failure_reason=str(exc))
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    except ValueError as exc:
        if reservation is not None:
            release_deployment_reservation(db, reservation, failure_reason=str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    except ApiException as exc:
        detail_msg = _format_k8s_error(exc, "Kubernetes deployment operation failed.")
        if reservation is not None:
            release_deployment_reservation(db, reservation, failure_reason=detail_msg)
        status_code = exc.status if exc.status in {403, 404, 409, 422} else 502
        raise HTTPException(
            status_code=status_code,
            detail=detail_msg,
        ) from exc

    except Exception as exc:
        if reservation is not None:
            release_deployment_reservation(db, reservation, failure_reason=str(exc))
        raise HTTPException(
            status_code=500,
            detail=f"Model deployment failed: {exc}",
        ) from exc


@router.get("/deployments/by-id/{deployment_id}")
def get_deployment_status_by_id(
    deployment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        owned = require_owned_deployment_by_id(db, current_user.id, deployment_id)
        result = get_model_deployment_by_id(deployment_id)
        sync_deployment_record(
            db,
            owned,
            status=result.status,
            endpoint=result.endpoint,
            failure_reason=result.failure_reason,
        )
        return result.model_dump(mode="json")

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ApiException as exc:
        raise HTTPException(
            status_code=502,
            detail=_format_k8s_error(exc, "Could not retrieve deployment from Kubernetes."),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve deployment: {exc}",
        ) from exc


@router.get("/deployments/{deployment_name}")
def get_deployment_status(
    deployment_name: str,
    namespace: str = Query(default="default", min_length=1),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        owned = require_owned_deployment(
            db,
            user_id=current_user.id,
            deployment_name=deployment_name,
            namespace=namespace,
        )
        result = get_model_deployment(
            deployment_name=deployment_name,
            namespace=namespace,
        )
        sync_deployment_record(
            db,
            owned,
            status=result.status,
            endpoint=result.endpoint,
            failure_reason=result.failure_reason,
        )
        return result.model_dump(mode="json")

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ApiException as exc:
        raise HTTPException(
            status_code=502,
            detail=_format_k8s_error(exc, "Could not retrieve deployment from Kubernetes."),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve deployment: {exc}",
        ) from exc


@router.delete("/deployments/{deployment_name}")
def delete_deployment(
    deployment_name: str,
    namespace: str = Query(default="default", min_length=1),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        owned = require_owned_deployment(
            db,
            user_id=current_user.id,
            deployment_name=deployment_name,
            namespace=namespace,
        )
        try:
            delete_model_deployment(
                deployment_name=deployment_name,
                namespace=namespace,
            )
        except LookupError:
            # If the KServe resource was never created (e.g. failed during staging),
            # still mark the owned DB record deleted.
            pass

        mark_deployment_deleted(db, owned)

        return {
            "status": "deletion_requested",
            "deployment_name": deployment_name,
            "namespace": namespace,
        }

    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    except ApiException as exc:
        raise HTTPException(
            status_code=502,
            detail=_format_k8s_error(exc, "Could not delete deployment from Kubernetes."),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete deployment: {exc}",
        ) from exc
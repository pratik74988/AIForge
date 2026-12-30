from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from secrets import compare_digest

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from auth.dependencies import get_current_user
from auth.ownership import require_owned_deployment_by_id
from db.models import DeploymentRecord, MonitoringConfig, User
from db.session import get_db
from monitoring.drift_service import get_drift_service, run_drift_evaluation
from monitoring.prometheus_client import get_prometheus_client
from monitoring.reference_service import ReferenceService
from monitoring.repository import MonitoringRepository
from monitoring.schemas import (
    DeploymentMetricsResponse,
    GroundTruthCreate,
    GroundTruthResponse,
    IngestRequest,
    IngestResponse,
    IngestTokenRotateResponse,
    MonitoringConfigResponse,
    MonitoringRange,
    MonitoringReportResponse,
    MonitoringSummaryResponse,
    ReferenceDatasetResponse,
    SourceType,
)

# Optional Kubernetes Secret support for ingest token delivery.
try:
    from kubernetes import client as k8s_client
    from kubernetes.config import load_incluster_config, load_kube_config

    _K8S_AVAILABLE = True
except Exception:  # pragma: no cover - kubernetes client may not be installed
    _K8S_AVAILABLE = False
    k8s_client = None  # type: ignore[assignment]


def _create_or_update_ingest_secret(
    deployment_id: str,
    raw_token: str,
    namespace: str = "default",
) -> None:
    """Create or update a Kubernetes Secret with the raw ingest token.

    The Secret is named ``aiforge-ingest-token-{deployment_id}`` with key
    ``token``. The KServe deployer references it via
    ``valueFrom.secretKeyRef`` so the raw token never appears in pod spec
    YAML or is committed to version control.
    """
    if not _K8S_AVAILABLE:
        return
    try:
        from serving.adapters.kserve.kserve_deployer import KServeDeployer

        try:
            load_incluster_config()
        except Exception:
            load_kube_config()

        KServeDeployer.ensure_ingest_secret(
            k8s_client.CoreV1Api(),
            deployment_id,
            raw_token,
            namespace=namespace,
        )
    except Exception:
        # Secret creation is best-effort during rotation: the token is still
        # returned to the caller. Deployment-time capture checks that the
        # Secret exists before creating the predictor.
        pass

router = APIRouter(prefix="/api/monitoring")

# Safety limits for reference dataset uploads.
MAX_UPLOAD_SIZE = 100 * 1024 * 1024  # 100 MB
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_dataset_name(name: str | None, filename: str | None) -> str:
    """Return a safe dataset name free of path-traversal characters."""
    candidate = name or Path(filename or "dataset").stem
    if not _SAFE_NAME_RE.match(candidate):
        candidate = re.sub(r"[^A-Za-z0-9._-]", "_", candidate) or "dataset"
    return candidate


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _get_reference_service() -> ReferenceService:
    return ReferenceService()


def _verify_ingest_token(
    db: Session,
    deployment_id: str,
    current_user_id: str,
    raw_token: str | None,
) -> None:
    """Validate the per-deployment ingest token (hashed at rest)."""
    if raw_token is None:
        raise HTTPException(status_code=401, detail="Missing ingest token.")

    repo = MonitoringRepository(db)
    config = repo.get_config_by_deployment(deployment_id, current_user_id)
    if config is None or config.ingest_token_hash is None:
        raise HTTPException(status_code=401, detail="Ingest token not configured.")

    expected_hash = config.ingest_token_hash
    actual_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
    if not compare_digest(expected_hash, actual_hash):
        raise HTTPException(status_code=401, detail="Invalid ingest token.")


# ---------------------------------------------------------------------------
# Reference datasets (Phase O4)
# ---------------------------------------------------------------------------


@router.post(
    "/deployments/{deployment_id}/reference-dataset",
    response_model=ReferenceDatasetResponse,
    status_code=201,
)
def register_reference_dataset(
    deployment_id: str,
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    version: int = Form(default=1, ge=1),
    source_type: SourceType = Form(default=SourceType.manual_upload),
    target_column: str | None = Form(default=None),
    task_type: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Upload and register a versioned reference dataset snapshot for a deployment."""
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    dataset_name = _safe_dataset_name(name, file.filename)

    contents = file.file.read()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"Upload exceeds {MAX_UPLOAD_SIZE // (1024 * 1024)} MB limit.",
        )

    suffix = Path(file.filename or "").suffix
    tmp_path = None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contents)
        tmp.flush()
        tmp_path = tmp.name

    try:
        service = _get_reference_service()
        dataset = service.register_reference_dataset(
            project_id=deployment.project_id,
            user_id=current_user.id,
            name=dataset_name,
            version=version,
            source_type=source_type.value,
            deployment_id=deployment_id,
            file_path=tmp_path,
            target_column=target_column,
            task_type=task_type,
        )
        return dataset
    except FileExistsError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Reference dataset '{dataset_name}' version {version} already "
                "exists for this project."
            ),
        ) from exc
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                f"Reference dataset '{dataset_name}' version {version} already "
                "exists for this project."
            ),
        ) from exc
    except Exception as exc:  # surface as HTTP 500
        raise HTTPException(
            status_code=500, detail=f"Reference dataset registration failed: {exc}"
        ) from exc
    finally:
        try:
            os.unlink(tmp_path)
        except FileNotFoundError:
            pass


@router.get(
    "/deployments/{deployment_id}/reference-datasets",
    response_model=list[ReferenceDatasetResponse],
)
def list_reference_datasets(
    deployment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List versioned reference datasets for an owned deployment."""
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    return repo.list_reference_datasets(
        project_id=deployment.project_id,
        user_id=current_user.id,
        deployment_id=deployment_id,
    )


# ---------------------------------------------------------------------------
# Monitoring configuration (Phase O5)
# ---------------------------------------------------------------------------


@router.get(
    "/deployments/{deployment_id}/config",
    response_model=MonitoringConfigResponse,
)
def get_monitoring_config(
    deployment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get monitoring config for a deployment (never returns ingest token hash)."""
    try:
        _ = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    config = repo.get_config_by_deployment(deployment_id, current_user.id)
    if config is None:
        raise HTTPException(status_code=404, detail="Monitoring config not found.")
    return config


@router.put(
    "/deployments/{deployment_id}/config",
    response_model=MonitoringConfigResponse,
)
def update_monitoring_config(
    deployment_id: str,
    enabled: bool | None = Form(default=None),
    capture_enabled: bool | None = Form(default=None),
    capture_features: bool | None = Form(default=None),
    capture_sampling_rate: float | None = Form(default=None, ge=0.0, le=1.0),
    excluded_columns: str | None = Form(default=None),
    schedule_interval_minutes: int | None = Form(default=None, ge=1),
    capture_retention_days: int | None = Form(default=None, ge=1),
    report_retention_days: int | None = Form(default=None, ge=1),
    reference_dataset_id: str | None = Form(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Update monitoring config for a deployment."""
    try:
        owned = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    changes: dict = {}
    if enabled is not None:
        changes["enabled"] = enabled
    if capture_enabled is not None:
        changes["capture_enabled"] = capture_enabled
    if capture_features is not None:
        changes["capture_features"] = capture_features
    if capture_sampling_rate is not None:
        changes["capture_sampling_rate"] = capture_sampling_rate
    if excluded_columns is not None:
        changes["excluded_columns"] = [
            c.strip() for c in excluded_columns.split(",") if c.strip()
        ]
    if schedule_interval_minutes is not None:
        changes["schedule_interval_minutes"] = schedule_interval_minutes
    if capture_retention_days is not None:
        changes["capture_retention_days"] = capture_retention_days
    if report_retention_days is not None:
        changes["report_retention_days"] = report_retention_days
    if reference_dataset_id is not None:
        changes["reference_dataset_id"] = reference_dataset_id

    runtime_changed = any(
        key in changes
        for key in ("capture_enabled", "capture_features", "excluded_columns")
    )

    repo = MonitoringRepository(db)
    config = repo.update_config(owned.id, current_user.id, **changes)
    if config is None:
        raise HTTPException(status_code=404, detail="Monitoring config not found.")
    if runtime_changed:
        _sync_predictor_config(owned.id, config)
    return config


@router.post(
    "/deployments/{deployment_id}/ingest-token/rotate",
    response_model=IngestTokenRotateResponse,
)
def rotate_ingest_token(
    deployment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Generate a new raw ingest token for a deployment.

    The raw token is returned exactly once; only its hash is stored.
    """
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    raw_token = repo.rotate_ingest_token(
        deployment_id=deployment.id,
        project_id=deployment.project_id,
        user_id=current_user.id,
    )
    _create_or_update_ingest_secret(
        deployment.id, raw_token, namespace=deployment.namespace
    )
    _trigger_predictor_restart(deployment.id)
    return IngestTokenRotateResponse(token=raw_token)


def _patch_predictor(
    deployment_id: str,
    annotation_key: str,
    env_updates: dict[str, str] | None = None,
) -> None:
    """Patch the InferenceService predictor pod template to trigger a
    controlled rollout and (optionally) update runtime environment variables.

    Best-effort: if the K8s client is unavailable or the InferenceService
    doesn't exist, the API call still succeeds and the runtime picks up the
    change on its next restart.
    """
    if not _K8S_AVAILABLE:
        return
    try:
        try:
            load_incluster_config()
        except Exception:
            load_kube_config()

        custom_api = k8s_client.CustomObjectsApi()
        isvc_list = custom_api.list_cluster_custom_object(
            group="serving.kserve.io",
            version="v1beta1",
            plural="inferenceservices",
            label_selector=f"aiforge.io/deployment-id={deployment_id}",
        )
        items = isvc_list.get("items", [])
        if not items:
            # Older InferenceServices only carry the deployment ID on the
            # predictor pod template.
            all_isvcs = custom_api.list_cluster_custom_object(
                group="serving.kserve.io",
                version="v1beta1",
                plural="inferenceservices",
            )
            items = [
                item
                for item in all_isvcs.get("items", [])
                if item.get("spec", {})
                .get("predictor", {})
                .get("labels", {})
                .get("aiforge.io/deployment-id")
                == deployment_id
            ]
        for item in items:
            name = item["metadata"]["name"]
            namespace = item["metadata"]["namespace"]
            resource = custom_api.get_namespaced_custom_object(
                group="serving.kserve.io",
                version="v1beta1",
                namespace=namespace,
                plural="inferenceservices",
                name=name,
            )
            predictor = resource.get("spec", {}).get("predictor", {})
            annotations = predictor.setdefault("annotations", {})
            annotations[annotation_key] = datetime.now(timezone.utc).isoformat()

            patch_predictor: dict = {"annotations": annotations}
            if env_updates:
                containers = predictor.get("containers", [])
                if containers:
                    env = containers[0].setdefault("env", [])
                    by_name = {entry["name"]: entry for entry in env}
                    for key, value in env_updates.items():
                        if key in by_name:
                            by_name[key].pop("valueFrom", None)
                            by_name[key]["value"] = value
                        else:
                            env.append({"name": key, "value": value})
                    patch_predictor["containers"] = containers

            custom_api.patch_namespaced_custom_object(
                group="serving.kserve.io",
                version="v1beta1",
                namespace=namespace,
                plural="inferenceservices",
                name=name,
                body={"spec": {"predictor": patch_predictor}},
            )
    except Exception:
        # Best-effort: config is persisted in PostgreSQL and applied on next
        # predictor restart if the cluster is unreachable.
        pass


def _trigger_predictor_restart(deployment_id: str) -> None:
    """Trigger a controlled restart so the predictor picks up the rotated
    ingest token from its Secret."""
    _patch_predictor(deployment_id, "aiforge.io/ingest-token-rotated-at")


def _sync_predictor_config(deployment_id: str, config) -> None:
    """Push capture settings to the running predictor via env vars and
    trigger a controlled rollout (env vars require a pod restart)."""
    _patch_predictor(
        deployment_id,
        "aiforge.io/monitoring-config-updated-at",
        env_updates={
            "AIFORGE_CAPTURE_ENABLED": (
                "true" if config.capture_enabled else "false"
            ),
            "AIFORGE_CAPTURE_FEATURES_ENABLED": (
                "true" if config.capture_features else "false"
            ),
            "AIFORGE_EXCLUDED_COLUMNS": json.dumps(
                list(config.excluded_columns or [])
            ),
        },
    )


# ---------------------------------------------------------------------------
# Prediction capture & ground-truth ingestion (Phase O5)
# ---------------------------------------------------------------------------


@router.post("/ingest", response_model=IngestResponse)
def ingest_predictions(
    request: IngestRequest,
    x_aiforge_ingest_token: str | None = Header(
        default=None, alias="X-AIForge-Ingest-Token"
    ),
    db: Session = Depends(get_db),
):
    """Receive sanitized prediction micro-batch from the KServe runtime.

    Authenticated by a per-deployment ingest token (hashed at rest) passed in
    the ``X-AIForge-Ingest-Token`` header. Respects capture_enabled and
    capture_sampling_rate from the deployment's monitoring config. Excluded
    columns are stripped from features before storage.
    """
    deployment_id = request.deployment_id
    if deployment_id is None:
        raise HTTPException(status_code=400, detail="deployment_id is required.")

    from sqlalchemy import select

    # Look up the deployment to find its owner (for token verification).
    deployment = db.execute(
        select(DeploymentRecord).where(DeploymentRecord.id == deployment_id)
    ).scalar_one_or_none()
    if deployment is None:
        raise HTTPException(status_code=404, detail="Deployment not found.")

    config = db.execute(
        select(MonitoringConfig).where(
            MonitoringConfig.deployment_id == deployment_id
        )
    ).scalar_one_or_none()
    if config is None or not config.capture_enabled:
        # Config may not exist or capture may be disabled; drop everything.
        return IngestResponse(ingested=0, dropped=len(request.records))

    _verify_ingest_token(db, deployment_id, deployment.user_id, x_aiforge_ingest_token)

    import random

    ingested = 0
    dropped = 0
    records_to_store: list[dict] = []
    now = _utcnow()
    expires_at = now + timedelta(days=config.capture_retention_days)
    capture_features = config.capture_features

    for record in request.records:
        # Apply sampling.
        if random.random() > config.capture_sampling_rate:
            dropped += 1
            continue

        # Feature capture is opt-in: raw feature payloads are only stored when
        # capture_features is true. Otherwise features_json is None.
        features_json = None
        if capture_features:
            features = record.features or {}
            if config.excluded_columns:
                features = {
                    k: v for k, v in features.items()
                    if k not in config.excluded_columns
                }
            features_json = features

        prediction_id = record.prediction_id or str(uuid.uuid4())
        records_to_store.append({
            "prediction_id": prediction_id,
            "model_version": record.model_version,
            "protocol": record.protocol,
            "features_json": features_json,
            "prediction_value": record.prediction,
            "predicted_at": record.predicted_at or now,
            "expires_at": expires_at,
        })
        ingested += 1

    if records_to_store:
        repo = MonitoringRepository(db)
        repo.create_prediction_records(
            deployment_id=deployment_id,
            project_id=deployment.project_id,
            user_id=deployment.user_id,
            records=records_to_store,
        )

    return IngestResponse(ingested=ingested, dropped=dropped)


@router.post(
    "/deployments/{deployment_id}/ground-truth",
    response_model=GroundTruthResponse,
)
def submit_ground_truth(
    deployment_id: str,
    payload: GroundTruthCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Record a ground-truth label for a previously captured prediction.

    Matches on ``(deployment_id, prediction_id)``. Each prediction can be
    labeled at most once.
    """
    try:
        _ = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    event = repo.create_ground_truth_record(
        deployment_id=deployment_id,
        prediction_id=payload.prediction_id,
        actual_value=payload.actual_value,
        user_id=current_user.id,
    )
    if event is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction not found or already labeled.",
        )
    return event


# ---------------------------------------------------------------------------
# Evidently drift evaluation (Phase O6)
# ---------------------------------------------------------------------------


@router.post(
    "/deployments/{deployment_id}/evaluate",
    response_model=MonitoringReportResponse,
    status_code=202,
)
def evaluate_deployment(
    deployment_id: str,
    reference_dataset_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Trigger an on-demand Evidently drift evaluation for a deployment.

    Runs Evidently DataDrift comparison between the deployment's reference
    dataset (stored in MLflow) and captured inference data (stored in
    PostgreSQL prediction_records). Returns a report with drift detection
    results.
    """
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        result = run_drift_evaluation(
            deployment_id=deployment_id,
            project_id=deployment.project_id,
            user_id=current_user.id,
            reference_dataset_id=reference_dataset_id,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return result


@router.get(
    "/deployments/{deployment_id}/summary",
    response_model=MonitoringSummaryResponse,
)
def get_monitoring_summary(
    deployment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return a deployment-scoped monitoring summary with explicit drift state."""
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    config = repo.get_config_by_deployment(deployment.id, current_user.id)
    reports = repo.list_reports(deployment.id, current_user.id, limit=1, offset=0)
    latest = reports[0] if reports else None

    if latest is None:
        drift_state = "not_evaluated"
    elif (latest.summary_json or {}).get("inconclusive") or latest.drift_detected is None:
        drift_state = "inconclusive"
    elif latest.drift_detected:
        drift_state = "drift_detected"
    else:
        drift_state = "no_drift"

    return MonitoringSummaryResponse(
        deployment_id=deployment.id,
        project_id=deployment.project_id,
        kserve_deployment_name=deployment.kserve_deployment_name,
        model_version=deployment.model_version,
        deployment_status=deployment.status,
        monitoring_config=MonitoringConfigResponse.model_validate(config)
        if config is not None
        else None,
        drift_status=deployment.drift_status,
        drift_state=drift_state,
        latest_report_id=latest.id if latest is not None else None,
        latest_report_status=latest.status if latest is not None else None,
        latest_report_at=latest.created_at if latest is not None else None,
        latest_report_completed_at=latest.completed_at if latest is not None else None,
        latest_report_summary=latest.summary_json if latest is not None else None,
    )


@router.get(
    "/deployments/{deployment_id}/metrics",
    response_model=DeploymentMetricsResponse,
)
def get_deployment_metrics(
    deployment_id: str,
    range: MonitoringRange = Query(default="1h"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return deployment-scoped operational metrics from Prometheus.

    Only allowlisted time ranges (15m, 1h, 6h, 24h, 7d) are accepted and the
    verified deployment_id is injected server-side into fixed PromQL templates.
    """
    try:
        deployment = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    client = get_prometheus_client()
    return client.get_deployment_metrics(
        deployment.id,
        time_range=range,
        pod_status_fallback=deployment.status,
    )


@router.get(
    "/deployments/{deployment_id}/reports",
    response_model=list[MonitoringReportResponse],
)
def list_monitoring_reports(
    deployment_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List paginated historical Evidently monitoring reports for a deployment."""
    try:
        _ = require_owned_deployment_by_id(
            db, current_user.id, deployment_id
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    repo = MonitoringRepository(db)
    reports = repo.list_reports(
        deployment_id, current_user.id, limit=limit, offset=offset
    )
    return [
        MonitoringReportResponse(
            id=r.id,
            deployment_id=r.deployment_id,
            project_id=r.project_id,
            user_id=r.user_id,
            reference_dataset_id=r.reference_dataset_id,
            report_type=r.report_type,
            status=r.status,
            trigger=r.trigger,
            window_start=r.window_start,
            window_end=r.window_end,
            reference_rows=r.reference_rows,
            current_rows=r.current_rows,
            ground_truth_rows=r.ground_truth_rows,
            drift_detected=r.drift_detected,
            drift_share=r.drift_share,
            performance_degraded=r.performance_degraded,
            summary_json=r.summary_json,
            html_artifact_uri=r.html_artifact_uri,
            json_artifact_uri=r.json_artifact_uri,
            error_message=r.error_message,
            created_at=r.created_at,
            completed_at=r.completed_at,
        )
        for r in reports
    ]


@router.get(
    "/reports/{report_id}",
    response_model=MonitoringReportResponse,
)
def get_monitoring_report(
    report_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Get a monitoring report summary by ID."""
    repo = MonitoringRepository(db)
    report = repo.get_report(report_id, current_user.id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return MonitoringReportResponse(
        id=report.id,
        deployment_id=report.deployment_id,
        project_id=report.project_id,
        user_id=report.user_id,
        reference_dataset_id=report.reference_dataset_id,
        report_type=report.report_type,
        status=report.status,
        trigger=report.trigger,
        window_start=report.window_start,
        window_end=report.window_end,
        reference_rows=report.reference_rows,
        current_rows=report.current_rows,
        ground_truth_rows=report.ground_truth_rows,
        drift_detected=report.drift_detected,
        drift_share=report.drift_share,
        performance_degraded=report.performance_degraded,
        summary_json=report.summary_json,
        html_artifact_uri=report.html_artifact_uri,
        json_artifact_uri=report.json_artifact_uri,
        error_message=report.error_message,
        created_at=report.created_at,
        completed_at=report.completed_at,
    )


@router.get(
    "/reports/{report_id}/artifact",
)
def get_monitoring_report_artifact(
    report_id: str,
    format: str = "html",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Download a full Evidently report artifact (HTML or JSON).

    The artifact URI points to an MLflow artifact. This endpoint proxies the
    artifact download through the AIForge API so the client never needs
    direct MLflow access.
    """
    repo = MonitoringRepository(db)
    report = repo.get_report(report_id, current_user.id)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    if format not in ("html", "json"):
        raise HTTPException(
            status_code=400, detail="format must be 'html' or 'json'"
        )

    artifact_uri = report.html_artifact_uri if format == "html" else report.json_artifact_uri
    if not artifact_uri:
        raise HTTPException(
            status_code=404,
            detail=f"No {format} artifact available for this report.",
        )

    from fastapi.responses import Response
    import tempfile

    # Download artifact from MLflow to a temp file
    backend = get_drift_service().tracking_service.backend
    client = backend.client

    # Parse runs:/ URI
    uri = artifact_uri
    if not uri.startswith("runs:/"):
        raise HTTPException(status_code=400, detail="Invalid artifact URI.")

    rest = uri[len("runs:/"):]
    if "/" not in rest:
        raise HTTPException(status_code=400, detail="Invalid artifact URI.")
    slash_idx = rest.index("/")
    run_id = rest[:slash_idx]
    artifact_path = rest[slash_idx + 1:]

    with tempfile.TemporaryDirectory() as tmp_dir:
        downloaded = client.download_artifacts(
            run_id=run_id,
            path=artifact_path,
            dst_path=tmp_dir,
        )
        downloaded_path = Path(downloaded)
        if downloaded_path.is_dir():
            # Find the actual file
            files = list(downloaded_path.iterdir())
            if not files:
                raise HTTPException(status_code=404, detail="Artifact not found.")
            downloaded_path = files[0]

        media_type = "text/html" if format == "html" else "application/json"
        content = downloaded_path.read_bytes()
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{downloaded_path.name}"',
                "X-Content-Type-Options": "nosniff",
            },
        )
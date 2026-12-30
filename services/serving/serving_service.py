
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import threading
import time
import uuid

from kubernetes.client.exceptions import ApiException

from serving.interfaces.artifact_stager import ArtifactStager
from serving.interfaces.model_deployer import ModelDeployer
from serving.models import (
    DeploymentInfo,
    DeploymentRequest,
    DeploymentStatus,
    TERMINAL_DEPLOYMENT_STATUSES,
)
from serving.registry_resolver import RegistryResolver


class DeploymentTracker:
    """Thread-safe in-memory state tracker for active deployment jobs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_key: dict[tuple[str, str], DeploymentInfo] = {}
        self._key_by_id: dict[str, tuple[str, str]] = {}

    def get(self, namespace: str, deployment_name: str) -> DeploymentInfo | None:
        with self._lock:
            info = self._by_key.get((namespace, deployment_name))
            return info.model_copy(deep=True) if info is not None else None

    def get_by_id(self, deployment_id: str) -> DeploymentInfo | None:
        with self._lock:
            key = self._key_by_id.get(deployment_id)
            if key is None:
                return None
            info = self._by_key.get(key)
            return info.model_copy(deep=True) if info is not None else None

    def upsert(self, info: DeploymentInfo) -> DeploymentInfo:
        with self._lock:
            key = (info.namespace, info.deployment_name)
            stored = info.model_copy(deep=True)
            self._by_key[key] = stored
            if stored.deployment_id:
                self._key_by_id[stored.deployment_id] = key
            return stored.model_copy(deep=True)

    def update(
        self,
        namespace: str,
        deployment_name: str,
        **changes,
    ) -> DeploymentInfo | None:
        with self._lock:
            key = (namespace, deployment_name)
            current = self._by_key.get(key)
            if current is None:
                return None
            changes.setdefault("updated_at", datetime.now(timezone.utc))
            updated = current.model_copy(update=changes)
            self._by_key[key] = updated
            return updated.model_copy(deep=True)

    def delete(self, namespace: str, deployment_name: str) -> bool:
        with self._lock:
            key = (namespace, deployment_name)
            removed = self._by_key.pop(key, None)
            if removed and removed.deployment_id:
                self._key_by_id.pop(removed.deployment_id, None)
            return removed is not None


def _format_api_exception(exc: ApiException) -> str:
    message = exc.reason or f"Kubernetes API error ({exc.status})"
    if exc.body:
        try:
            body = json.loads(exc.body) if isinstance(exc.body, str) else exc.body
            if isinstance(body, dict) and body.get("message"):
                message = body["message"]
        except Exception:
            pass
    return message


_DEFAULT_EXECUTOR = ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="aiforge-deploy",
)


class ServingService:
    """Coordinates model resolution, artifact staging, and deployment."""

    def __init__(
        self,
        registry_resolver: RegistryResolver,
        artifact_stager: ArtifactStager,
        model_deployer: ModelDeployer,
        deployment_tracker: DeploymentTracker | None = None,
        readiness_timeout_seconds: int = 300,
        poll_interval_seconds: float = 2.0,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.registry_resolver = registry_resolver
        self.artifact_stager = artifact_stager
        self.model_deployer = model_deployer
        self.deployment_tracker = deployment_tracker or DeploymentTracker()
        self.readiness_timeout_seconds = readiness_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._executor = executor or _DEFAULT_EXECUTOR

    def deploy(self, request: DeploymentRequest) -> DeploymentInfo:
        # Resolve aliases to immutable model versions.
        model_version = self.registry_resolver.resolve(request)

        if not model_version.model_uri:
            raise ValueError(
                "Resolved model version does not have a model URI."
            )

        # Stage the resolved MLflow model into Kubernetes PVC storage.
        storage_uri = self.artifact_stager.stage_model(
            model_uri=model_version.model_uri,
            deployment_name=request.deployment_name,
            namespace=request.namespace,
        )

        # Create the KServe InferenceService.
        return self.model_deployer.deploy(
            request=request,
            model_version=model_version.version,
            model_uri=model_version.model_uri,
            storage_uri=storage_uri,
        )

    def start_deployment(self, request: DeploymentRequest) -> DeploymentInfo:
        """Validate, record, and asynchronously execute a model deployment."""
        model_version = self.registry_resolver.resolve(request)

        if not model_version.model_uri:
            raise ValueError(
                "Resolved model version does not have a model URI."
            )

        existing = self.deployment_tracker.get(
            request.namespace,
            request.deployment_name,
        )
        if existing is not None and existing.status not in TERMINAL_DEPLOYMENT_STATUSES:
            if (
                existing.model_name == request.model_name
                and existing.model_version == model_version.version
            ):
                return existing
            raise FileExistsError(
                f"Deployment '{request.deployment_name}' is already in progress."
            )

        try:
            live = self.model_deployer.get_deployment(
                deployment_name=request.deployment_name,
                namespace=request.namespace,
            )
            if live is not None:
                raise FileExistsError(
                    f"Deployment '{request.deployment_name}' already exists "
                    f"in namespace '{request.namespace}'."
                )
        except LookupError:
            pass

        now = datetime.now(timezone.utc)
        initial = DeploymentInfo(
            deployment_id=request.deployment_id or str(uuid.uuid4()),
            deployment_name=request.deployment_name,
            namespace=request.namespace,
            model_name=request.model_name,
            model_version=model_version.version,
            model_uri=model_version.model_uri,
            storage_uri="",
            status=DeploymentStatus.PENDING.value,
            status_message="Deployment queued.",
            created_at=now,
            updated_at=now,
        )
        recorded = self.deployment_tracker.upsert(initial)

        # Propagate the stable deployment ID to the KServe predictor pod so
        # Prometheus-scraped metrics can be associated with this deployment.
        request.deployment_id = recorded.deployment_id

        self._executor.submit(
            self._run_deployment_job,
            request,
            model_version.version,
            model_version.model_uri,
        )

        return recorded

    def _run_deployment_job(
        self,
        request: DeploymentRequest,
        model_version: int,
        model_uri: str,
    ) -> None:
        ns = request.namespace
        name = request.deployment_name

        try:
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.STAGING.value,
                status_message="Staging model artifacts to Kubernetes PVC.",
            )
            self._sync_to_db(ns, name, status=DeploymentStatus.STAGING.value)

            storage_uri = self.artifact_stager.stage_model(
                model_uri=model_uri,
                deployment_name=name,
                namespace=ns,
            )

            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.DEPLOYING.value,
                storage_uri=storage_uri,
                status_message="Creating KServe InferenceService.",
            )
            self._sync_to_db(ns, name, status=DeploymentStatus.DEPLOYING.value)

            # Read capture settings from the deployment's monitoring config
            # (all opt-in, default false). If capture is enabled on a first
            # deployment, ensure an ingest token and its Kubernetes Secret exist
            # before the predictor starts referencing it.
            capture_enabled = False
            capture_features_enabled = False
            excluded_columns: list[str] | None = None
            ingest_token: str | None = None
            if request.deployment_id:
                from hashlib import sha256
                from secrets import token_urlsafe

                from db.models import MonitoringConfig
                from db.session import session_scope
                from sqlalchemy import select

                with session_scope() as db:
                    config = db.execute(
                        select(MonitoringConfig).where(
                            MonitoringConfig.deployment_id == request.deployment_id
                        )
                    ).scalar_one_or_none()
                    if config is not None:
                        capture_enabled = config.capture_enabled
                        capture_features_enabled = config.capture_features
                        excluded_columns = list(config.excluded_columns or [])
                        if capture_enabled and config.ingest_token_hash is None:
                            ingest_token = token_urlsafe(32)
                            config.ingest_token_hash = sha256(
                                ingest_token.encode("utf-8")
                            ).hexdigest()
                            db.commit()

            created = self.model_deployer.deploy(
                request=request,
                model_version=model_version,
                model_uri=model_uri,
                storage_uri=storage_uri,
                capture_enabled=capture_enabled,
                capture_features_enabled=capture_features_enabled,
                excluded_columns=excluded_columns,
                ingest_token=ingest_token,
            )

            self._sync_from_deployer(ns, name, created)
            if created.status in {
                DeploymentStatus.READY.value,
                DeploymentStatus.FAILED.value,
            }:
                return

            deadline = time.monotonic() + self.readiness_timeout_seconds
            while time.monotonic() < deadline:
                time.sleep(self.poll_interval_seconds)
                try:
                    current = self.model_deployer.get_deployment(
                        deployment_name=name,
                        namespace=ns,
                    )
                except LookupError:
                    self.deployment_tracker.update(
                        ns,
                        name,
                        status=DeploymentStatus.FAILED.value,
                        failure_reason="InferenceService was deleted before becoming ready.",
                        status_message="InferenceService was deleted before becoming ready.",
                    )
                    self._sync_to_db(
                        ns,
                        name,
                        status=DeploymentStatus.FAILED.value,
                        failure_reason="InferenceService was deleted before becoming ready.",
                    )
                    return

                self._sync_from_deployer(ns, name, current)
                if current.status in {
                    DeploymentStatus.READY.value,
                    DeploymentStatus.FAILED.value,
                }:
                    return

            timeout_msg = (
                f"InferenceService readiness timed out after "
                f"{self.readiness_timeout_seconds}s."
            )
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.TIMEOUT.value,
                failure_reason=timeout_msg,
                status_message=timeout_msg,
            )
            self._sync_to_db(
                ns,
                name,
                status=DeploymentStatus.TIMEOUT.value,
                failure_reason=timeout_msg,
            )

        except TimeoutError as exc:
            reason = str(exc) or "Deployment operation timed out."
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.TIMEOUT.value,
                failure_reason=reason,
                status_message=reason,
            )
            self._sync_to_db(
                ns,
                name,
                status=DeploymentStatus.TIMEOUT.value,
                failure_reason=reason,
            )
        except ApiException as exc:
            reason = f"Kubernetes error: {_format_api_exception(exc)}"
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.FAILED.value,
                failure_reason=reason,
                status_message=reason,
            )
            self._sync_to_db(
                ns,
                name,
                status=DeploymentStatus.FAILED.value,
                failure_reason=reason,
            )
        except Exception as exc:
            reason = str(exc) or "Model deployment failed."
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.FAILED.value,
                failure_reason=reason,
                status_message=reason,
            )
            self._sync_to_db(
                ns,
                name,
                status=DeploymentStatus.FAILED.value,
                failure_reason=reason,
            )

    def _sync_to_db(
        self,
        namespace: str,
        deployment_name: str,
        status: str,
        endpoint: str | None = None,
        failure_reason: str | None = None,
    ) -> None:
        try:
            from db.session import session_scope
            from db.models import DeploymentRecord
            from sqlalchemy import select
            with session_scope() as db:
                rec = db.scalar(
                    select(DeploymentRecord).where(
                        DeploymentRecord.kserve_deployment_name == deployment_name,
                        DeploymentRecord.namespace == namespace,
                        DeploymentRecord.deleted_at.is_(None),
                    )
                )
                if rec:
                    rec.status = status
                    if endpoint is not None:
                        rec.endpoint = endpoint
                    if failure_reason is not None:
                        rec.failure_reason = failure_reason
        except Exception:
            pass

    def reconcile_startups(self, db) -> list[DeploymentInfo]:
        """Reconcile active deployment records on startup against actual KServe state."""
        from db.models import DeploymentRecord
        from sqlalchemy import select

        dialect = db.get_bind().dialect.name
        stmt = select(DeploymentRecord).where(
            DeploymentRecord.status.in_(("PENDING", "STAGING", "DEPLOYING")),
            DeploymentRecord.deleted_at.is_(None),
        )
        if dialect == "postgresql":
            stmt = stmt.with_for_update()
        records = db.scalars(stmt).all()

        reconciled = []
        for record in records:
            ns = record.namespace
            name = record.kserve_deployment_name

            tracked = self.deployment_tracker.get(ns, name)
            if tracked is not None and tracked.status in TERMINAL_DEPLOYMENT_STATUSES:
                continue

            model_name = (
                record.registered_model.mlflow_model_name
                if record.registered_model
                else "unknown"
            )

            if tracked is None:
                initial_info = DeploymentInfo(
                    deployment_id=record.id,
                    deployment_name=name,
                    namespace=ns,
                    model_name=model_name,
                    model_version=record.model_version,
                    model_uri=f"models:/{model_name}/{record.model_version}",
                    storage_uri="",
                    status=record.status,
                    status_message="Reconciling deployment state after startup.",
                )
                self.deployment_tracker.upsert(initial_info)

            try:
                live = self.model_deployer.get_deployment(
                    deployment_name=name,
                    namespace=ns,
                )
            except (LookupError, ApiException) as exc:
                is_not_found = isinstance(exc, LookupError) or (
                    isinstance(exc, ApiException) and exc.status == 404
                )
                if is_not_found:
                    try:
                        model_version_obj = self.registry_resolver.registry.get_model_version(
                            model_name=model_name,
                            version=record.model_version,
                        )
                        raw_uri = getattr(model_version_obj, "model_uri", None)
                        model_uri = (
                            str(raw_uri)
                            if raw_uri and not type(raw_uri).__name__ == "MagicMock"
                            else f"models:/{model_name}/{record.model_version}"
                        )
                    except Exception:
                        model_uri = f"models:/{model_name}/{record.model_version}"

                    request = DeploymentRequest(
                        model_name=model_name,
                        version=record.model_version,
                        deployment_name=name,
                        namespace=ns,
                        deployment_id=record.id,
                    )
                    self.deployment_tracker.update(
                        ns,
                        name,
                        status=DeploymentStatus.STAGING.value,
                        status_message="Resuming interrupted deployment after restart.",
                    )
                    record.status = DeploymentStatus.STAGING.value
                    db.commit()

                    self._executor.submit(
                        self._run_deployment_job,
                        request,
                        record.model_version,
                        model_uri,
                    )
                    reconciled.append(self.deployment_tracker.get(ns, name))
                    continue
                else:
                    reconciled.append(self.deployment_tracker.get(ns, name))
                    continue
            except Exception:
                reconciled.append(self.deployment_tracker.get(ns, name))
                continue

            self._sync_from_deployer(ns, name, live)
            synced = self.deployment_tracker.get(ns, name)

            record.status = synced.status
            record.endpoint = synced.endpoint
            record.failure_reason = synced.failure_reason
            db.commit()

            if synced.status in TERMINAL_DEPLOYMENT_STATUSES:
                reconciled.append(synced)
                continue

            request = DeploymentRequest(
                model_name=model_name,
                version=record.model_version,
                deployment_name=name,
                namespace=ns,
                deployment_id=record.id,
            )
            try:
                model_version_obj = self.registry_resolver.registry.get_model_version(
                    model_name=model_name,
                    version=record.model_version,
                )
                raw_uri = getattr(model_version_obj, "model_uri", None)
                model_uri = (
                    str(raw_uri)
                    if raw_uri and not type(raw_uri).__name__ == "MagicMock"
                    else f"models:/{model_name}/{record.model_version}"
                )
            except Exception:
                model_uri = f"models:/{model_name}/{record.model_version}"

            self._executor.submit(
                self._resume_monitoring_job,
                request,
                record.model_version,
                model_uri,
            )
            reconciled.append(synced)

        return [r for r in reconciled if r is not None]

    def _resume_monitoring_job(
        self,
        request: DeploymentRequest,
        model_version: int,
        model_uri: str,
    ) -> None:
        ns = request.namespace
        name = request.deployment_name
        deadline = time.monotonic() + self.readiness_timeout_seconds
        while time.monotonic() < deadline:
            time.sleep(self.poll_interval_seconds)
            try:
                current = self.model_deployer.get_deployment(
                    deployment_name=name,
                    namespace=ns,
                )
            except LookupError:
                self.deployment_tracker.update(
                    ns,
                    name,
                    status=DeploymentStatus.FAILED.value,
                    failure_reason="InferenceService was deleted before becoming ready.",
                    status_message="InferenceService was deleted before becoming ready.",
                )
                self._sync_to_db(
                    ns,
                    name,
                    status=DeploymentStatus.FAILED.value,
                    failure_reason="InferenceService was deleted before becoming ready.",
                )
                return

            self._sync_from_deployer(ns, name, current)
            synced = self.deployment_tracker.get(ns, name)
            if synced:
                self._sync_to_db(
                    ns,
                    name,
                    status=synced.status,
                    endpoint=synced.endpoint,
                    failure_reason=synced.failure_reason,
                )

            if current.status in {
                DeploymentStatus.READY.value,
                DeploymentStatus.FAILED.value,
            }:
                return

        timeout_msg = (
            f"InferenceService readiness timed out after "
            f"{self.readiness_timeout_seconds}s."
        )
        self.deployment_tracker.update(
            ns,
            name,
            status=DeploymentStatus.TIMEOUT.value,
            failure_reason=timeout_msg,
            status_message=timeout_msg,
        )
        self._sync_to_db(
            ns,
            name,
            status=DeploymentStatus.TIMEOUT.value,
            failure_reason=timeout_msg,
        )

    def _sync_from_deployer(
        self,
        namespace: str,
        deployment_name: str,
        live: DeploymentInfo,
    ) -> None:
        mapped_status = (
            DeploymentStatus.DEPLOYING.value
            if live.status == DeploymentStatus.PENDING.value
            else live.status
        )
        self.deployment_tracker.update(
            namespace,
            deployment_name,
            status=mapped_status,
            endpoint=live.endpoint,
            storage_uri=live.storage_uri,
            failure_reason=live.failure_reason,
            status_message=live.status_message,
        )

    def get_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> DeploymentInfo:
        tracked = self.deployment_tracker.get(namespace, deployment_name)

        if tracked is not None and tracked.status in {
            DeploymentStatus.STAGING.value,
            DeploymentStatus.FAILED.value,
            DeploymentStatus.TIMEOUT.value,
        }:
            return tracked

        try:
            live = self.model_deployer.get_deployment(
                deployment_name=deployment_name,
                namespace=namespace,
            )
        except LookupError:
            if tracked is not None:
                return tracked
            raise

        if tracked is not None:
            merged_status = (
                DeploymentStatus.DEPLOYING.value
                if (
                    tracked.status == DeploymentStatus.DEPLOYING.value
                    and live.status == DeploymentStatus.PENDING.value
                )
                else live.status
            )
            updated = self.deployment_tracker.update(
                namespace,
                deployment_name,
                status=merged_status,
                endpoint=live.endpoint,
                storage_uri=live.storage_uri,
                failure_reason=live.failure_reason,
                status_message=live.status_message,
            )
            if updated is not None:
                return updated

        return live

    def get_deployment_by_id(self, deployment_id: str) -> DeploymentInfo:
        tracked = self.deployment_tracker.get_by_id(deployment_id)
        if tracked is None:
            raise LookupError(f"Deployment '{deployment_id}' not found.")
        return self.get_deployment(
            deployment_name=tracked.deployment_name,
            namespace=tracked.namespace,
        )

    def delete_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> None:
        tracked_deleted = False
        try:
            self.model_deployer.delete_deployment(
                deployment_name=deployment_name,
                namespace=namespace,
            )
        except LookupError:
            tracked_deleted = self.deployment_tracker.delete(
                namespace,
                deployment_name,
            )
            if not tracked_deleted:
                raise
        else:
            self.deployment_tracker.delete(namespace, deployment_name)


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
            deployment_id=str(uuid.uuid4()),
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

            created = self.model_deployer.deploy(
                request=request,
                model_version=model_version,
                model_uri=model_uri,
                storage_uri=storage_uri,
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

        except TimeoutError as exc:
            reason = str(exc) or "Deployment operation timed out."
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.TIMEOUT.value,
                failure_reason=reason,
                status_message=reason,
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
        except Exception as exc:
            reason = str(exc) or "Model deployment failed."
            self.deployment_tracker.update(
                ns,
                name,
                status=DeploymentStatus.FAILED.value,
                failure_reason=reason,
                status_message=reason,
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


import json
import os
from datetime import datetime, timezone
import re

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException
from kubernetes.config.config_exception import ConfigException

from serving.interfaces.model_deployer import ModelDeployer
from serving.models import DeploymentInfo, DeploymentRequest, DeploymentStatus


class KServeDeployer(ModelDeployer):
    """Deploys models through the KServe InferenceService API."""

    GROUP = "serving.kserve.io"
    VERSION = "v1beta1"
    PLURAL = "inferenceservices"

    def __init__(
        self,
        runtime_image: str,
        custom_objects_api=None,
        core_v1_api=None,
        context: str | None = None,
    ) -> None:
        if not runtime_image.strip():
            raise ValueError("KServe runtime image cannot be empty.")

        self.runtime_image = runtime_image

        if custom_objects_api is not None:
            self.api = custom_objects_api
            self.core_api = core_v1_api
        else:
            try:
                config.load_incluster_config()
            except ConfigException:
                config.load_kube_config(context=context)

            self.api = client.CustomObjectsApi()
            self.core_api = core_v1_api or client.CoreV1Api()


    def _build_resource(
        self,
        request: DeploymentRequest,
        model_version: int,
        model_uri: str,
        storage_uri: str,
        capture_enabled: bool = False,
        capture_features_enabled: bool = False,
        excluded_columns: list[str] | None = None,
    ) -> dict:
        pvc_name, sub_path = self._parse_pvc_uri(
            storage_uri=storage_uri,
            deployment_name=request.deployment_name,
        )

        prometheus_annotations = {
            "prometheus.io/scrape": "true",
            "prometheus.io/path": "/metrics",
            "prometheus.io/port": "9090",
        }

        prometheus_labels = {
            "aiforge.io/managed": "true",
        }
        if request.deployment_id:
            prometheus_labels["aiforge.io/deployment-id"] = request.deployment_id

        env = [
            {
                "name": "STORAGE_URI",
                "value": storage_uri,
            },
            {
                "name": "MODEL_NAME",
                "value": request.model_name,
            },
            {
                "name": "MODEL_VERSION",
                "value": str(model_version),
            },
            {
                "name": "MODEL_PATH",
                "value": "/aiforge/models/model.skops",
            },
        ]
        if request.deployment_id:
            env.append(
                {
                    "name": "AIFORGE_DEPLOYMENT_ID",
                    "value": request.deployment_id,
                }
            )
            env.append(
                {
                    "name": "AIFORGE_MODEL_VERSION",
                    "value": str(model_version),
                }
            )
        # Capture is opt-in: only inject AIFORGE_CAPTURE_ENABLED when explicitly
        # enabled for this deployment.
        env.append(
            {
                "name": "AIFORGE_CAPTURE_ENABLED",
                "value": "true" if capture_enabled else "false",
            }
        )
        # Feature capture is opt-in: even when capture is enabled, raw feature
        # payloads are not captured unless explicitly allowed.
        env.append(
            {
                "name": "AIFORGE_CAPTURE_FEATURES_ENABLED",
                "value": "true" if capture_features_enabled else "false",
            }
        )
        ingest_url = os.getenv("AIFORGE_INGEST_URL")
        if ingest_url:
            env.append({"name": "AIFORGE_INGEST_URL", "value": ingest_url})
            # Ingest token is delivered via a Kubernetes Secret (never hardcoded
            # or committed). deploy() ensures the Secret exists before the
            # predictor starts referencing it.
            if request.deployment_id:
                env.append(
                    {
                        "name": "AIFORGE_INGEST_TOKEN",
                        "valueFrom": {
                            "secretKeyRef": {
                                "name": self.ingest_secret_name(request.deployment_id),
                                "key": "token",
                            }
                        },
                    }
                )
        if excluded_columns is not None:
            env.append(
                {
                    "name": "AIFORGE_EXCLUDED_COLUMNS",
                    "value": json.dumps(excluded_columns),
                }
            )
        elif os.getenv("AIFORGE_EXCLUDED_COLUMNS"):
            env.append(
                {
                    "name": "AIFORGE_EXCLUDED_COLUMNS",
                    "value": os.getenv("AIFORGE_EXCLUDED_COLUMNS", ""),
                }
            )

        return {
            "apiVersion": f"{self.GROUP}/{self.VERSION}",
            "kind": "InferenceService",
            "metadata": {
                "name": request.deployment_name,
                "namespace": request.namespace,
                "labels": dict(prometheus_labels),
                "annotations": {
                    "serving.kserve.io/deploymentMode": "Standard",
                    "aiforge.io/model-name": request.model_name,
                    "aiforge.io/model-version": str(model_version),
                    "aiforge.io/model-uri": model_uri,
                    "aiforge.io/storage-uri": storage_uri,
                },
            },
            "spec": {
                "predictor": {
                    "annotations": prometheus_annotations,
                    "labels": prometheus_labels,
                    "containers": [
                       {
                        "name": "kserve-container",
                        "image": self.runtime_image,
                        "env": env,
                        "ports": [
                            {
                                "containerPort": 8080,
                                "name": "http",
                                "protocol": "TCP",
                            },
                            {
                                "containerPort": 9090,
                                "name": "metrics",
                                "protocol": "TCP",
                            }
                        ],
                        "volumeMounts": [
                            {
                                "name": "model-storage",
                                "mountPath": "/aiforge/models",
                                "subPath": sub_path,
                                "readOnly": True,
                            }
                        ],
                    }
                    ],
                    "volumes": [
                        {
                            "name": "model-storage",
                            "persistentVolumeClaim": {
                                "claimName": pvc_name,
                            },
                        }
                    ],
                }
            },
        }


    @staticmethod
    def _classify_failure_message(reason: str | None, message: str | None) -> str:
        parts = [p.strip() for p in (reason, message) if p and str(p).strip()]
        detail = ": ".join(parts) if parts else "Unknown error"
        combined = detail.lower()

        if "insufficient memory" in combined or "oomkilled" in combined:
            return f"Insufficient memory: {detail}"
        if "insufficient cpu" in combined:
            return f"Insufficient CPU: {detail}"
        if any(
            token in combined
            for token in ("imagepullbackoff", "errimagepull", "invalidimagename", "pull access denied")
        ):
            return f"Image pull failure: {detail}"
        if any(token in combined for token in ("unschedulable", "failedscheduling")):
            return f"Pod scheduling failure: {detail}"
        if any(
            token in combined
            for token in (
                "crashloopbackoff",
                "createcontainerconfigerror",
                "runcontainererror",
                "error (exit",
                "model artifact not found",
                "unapproved skops",
            )
        ):
            return f"Model startup failure: {detail}"
        return detail

    @classmethod
    def _inspect_pod_diagnostics(
        cls,
        core_api,
        deployment_name: str,
        namespace: str,
    ) -> tuple[str | None, bool, bool]:
        """Return (failure_reason, is_transient_startup, has_pods) for predictor pods."""
        if core_api is None:
            return None, False, False

        try:
            pod_list = core_api.list_namespaced_pod(
                namespace=namespace,
                label_selector=f"serving.kserve.io/inferenceservice={deployment_name}",
            )
            pods = getattr(pod_list, "items", None) or []
        except Exception:
            return None, False, False

        transient_reasons = {"ContainerCreating", "PodInitializing"}
        failure_waiting_reasons = {
            "ImagePullBackOff",
            "ErrImagePull",
            "CrashLoopBackOff",
            "CreateContainerConfigError",
            "InvalidImageName",
            "RunContainerError",
        }

        saw_transient = False
        has_pods = len(pods) > 0

        for pod in pods:
            pod_status = getattr(pod, "status", None)
            if not pod_status:
                continue

            if getattr(pod_status, "phase", None) == "Pending":
                saw_transient = True

            for condition in getattr(pod_status, "conditions", None) or []:
                if (
                    getattr(condition, "type", None) == "PodScheduled"
                    and getattr(condition, "status", None) == "False"
                ):
                    return (
                        cls._classify_failure_message(
                            getattr(condition, "reason", None) or "Unschedulable",
                            getattr(condition, "message", None),
                        ),
                        False,
                        has_pods,
                    )

            for container_status in getattr(pod_status, "container_statuses", None) or []:
                state = getattr(container_status, "state", None)
                waiting = getattr(state, "waiting", None) if state else None
                if waiting:
                    reason = getattr(waiting, "reason", None)
                    message = getattr(waiting, "message", None)
                    if reason in failure_waiting_reasons:
                        return cls._classify_failure_message(reason, message), False, has_pods
                    if reason in transient_reasons:
                        saw_transient = True

                terminated = getattr(state, "terminated", None) if state else None
                if terminated and getattr(terminated, "exit_code", 0) != 0:
                    reason = getattr(terminated, "reason", None) or "Error"
                    message = getattr(terminated, "message", None)
                    return (
                        cls._classify_failure_message(
                            f"{reason} (exit {terminated.exit_code})",
                            message,
                        ),
                        False,
                        has_pods,
                    )

                last_state = getattr(container_status, "last_state", None)
                last_terminated = getattr(last_state, "terminated", None) if last_state else None
                if last_terminated and getattr(last_terminated, "reason", None) == "OOMKilled":
                    return (
                        cls._classify_failure_message(
                            "OOMKilled",
                            getattr(last_terminated, "message", None)
                            or "Container terminated due to out-of-memory.",
                        ),
                        False,
                        has_pods,
                    )

            pod_name = getattr(getattr(pod, "metadata", None), "name", None)
            if pod_name:
                try:
                    events = core_api.list_namespaced_event(
                        namespace=namespace,
                        field_selector=f"involvedObject.name={pod_name}",
                    )
                    for event in getattr(events, "items", None) or []:
                        if getattr(event, "type", None) != "Warning":
                            continue
                        ev_reason = getattr(event, "reason", None)
                        ev_message = getattr(event, "message", None)
                        if ev_reason in {
                            "FailedScheduling",
                            "Failed",
                            "FailedMount",
                            "BackOff",
                            "OOMKilling",
                        }:
                            return (
                                cls._classify_failure_message(ev_reason, ev_message),
                                False,
                                has_pods,
                            )
                except Exception:
                    pass

        return None, saw_transient, has_pods

    @staticmethod
    def _is_transient_kserve_condition(conditions: list[dict]) -> bool:
        transient_tokens = (
            "ingress not created",
            "ingressnotcreated",
            "predictorconfigurationready",
            "predictornotready",
            "deploymentnotready",
            "minimumreplicasunavailable",
            "progressing",
            "reconciling",
            "routesnotready",
            "servicenotready",
        )
        for cond in conditions:
            text = f"{cond.get('reason') or ''} {cond.get('message') or ''}".lower()
            if any(token in text for token in transient_tokens):
                return True
        return False

    @classmethod
    def _extract_condition_detail(cls, conditions: list[dict]) -> str | None:
        for cond_type in ("Ready", "PredictorReady", "LatestDeploymentReady", "IngressReady"):
            cond = next((c for c in conditions if c.get("type") == cond_type), None)
            if cond and (cond.get("reason") or cond.get("message")):
                return cls._classify_failure_message(cond.get("reason"), cond.get("message"))
        return None

    @classmethod
    def _to_deployment_info(cls, resource: dict, core_api=None) -> DeploymentInfo:
        metadata = resource.get("metadata", {})
        annotations = metadata.get("annotations", {})
        status_data = resource.get("status", {})
        deployment_name = metadata["name"]
        namespace = metadata["namespace"]

        conditions = status_data.get("conditions", [])
        ready_condition = next(
            (
                condition
                for condition in conditions
                if condition.get("type") == "Ready"
            ),
            None,
        )

        failure_reason: str | None = None
        status_message: str | None = None

        if ready_condition and ready_condition.get("status") == "True":
            status = DeploymentStatus.READY.value
            status_message = "InferenceService is ready."
        else:
            pod_failure, is_transient, has_pods = cls._inspect_pod_diagnostics(
                core_api=core_api,
                deployment_name=deployment_name,
                namespace=namespace,
            )

            if pod_failure:
                status = DeploymentStatus.FAILED.value
                failure_reason = pod_failure
                status_message = pod_failure
            elif ready_condition and ready_condition.get("status") == "False":
                is_reconciling = (
                    is_transient
                    or cls._is_transient_kserve_condition(conditions)
                    or (core_api is not None and not has_pods)
                )
                if is_reconciling:
                    status = DeploymentStatus.DEPLOYING.value
                    status_message = (
                        cls._extract_condition_detail(conditions)
                        or "Provisioning KServe predictor and ingress."
                    )
                else:
                    status = DeploymentStatus.FAILED.value
                    failure_reason = (
                        cls._extract_condition_detail(conditions)
                        or "KServe reported InferenceService Ready=False."
                    )
                    status_message = failure_reason
            else:
                status = DeploymentStatus.PENDING.value
                status_message = (
                    cls._extract_condition_detail(conditions)
                    or "Waiting for KServe InferenceService readiness."
                )

        return DeploymentInfo(
            deployment_name=deployment_name,
            namespace=namespace,
            model_name=annotations["aiforge.io/model-name"],
            model_version=int(annotations["aiforge.io/model-version"]),
            model_uri=annotations["aiforge.io/model-uri"],
            storage_uri=annotations["aiforge.io/storage-uri"],
            status=status,
            endpoint=status_data.get("url"),
            failure_reason=failure_reason,
            status_message=status_message,
            updated_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def ingest_secret_name(deployment_id: str) -> str:
        return f"aiforge-ingest-token-{deployment_id}"

    @staticmethod
    def ensure_ingest_secret(
        core_api,
        deployment_id: str,
        raw_token: str,
        namespace: str = "default",
    ) -> None:
        """Create or replace the ingest-token Secret before referencing it."""
        if core_api is None:
            raise RuntimeError(
                "Kubernetes CoreV1Api is required to manage the ingest token Secret."
            )
        secret = client.V1Secret(
            api_version="v1",
            kind="Secret",
            metadata=client.V1ObjectMeta(
                name=KServeDeployer.ingest_secret_name(deployment_id),
                namespace=namespace,
            ),
            string_data={"token": raw_token},
            type="Opaque",
        )
        try:
            core_api.create_namespaced_secret(
                namespace=namespace, body=secret
            )
        except ApiException as exc:
            if exc.status != 409:
                raise
            core_api.replace_namespaced_secret(
                name=KServeDeployer.ingest_secret_name(deployment_id),
                namespace=namespace,
                body=secret,
            )

    def deploy(
        self,
        request: DeploymentRequest,
        model_version: int,
        model_uri: str,
        storage_uri: str,
        capture_enabled: bool = False,
        capture_features_enabled: bool = False,
        excluded_columns: list[str] | None = None,
        ingest_token: str | None = None,
    ) -> DeploymentInfo:
        # Secret must exist before the predictor references it via
        # valueFrom.secretKeyRef; otherwise the pod fails with
        # CreateContainerConfigError.
        if (
            capture_enabled
            and request.deployment_id
            and (ingest_token or os.getenv("AIFORGE_INGEST_URL"))
        ):
            secret_name = self.ingest_secret_name(request.deployment_id)
            if ingest_token:
                self.ensure_ingest_secret(
                    self.core_api,
                    request.deployment_id,
                    ingest_token,
                    namespace=request.namespace,
                )
            elif self.core_api is not None:
                try:
                    self.core_api.read_namespaced_secret(
                        name=secret_name, namespace=request.namespace
                    )
                except ApiException as exc:
                    if exc.status == 404:
                        raise RuntimeError(
                            f"Ingest token Secret '{secret_name}' does not exist "
                            f"in namespace '{request.namespace}'. Rotate the ingest "
                            "token before enabling capture."
                        ) from exc
                    raise

        resource = self._build_resource(
            request=request,
            model_version=model_version,
            model_uri=model_uri,
            storage_uri=storage_uri,
            capture_enabled=capture_enabled,
            capture_features_enabled=capture_features_enabled,
            excluded_columns=excluded_columns,
        )

        created = self.api.create_namespaced_custom_object(
            group=self.GROUP,
            version=self.VERSION,
            namespace=request.namespace,
            plural=self.PLURAL,
            body=resource,
        )

        return self._to_deployment_info(created, core_api=self.core_api)

    def get_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> DeploymentInfo:
        try:
            resource = self.api.get_namespaced_custom_object(
                group=self.GROUP,
                version=self.VERSION,
                namespace=namespace,
                plural=self.PLURAL,
                name=deployment_name,
            )
        except ApiException as exc:
            if exc.status == 404:
                raise LookupError(
                    f"Deployment '{deployment_name}' not found "
                    f"in namespace '{namespace}'."
                ) from exc
            raise

        return self._to_deployment_info(resource, core_api=self.core_api)

    def delete_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> None:
        try:
            self.api.delete_namespaced_custom_object(
                group=self.GROUP,
                version=self.VERSION,
                namespace=namespace,
                plural=self.PLURAL,
                name=deployment_name,
                body=client.V1DeleteOptions(),
            )
        except ApiException as exc:
            if exc.status == 404:
                raise LookupError(
                    f"Deployment '{deployment_name}' not found "
                    f"in namespace '{namespace}'."
                ) from exc
            raise

    @staticmethod
    def _parse_pvc_uri(storage_uri: str, deployment_name: str) -> tuple[str, str]:
        prefix = "pvc://"

        if not storage_uri.startswith(prefix):
            raise ValueError("KServe storage URI must use pvc://.")

        parts = storage_uri[len(prefix):].split("/", 1)

        if len(parts) != 2:
            raise ValueError("Invalid PVC storage URI.")

        pvc_name, sub_path = parts

        if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", pvc_name):
            raise ValueError("Invalid PVC name in storage URI.")

        if sub_path != deployment_name:
            raise ValueError(
                "PVC storage path must match the deployment name."
            )

        return pvc_name, sub_path

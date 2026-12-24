
import base64
import io
import re
import tarfile
import time
import uuid
from pathlib import Path

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException
from kubernetes.stream import stream
from mlflow.tracking import MlflowClient

from serving.interfaces.artifact_stager import ArtifactStager


class KubernetesArtifactStager(ArtifactStager):
    """Stages MLflow model artifacts into a Kubernetes PVC."""

    def __init__(
        self,
        tracking_uri: str,
        pvc_name: str,
        namespace: str = "default",
        staging_image: str = "busybox:1.36",
        mount_path: str = "/mnt/models",
        timeout_seconds: int = 180,
    ):
        if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", pvc_name):
            raise ValueError("Invalid Kubernetes PVC name.")

        if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", namespace):
            raise ValueError("Invalid Kubernetes namespace.")

        self.tracking_uri = tracking_uri
        self.mlflow_client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
            )
        self.pvc_name = pvc_name
        self.namespace = namespace
        self.staging_image = staging_image
        self.mount_path = mount_path.rstrip("/")
        self.timeout_seconds = timeout_seconds

        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()

        # Keep separate API clients because stream() changes the
        # API client's request protocol for WebSocket communication.
        self.core_api = client.CoreV1Api()
        self.exec_api = client.CoreV1Api()

    def stage_model(
        self,
        model_uri: str,
        deployment_name: str,
        namespace: str,
    ) -> str:
        if not re.fullmatch(
            r"[a-z0-9]([-a-z0-9]*[a-z0-9])?",
            deployment_name,
        ):
            raise ValueError("Invalid Kubernetes deployment name.")

        if namespace != self.namespace:
            raise ValueError(
                "Deployment namespace must match the staging PVC namespace."
            )

        pod_name = (
            f"aiforge-stage-{deployment_name[:35]}-{uuid.uuid4().hex[:8]}"
        )

        with __import__("tempfile").TemporaryDirectory(
            prefix="aiforge-model-"
        ) as temporary_directory:
            model_ref = re.fullmatch(
                r"models:/([^/]+)/(\d+)",
                model_uri,
            )

            if not model_ref:
                raise ValueError(
                    "Expected an immutable MLflow model URI: "
                    "models:/<model_name>/<version>."
                )

            model_version = self.mlflow_client.get_model_version(
                name=model_ref.group(1),
                version=model_ref.group(2),
            )

            downloaded_path = Path(
                self.mlflow_client.download_artifacts(
                    run_id=model_version.run_id,
                    path="model",
                    dst_path=temporary_directory,
                )
            )

            if not downloaded_path.is_dir():
                raise ValueError(
                    "MLflow returned an invalid model directory."
                )

            model_file = downloaded_path / "model.skops"
            mlmodel_file = downloaded_path / "MLmodel"

            if not model_file.is_file() or not mlmodel_file.is_file():
                raise ValueError(
                    "Downloaded artifact must contain model.skops and MLmodel."
                )

            if model_file.stat().st_size == 0 or mlmodel_file.stat().st_size == 0:
                raise ValueError(
                    "Downloaded model.skops and MLmodel must be non-empty."
                )

            archive = io.BytesIO()

            with tarfile.open(fileobj=archive, mode="w:gz") as tar:
                for item in downloaded_path.iterdir():
                    tar.add(item, arcname=item.name)

            archive.seek(0)
            payload = base64.b64encode(archive.read()).decode("ascii")
        try:
            self._create_staging_pod(pod_name)
            self._wait_for_pod(pod_name)
            self._transfer_archive(pod_name, deployment_name, payload)

            return f"pvc://{self.pvc_name}/{deployment_name}"

        finally:
            try:
                self._delete_staging_pod(pod_name)
            except Exception:
                # Never mask the primary staging error during best-effort cleanup.
                pass

    def _create_staging_pod(self, pod_name: str) -> None:
        pod = client.V1Pod(
            metadata=client.V1ObjectMeta(
                name=pod_name,
                namespace=self.namespace,
                labels={"app": "aiforge-artifact-stager"},
            ),
            spec=client.V1PodSpec(
                restart_policy="Never",
                containers=[
                    client.V1Container(
                        name="stager",
                        image=self.staging_image,
                        image_pull_policy="IfNotPresent",
                        command=["sh", "-c", "sleep 3600"],
                        volume_mounts=[
                            client.V1VolumeMount(
                                name="model-storage",
                                mount_path=self.mount_path,
                            )
                        ],
                    )
                ],
                volumes=[
                    client.V1Volume(
                        name="model-storage",
                        persistent_volume_claim=client.V1PersistentVolumeClaimVolumeSource(
                            claim_name=self.pvc_name
                        ),
                    )
                ],
            ),
        )

        self.core_api.create_namespaced_pod(
            namespace=self.namespace,
            body=pod,
        )

    def _extract_pod_failure_reason(self, pod) -> str | None:
        """Inspect pod conditions and container statuses for actionable errors."""
        status = getattr(pod, "status", None)
        if not status:
            return None

        for condition in getattr(status, "conditions", None) or []:
            if (
                getattr(condition, "type", None) == "PodScheduled"
                and getattr(condition, "status", None) == "False"
            ):
                reason = getattr(condition, "reason", None) or "Unschedulable"
                message = getattr(condition, "message", None) or ""
                return f"{reason}: {message}".strip(": ")

        failure_waiting_reasons = {
            "ImagePullBackOff",
            "ErrImagePull",
            "CrashLoopBackOff",
            "CreateContainerConfigError",
            "InvalidImageName",
            "RunContainerError",
        }
        for container_status in getattr(status, "container_statuses", None) or []:
            state = getattr(container_status, "state", None)
            waiting = getattr(state, "waiting", None) if state else None
            if waiting and getattr(waiting, "reason", None) in failure_waiting_reasons:
                reason = waiting.reason
                message = getattr(waiting, "message", None) or ""
                return f"{reason}: {message}".strip(": ")

            terminated = getattr(state, "terminated", None) if state else None
            if terminated and getattr(terminated, "exit_code", 0) != 0:
                reason = getattr(terminated, "reason", None) or "Error"
                message = getattr(terminated, "message", None) or ""
                return f"{reason} (exit {terminated.exit_code}): {message}".strip(": ")

        return None

    def _get_pod_warning_events(self, pod_name: str) -> str | None:
        try:
            events = self.core_api.list_namespaced_event(
                namespace=self.namespace,
                field_selector=f"involvedObject.name={pod_name}",
            )
            warnings = [
                f"{getattr(ev, 'reason', 'Warning')}: {getattr(ev, 'message', '')}".strip(": ")
                for ev in (getattr(events, "items", None) or [])
                if getattr(ev, "type", None) == "Warning"
            ]
            if warnings:
                return "; ".join(warnings[-3:])
        except Exception:
            return None
        return None

    def _wait_for_pod(self, pod_name: str) -> None:
        deadline = time.monotonic() + self.timeout_seconds
        last_diagnostic: str | None = None

        while time.monotonic() < deadline:
            pod = self.core_api.read_namespaced_pod(
                name=pod_name,
                namespace=self.namespace,
            )

            if pod.status.phase == "Running":
                if any(
                    container.ready
                    for container in (pod.status.container_statuses or [])
                ):
                    return

            diagnostic = self._extract_pod_failure_reason(pod)
            if diagnostic:
                last_diagnostic = diagnostic
                if any(
                    token in diagnostic
                    for token in (
                        "ImagePullBackOff",
                        "ErrImagePull",
                        "CrashLoopBackOff",
                        "CreateContainerConfigError",
                        "InvalidImageName",
                    )
                ):
                    raise RuntimeError(
                        f"Artifact staging pod '{pod_name}' failed: {diagnostic}"
                    )

            if pod.status.phase in {"Failed", "Unknown"}:
                event_msg = self._get_pod_warning_events(pod_name)
                detail = diagnostic or event_msg or f"Pod entered {pod.status.phase}."
                raise RuntimeError(
                    f"Artifact staging pod '{pod_name}' failed: {detail}"
                )

            time.sleep(2)

        event_msg = self._get_pod_warning_events(pod_name)
        detail = last_diagnostic or event_msg
        if detail:
            raise TimeoutError(
                f"Staging pod '{pod_name}' did not become ready: {detail}"
            )

        raise TimeoutError(
            f"Staging pod '{pod_name}' did not become ready."
        )

    
    
    def _transfer_archive(
        self,
        pod_name: str,
        deployment_name: str,
        payload: str,
    ) -> None:
        if not payload:
            raise ValueError("Archive payload cannot be empty.")

        target_path = f"{self.mount_path}/{deployment_name}"
        staging_path = (
            f"{target_path}.tmp-{uuid.uuid4().hex[:8]}"
        )

        # Check whether the model is already staged.
        check_command = [
            "sh",
            "-c",
            f"if [ -d '{target_path}' ] "
            f"&& [ -s '{target_path}/model.skops' ] "
            f"&& [ -s '{target_path}/MLmodel' ]; then "
            "echo TARGET_ALREADY_STAGED; "
            f"elif [ -e '{target_path}' ]; then "
            "echo TARGET_INVALID; "
            "else echo TARGET_AVAILABLE; fi",
        ]

        check_output = stream(
            self.exec_api.connect_get_namespaced_pod_exec,
            name=pod_name,
            namespace=self.namespace,
            command=check_command,
            container="stager",
            stderr=True,
            stdin=False,
            stdout=True,
            tty=False,
        )

        if "TARGET_ALREADY_STAGED" in check_output:
            return

        if "TARGET_INVALID" in check_output:
            raise RuntimeError(
                f"Existing model artifacts for '{deployment_name}' "
                "are incomplete or invalid."
            )

        # Receive base64 archive, extract into a temporary directory,
        # validate the model, and atomically move it into place.
        extraction_script = (
            "set -eu; "
            f"target_path='{target_path}'; "
            f"staging_path='{staging_path}'; "
            'if [ -e "$target_path" ]; then '
            "echo TARGET_ALREADY_EXISTS >&2; exit 17; fi; "
            'mkdir -p "$staging_path"; '
            'trap \'rm -rf "$staging_path"\' EXIT; '
            'base64 -d | tar -xzf - -C "$staging_path"; '
            'test -s "$staging_path/model.skops"; '
            'test -s "$staging_path/MLmodel"; '
            'mv "$staging_path" "$target_path"; '
            "trap - EXIT; "
            "echo STAGING_OK"
        )

        command = ["sh", "-c", extraction_script]

        ws = stream(
            self.exec_api.connect_get_namespaced_pod_exec,
            name=pod_name,
            namespace=self.namespace,
            command=command,
            container="stager",
            stderr=True,
            stdin=True,
            stdout=True,
            tty=False,
            _preload_content=False,
        )

        stdout_parts = []
        stderr_parts = []
        transfer_deadline = time.monotonic() + self.timeout_seconds

        try:
            chunk_size = 64 * 1024

            for offset in range(0, len(payload), chunk_size):
                ws.write_stdin(payload[offset:offset + chunk_size])
                # Drain output between large chunks to avoid buffer backpressure.
                ws.update(timeout=0)
                if ws.peek_stdout():
                    stdout_parts.append(ws.read_stdout())
                if ws.peek_stderr():
                    stderr_parts.append(ws.read_stderr())

            # Important: send EOF on stdin (channel 0) so base64 and tar can finish.
            ws.close_channel(0)

            while ws.is_open():
                if time.monotonic() > transfer_deadline:
                    raise TimeoutError(
                        f"Timed out waiting for artifact extraction in pod '{pod_name}'."
                    )

                ws.update(timeout=1)

                if ws.peek_stdout():
                    stdout_parts.append(ws.read_stdout())

                if ws.peek_stderr():
                    stderr_parts.append(ws.read_stderr())

            if ws.peek_stdout():
                stdout_parts.append(ws.read_stdout())

            if ws.peek_stderr():
                stderr_parts.append(ws.read_stderr())

        finally:
            ws.close()

        stdout = "".join(stdout_parts)
        stderr = "".join(stderr_parts)

        if "TARGET_ALREADY_EXISTS" in stderr:
            raise FileExistsError(
                f"Model artifacts already staged for '{deployment_name}'."
            )

        if "STAGING_OK" not in stdout:
            raise RuntimeError(
                f"Model artifact transfer failed. "
                f"stdout={stdout!r}, stderr={stderr!r}"
            )



    def _delete_staging_pod(self, pod_name: str) -> None:
        try:
            self.core_api.delete_namespaced_pod(
                name=pod_name,
                namespace=self.namespace,
                grace_period_seconds=0,
            )
        except ApiException as exc:
            if exc.status != 404:
                raise

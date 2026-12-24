
import os
import re
import tempfile
from pathlib import Path

from mlflow.artifacts import download_artifacts

from serving.interfaces.artifact_stager import ArtifactStager


class MLflowArtifactStager(ArtifactStager):
    """Downloads MLflow artifacts into a shared Kubernetes PVC mount."""

    def __init__(
        self,
        tracking_uri: str,
        mount_path: str,
        pvc_name: str,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.mount_path = Path(mount_path).resolve()
        self.pvc_name = pvc_name

        if not re.fullmatch(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?", pvc_name):
            raise ValueError("Invalid Kubernetes PVC name.")

        self.mount_path.mkdir(parents=True, exist_ok=True)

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

        target_path = (self.mount_path / deployment_name).resolve()

        if target_path.parent != self.mount_path:
            raise ValueError("Invalid deployment storage path.")

        if target_path.exists():
            raise FileExistsError(
                f"Model artifacts already staged for '{deployment_name}'."
            )

        with tempfile.TemporaryDirectory(
            prefix=f".{deployment_name}-",
            dir=self.mount_path,
        ) as temporary_directory:
            download_path = Path(temporary_directory) / "download"

            downloaded_path = Path(
                download_artifacts(
                    artifact_uri=model_uri,
                    dst_path=str(download_path),
                    tracking_uri=self.tracking_uri,
                )
            )

            if not downloaded_path.exists() or not downloaded_path.is_dir():
                raise ValueError(
                    "MLflow did not return a valid model artifact directory."
                )

            os.replace(downloaded_path, target_path)

        return f"pvc://{self.pvc_name}/{deployment_name}"

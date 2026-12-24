
from pathlib import Path

import pytest

from serving.adapters.mlflow.mlflow_artifact_stager import MLflowArtifactStager


@pytest.fixture
def stager(tmp_path):
    return MLflowArtifactStager(
        tracking_uri="sqlite:///test.db",
        mount_path=str(tmp_path / "models"),
        pvc_name="aiforge-model-storage",
    )


def test_stage_model(stager, tmp_path, monkeypatch):
    def fake_download_artifacts(
        artifact_uri,
        dst_path,
        tracking_uri,
    ):
        download_dir = Path(dst_path)
        download_dir.mkdir(parents=True)
        (download_dir / "MLmodel").write_text("test model")
        (download_dir / "model.skops").write_bytes(b"test")
        return str(download_dir)

    monkeypatch.setattr(
        "serving.adapters.mlflow.mlflow_artifact_stager.download_artifacts",
        fake_download_artifacts,
    )

    storage_uri = stager.stage_model(
        model_uri="runs:/test-run/model",
        deployment_name="test-deployment",
        namespace="default",
    )

    assert storage_uri == (
        "pvc://aiforge-model-storage/test-deployment"
    )

    staged_path = tmp_path / "models" / "test-deployment"

    assert (staged_path / "MLmodel").exists()
    assert (staged_path / "model.skops").exists()


def test_reject_existing_staging_directory(stager, tmp_path):
    existing = tmp_path / "models" / "test-deployment"
    existing.mkdir(parents=True)

    with pytest.raises(FileExistsError):
        stager.stage_model(
            model_uri="runs:/test-run/model",
            deployment_name="test-deployment",
            namespace="default",
        )


def test_reject_invalid_deployment_name(stager):
    with pytest.raises(ValueError, match="Invalid Kubernetes deployment name"):
        stager.stage_model(
            model_uri="runs:/test-run/model",
            deployment_name="../outside",
            namespace="default",
        )


def test_reject_invalid_pvc_name(tmp_path):
    with pytest.raises(ValueError, match="Invalid Kubernetes PVC name"):
        MLflowArtifactStager(
            tracking_uri="sqlite:///test.db",
            mount_path=str(tmp_path),
            pvc_name="Invalid_PVC",
        )

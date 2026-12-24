
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from serving.adapters.kubernetes.kubernetes_artifact_stager import (
    KubernetesArtifactStager,
)


MODULE = "serving.adapters.kubernetes.kubernetes_artifact_stager"

MODEL_URI = "models:/test-model/2"


@pytest.fixture
def stager():
    with (
        patch(f"{MODULE}.config.load_incluster_config"),
        patch(f"{MODULE}.client.CoreV1Api") as api_factory,
        patch(f"{MODULE}.MlflowClient") as mlflow_factory,
    ):
        api_factory.side_effect = [MagicMock(), MagicMock()]

        instance = KubernetesArtifactStager(
            tracking_uri="sqlite:///test.db",
            pvc_name="aiforge-model-artifacts",
            namespace="default",
        )

        instance.mlflow_client = mlflow_factory.return_value
        yield instance


def create_fake_model(*, dst_path, **kwargs):
    model_dir = Path(dst_path) / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.skops").write_bytes(b"fake-model")
    (model_dir / "MLmodel").write_text("fake-model-metadata")
    return str(model_dir)


def configure_fake_download(stager):
    stager.mlflow_client.get_model_version.return_value = MagicMock(
        run_id="test-run"
    )
    stager.mlflow_client.download_artifacts.side_effect = create_fake_model


def test_stage_model_returns_pvc_uri(stager):
    configure_fake_download(stager)

    with (
        patch.object(stager, "_create_staging_pod") as create_pod,
        patch.object(stager, "_wait_for_pod") as wait_pod,
        patch.object(stager, "_transfer_archive") as transfer,
        patch.object(stager, "_delete_staging_pod") as delete_pod,
    ):
        result = stager.stage_model(
            model_uri=MODEL_URI,
            deployment_name="test-model",
            namespace="default",
        )

    assert result == "pvc://aiforge-model-artifacts/test-model"

    stager.mlflow_client.get_model_version.assert_called_once_with(
        name="test-model",
        version="2",
    )
    stager.mlflow_client.download_artifacts.assert_called_once()

    create_pod.assert_called_once()
    wait_pod.assert_called_once()
    transfer.assert_called_once()
    delete_pod.assert_called_once()


def test_stage_model_deletes_pod_when_transfer_fails(stager):
    configure_fake_download(stager)

    with (
        patch.object(stager, "_create_staging_pod"),
        patch.object(stager, "_wait_for_pod"),
        patch.object(
            stager,
            "_transfer_archive",
            side_effect=RuntimeError("Transfer failed"),
        ),
        patch.object(stager, "_delete_staging_pod") as delete_pod,
    ):
        with pytest.raises(RuntimeError, match="Transfer failed"):
            stager.stage_model(
                model_uri=MODEL_URI,
                deployment_name="test-model",
                namespace="default",
            )

    delete_pod.assert_called_once()


def test_stage_model_rejects_invalid_deployment_name(stager):
    with pytest.raises(ValueError, match="deployment name"):
        stager.stage_model(
            model_uri=MODEL_URI,
            deployment_name="../invalid",
            namespace="default",
        )


def test_stage_model_rejects_different_namespace(stager):
    with pytest.raises(ValueError, match="namespace"):
        stager.stage_model(
            model_uri=MODEL_URI,
            deployment_name="test-model",
            namespace="other",
        )


def test_stage_model_rejects_non_versioned_model_uri(stager):
    with pytest.raises(ValueError, match="immutable MLflow model URI"):
        stager.stage_model(
            model_uri="runs:/test-run/model",
            deployment_name="test-model",
            namespace="default",
        )


def test_constructor_rejects_invalid_pvc_name():
    with pytest.raises(ValueError, match="PVC name"):
        KubernetesArtifactStager(
            tracking_uri="sqlite:///test.db",
            pvc_name="../invalid",
        )


def test_constructor_rejects_invalid_namespace():
    with pytest.raises(ValueError, match="namespace"):
        KubernetesArtifactStager(
            tracking_uri="sqlite:///test.db",
            pvc_name="valid-pvc",
            namespace="../invalid",
        )


def test_transfer_reuses_existing_target(stager):
    with patch(
        f"{MODULE}.stream",
        return_value="TARGET_ALREADY_STAGED",
    ) as mock_stream:
        result = stager._transfer_archive(
            pod_name="test-staging-pod",
            deployment_name="existing-model",
            payload="test-payload",
        )

    assert result is None
    mock_stream.assert_called_once()


def test_stage_model_rejects_empty_model_file(stager, tmp_path):
    def create_empty_model(*, dst_path, **kwargs):
        model_dir = Path(dst_path) / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "model.skops").write_bytes(b"")
        (model_dir / "MLmodel").write_text("fake-model-metadata")
        return str(model_dir)

    stager.mlflow_client.get_model_version.return_value = MagicMock(
        run_id="test-run"
    )
    stager.mlflow_client.download_artifacts.side_effect = create_empty_model

    with pytest.raises(ValueError, match="non-empty"):
        stager.stage_model(
            model_uri=MODEL_URI,
            deployment_name="test-model",
            namespace="default",
        )


def test_transfer_archive_writes_chunks_closes_stdin_and_closes_ws(stager):
    ws = MagicMock()
    ws.is_open.side_effect = [True, False]
    ws.peek_stdout.side_effect = [False, False, True, False]
    ws.read_stdout.return_value = "STAGING_OK\n"
    ws.peek_stderr.return_value = False

    payload = "A" * (70 * 1024)

    with patch(
        f"{MODULE}.stream",
        side_effect=["TARGET_AVAILABLE", ws],
    ):
        stager._transfer_archive(
            pod_name="test-staging-pod",
            deployment_name="new-model",
            payload=payload,
        )

    assert ws.write_stdin.call_count == 2
    ws.close_channel.assert_called_once_with(0)
    ws.close.assert_called_once()


def test_transfer_archive_always_closes_ws_on_failure(stager):
    ws = MagicMock()
    ws.is_open.return_value = False
    ws.peek_stdout.return_value = False
    ws.peek_stderr.side_effect = [True, False]
    ws.read_stderr.return_value = "tar: invalid gzip magic"

    with patch(
        f"{MODULE}.stream",
        side_effect=["TARGET_AVAILABLE", ws],
    ):
        with pytest.raises(RuntimeError, match="Model artifact transfer failed"):
            stager._transfer_archive(
                pod_name="test-staging-pod",
                deployment_name="broken-model",
                payload="ZmFrZQ==",
            )

    ws.close_channel.assert_called_once_with(0)
    ws.close.assert_called_once()


def test_wait_for_pod_reports_image_pull_failure(stager):
    waiting = MagicMock(reason="ImagePullBackOff", message="Back-off pulling image")
    container_status = MagicMock(
        ready=False,
        state=MagicMock(waiting=waiting, terminated=None),
    )
    pod = MagicMock(
        status=MagicMock(
            phase="Pending",
            conditions=[],
            container_statuses=[container_status],
        )
    )
    stager.core_api.read_namespaced_pod.return_value = pod

    with pytest.raises(RuntimeError, match="ImagePullBackOff"):
        stager._wait_for_pod("test-pod")


def test_wait_for_pod_timeout_includes_unschedulable_reason(stager):
    stager.timeout_seconds = 0
    condition = MagicMock(
        type="PodScheduled",
        status="False",
        reason="Unschedulable",
        message="0/1 nodes are available: 1 Insufficient memory.",
    )
    pod = MagicMock(
        status=MagicMock(
            phase="Pending",
            conditions=[condition],
            container_statuses=[],
        )
    )
    stager.core_api.read_namespaced_pod.return_value = pod
    stager.timeout_seconds = 1

    with patch(f"{MODULE}.time.sleep"):
        with pytest.raises(TimeoutError, match="Insufficient memory"):
            stager._wait_for_pod("test-pod")

import os
from unittest.mock import Mock

import pytest
from kubernetes.client.exceptions import ApiException

from serving.adapters.kserve import KServeDeployer
from serving.models import DeploymentRequest


@pytest.fixture
def setup_deployer():
    api = Mock()
    deployer = KServeDeployer(
        runtime_image="aiforge/skops-runtime:dev",
        custom_objects_api=api,
    )
    return deployer, api


@pytest.fixture
def deployment_request():
    return DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
    )


def make_resource():
    return {
        "metadata": {
            "name": "aiforge-test-model",
            "namespace": "default",
            "annotations": {
                "aiforge.io/model-name": "aiforge-test-model",
                "aiforge.io/model-version": "2",
                "aiforge.io/model-uri": "models:/aiforge-test-model/2",
                "aiforge.io/storage-uri": (
                    "pvc://aiforge-model-storage/aiforge-test-model"
                ),
            },
        },
        "status": {
            "conditions": [{"type": "Ready", "status": "True"}],
            "url": "http://aiforge-test-model.default.example.com",
        },
    }


def test_deploy_creates_inferenceservice(setup_deployer, deployment_request):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    result = deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    assert result.deployment_name == "aiforge-test-model"
    assert result.model_version == 2
    assert result.status == "READY"

    api.create_namespaced_custom_object.assert_called_once()
    body = api.create_namespaced_custom_object.call_args.kwargs["body"]

    assert body["kind"] == "InferenceService"
    assert body["spec"]["predictor"]["containers"][0]["image"] == (
        "aiforge/skops-runtime:dev"
    )


def test_get_deployment(setup_deployer):
    deployer, api = setup_deployer
    api.get_namespaced_custom_object.return_value = make_resource()

    result = deployer.get_deployment("aiforge-test-model", "default")

    assert result.status == "READY"
    assert result.model_version == 2


def test_get_missing_deployment_raises_lookup_error(setup_deployer):
    deployer, api = setup_deployer
    api.get_namespaced_custom_object.side_effect = ApiException(
        status=404, reason="Not Found"
    )

    with pytest.raises(LookupError, match="not found"):
        deployer.get_deployment("missing-model", "default")


def test_delete_deployment(setup_deployer):
    deployer, api = setup_deployer

    deployer.delete_deployment("aiforge-test-model", "default")

    api.delete_namespaced_custom_object.assert_called_once()


def test_delete_missing_deployment_raises_lookup_error(setup_deployer):
    deployer, api = setup_deployer
    api.delete_namespaced_custom_object.side_effect = ApiException(
        status=404, reason="Not Found"
    )

    with pytest.raises(LookupError, match="not found"):
        deployer.delete_deployment("missing-model", "default")


def test_pending_deployment_status(setup_deployer):
    deployer, _ = setup_deployer
    resource = make_resource()
    resource["status"]["conditions"][0]["status"] = "Unknown"

    result = deployer._to_deployment_info(resource)

    assert result.status == "PENDING"


def test_insufficient_memory_pod_diagnostic():
    api = Mock()
    core_api = Mock()
    pod = Mock()
    pod.metadata.name = "aiforge-test-model-predictor-123"
    pod.status.conditions = [
        Mock(
            type="PodScheduled",
            status="False",
            reason="Unschedulable",
            message="0/1 nodes are available: 1 Insufficient memory.",
        )
    ]
    pod.status.container_statuses = []
    core_api.list_namespaced_pod.return_value = Mock(items=[pod])

    deployer = KServeDeployer(
        runtime_image="aiforge/skops-runtime:dev",
        custom_objects_api=api,
        core_v1_api=core_api,
    )
    resource = make_resource()
    resource["status"]["conditions"][0]["status"] = "Unknown"
    api.get_namespaced_custom_object.return_value = resource

    result = deployer.get_deployment("aiforge-test-model", "default")

    assert result.status == "FAILED"
    assert "Insufficient memory" in result.failure_reason


def test_image_pull_failure_pod_diagnostic():
    api = Mock()
    core_api = Mock()
    waiting = Mock(reason="ImagePullBackOff", message="Back-off pulling image")
    container_status = Mock(
        state=Mock(waiting=waiting, terminated=None),
        last_state=Mock(terminated=None),
    )
    pod = Mock()
    pod.metadata.name = "aiforge-test-model-predictor-123"
    pod.status.conditions = []
    pod.status.container_statuses = [container_status]
    core_api.list_namespaced_pod.return_value = Mock(items=[pod])

    deployer = KServeDeployer(
        runtime_image="aiforge/skops-runtime:dev",
        custom_objects_api=api,
        core_v1_api=core_api,
    )
    resource = make_resource()
    resource["status"]["conditions"][0]["status"] = "False"
    api.get_namespaced_custom_object.return_value = resource

    result = deployer.get_deployment("aiforge-test-model", "default")

    assert result.status == "FAILED"
    assert "Image pull failure" in result.failure_reason


def test_transient_container_creating_maps_to_deploying():
    api = Mock()
    core_api = Mock()
    waiting = Mock(reason="ContainerCreating", message="")
    container_status = Mock(
        state=Mock(waiting=waiting, terminated=None),
        last_state=Mock(terminated=None),
    )
    pod = Mock()
    pod.metadata.name = "aiforge-test-model-predictor-123"
    pod.status.conditions = []
    pod.status.container_statuses = [container_status]
    core_api.list_namespaced_pod.return_value = Mock(items=[pod])
    core_api.list_namespaced_event.return_value = Mock(items=[])

    deployer = KServeDeployer(
        runtime_image="aiforge/skops-runtime:dev",
        custom_objects_api=api,
        core_v1_api=core_api,
    )
    resource = make_resource()
    resource["status"]["conditions"][0]["status"] = "False"
    resource["status"]["conditions"][0]["reason"] = "PredictorConfigurationReady"
    api.get_namespaced_custom_object.return_value = resource

    result = deployer.get_deployment("aiforge-test-model", "default")

    assert result.status == "DEPLOYING"


def test_predictor_pod_has_prometheus_scrape_annotations(setup_deployer, deployment_request):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    annotations = body["spec"]["predictor"]["annotations"]

    assert annotations["prometheus.io/scrape"] == "true"
    assert annotations["prometheus.io/path"] == "/metrics"
    assert annotations["prometheus.io/port"] == "9090"


def test_predictor_pod_has_aiforge_labels(setup_deployer, deployment_request):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    labels = body["spec"]["predictor"]["labels"]

    assert labels["aiforge.io/managed"] == "true"


def test_predictor_pod_deployment_id_label_when_provided(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    labels = body["spec"]["predictor"]["labels"]

    assert labels["aiforge.io/deployment-id"] == "dep-123"
    assert body["metadata"]["labels"]["aiforge.io/deployment-id"] == "dep-123"


def test_predictor_pod_deployment_id_label_absent_when_not_provided(
    setup_deployer, deployment_request
):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    labels = body["spec"]["predictor"]["labels"]

    assert "aiforge.io/deployment-id" not in labels


def test_predictor_container_exposes_port_9090(setup_deployer, deployment_request):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    ports = body["spec"]["predictor"]["containers"][0]["ports"]

    port_numbers = {p["containerPort"] for p in ports}
    assert 9090 in port_numbers
    assert 8080 in port_numbers


def test_predictor_container_has_deployment_id_env(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    env = {
        e["name"]: e["value"]
        for e in body["spec"]["predictor"]["containers"][0]["env"]
    }

    assert env["AIFORGE_DEPLOYMENT_ID"] == "dep-123"


def test_predictor_container_has_model_version_env(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    env = {
        e["name"]: e["value"]
        for e in body["spec"]["predictor"]["containers"][0]["env"]
    }

    assert env["AIFORGE_MODEL_VERSION"] == "2"


def test_predictor_capture_enabled_false_by_default(setup_deployer, deployment_request):
    """Capture is opt-in: disabled unless explicitly enabled."""
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    deployer.deploy(
        request=deployment_request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    env = {
        e["name"]: e["value"]
        for e in body["spec"]["predictor"]["containers"][0]["env"]
    }

    assert env["AIFORGE_CAPTURE_ENABLED"] == "false"


def test_predictor_capture_enabled_true_when_requested(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
        capture_enabled=True,
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    env = {
        e["name"]: e["value"]
        for e in body["spec"]["predictor"]["containers"][0]["env"]
    }

    assert env["AIFORGE_CAPTURE_ENABLED"] == "true"


def test_predictor_ingest_token_from_secret(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
        capture_enabled=True,
    )

    body = api.create_namespaced_custom_object.call_args.kwargs["body"]
    env = body["spec"]["predictor"]["containers"][0]["env"]

    ingest_token_env = next(
        (e for e in env if e["name"] == "AIFORGE_INGEST_TOKEN"), None
    )
    assert ingest_token_env is not None
    assert ingest_token_env["valueFrom"]["secretKeyRef"]["name"] == (
        "aiforge-ingest-token-dep-123"
    )
    assert ingest_token_env["valueFrom"]["secretKeyRef"]["key"] == "token"
    ingest_url_env = next(
        (e for e in env if e["name"] == "AIFORGE_INGEST_URL"), None
    )
    assert ingest_url_env is not None
    assert ingest_url_env["value"] == "http://127.0.0.1:8000/api/monitoring/ingest"


def test_predictor_excluded_columns_from_config(setup_deployer):
    deployer, api = setup_deployer
    api.create_namespaced_custom_object.return_value = make_resource()

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
        capture_enabled=True,
        capture_features_enabled=True,
        excluded_columns=["email", "phone"],
    )

    env = {
        e["name"]: e.get("value")
        for e in api.create_namespaced_custom_object.call_args.kwargs["body"][
            "spec"
        ]["predictor"]["containers"][0]["env"]
    }
    assert env["AIFORGE_CAPTURE_ENABLED"] == "true"
    assert env["AIFORGE_CAPTURE_FEATURES_ENABLED"] == "true"
    assert env["AIFORGE_EXCLUDED_COLUMNS"] == '["email", "phone"]'


def test_ingest_secret_created_before_inferenceservice(setup_deployer):
    deployer, api = setup_deployer
    core_api = Mock()
    deployer.core_api = core_api
    api.create_namespaced_custom_object.return_value = make_resource()

    parent = Mock()
    parent.attach_mock(core_api.create_namespaced_secret, "create_secret")
    parent.attach_mock(api.create_namespaced_custom_object, "create_isvc")

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    deployer.deploy(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
        capture_enabled=True,
        ingest_token="raw-token",
    )

    assert [call[0] for call in parent.mock_calls] == [
        "create_secret",
        "create_isvc",
    ]
    secret = core_api.create_namespaced_secret.call_args.kwargs["body"]
    assert secret.metadata.name == "aiforge-ingest-token-dep-123"
    assert secret.string_data == {"token": "raw-token"}


def test_capture_enabled_requires_existing_ingest_secret(setup_deployer):
    deployer, api = setup_deployer
    core_api = Mock()
    core_api.read_namespaced_secret.side_effect = ApiException(status=404)
    deployer.core_api = core_api

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=2,
        deployment_name="aiforge-test-model",
        namespace="default",
        deployment_id="dep-123",
    )
    with pytest.raises(RuntimeError, match="aiforge-ingest-token-dep-123"):
        deployer.deploy(
            request=request,
            model_version=2,
            model_uri="models:/aiforge-test-model/2",
            storage_uri="pvc://aiforge-model-storage/aiforge-test-model",
            capture_enabled=True,
        )
    api.create_namespaced_custom_object.assert_not_called()


def test_transient_ingress_not_created_maps_to_deploying():
    api = Mock()
    core_api = Mock()
    core_api.list_namespaced_pod.return_value = Mock(items=[])

    deployer = KServeDeployer(
        runtime_image="aiforge/skops-runtime:dev",
        custom_objects_api=api,
        core_v1_api=core_api,
    )
    resource = make_resource()
    resource["status"]["conditions"][0]["status"] = "False"
    resource["status"]["conditions"][0]["reason"] = "Predictor ingress not created"
    resource["status"]["conditions"][0]["message"] = None
    api.get_namespaced_custom_object.return_value = resource

    result = deployer.get_deployment("aiforge-test-model", "default")

    assert result.status == "DEPLOYING"
    assert "None" not in result.status_message

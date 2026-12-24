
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

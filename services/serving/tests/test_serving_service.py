
from unittest.mock import MagicMock

import pytest

from registry.models import ModelVersion
from serving.models import DeploymentInfo, DeploymentRequest
from serving.serving_service import ServingService


@pytest.fixture
def components():
    resolver = MagicMock()
    stager = MagicMock()
    deployer = MagicMock()

    model_version = ModelVersion(
        name="aiforge-test-model",
        version=2,
        status="READY",
        source_run_id="test-run",
        source_experiment_id="1",
        source="runs:/test-run/model",
        model_uri="models:/aiforge-test-model/2",
        aliases=["champion"],
    )

    resolver.resolve.return_value = model_version

    stager.stage_model.return_value = (
        "pvc://aiforge-model-artifacts/test-deployment"
    )

    deployer.deploy.return_value = DeploymentInfo(
        deployment_name="test-deployment",
        namespace="default",
        model_name="aiforge-test-model",
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-artifacts/test-deployment",
        status="PENDING",
    )

    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
    )

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        alias="champion",
        deployment_name="test-deployment",
    )

    return service, resolver, stager, deployer, request


def test_deploy_resolves_stages_and_deploys(components):
    service, resolver, stager, deployer, request = components

    result = service.deploy(request)

    resolver.resolve.assert_called_once_with(request)

    stager.stage_model.assert_called_once_with(
        model_uri="models:/aiforge-test-model/2",
        deployment_name="test-deployment",
        namespace="default",
    )

    deployer.deploy.assert_called_once_with(
        request=request,
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-artifacts/test-deployment",
    )

    assert result.status == "PENDING"
    assert result.model_version == 2


def test_deploy_stops_if_registry_resolution_fails(components):
    service, resolver, stager, deployer, request = components

    resolver.resolve.side_effect = LookupError("Model not found")

    with pytest.raises(LookupError, match="Model not found"):
        service.deploy(request)

    stager.stage_model.assert_not_called()
    deployer.deploy.assert_not_called()


def test_deploy_stops_if_staging_fails(components):
    service, resolver, stager, deployer, request = components

    stager.stage_model.side_effect = RuntimeError("Staging failed")

    with pytest.raises(RuntimeError, match="Staging failed"):
        service.deploy(request)

    deployer.deploy.assert_not_called()


def test_deploy_rejects_missing_model_uri(components):
    service, resolver, stager, deployer, request = components

    resolver.resolve.return_value.model_uri = None

    with pytest.raises(ValueError, match="model URI"):
        service.deploy(request)

    stager.stage_model.assert_not_called()
    deployer.deploy.assert_not_called()




def test_get_deployment_delegates(components):
    service, _, _, deployer, _ = components

    expected = DeploymentInfo(
        deployment_name="test-deployment",
        namespace="default",
        model_name="aiforge-test-model",
        model_version=2,
        model_uri="models:/aiforge-test-model/2",
        storage_uri="pvc://aiforge-model-artifacts/test-deployment",
        status="READY",
    )
    deployer.get_deployment.return_value = expected

    result = service.get_deployment("test-deployment", "default")

    deployer.get_deployment.assert_called_once_with(
        deployment_name="test-deployment",
        namespace="default",
    )
    assert result == expected



def test_delete_deployment_delegates(components):
    service, _, _, deployer, _ = components

    service.delete_deployment("test-deployment", "default")

    deployer.delete_deployment.assert_called_once_with(
        deployment_name="test-deployment",
        namespace="default",
    )


def test_start_deployment_tracks_async_to_ready(components):
    import time
    from serving.serving_service import DeploymentTracker

    _, resolver, stager, deployer, request = components
    tracker = DeploymentTracker()

    from serving.serving_service import ServingService

    call_count = 0
    def mock_get_deployment(deployment_name, namespace):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise LookupError("not created yet")
        return DeploymentInfo(
            deployment_name="test-deployment",
            namespace="default",
            model_name="aiforge-test-model",
            model_version=2,
            model_uri="models:/aiforge-test-model/2",
            storage_uri="pvc://aiforge-model-artifacts/test-deployment",
            status="READY",
            endpoint="http://test-deployment.default.example.com",
        )
    deployer.get_deployment.side_effect = mock_get_deployment

    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
        deployment_tracker=tracker,
        readiness_timeout_seconds=10,
        poll_interval_seconds=0.01,
    )

    initial = service.start_deployment(request)
    assert initial.status == "PENDING"
    assert initial.deployment_id is not None

    # Deduplicate same active request
    duplicate = service.start_deployment(request)
    assert duplicate.deployment_id == initial.deployment_id

    for _ in range(50):
        current = service.get_deployment("test-deployment", "default")
        if current.status == "READY":
            break
        time.sleep(0.02)

    assert current.status == "READY"
    assert current.endpoint == "http://test-deployment.default.example.com"


def test_start_deployment_records_staging_failure_and_allows_delete(components):
    import time
    from serving.serving_service import DeploymentTracker, ServingService

    _, resolver, stager, deployer, request = components
    tracker = DeploymentTracker()
    deployer.get_deployment.side_effect = LookupError("not found")
    stager.stage_model.side_effect = RuntimeError("Insufficient memory on staging node")

    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
        deployment_tracker=tracker,
        poll_interval_seconds=0.01,
    )

    initial = service.start_deployment(request)
    assert initial.status == "PENDING"

    for _ in range(50):
        current = service.get_deployment("test-deployment", "default")
        if current.status == "FAILED":
            break
        time.sleep(0.02)

    assert current.status == "FAILED"
    assert "Insufficient memory" in current.failure_reason

    # Deleting a staging-failed deployment cleans tracker even when KServe returns 404
    deployer.delete_deployment.side_effect = LookupError("not in kserve")
    service.delete_deployment("test-deployment", "default")
    with pytest.raises(LookupError):
        service.get_deployment("test-deployment", "default")


def test_start_deployment_records_timeout(components):
    import time
    from serving.serving_service import DeploymentTracker, ServingService

    _, resolver, stager, deployer, request = components
    tracker = DeploymentTracker()
    deployer.get_deployment.side_effect = [
        LookupError("not found"),
        DeploymentInfo(
            deployment_name="test-deployment",
            namespace="default",
            model_name="aiforge-test-model",
            model_version=2,
            model_uri="models:/aiforge-test-model/2",
            storage_uri="pvc://aiforge-model-artifacts/test-deployment",
            status="PENDING",
        ),
    ]

    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
        deployment_tracker=tracker,
        readiness_timeout_seconds=0,
        poll_interval_seconds=0.01,
    )

    service.start_deployment(request)

    for _ in range(50):
        current = service.get_deployment("test-deployment", "default")
        if current.status == "TIMEOUT":
            break
        time.sleep(0.02)

    assert current.status == "TIMEOUT"
    assert "timed out" in current.failure_reason.lower()

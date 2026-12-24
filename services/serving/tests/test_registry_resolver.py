from unittest.mock import Mock

from registry.models import ModelVersion
from serving.models import DeploymentRequest
from serving.registry_resolver import RegistryResolver


def make_version(version: int) -> ModelVersion:
    return ModelVersion(
        name="aiforge-test-model",
        version=version,
        status="READY",
        source_run_id="test-run",
        source_experiment_id="1",
        source="runs:/test-run/model",
        model_uri=f"models:/aiforge-test-model/{version}",
        aliases=["champion"] if version == 2 else [],
    )


def test_resolve_specific_version():
    registry = Mock()
    registry.get_model_version.return_value = make_version(1)

    resolver = RegistryResolver(registry)

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        version=1,
        deployment_name="test-deployment",
    )

    result = resolver.resolve(request)

    assert result.version == 1
    registry.get_model_version.assert_called_once_with(
        model_name="aiforge-test-model",
        version=1,
    )


def test_resolve_alias():
    registry = Mock()
    registry.get_model_version_by_alias.return_value = make_version(2)

    resolver = RegistryResolver(registry)

    request = DeploymentRequest(
        model_name="aiforge-test-model",
        alias="champion",
        deployment_name="test-deployment",
    )

    result = resolver.resolve(request)

    assert result.version == 2
    registry.get_model_version_by_alias.assert_called_once_with(
        model_name="aiforge-test-model",
        alias="champion",
    )
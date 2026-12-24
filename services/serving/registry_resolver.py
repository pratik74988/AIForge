from registry.registry_service import RegistryService
from registry.models import ModelVersion
from serving.models import DeploymentRequest


class RegistryResolver:
    """Resolves a deployment request to an immutable model version."""

    def __init__(self, registry: RegistryService) -> None:
        self.registry = registry

    def resolve(self, request: DeploymentRequest) -> ModelVersion:
        if request.version is not None:
            return self.registry.get_model_version(
                model_name=request.model_name,
                version=request.version,
            )

        return self.registry.get_model_version_by_alias(
            model_name=request.model_name,
            alias=request.alias,
        )
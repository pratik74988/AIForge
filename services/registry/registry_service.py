
from registry.interfaces import ModelRegistry
from registry.models import ModelVersion, RegisteredModel


class RegistryService:
    """Coordinate model registration and version management."""

    def __init__(self, backend: ModelRegistry) -> None:
        self.backend = backend

    def register_model(
        self,
        run_id: str,
        model_name: str,
        description: str | None = None,
    ) -> ModelVersion:
        return self.backend.register_model(
            run_id=run_id,
            model_name=model_name,
            description=description,
        )

    def get_model(self, model_name: str) -> RegisteredModel:
        return self.backend.get_model(model_name)

    def get_model_version(
        self,
        model_name: str,
        version: int,
    ) -> ModelVersion:
        return self.backend.get_model_version(
            model_name=model_name,
            version=version,
        )

    def list_models(self) -> list[RegisteredModel]:
        return self.backend.list_models()

    def set_alias(
        self,
        model_name: str,
        version: int,
        alias: str,
    ) -> None:
        self.backend.set_alias(
            model_name=model_name,
            version=version,
            alias=alias,
        )

    def delete_alias(
        self,
        model_name: str,
        alias: str,
    ) -> None:
        self.backend.delete_alias(
            model_name=model_name,
            alias=alias,
        )

    def get_model_version_by_alias(
        self,
        model_name: str,
        alias: str,
    ) -> ModelVersion:
        return self.backend.get_model_version_by_alias(
            model_name=model_name,
            alias=alias,
        )

from abc import ABC, abstractmethod

from registry.models import RegisteredModel, ModelVersion


class ModelRegistry(ABC):
    """Contract for model registration and version management."""

    @abstractmethod
    def register_model(
        self,
        run_id: str,
        model_name: str,
        description: str | None = None,
    ) -> ModelVersion:
        raise NotImplementedError

    @abstractmethod
    def get_model(self, model_name: str) -> RegisteredModel:
        raise NotImplementedError

    @abstractmethod
    def get_model_version(
        self,
        model_name: str,
        version: int,
    ) -> ModelVersion:
        raise NotImplementedError

    @abstractmethod
    def list_models(self) -> list[RegisteredModel]:
        raise NotImplementedError

    @abstractmethod
    def set_alias(
        self,
        model_name: str,
        version: int,
        alias: str,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_alias(
        self,
        model_name: str,
        alias: str,
    ) -> None:
        raise NotImplementedError


    @abstractmethod
    def get_model_version_by_alias(
        self,
        model_name: str,
        alias: str,
    ) -> ModelVersion:
        raise NotImplementedError
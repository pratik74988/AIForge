
from abc import ABC, abstractmethod

from serving.models import DeploymentInfo, DeploymentRequest


class ModelDeployer(ABC):

    @abstractmethod
    def deploy(
        self,
        request: DeploymentRequest,
        model_version: int,
        model_uri: str,
        storage_uri: str,
    ) -> DeploymentInfo:
        raise NotImplementedError

    @abstractmethod
    def get_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> DeploymentInfo:
        raise NotImplementedError

    @abstractmethod
    def delete_deployment(
        self,
        deployment_name: str,
        namespace: str,
    ) -> None:
        raise NotImplementedError

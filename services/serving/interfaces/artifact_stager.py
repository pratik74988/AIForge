
from abc import ABC, abstractmethod


class ArtifactStager(ABC):

    @abstractmethod
    def stage_model(
        self,
        model_uri: str,
        deployment_name: str,
        namespace: str,
    ) -> str:
        """Stage a registered model and return its Kubernetes storage URI."""
        raise NotImplementedError

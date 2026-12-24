
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from registry.interfaces import ModelRegistry
from registry.models import ModelVersion, RegisteredModel


class MLflowModelRegistry(ModelRegistry):
    """MLflow implementation of the AIForge model registry."""

    def __init__(self, tracking_uri: str) -> None:
        self.client = MlflowClient(
            tracking_uri=tracking_uri,
            registry_uri=tracking_uri,
        )

    @staticmethod
    def _to_model_version(version) -> ModelVersion:
        return ModelVersion(
            name=version.name,
            version=int(version.version),
            status=version.status,
            source_run_id=version.run_id or "",
            source_experiment_id=None,
            source=version.source,
            description=version.description,
            creation_timestamp=version.creation_timestamp,
            last_updated_timestamp=version.last_updated_timestamp,
            aliases=list(version.aliases or []),
            model_uri=f"models:/{version.name}/{version.version}",
        )

    def register_model(
        self,
        run_id: str,
        model_name: str,
        description: str | None = None,
    ) -> ModelVersion:
        """Register the model artifact from a successful experiment run."""

        if not model_name or not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        model_name = model_name.strip()

        run = self.client.get_run(run_id)

        if run.info.status != "FINISHED":
            raise ValueError(
                f"Cannot register model from run with status "
                f"'{run.info.status}'. Only FINISHED runs are allowed."
            )

        # Ensure the run contains a valid MLflow model artifact.
        artifacts = self.client.list_artifacts(run_id, "model")

        if not any(
            artifact.path == "model/MLmodel"
            for artifact in artifacts
        ):
            raise ValueError(
                f"Run '{run_id}' does not contain a valid MLflow model."
            )

        # Create the registered model if it does not exist.
        try:
            self.client.get_registered_model(model_name)

        except MlflowException:
            try:
                self.client.create_registered_model(
                    name=model_name,
                    description=description,
                    tags={"aiforge.managed": "true"},
                )
            except MlflowException:
                # Another request may have created it concurrently.
                self.client.get_registered_model(model_name)

        source = f"runs:/{run_id}/model"

        version = self.client.create_model_version(
            name=model_name,
            source=source,
            run_id=run_id,
            description=description,
        )

        return self._to_model_version(version)

    def get_model(self, model_name: str) -> RegisteredModel:
        model = self.client.get_registered_model(model_name)

        return RegisteredModel(
            name=model.name,
            description=model.description,
            creation_timestamp=model.creation_timestamp,
            last_updated_timestamp=model.last_updated_timestamp,
            latest_versions=[
                int(version.version)
                for version in model.latest_versions
            ],
        )

    def get_model_version(
        self,
        model_name: str,
        version: int,
    ) -> ModelVersion:
        model_version = self.client.get_model_version(
            name=model_name,
            version=str(version),
        )

        result = self._to_model_version(model_version)

        if result.source_run_id:
            run = self.client.get_run(result.source_run_id)
            result.source_experiment_id = run.info.experiment_id

        return result

    def list_models(self) -> list[RegisteredModel]:
        models = self.client.search_registered_models()

        return [
            RegisteredModel(
                name=model.name,
                description=model.description,
                creation_timestamp=model.creation_timestamp,
                last_updated_timestamp=model.last_updated_timestamp,
                latest_versions=[
                    int(version.version)
                    for version in model.latest_versions
                ],
            )
            for model in models
        ]

    def set_alias(
        self,
        model_name: str,
        version: int,
        alias: str,
    ) -> None:
        self.client.set_registered_model_alias(
            name=model_name,
            alias=alias,
            version=str(version),
        )

    def delete_alias(
        self,
        model_name: str,
        alias: str,
    ) -> None:
        self.client.delete_registered_model_alias(
            name=model_name,
            alias=alias,
        )

    def get_model_version_by_alias(
        self,
        model_name: str,
        alias: str,
    ) -> ModelVersion:
        version = self.client.get_model_version_by_alias(
            name=model_name,
            alias=alias,
        )

        result = self._to_model_version(version)

        if result.source_run_id:
            run = self.client.get_run(result.source_run_id)
            result.source_experiment_id = run.info.experiment_id

        return result

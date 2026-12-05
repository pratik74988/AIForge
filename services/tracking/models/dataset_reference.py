from pydantic import BaseModel, ConfigDict


class DatasetReference(BaseModel):
    """Reference to the dataset used for an experiment."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str | None = None
    version: str | None = None
    uri: str | None = None
    fingerprint: str | None = None

from pydantic import BaseModel, ConfigDict, Field


class ModelVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: int
    status: str
    source_run_id: str
    source_experiment_id: str | None = None
    source: str
    model_uri: str
    description: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    aliases: list[str] = Field(default_factory=list)

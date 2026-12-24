
from pydantic import BaseModel, ConfigDict, Field


class RegisteredModel(BaseModel):
    """Stable identity of a model in the registry."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str | None = None
    creation_timestamp: int | None = None
    last_updated_timestamp: int | None = None
    latest_versions: list[int] = Field(default_factory=list)

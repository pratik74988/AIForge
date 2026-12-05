from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ArtifactInfo(BaseModel):
    """Reference to an artifact persisted for an experiment run."""

    model_config = ConfigDict(extra="forbid")

    name: str
    artifact_type: str
    uri: str
    format: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
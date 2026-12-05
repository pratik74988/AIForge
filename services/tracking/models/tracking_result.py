from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from tracking.models.artifact import ArtifactInfo


class TrackingResult(BaseModel):
    """Result of recording an AIForge execution in the tracking backend."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    run_id: str
    run_name: str | None = None

    status: str = "FINISHED"

    metrics: dict[str, float] = Field(default_factory=dict)
    artifacts: list[ArtifactInfo] = Field(default_factory=list)

    started_at: datetime | None = None
    finished_at: datetime | None = None
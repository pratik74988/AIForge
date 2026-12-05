from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from execution.models.execution_result import ExecutionResult
from planner.models.training_spec import TrainingSpec
from tracking.models.dataset_reference import DatasetReference


class TrackingRequest(BaseModel):
    """Input contract for recording a successful AIForge execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    execution_result: ExecutionResult
    training_spec: TrainingSpec

    experiment_name: str = "aiforge"

    user_id: str | None = None
    project_id: str | None = None

    dataset_reference: DatasetReference | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)
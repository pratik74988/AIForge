from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ExecutionResult(BaseModel):
    """Successful result of executing a compiled ML pipeline."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    metrics: dict[str, float] = Field(default_factory=dict)

    execution_time_seconds: float = Field(ge=0)

    fitted_pipeline: Any = Field(
        description="Trained pipeline produced by execution."
    )

    predictions: Any | None = Field(
        default=None,
        description="Predictions for supervised execution, preserving sample indices."
    )

    labels: Any | None = Field(
        default=None,
        description="Cluster assignments for clustering execution, preserving sample indices."
    )

from dataclasses import dataclass

import pandas as pd

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.execution_service import ExecutionRun, ExecutionService
from planner.models.training_spec import TrainingSpec
from tracking.models import TrackingRequest, TrackingResult
from tracking.tracking_service import TrackingService


@dataclass
class TrainingRun:
    """Combined execution and tracking output."""

    execution: ExecutionRun
    tracking: TrackingResult


class TrainingOrchestrator:
    """Coordinate local training and experiment tracking."""

    def __init__(
        self,
        execution_service: ExecutionService,
        tracking_service: TrackingService,
    ) -> None:
        self.execution_service = execution_service
        self.tracking_service = tracking_service

    def run(
        self,
        X: pd.DataFrame,
        spec: TrainingSpec,
        compiled_pipeline: CompiledPipeline,
        y: pd.Series | None = None,
        experiment_name: str = "aiforge",
        user_id: str | None = None,
        project_id: str | None = None,
    ) -> TrainingRun:

        execution = self.execution_service.execute(
            X=X,
            y=y,
            spec=spec,
            compiled_pipeline=compiled_pipeline,
        )

        tracking = self.tracking_service.track(
            TrackingRequest(
                execution_result=execution.result,
                training_spec=spec,
                experiment_name=experiment_name,
                user_id=user_id,
                project_id=project_id,
            )
        )

        return TrainingRun(
            execution=execution,
            tracking=tracking,
        )

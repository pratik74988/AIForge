
import os
from pathlib import Path

from dotenv import load_dotenv

from execution.execution_service import ExecutionService
from orchestration.training_orchestrator import TrainingOrchestrator
from tracking.adapters.mlflow import MLflowTrackingBackend
from tracking.tracking_service import TrackingService


_REPO_ROOT = Path(__file__).resolve().parents[2]


def create_training_orchestrator() -> TrainingOrchestrator:
    """Construct the application services using environment configuration."""

    load_dotenv(_REPO_ROOT / ".env")

    tracking_uri = os.getenv("AIFORGE_MLFLOW_TRACKING_URI")

    if not tracking_uri:
        tracking_uri = f"sqlite:///{(_REPO_ROOT / 'mlflow.db').as_posix()}"

    execution_service = ExecutionService()
    tracking_backend = MLflowTrackingBackend(
        tracking_uri=tracking_uri,
    )
    tracking_service = TrackingService(tracking_backend)

    return TrainingOrchestrator(
        execution_service=execution_service,
        tracking_service=tracking_service,
    )

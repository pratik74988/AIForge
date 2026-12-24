
from abc import ABC, abstractmethod
from pathlib import Path

from tracking.models.tracking_request import TrackingRequest
from tracking.models.tracking_result import TrackingResult


class TrackingBackend(ABC):
    """Backend contract for experiment and run tracking."""

    @abstractmethod
    def track_run(self, request: TrackingRequest) -> TrackingResult:
        """Record an execution and persist its artifacts."""
        raise NotImplementedError

    @abstractmethod
    def get_run(self, run_id: str) -> TrackingResult:
        """Retrieve a previously recorded run."""
        raise NotImplementedError

    @abstractmethod
    def download_artifact(
        self,
        run_id: str,
        artifact_path: str,
        dst_path: str | Path,
    ) -> Path:
        """Download an artifact and return its local path."""
        raise NotImplementedError
    @abstractmethod
    def list_runs(
        self,
        experiment_name: str = "aiforge",
        max_results: int = 100,
    ) -> list[TrackingResult]:
        """List runs belonging to an experiment."""
        raise NotImplementedError
from tracking.interfaces.tracking_backend import TrackingBackend
from tracking.models.tracking_request import TrackingRequest
from tracking.models.tracking_result import TrackingResult
from pathlib import Path

class TrackingService:
    """Coordinate persistence of successful AIForge executions."""

    def __init__(self, backend: TrackingBackend) -> None:
        self.backend = backend

    def track(self, request: TrackingRequest) -> TrackingResult:
        """Record an execution through the configured tracking backend."""
        return self.backend.track_run(request)
    def get_run(self, run_id: str) -> TrackingResult:
        return self.backend.get_run(run_id)


    def download_artifact(
        self,
        run_id: str,
        artifact_path: str,
        dst_path: str | Path,
    ) -> Path:
        return self.backend.download_artifact(
            run_id=run_id,
            artifact_path=artifact_path,
            dst_path=dst_path,
        )
    def list_runs(
        self,
        experiment_name: str = "aiforge",
        max_results: int = 100,
    ) -> list[TrackingResult]:
        return self.backend.list_runs(
            experiment_name=experiment_name,
            max_results=max_results,
        )
from datetime import datetime, timezone
from unittest.mock import Mock

from tracking.models import (
    ArtifactInfo,
    TrackingRequest,
    TrackingResult,
)
from tracking.tracking_service import TrackingService


def test_track_delegates_request_to_backend():
    request = Mock(spec=TrackingRequest)

    expected = TrackingResult(
        experiment_id="experiment-1",
        run_id="run-1",
        metrics={"accuracy": 0.95},
        artifacts=[
            ArtifactInfo(
                name="model",
                artifact_type="model",
                uri="runs:/run-1/model",
                format="sklearn",
            )
        ],
        started_at=datetime.now(timezone.utc),
        finished_at=datetime.now(timezone.utc),
    )

    backend = Mock()
    backend.track_run.return_value = expected

    service = TrackingService(backend)

    result = service.track(request)

    backend.track_run.assert_called_once_with(request)
    assert result == expected


def test_track_propagates_backend_errors():
    request = Mock(spec=TrackingRequest)

    backend = Mock()
    backend.track_run.side_effect = RuntimeError("Tracking failed")

    service = TrackingService(backend)

    try:
        service.track(request)
    except RuntimeError as exc:
        assert str(exc) == "Tracking failed"
    else:
        raise AssertionError("Expected tracking failure to propagate.")
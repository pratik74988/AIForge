"""Phase O5 tests for the Skops runtime prediction capture module.

Covers:
- start_capture() is a no-op when no ingest URL/token configured
- enqueue() is a no-op when capture not started
- enqueue() drops records when queue is full (increments dropped counter)
- flush_loop() drops batches when POST fails (increments dropped counter)
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from prometheus_client import REGISTRY

from serving.runtime import capture, metrics
from serving.runtime.model import _capture_features_enabled


def _reset_capture() -> None:
    capture._CAPTURE_QUEUE = None  # type: ignore[attr-defined]
    capture._FLUSH_THREAD = None  # type: ignore[attr-defined]
    capture._STARTED = False  # type: ignore[attr-defined]


class TestCapture(unittest.TestCase):

    def setUp(self) -> None:
        _reset_capture()
        os.environ.pop("AIFORGE_INGEST_URL", None)
        os.environ.pop("AIFORGE_INGEST_TOKEN", None)
        os.environ.pop("AIFORGE_DEPLOYMENT_ID", None)
        os.environ.pop("AIFORGE_CAPTURE_ENABLED", None)

    def tearDown(self) -> None:
        capture.shutdown()
        _reset_capture()
        os.environ.pop("AIFORGE_INGEST_URL", None)
        os.environ.pop("AIFORGE_INGEST_TOKEN", None)
        os.environ.pop("AIFORGE_DEPLOYMENT_ID", None)
        os.environ.pop("AIFORGE_CAPTURE_ENABLED", None)

    def test_start_capture_noop_without_url_token(self) -> None:
        """No URL/token: capture should not start."""
        capture.start_capture()
        self.assertIsNone(capture._CAPTURE_QUEUE)  # type: ignore[attr-defined]
        self.assertIsNone(capture._FLUSH_THREAD)  # type: ignore[attr-defined]
        self.assertFalse(capture._STARTED)  # type: ignore[attr-defined]

    def test_capture_disabled_by_default(self) -> None:
        """URL/token set but AIFORGE_CAPTURE_ENABLED not set: capture off."""
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        capture.start_capture()
        self.assertIsNone(capture._CAPTURE_QUEUE)  # type: ignore[attr-defined]
        self.assertIsNone(capture._FLUSH_THREAD)  # type: ignore[attr-defined]
        self.assertFalse(capture._STARTED)  # type: ignore[attr-defined]
        capture.shutdown()

    def test_capture_features_disabled_by_default(self) -> None:
        """AIFORGE_CAPTURE_FEATURES_ENABLED not set: features not captured."""
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        os.environ["AIFORGE_CAPTURE_ENABLED"] = "true"
        # No AIFORGE_CAPTURE_FEATURES_ENABLED set
        self.assertFalse(_capture_features_enabled())
        capture.shutdown()

    def test_capture_features_enabled_when_true(self) -> None:
        """AIFORGE_CAPTURE_FEATURES_ENABLED=true: features captured."""
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        os.environ["AIFORGE_CAPTURE_ENABLED"] = "true"
        os.environ["AIFORGE_CAPTURE_FEATURES_ENABLED"] = "true"
        self.assertTrue(_capture_features_enabled())
        capture.shutdown()

    def test_start_capture_starts_with_url_token(self) -> None:
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        os.environ["AIFORGE_CAPTURE_ENABLED"] = "true"
        capture.start_capture()
        self.assertIsNotNone(capture._CAPTURE_QUEUE)  # type: ignore[attr-defined]
        self.assertIsNotNone(capture._FLUSH_THREAD)  # type: ignore[attr-defined]
        self.assertTrue(capture._STARTED)  # type: ignore[attr-defined]
        capture.shutdown()

    def test_enqueue_noop_when_not_started(self) -> None:
        """Enqueue with no capture started must not raise."""
        capture.enqueue(
            prediction_id="pred-1",
            model_version=1,
            protocol="v2",
            features_json={"feature": 1.0},
            prediction_value={"value": 0},
            predicted_at=0.0,
        )
        # Should complete without raising.

    def test_enqueue_drops_when_queue_full(self) -> None:
        """Full queue: record dropped, counter incremented."""
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        os.environ["AIFORGE_CAPTURE_ENABLED"] = "true"
        os.environ["AIFORGE_DEPLOYMENT_ID"] = "dep-full"
        capture.start_capture(queue_maxsize=1)
        assert capture._CAPTURE_QUEUE is not None
        # Fill the queue.
        capture._CAPTURE_QUEUE.put_nowait({"existing": 1})  # type: ignore[attr-defined]
        counter = metrics.INFERENCE_CAPTURE_DROPPED_TOTAL.labels(
            deployment_id="dep-full"
        )
        before = counter._value.get()  # type: ignore[attr-defined]
        # This should drop.
        capture.enqueue(
            prediction_id="pred-1",
            model_version=1,
            protocol="v2",
            features_json={"feature": 1.0},
            prediction_value={"value": 0},
            predicted_at=0.0,
        )
        self.assertEqual(counter._value.get(), before + 1)  # type: ignore[attr-defined]
        capture.shutdown()

    def test_flush_batch_failure_returns_false(self) -> None:
        """POST failure: _flush_batch returns False without raising."""
        os.environ["AIFORGE_INGEST_URL"] = "http://127.0.0.1:8000/api/monitoring/ingest"
        os.environ["AIFORGE_INGEST_TOKEN"] = "test-token"
        os.environ["AIFORGE_CAPTURE_ENABLED"] = "true"
        os.environ["AIFORGE_DEPLOYMENT_ID"] = "dep-flush-xyz"
        capture.start_capture(queue_maxsize=100)
        assert capture._CAPTURE_QUEUE is not None

        ok = capture._flush_batch(  # type: ignore[attr-defined]
            "http://127.0.0.1:1/api/monitoring/ingest",
            "test-token",
            [
                {
                    "prediction_id": "pred-1",
                    "model_version": 1,
                    "protocol": "v2",
                    "features_json": {"feature": 1.0},
                    "prediction_value": {"value": 0},
                    "predicted_at": 0.0,
                }
            ],
        )
        self.assertFalse(ok)
        capture.shutdown()

    def test_to_ingest_record_matches_api_contract(self) -> None:
        """Internal capture records map to IngestRecord field names and ISO time."""
        record = capture._to_ingest_record(  # type: ignore[attr-defined]
            {
                "prediction_id": "pred-1",
                "model_version": 1,
                "protocol": "v2",
                "features_json": {"feature": 1.0},
                "prediction_value": {"value": 0},
                "predicted_at": 1700000000.0,
            }
        )
        self.assertEqual(record["features"], {"feature": 1.0})
        self.assertEqual(record["prediction"], {"value": 0})
        self.assertEqual(record["predicted_at"], "2023-11-14T22:13:20+00:00")
        self.assertNotIn("features_json", record)
        self.assertNotIn("prediction_value", record)

    def test_capture_metric_registered(self) -> None:
        # Force-register the counter by touching it (Prometheus registers
        # metrics lazily on first use).
        metrics.INFERENCE_CAPTURE_DROPPED_TOTAL.labels(
            deployment_id="reg-test"
        ).inc(0)
        names = {m.name for m in REGISTRY.collect()}
        # Prometheus Client strips the "_total" suffix from Counter names.
        self.assertIn("aiforge_capture_dropped", names)


if __name__ == "__main__":
    unittest.main()

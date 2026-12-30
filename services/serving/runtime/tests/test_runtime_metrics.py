"""Phase O1 tests for the Skops runtime Prometheus metrics.

Verifies that inference telemetry is recorded on every predict() call
(V1 and V2), errors are classified by type, and the model readiness gauge
tracks load state -- without blocking or altering inference results.
"""

from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from kserve import InferInput, InferRequest
from kserve.errors import InvalidInput
from prometheus_client import REGISTRY

from serving.runtime.metrics import (
    INFERENCE_BATCH_SIZE,
    INFERENCE_ERRORS_TOTAL,
    INFERENCE_REQUEST_DURATION_SECONDS,
    INFERENCE_REQUESTS_TOTAL,
    MODEL_LOADED,
    base_labels,
)
from serving.runtime.model import SkopsModel


def _registry_samples() -> dict[tuple[str, ...], dict[str, float]]:
    """Flatten all Prometheus samples into {labels_tuple: {name: value}}."""
    samples: dict[tuple[str, ...], dict[str, float]] = {}
    for metric_family in REGISTRY.collect():
        for sample in metric_family.samples:
            key = tuple(sorted(sample.labels.items()))
            samples.setdefault(key, {})[sample.name] = sample.value
    return samples


def _counter_value(metric_name: str, **labels) -> int:
    key = tuple(sorted(labels.items()))
    return int(_registry_samples().get(key, {}).get(metric_name, 0.0))


def _histogram_count(metric_name: str, **labels) -> int:
    key = tuple(sorted(labels.items()))
    return int(
        _registry_samples()
        .get(key, {})
        .get(f"{metric_name}_count", 0.0)
    )


class TestRuntimeMetrics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.INSTANCE = {
            "date": "2014-05-02T00:00:00",
            "bedrooms": 3,
            "bathrooms": 2,
            "sqft_living": 1800,
            "sqft_lot": 5000,
            "floors": 1,
            "waterfront": 0,
            "view": 0,
            "condition": 3,
            "sqft_above": 1500,
            "sqft_basement": 300,
            "yr_built": 1990,
            "yr_renovated": 0,
            "street": "123 Main St",
            "city": "Seattle",
            "statezip": "WA 98103",
            "country": "USA",
        }

        cls.mock_model = MagicMock()
        cls.mock_model.predict.return_value = np.array([42.0])
        cls.mock_model.feature_names_in_ = np.array(list(cls.INSTANCE.keys()))

        cls.get_untrusted_patcher = patch(
            "serving.runtime.model.sio.get_untrusted_types", return_value=[]
        )
        cls.load_patcher = patch(
            "serving.runtime.model.sio.load", return_value=cls.mock_model
        )
        cls.get_untrusted_patcher.start()
        cls.load_patcher.start()

        cls.model = SkopsModel(
            name="test-model",
            model_path=os.getenv(
                "MODEL_PATH",
                "/mnt/models/model.skops",
            ),
        )

        # Force-register every metric with the default registry so the
        # /metrics exposition endpoint will expose them even before any
        # inference request arrives.
        empty_labels = {"deployment_id": "", "model_version": "", "protocol": "v1"}
        INFERENCE_REQUESTS_TOTAL.labels(
            **empty_labels, outcome="success"
        ).inc(0)
        INFERENCE_REQUEST_DURATION_SECONDS.labels(**empty_labels).observe(0)
        INFERENCE_BATCH_SIZE.labels(**empty_labels).observe(0)
        INFERENCE_ERRORS_TOTAL.labels(
            **empty_labels, error_type="invalid_input"
        ).inc(0)
        MODEL_LOADED.labels(deployment_id="", model_version="").set(0)

        # Ensure metrics start from a clean, known state for these labels.
        os.environ.pop("AIFORGE_DEPLOYMENT_ID", None)
        os.environ.pop("AIFORGE_MODEL_VERSION", None)

    @classmethod
    def tearDownClass(cls):
        cls.load_patcher.stop()
        cls.get_untrusted_patcher.stop()

    def test_metrics_are_registered(self):
        names = {m.name for m in REGISTRY.collect()}
        # Prometheus Client strips type suffixes (_total, _seconds, _count,
        # etc.) from sample names; the base names below are what surface.
        for expected in (
            "aiforge_inference_requests",
            "aiforge_inference_request_duration_seconds",
            "aiforge_inference_batch_size",
            "aiforge_inference_errors",
            "aiforge_model_loaded",
        ):
            self.assertIn(expected, names)

    def test_model_loaded_gauge_is_one_after_successful_load(self):
        labels = {"deployment_id": "", "model_version": ""}
        SkopsModel(
            name="fresh-model",
            model_path=os.getenv("MODEL_PATH", "/mnt/models/model.skops"),
        )
        self.assertEqual(
            MODEL_LOADED.labels(**labels)._value.get(), 1
        )

    def test_v1_prediction_records_success_metrics_and_returns_result(self):
        v1_labels = base_labels("v1")
        requests_before = _counter_value(
            "aiforge_inference_requests_total", **v1_labels, outcome="success"
        )

        response = self.model.predict({"instances": [self.INSTANCE]})

        self.assertIn("predictions", response)
        self.assertEqual(len(response["predictions"]), 1)

        self.assertEqual(
            _counter_value("aiforge_inference_requests_total", **v1_labels, outcome="success"),
            requests_before + 1,
        )
        self.assertGreater(
            _histogram_count("aiforge_inference_request_duration_seconds", **v1_labels), 0
        )
        self.assertGreater(
            _histogram_count("aiforge_inference_batch_size", **v1_labels), 0
        )

    def test_v2_prediction_records_success_metrics(self):

        string_features = {
            "date", "street", "city", "statezip", "country",
        }
        inputs = [
            InferInput(
                name=name,
                shape=[1],
                datatype="BYTES" if name in string_features else "FP64",
                data=[value],
            )
            for name, value in self.INSTANCE.items()
        ]
        request = InferRequest(
            model_name="test-model", infer_inputs=inputs
        )

        v2_labels = base_labels("v2")
        requests_before = _counter_value(
            "aiforge_inference_requests_total", **v2_labels, outcome="success"
        )

        response = self.model.predict(request)
        result = response.to_dict()

        self.assertIsInstance(result["outputs"][0]["data"][0], (int, float))
        self.assertEqual(
            _counter_value("aiforge_inference_requests_total", **v2_labels, outcome="success"),
            requests_before + 1,
        )
        self.assertGreater(
            _histogram_count("aiforge_inference_request_duration_seconds", **v2_labels), 0
        )
        self.assertGreater(
            _histogram_count("aiforge_inference_batch_size", **v2_labels), 0
        )

    def test_invalid_input_classifies_as_invalid_input_error(self):
        v1_labels = base_labels("v1")
        errors_before = _counter_value(
            "aiforge_inference_errors_total", **v1_labels, error_type="invalid_input"
        )
        requests_before = _counter_value(
            "aiforge_inference_requests_total", **v1_labels, outcome="error"
        )

        with self.assertRaises(InvalidInput):
            self.model.predict({"instances": []})

        self.assertEqual(
            _counter_value("aiforge_inference_errors_total", **v1_labels, error_type="invalid_input"),
            errors_before + 1,
        )
        self.assertEqual(
            _counter_value("aiforge_inference_requests_total", **v1_labels, outcome="error"),
            requests_before + 1,
        )

    def test_model_error_classifies_as_model_error(self):
        self.mock_model.predict.side_effect = RuntimeError("boom")

        v1_labels = base_labels("v1")
        errors_before = _counter_value(
            "aiforge_inference_errors_total", **v1_labels, error_type="model_error"
        )
        requests_before = _counter_value(
            "aiforge_inference_requests_total", **v1_labels, outcome="error"
        )

        with self.assertRaises(RuntimeError):
            self.model.predict({"instances": [self.INSTANCE]})

        self.assertEqual(
            _counter_value("aiforge_inference_errors_total", **v1_labels, error_type="model_error"),
            errors_before + 1,
        )
        self.assertEqual(
            _counter_value("aiforge_inference_requests_total", **v1_labels, outcome="error"),
            requests_before + 1,
        )

        self.mock_model.predict.side_effect = None
        self.mock_model.predict.return_value = np.array([42.0])

    def test_v1_records_metrics_exactly_once(self):
        v1_labels = base_labels("v1")
        before = _counter_value(
            "aiforge_inference_requests_total", **v1_labels, outcome="success"
        )

        self.model.predict({"instances": [self.INSTANCE]})

        self.assertEqual(
            _counter_value(
                "aiforge_inference_requests_total", **v1_labels, outcome="success"
            ),
            before + 1,
        )

    def test_v2_records_metrics_exactly_once(self):
        string_features = {
            "date", "street", "city", "statezip", "country",
        }
        inputs = [
            InferInput(
                name=name,
                shape=[1],
                datatype="BYTES" if name in string_features else "FP64",
                data=[value],
            )
            for name, value in self.INSTANCE.items()
        ]
        request = InferRequest(
            model_name="test-model", infer_inputs=inputs
        )

        v2_labels = base_labels("v2")
        before = _counter_value(
            "aiforge_inference_requests_total", **v2_labels, outcome="success"
        )

        self.model.predict(request)

        self.assertEqual(
            _counter_value(
                "aiforge_inference_requests_total", **v2_labels, outcome="success"
            ),
            before + 1,
        )

    def test_failed_request_records_metrics_exactly_once(self):
        v1_labels = base_labels("v1")
        errors_before = _counter_value(
            "aiforge_inference_errors_total", **v1_labels, error_type="invalid_input"
        )
        requests_before = _counter_value(
            "aiforge_inference_requests_total", **v1_labels, outcome="error"
        )

        with self.assertRaises(InvalidInput):
            self.model.predict({"instances": []})

        self.assertEqual(
            _counter_value(
                "aiforge_inference_errors_total",
                **v1_labels,
                error_type="invalid_input",
            ),
            errors_before + 1,
        )
        self.assertEqual(
            _counter_value(
                "aiforge_inference_requests_total",
                **v1_labels,
                outcome="error",
            ),
            requests_before + 1,
        )


if __name__ == "__main__":
    unittest.main()

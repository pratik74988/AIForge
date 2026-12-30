"""Prometheus metrics for the AIForge Skops serving runtime (Phase O1).

Exposes low-cardinality inference telemetry on a dedicated HTTP port
(``:9090``) so that scraping traffic is isolated from inference traffic
(``:8080``).

Metric names and labels follow the observability roadmap Decision 1. Only
low-cardinality labels are used: ``deployment_id``, ``model_version``,
``protocol``, ``outcome`` and ``error_type``. No per-request, per-feature,
or PII labels are ever emitted.
"""

from __future__ import annotations

import os
from typing import Final

from prometheus_client import Counter, Gauge, Histogram, start_http_server


def _runtime_labels() -> dict[str, str]:
    """Base deployment/model labels read from the container environment.

    Populated by Phase O2 (KServe metadata injection). Until then they
    default to empty strings so the runtime works standalone in local dev.
    """
    return {
        "deployment_id": os.getenv("AIFORGE_DEPLOYMENT_ID", ""),
        "model_version": os.getenv("AIFORGE_MODEL_VERSION", ""),
    }


def base_labels(protocol: str) -> dict[str, str]:
    """Full label set for an inference request/observation."""
    return {**_runtime_labels(), "protocol": protocol}


# Request counter: requests_total{deployment_id, model_version, protocol, outcome}
INFERENCE_REQUESTS_TOTAL: Final = Counter(
    "aiforge_inference_requests_total",
    "Total number of inference requests.",
    labelnames=["deployment_id", "model_version", "protocol", "outcome"],
)

# Request latency histogram: request_duration_seconds{deployment_id, model_version, protocol}
INFERENCE_REQUEST_DURATION_SECONDS: Final = Histogram(
    "aiforge_inference_request_duration_seconds",
    "Inference request duration in seconds.",
    labelnames=["deployment_id", "model_version", "protocol"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)

# Batch size histogram: inference_batch_size{deployment_id, model_version, protocol}
INFERENCE_BATCH_SIZE: Final = Histogram(
    "aiforge_inference_batch_size",
    "Inference request batch size (number of rows).",
    labelnames=["deployment_id", "model_version", "protocol"],
    buckets=(1, 2, 5, 10, 25, 50, 100, 250),
)

# Error counter: inference_errors_total{deployment_id, model_version, protocol, error_type}
INFERENCE_ERRORS_TOTAL: Final = Counter(
    "aiforge_inference_errors_total",
    "Total number of inference errors.",
    labelnames=["deployment_id", "model_version", "protocol", "error_type"],
)

# Readiness gauge: model_loaded{deployment_id, model_version}
MODEL_LOADED: Final = Gauge(
    "aiforge_model_loaded",
    "1 if the model is loaded and ready, 0 otherwise.",
    labelnames=["deployment_id", "model_version"],
)

# Capture dropped counter: inference_capture_dropped_total{deployment_id}
INFERENCE_CAPTURE_DROPPED_TOTAL: Final = Counter(
    "aiforge_capture_dropped_total",
    "Total number of capture batches dropped (queue full or API unreachable).",
    labelnames=["deployment_id"],
)


def start_metrics_server(port: int = 9090) -> None:
    """Start a Prometheus HTTP exposition server on ``/metrics``.

    Runs in a background daemon thread and never blocks inference traffic.
    """
    start_http_server(port)

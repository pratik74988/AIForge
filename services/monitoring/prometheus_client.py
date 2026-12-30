"""Scoped, read-only Prometheus client for AIForge monitoring (Phase O7).

Executes fixed, parameterized PromQL templates with a server-injected,
UUID-validated ``deployment_id`` filter and an allowlisted time range
(``15m``, ``1h``, ``6h``, ``24h``, ``7d``). Never accepts arbitrary user PromQL.

Uses only the Python standard library (``urllib``) so no extra runtime
dependency is required. Returns a structured unavailable response when
Prometheus is unreachable so monitoring never disrupts AIForge operations.
"""

from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from monitoring.config import load_monitoring_config

# Allowlisted range -> (lookback_seconds, step_seconds, rate_window)
RANGE_WINDOWS: dict[str, tuple[int, int, str]] = {
    "15m": (15 * 60, 15, "5m"),
    "1h": (60 * 60, 60, "5m"),
    "6h": (6 * 60 * 60, 300, "10m"),
    "24h": (24 * 60 * 60, 900, "15m"),
    "7d": (7 * 24 * 60 * 60, 3600, "1h"),
}

_DEFAULT_CACHE_TTL_SECONDS = 15.0
_DEFAULT_TIMEOUT_SECONDS = 5.0


def _validate_deployment_id(deployment_id: str) -> str:
    """Validate that deployment_id is a canonical UUID string before PromQL injection."""
    try:
        return str(uuid.UUID(deployment_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid deployment_id: {deployment_id!r}") from exc


def _validate_range(time_range: str) -> tuple[int, int, str]:
    spec = RANGE_WINDOWS.get(time_range)
    if spec is None:
        allowed = ", ".join(sorted(RANGE_WINDOWS))
        raise ValueError(f"Unsupported range {time_range!r}; allowed: {allowed}")
    return spec


def _parse_float(raw: Any) -> float | None:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _extract_series(payload: dict[str, Any]) -> list[dict[str, float]]:
    """Extract normalized ``[{timestamp, value}, ...]`` points from a range response."""
    results = payload.get("data", {}).get("result", [])
    if not results:
        return []
    values = results[0].get("values", [])
    points: list[dict[str, float]] = []
    for item in values:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        ts = _parse_float(item[0])
        val = _parse_float(item[1])
        if ts is not None and val is not None:
            points.append({"timestamp": ts, "value": val})
    return points


def _latest_value(points: list[dict[str, float]]) -> float | None:
    return points[-1]["value"] if points else None


class PrometheusClient:
    """Read-only, deployment-scoped Prometheus HTTP query client with TTL cache."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        cache_ttl_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        resolved_url = base_url if base_url is not None else load_monitoring_config().prometheus_url
        self.base_url = resolved_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self._lock = threading.Lock()

    def _query_range(
        self,
        promql: str,
        *,
        start: float,
        end: float,
        step: int,
    ) -> dict[str, Any]:
        params = urllib.parse.urlencode(
            {
                "query": promql,
                "start": f"{start:.3f}",
                "end": f"{end:.3f}",
                "step": str(step),
            }
        )
        url = f"{self.base_url}/api/v1/query_range?{params}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("status") != "success":
            raise RuntimeError(str(data.get("error") or "Prometheus query failed."))
        return data

    def get_deployment_metrics(
        self,
        deployment_id: str,
        time_range: str = "1h",
        *,
        pod_status_fallback: str | None = None,
    ) -> dict[str, Any]:
        """Fetch scoped operational metrics for a single deployment."""
        safe_id = _validate_deployment_id(deployment_id)
        lookback, step, window = _validate_range(time_range)

        cache_key = (safe_id, time_range)
        now = time.monotonic()
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
                return dict(cached[1])

        end = time.time()
        start = end - lookback

        # Fixed, parameterized PromQL templates (never arbitrary client queries).
        queries: dict[str, str] = {
            "request_rate": (
                f'sum(rate(aiforge_inference_requests_total{{deployment_id="{safe_id}"}}[{window}]))'
            ),
            "error_rate": (
                f'sum(rate(aiforge_inference_requests_total{{deployment_id="{safe_id}",outcome="error"}}[{window}]))'
                f' / clamp_min(sum(rate(aiforge_inference_requests_total{{deployment_id="{safe_id}"}}[{window}])), 1e-9)'
            ),
            "latency_p50": (
                f'histogram_quantile(0.50, sum(rate(aiforge_inference_request_duration_seconds_bucket{{deployment_id="{safe_id}"}}[{window}])) by (le))'
            ),
            "latency_p95": (
                f'histogram_quantile(0.95, sum(rate(aiforge_inference_request_duration_seconds_bucket{{deployment_id="{safe_id}"}}[{window}])) by (le))'
            ),
            "latency_p99": (
                f'histogram_quantile(0.99, sum(rate(aiforge_inference_request_duration_seconds_bucket{{deployment_id="{safe_id}"}}[{window}])) by (le))'
            ),
            "cpu_usage": (
                f'sum(rate(container_cpu_usage_seconds_total{{container="kserve-container",pod=~".*{safe_id}.*"}}[{window}]))'
            ),
            "memory_bytes": (
                f'sum(container_memory_working_set_bytes{{container="kserve-container",pod=~".*{safe_id}.*"}})'
            ),
        }

        series: dict[str, list[dict[str, float]]] = {}
        try:
            for key, promql in queries.items():
                payload = self._query_range(promql, start=start, end=end, step=step)
                series[key] = _extract_series(payload)
        except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
            return {
                "deployment_id": safe_id,
                "range": time_range,
                "prometheus_available": False,
                "error": f"Prometheus unavailable: {exc}",
                "request_rate": None,
                "error_rate": None,
                "latency_p50": None,
                "latency_p95": None,
                "latency_p99": None,
                "cpu_usage": None,
                "memory_bytes": None,
                "pod_status": pod_status_fallback or "unknown",
                "series": {},
            }

        result: dict[str, Any] = {
            "deployment_id": safe_id,
            "range": time_range,
            "prometheus_available": True,
            "error": None,
            "request_rate": _latest_value(series.get("request_rate", [])),
            "error_rate": _latest_value(series.get("error_rate", [])),
            "latency_p50": _latest_value(series.get("latency_p50", [])),
            "latency_p95": _latest_value(series.get("latency_p95", [])),
            "latency_p99": _latest_value(series.get("latency_p99", [])),
            "cpu_usage": _latest_value(series.get("cpu_usage", [])),
            "memory_bytes": _latest_value(series.get("memory_bytes", [])),
            "pod_status": pod_status_fallback or "unknown",
            "series": series,
        }

        with self._lock:
            self._cache[cache_key] = (now, result)
        return dict(result)


def get_prometheus_client() -> PrometheusClient:
    """Lazily instantiate a PrometheusClient using current monitoring config."""
    return PrometheusClient()

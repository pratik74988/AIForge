"""Unit tests for the scoped PrometheusClient (Phase O7)."""

from __future__ import annotations

import json
import urllib.error
import uuid
from unittest.mock import patch

import pytest

from monitoring.prometheus_client import PrometheusClient


def _mock_prom_response(points: list[list]) -> dict:
    return {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [{"metric": {}, "values": points}],
        },
    }


def test_prometheus_client_scopes_queries_to_deployment_id():
    dep_id = str(uuid.uuid4())
    captured_urls: list[str] = []

    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        captured_urls.append(req.full_url)
        body = json.dumps(_mock_prom_response([[1700000000, "1.25"], [1700000060, "2.5"]]))
        return _FakeResp(body.encode("utf-8"))

    client = PrometheusClient("http://prometheus.local:9090", cache_ttl_seconds=60.0)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        metrics = client.get_deployment_metrics(
            dep_id, "1h", pod_status_fallback="READY"
        )

    assert metrics["prometheus_available"] is True
    assert metrics["deployment_id"] == dep_id
    assert metrics["range"] == "1h"
    assert metrics["request_rate"] == 2.5
    assert metrics["pod_status"] == "READY"
    assert len(captured_urls) == 7
    for url in captured_urls:
        assert dep_id in url


def test_prometheus_client_caches_results_within_ttl():
    dep_id = str(uuid.uuid4())
    call_count = 0

    class _FakeResp:
        def read(self) -> bytes:
            return json.dumps(_mock_prom_response([[1700000000, "3.0"]])).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        nonlocal call_count
        call_count += 1
        return _FakeResp()

    client = PrometheusClient("http://prometheus.local:9090", cache_ttl_seconds=60.0)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        first = client.get_deployment_metrics(dep_id, "15m")
        second = client.get_deployment_metrics(dep_id, "15m")

    assert first["request_rate"] == 3.0
    assert second["request_rate"] == 3.0
    assert call_count == 7  # second call served from TTL cache


def test_prometheus_client_handles_unreachable_gracefully():
    dep_id = str(uuid.uuid4())
    client = PrometheusClient("http://127.0.0.1:1")
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("connection refused"),
    ):
        metrics = client.get_deployment_metrics(
            dep_id, "1h", pod_status_fallback="READY"
        )

    assert metrics["prometheus_available"] is False
    assert "Prometheus unavailable" in metrics["error"]
    assert metrics["request_rate"] is None
    assert metrics["pod_status"] == "READY"
    assert metrics["series"] == {}


def test_prometheus_client_rejects_invalid_deployment_id():
    client = PrometheusClient("http://prometheus.local:9090")
    with pytest.raises(ValueError, match="Invalid deployment_id"):
        client.get_deployment_metrics('abc" or 1==1 #', "1h")


def test_prometheus_client_rejects_invalid_range():
    client = PrometheusClient("http://prometheus.local:9090")
    with pytest.raises(ValueError, match="Unsupported range"):
        client.get_deployment_metrics(str(uuid.uuid4()), "999d")


def test_prometheus_client_cache_is_isolated_per_deployment():
    dep_a = str(uuid.uuid4())
    dep_b = str(uuid.uuid4())

    class _FakeResp:
        def __init__(self, value: str) -> None:
            self._value = value

        def read(self) -> bytes:
            return json.dumps(_mock_prom_response([[1700000000, self._value]])).encode(
                "utf-8"
            )

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=5.0):
        return _FakeResp("1.0" if dep_a in req.full_url else "99.0")

    client = PrometheusClient("http://prometheus.local:9090", cache_ttl_seconds=60.0)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        res_a = client.get_deployment_metrics(dep_a, "1h")
        res_b = client.get_deployment_metrics(dep_b, "1h")

    assert res_a["deployment_id"] == dep_a
    assert res_b["deployment_id"] == dep_b
    assert res_a["request_rate"] == 1.0
    assert res_b["request_rate"] == 99.0

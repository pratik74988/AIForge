"""Non-blocking prediction capture for the Skops serving runtime (Phase O5).

Pushes sanitized inference micro-batches to the AIForge ingest endpoint via a
bounded in-memory queue flushed by a daemon thread. Monitoring can never block,
crash, or degrade live inference: on queue full or API outage the batch is
dropped and ``aiforge_capture_dropped_total`` is incremented.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
import queue
import threading
import urllib.request
from typing import Any

from serving.runtime import metrics

_CAPTURE_QUEUE: queue.Queue[list[dict[str, Any]]] | None = None
_FLUSH_THREAD: threading.Thread | None = None
_STARTED = False


def _ingest_url() -> str | None:
    return os.getenv("AIFORGE_INGEST_URL")


def _ingest_token() -> str | None:
    return os.getenv("AIFORGE_INGEST_TOKEN")


def _deployment_id() -> str:
    return os.getenv("AIFORGE_DEPLOYMENT_ID", "")


def _model_version() -> str:
    return os.getenv("AIFORGE_MODEL_VERSION", "")


def _protocol_from_headers(headers: dict[str, str] | None) -> str:
    # KServe sets the protocol via headers; default to v2 for instrumented runs.
    return (headers or {}).get("X-AIForge-Protocol", "v2")


def _to_ingest_record(record: dict[str, Any]) -> dict[str, Any]:
    """Map an internal capture record to the ``IngestRecord`` API contract."""
    predicted_at = record.get("predicted_at")
    if isinstance(predicted_at, (int, float)):
        predicted_at = datetime.fromtimestamp(
            predicted_at, tz=timezone.utc
        ).isoformat()
    return {
        "prediction_id": record.get("prediction_id"),
        "model_version": record.get("model_version"),
        "protocol": record.get("protocol"),
        "features": record.get("features_json"),
        "prediction": record.get("prediction_value"),
        "predicted_at": predicted_at,
    }


def _flush_batch(session_url: str, token: str, batch: list[dict[str, Any]]) -> bool:
    """POST a micro-batch to the ingest endpoint. Returns True on success."""
    payload = {
        "deployment_id": _deployment_id(),
        "records": [_to_ingest_record(record) for record in batch],
    }
    data = json.dumps(payload, default=str).encode("utf-8")
    req = urllib.request.Request(
        session_url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-AIForge-Ingest-Token": token,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.status < 300
    except Exception:
        return False


def _flush_loop(session_url: str, token: str) -> None:
    """Daemon thread: drains the queue and flushes micro-batches."""
    while True:
        try:
            first = _CAPTURE_QUEUE.get()  # type: ignore[union-attr]
        except Exception:
            break
        batch = [first]
        # Drain up to 50 more records without blocking.
        for _ in range(49):
            try:
                batch.append(_CAPTURE_QUEUE.get_nowait())  # type: ignore[union-attr]
            except Exception:
                break
        ok = _flush_batch(session_url, token, batch)
        if not ok:
            metrics.INFERENCE_CAPTURE_DROPPED_TOTAL.labels(
                deployment_id=_deployment_id()
            ).inc(len(batch))


def _capture_enabled() -> bool:
    """Capture is opt-in: only enabled when explicitly set."""
    return os.getenv("AIFORGE_CAPTURE_ENABLED", "false").lower() in {
        "1", "true", "yes", "on",
    }


def start_capture(
    queue_maxsize: int = 1000,
    flush_interval_seconds: float = 5.0,
) -> None:
    """Start the capture daemon thread. Safe to call multiple times.

    Capture is opt-in: it only starts when ``AIFORGE_CAPTURE_ENABLED=true``
    AND both ``AIFORGE_INGEST_URL`` and ``AIFORGE_INGEST_TOKEN`` are set.
    When disabled, no records are enqueued or transmitted.
    """
    global _CAPTURE_QUEUE, _FLUSH_THREAD, _STARTED
    if _STARTED:
        return
    if not _capture_enabled():
        # Capture is disabled by default; silently no-op.
        return
    url = _ingest_url()
    token = _ingest_token()
    if not url or not token:
        # Capture enabled but no ingestion endpoint configured; silently no-op.
        return
    _CAPTURE_QUEUE = queue.Queue(maxsize=queue_maxsize)
    _FLUSH_THREAD = threading.Thread(
        target=_flush_loop,
        args=(url, token),
        daemon=True,
        name="aiforge-capture-flush",
    )
    _FLUSH_THREAD.start()
    _STARTED = True


def enqueue(
    *,
    prediction_id: str,
    model_version: int | None,
    protocol: str,
    features_json: dict[str, Any] | None,
    prediction_value: dict[str, Any] | None,
    predicted_at: float,
) -> None:
    """Enqueue a sanitized prediction record. Never blocks, never raises.

    Drops the record (and increments ``aiforge_capture_dropped_total``) if the
    queue is full, so live inference is never degraded.
    """
    if _CAPTURE_QUEUE is None:
        return
    record = {
        "prediction_id": prediction_id,
        "model_version": model_version,
        "protocol": protocol,
        "features_json": features_json,
        "prediction_value": prediction_value,
        "predicted_at": predicted_at,
    }
    try:
        _CAPTURE_QUEUE.put_nowait(record)  # type: ignore[union-attr]
    except queue.Full:
        metrics.INFERENCE_CAPTURE_DROPPED_TOTAL.labels(
            deployment_id=_deployment_id()
        ).inc(1)


def shutdown() -> None:
    """Stop the flush thread (for tests / clean exit)."""
    global _FLUSH_THREAD, _STARTED
    if _FLUSH_THREAD is not None:
        _FLUSH_THREAD = None
    _STARTED = False

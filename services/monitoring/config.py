"""Configuration for the AIForge monitoring subsystem (Phase O0).

Reads environment variables with safe development defaults. No secrets are
stored here; ingest tokens, Grafana credentials, and webhook URLs are handled
by the application secret management in later phases.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _get_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class MonitoringConfig:
    """Runtime configuration for observability and ML monitoring.

    Attributes:
        prometheus_url: Base URL of the Prometheus server used by the
            server-side PromQL proxy (e.g. ``http://127.0.0.1:9090`` when
            accessed via ``kubectl port-forward`` on Docker Desktop K8s).
        scheduler_enabled: Whether the in-process Evidently evaluation
            scheduler runs inside the FastAPI lifespan. Disabled by default;
            enabled per-deployment once monitoring is configured.
        artifacts_dir: Local directory for monitoring artifacts (Evidently
            HTML/JSON report downloads, reference dataset snapshots) before
            they are promoted to MLflow or object storage.
    """

    prometheus_url: str
    scheduler_enabled: bool
    artifacts_dir: Path


def load_monitoring_config() -> MonitoringConfig:
    """Load monitoring configuration from the environment.

    Loads the repository ``.env`` file (same convention as ``db.config``),
    then resolves each setting with a safe default.
    """
    load_dotenv(_REPO_ROOT / ".env")

    return MonitoringConfig(
        prometheus_url=os.getenv("AIFORGE_PROMETHEUS_URL", "http://127.0.0.1:9090"),
        scheduler_enabled=_get_bool("AIFORGE_MONITORING_SCHEDULER_ENABLED", False),
        artifacts_dir=Path(
            os.getenv(
                "AIFORGE_MONITORING_ARTIFACTS_DIR",
                str(_REPO_ROOT / "services" / "monitoring" / "artifacts"),
            )
        ),
    )

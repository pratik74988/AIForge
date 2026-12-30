"""Pydantic contracts for AIForge monitoring entities (Phase O0).

These schemas are the request/response contracts for the future
``/api/monitoring/*`` endpoints (Phase O7). No routes are defined here;
this file only establishes the shared Pydantic models used by the
repository, services, and routes layers.

Follows the same style as ``services/projects/schemas.py``: Pydantic v2,
``extra="forbid"``, ``from_attributes`` on ORM-mapped responses.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Allowlisted Prometheus query ranges for the scoped metrics proxy (Section 9,
# Decision 9). Clients may only pass this value; every query also receives a
# server-injected, ownership-verified ``deployment_id`` filter.
MonitoringRange = Literal["15m", "1h", "6h", "24h", "7d"]


class SourceType(StrEnum):
    training_snapshot = "training_snapshot"
    manual_upload = "manual_upload"


class ReportType(StrEnum):
    data_quality = "data_quality"
    data_drift = "data_drift"
    prediction_drift = "prediction_drift"
    model_performance = "model_performance"
    full = "full"


class ReportStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ReportTrigger(StrEnum):
    manual = "manual"
    scheduled = "scheduled"


class AlertCategory(StrEnum):
    operational = "operational"
    data_drift = "data_drift"
    prediction_drift = "prediction_drift"
    model_performance = "model_performance"


class AlertOperator(StrEnum):
    gt = "gt"
    gte = "gte"
    lt = "lt"
    lte = "lte"


class AlertSeverity(StrEnum):
    info = "info"
    warning = "warning"
    critical = "critical"


class AlertStatus(StrEnum):
    FIRING = "FIRING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"


# ---------------------------------------------------------------------------
# Monitoring configuration
# ---------------------------------------------------------------------------


class MonitoringConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = Field(default=False)
    capture_enabled: bool = Field(default=False)
    capture_sampling_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    excluded_columns: list[str] = Field(default_factory=list)
    capture_features: bool = Field(default=False)
    schedule_interval_minutes: int = Field(default=60, ge=1)
    capture_retention_days: int = Field(default=30, ge=1)
    report_retention_days: int = Field(default=90, ge=1)
    reference_dataset_id: str | None = Field(default=None)


class MonitoringConfigCreate(MonitoringConfigBase):
    pass


class MonitoringConfigUpdate(MonitoringConfigBase):
    enabled: bool | None = None
    capture_enabled: bool | None = None
    capture_sampling_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    excluded_columns: list[str] | None = None
    capture_features: bool | None = None
    schedule_interval_minutes: int | None = Field(default=None, ge=1)
    capture_retention_days: int | None = Field(default=None, ge=1)
    report_retention_days: int | None = Field(default=None, ge=1)
    reference_dataset_id: str | None = None


class MonitoringConfigResponse(MonitoringConfigBase):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    deployment_id: str
    project_id: str
    user_id: str
    last_evaluated_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    # ``ingest_token_hash`` is intentionally never exposed in responses.


class IngestTokenRotateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str = Field(
        description="Raw per-deployment ingestion token, shown exactly once. "
        "Only the hash is stored in the database."
    )


# ---------------------------------------------------------------------------
# Reference datasets
# ---------------------------------------------------------------------------


class ReferenceDatasetBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=255)
    version: int = Field(default=1, ge=1)
    source_type: SourceType = Field(default=SourceType.training_snapshot)
    target_column: str | None = Field(default=None, max_length=255)
    task_type: str | None = Field(default=None, max_length=32)


class ReferenceDatasetCreate(ReferenceDatasetBase):
    pass


class ReferenceDatasetResponse(ReferenceDatasetBase):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    project_id: str
    user_id: str
    deployment_id: str | None = None
    artifact_uri: str
    fingerprint_sha256: str
    row_count: int
    schema_json: dict | None = None
    created_at: datetime


# ---------------------------------------------------------------------------
# Monitoring reports (Evidently evaluations)
# ---------------------------------------------------------------------------


class MonitoringReportBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_type: ReportType
    status: ReportStatus = Field(default=ReportStatus.PENDING)
    trigger: ReportTrigger
    window_start: datetime | None = None
    window_end: datetime | None = None
    reference_rows: int | None = Field(default=None, ge=0)
    current_rows: int | None = Field(default=None, ge=0)
    ground_truth_rows: int | None = Field(default=None, ge=0)
    drift_detected: bool | None = None
    drift_share: float | None = Field(default=None, ge=0.0, le=1.0)
    performance_degraded: bool | None = None
    summary_json: dict | None = None
    error_message: str | None = None


class MonitoringReportCreate(MonitoringReportBase):
    pass


class MonitoringReportResponse(MonitoringReportBase):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    deployment_id: str
    project_id: str
    user_id: str
    reference_dataset_id: str | None = None
    html_artifact_uri: str | None = None
    json_artifact_uri: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


# ---------------------------------------------------------------------------
# Alert rules and alert events
# ---------------------------------------------------------------------------


class AlertRuleBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=150)
    category: AlertCategory
    metric_key: str = Field(min_length=1, max_length=64)
    operator: AlertOperator
    threshold: float
    severity: AlertSeverity
    cooldown_minutes: int = Field(default=30, ge=0)
    enabled: bool = Field(default=True)


class AlertRuleCreate(AlertRuleBase):
    pass


class AlertRuleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=150)
    category: AlertCategory | None = None
    metric_key: str | None = Field(default=None, min_length=1, max_length=64)
    operator: AlertOperator | None = None
    threshold: float | None = None
    severity: AlertSeverity | None = None
    cooldown_minutes: int | None = Field(default=None, ge=0)
    enabled: bool | None = None


class AlertRuleResponse(AlertRuleBase):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    deployment_id: str
    project_id: str
    user_id: str
    last_triggered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class AlertEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    alert_rule_id: str
    deployment_id: str
    project_id: str
    user_id: str
    status: AlertStatus
    severity: AlertSeverity
    metric_value: float
    threshold: float
    message: str
    triggered_at: datetime
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None


# ---------------------------------------------------------------------------
# Prediction capture & ground-truth ingestion (Phase O5)
# ---------------------------------------------------------------------------


class IngestRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str | None = Field(
        default=None, max_length=128,
        description="Opaque prediction id. Auto-generated if omitted.",
    )
    model_version: int | None = None
    protocol: str | None = Field(default=None, max_length=16)
    features: dict | None = Field(
        default=None, description="PII-filtered feature payload."
    )
    prediction: dict | None = None
    predicted_at: datetime | None = None


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    records: list[IngestRecord] = Field(default_factory=list, max_length=1000)


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ingested: int
    dropped: int = 0


class GroundTruthCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction_id: str = Field(min_length=1, max_length=128)
    actual_value: dict | None = None


class GroundTruthResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    deployment_id: str
    prediction_id: str
    actual_value: dict | None
    recorded_at: datetime


# ---------------------------------------------------------------------------
# Operational metrics proxy (Phase O7)
# ---------------------------------------------------------------------------


class MetricPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp: float
    value: float


class DeploymentMetricsResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    range: MonitoringRange
    prometheus_available: bool
    error: str | None = None
    request_rate: float | None = None
    error_rate: float | None = None
    latency_p50: float | None = None
    latency_p95: float | None = None
    latency_p99: float | None = None
    cpu_usage: float | None = None
    memory_bytes: float | None = None
    pod_status: str = "unknown"
    series: dict[str, list[MetricPoint]] = Field(default_factory=dict)


DriftState = Literal["drift_detected", "no_drift", "inconclusive", "not_evaluated"]


class MonitoringSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str
    project_id: str
    kserve_deployment_name: str
    model_version: int
    deployment_status: str
    monitoring_config: MonitoringConfigResponse | None = None
    drift_status: str | None = None
    drift_state: DriftState
    latest_report_id: str | None = None
    latest_report_status: str | None = None
    latest_report_at: datetime | None = None
    latest_report_completed_at: datetime | None = None
    latest_report_summary: dict | None = None

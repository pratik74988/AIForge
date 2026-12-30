from __future__ import annotations

from datetime import datetime, timezone
import uuid

from sqlalchemy import (
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
    JSON,
    Float,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.base import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    email: Mapped[str] = mapped_column(
        String(320),
        nullable=False,
        unique=True,
        index=True,
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("true"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    projects: Mapped[list[Project]] = relationship(
        back_populates="owner",
        cascade="all, delete-orphan",
    )
    monitoring_configs: Mapped[list["MonitoringConfig"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    reference_datasets: Mapped[list["ReferenceDataset"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    prediction_records: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    monitoring_reports: Mapped[list["MonitoringReport"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    alert_rules: Mapped[list["AlertRule"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    alert_events: Mapped[list["AlertEvent"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class Project(Base):
    __tablename__ = "projects"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_projects_user_id_name"),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    owner: Mapped[User] = relationship(back_populates="projects")
    training_runs: Mapped[list[ProjectTrainingRun]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    registered_models: Mapped[list[RegisteredModelRecord]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    deployments: Mapped[list[DeploymentRecord]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    monitoring_configs: Mapped[list["MonitoringConfig"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    reference_datasets: Mapped[list["ReferenceDataset"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    prediction_records: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    monitoring_reports: Mapped[list["MonitoringReport"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    alert_rules: Mapped[list["AlertRule"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    alert_events: Mapped[list["AlertEvent"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )


class ProjectTrainingRun(Base):
    __tablename__ = "project_training_runs"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mlflow_run_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        unique=True,
        index=True,
    )
    experiment_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        default="RUNNING",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    project: Mapped[Project] = relationship(back_populates="training_runs")


class RegisteredModelRecord(Base):
    __tablename__ = "registered_models"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mlflow_model_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    project: Mapped[Project] = relationship(back_populates="registered_models")
    versions: Mapped[list[ModelVersionRecord]] = relationship(
        back_populates="registered_model",
        cascade="all, delete-orphan",
    )
    deployments: Mapped[list[DeploymentRecord]] = relationship(
        back_populates="registered_model",
    )


class ModelVersionRecord(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint(
            "registered_model_id",
            "version",
            name="uq_model_versions_model_version",
        ),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    registered_model_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("registered_models.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    source_run_id: Mapped[str] = mapped_column(
        String(128),
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    registered_model: Mapped[RegisteredModelRecord] = relationship(
        back_populates="versions",
    )


class DeploymentRecord(Base):
    __tablename__ = "deployments"
    __table_args__ = (
        Index(
            "ix_deployments_user_status_deleted",
            "user_id",
            "status",
            "deleted_at",
        ),
        Index(
            "uq_deployments_active_kserve_name",
            "namespace",
            "kserve_deployment_name",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
            sqlite_where=text("deleted_at IS NULL"),
        ),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    registered_model_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("registered_models.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    model_version: Mapped[int] = mapped_column(Integer, nullable=False)
    kserve_deployment_name: Mapped[str] = mapped_column(
        String(253),
        nullable=False,
        index=True,
    )
    namespace: Mapped[str] = mapped_column(
        String(63),
        nullable=False,
        default="default",
    )
    endpoint: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="PENDING",
        index=True,
    )
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    monitoring_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    reference_dataset_uri: Mapped[str | None] = mapped_column(
        String(512),
        nullable=True,
    )
    drift_status: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    performance_status: Mapped[str | None] = mapped_column(
        String(32),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )

    project: Mapped[Project] = relationship(back_populates="deployments")
    registered_model: Mapped[RegisteredModelRecord] = relationship(
        back_populates="deployments",
    )
    monitoring_config: Mapped["MonitoringConfig | None"] = relationship(
        back_populates="deployment", uselist=False, cascade="all, delete-orphan"
    )
    reference_datasets: Mapped[list["ReferenceDataset"]] = relationship(
        back_populates="deployment",
    )
    prediction_records: Mapped[list["PredictionRecord"]] = relationship(
        back_populates="deployment", cascade="all, delete-orphan"
    )
    ground_truth_records: Mapped[list["GroundTruthRecord"]] = relationship(
        back_populates="deployment", cascade="all, delete-orphan"
    )
    monitoring_reports: Mapped[list["MonitoringReport"]] = relationship(
        back_populates="deployment", cascade="all, delete-orphan"
    )
    alert_rules: Mapped[list["AlertRule"]] = relationship(
        back_populates="deployment", cascade="all, delete-orphan"
    )
    alert_events: Mapped[list["AlertEvent"]] = relationship(
        back_populates="deployment", cascade="all, delete-orphan"
    )


class ReferenceDataset(Base):
    __tablename__ = "reference_datasets"
    __table_args__ = (
        UniqueConstraint(
            "project_id",
            "name",
            "version",
            name="uq_reference_datasets_project_name_version",
        ),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    deployment_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    artifact_uri: Mapped[str] = mapped_column(String(1024), nullable=False)
    fingerprint_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    target_column: Mapped[str | None] = mapped_column(String(255), nullable=True)
    task_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    schema_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )

    project: Mapped[Project] = relationship(back_populates="reference_datasets")
    user: Mapped[User] = relationship(back_populates="reference_datasets")
    deployment: Mapped["DeploymentRecord | None"] = relationship(
        back_populates="reference_datasets"
    )
    monitoring_reports: Mapped[list["MonitoringReport"]] = relationship(
        back_populates="reference_dataset",
    )


class MonitoringConfig(Base):
    __tablename__ = "monitoring_configs"
    __table_args__ = (
        UniqueConstraint(
            "deployment_id",
            name="uq_monitoring_configs_deployment_id",
        ),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    capture_enabled: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    capture_sampling_rate: Mapped[float] = mapped_column(
        Float(),
        nullable=False,
        default=1.0,
        server_default=text("1.0"),
    )
    excluded_columns: Mapped[list[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        server_default=text("'[]'"),
    )
    capture_features: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )
    ingest_token_hash: Mapped[str | None] = mapped_column(
        String(255), nullable=True
    )
    reference_dataset_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("reference_datasets.id", ondelete="SET NULL"),
        nullable=True,
    )
    schedule_interval_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=60, server_default=text("60")
    )
    capture_retention_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=30, server_default=text("30")
    )
    report_retention_days: Mapped[int] = mapped_column(
        Integer, nullable=False, default=90, server_default=text("90")
    )
    last_evaluated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    deployment: Mapped[DeploymentRecord] = relationship(back_populates="monitoring_config")
    project: Mapped[Project] = relationship(back_populates="monitoring_configs")
    user: Mapped[User] = relationship(back_populates="monitoring_configs")


class PredictionRecord(Base):
    __tablename__ = "prediction_records"
    __table_args__ = (
        UniqueConstraint(
            "deployment_id",
            "prediction_id",
            name="uq_prediction_records_deployment_prediction",
        ),
        Index("ix_prediction_records_deployment_predicted_at", "deployment_id", "predicted_at"),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction_id: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    protocol: Mapped[str | None] = mapped_column(String(16), nullable=True)
    features_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    prediction_value: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

    deployment: Mapped[DeploymentRecord] = relationship(back_populates="prediction_records")
    project: Mapped[Project] = relationship(back_populates="prediction_records")
    user: Mapped[User] = relationship(back_populates="prediction_records")
    ground_truth_records: Mapped[list["GroundTruthRecord"]] = relationship(
        back_populates="prediction_record", cascade="all, delete-orphan"
    )


class GroundTruthRecord(Base):
    __tablename__ = "ground_truth_records"
    __table_args__ = (
        UniqueConstraint(
            "deployment_id",
            "prediction_id",
            name="uq_ground_truth_records_deployment_prediction",
        ),
    )

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction_record_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("prediction_records.id", ondelete="CASCADE"),
        nullable=False,
    )
    prediction_id: Mapped[str] = mapped_column(String(128), nullable=False)
    actual_value: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        default=_utcnow,
        server_default=func.now(),
    )

    deployment: Mapped[DeploymentRecord] = relationship(back_populates="ground_truth_records")
    prediction_record: Mapped[PredictionRecord] = relationship(back_populates="ground_truth_records")


class MonitoringReport(Base):
    __tablename__ = "monitoring_reports"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reference_dataset_id: Mapped[str | None] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("reference_datasets.id", ondelete="SET NULL"),
        nullable=True,
    )
    report_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="PENDING", server_default=text("'PENDING'")
    )
    trigger: Mapped[str] = mapped_column(String(32), nullable=False)
    window_start: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    window_end: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    reference_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    current_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ground_truth_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    drift_detected: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    drift_share: Mapped[float | None] = mapped_column(Float(), nullable=True)
    performance_degraded: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    summary_json: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    html_artifact_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    json_artifact_uri: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    __table_args__ = (
        Index("ix_monitoring_reports_deployment_created_at", "deployment_id", "created_at"),
    )

    deployment: Mapped[DeploymentRecord] = relationship(back_populates="monitoring_reports")
    project: Mapped[Project] = relationship(back_populates="monitoring_reports")
    user: Mapped[User] = relationship(back_populates="monitoring_reports")
    reference_dataset: Mapped["ReferenceDataset | None"] = relationship(
        back_populates="monitoring_reports"
    )


class AlertRule(Base):
    __tablename__ = "alert_rules"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    metric_key: Mapped[str] = mapped_column(String(64), nullable=False)
    operator: Mapped[str] = mapped_column(String(8), nullable=False)
    threshold: Mapped[float] = mapped_column(Float(), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    cooldown_minutes: Mapped[int] = mapped_column(
        Integer, nullable=False, default=30, server_default=text("30")
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    last_triggered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utcnow,
        onupdate=_utcnow,
        server_default=func.now(),
    )

    deployment: Mapped[DeploymentRecord] = relationship(back_populates="alert_rules")
    project: Mapped[Project] = relationship(back_populates="alert_rules")
    user: Mapped[User] = relationship(back_populates="alert_rules")
    alert_events: Mapped[list["AlertEvent"]] = relationship(
        back_populates="alert_rule", cascade="all, delete-orphan"
    )


class AlertEvent(Base):
    __tablename__ = "alert_events"

    id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        primary_key=True,
        default=_uuid_str,
    )
    alert_rule_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("alert_rules.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    deployment_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("deployments.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    project_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[str] = mapped_column(
        Uuid(as_uuid=False),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    metric_value: Mapped[float] = mapped_column(Float(), nullable=False)
    threshold: Mapped[float] = mapped_column(Float(), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    triggered_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
        default=_utcnow,
        server_default=func.now(),
    )
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    alert_rule: Mapped[AlertRule] = relationship(back_populates="alert_events")
    deployment: Mapped[DeploymentRecord] = relationship(back_populates="alert_events")
    project: Mapped[Project] = relationship(back_populates="alert_events")
    user: Mapped[User] = relationship(back_populates="alert_events")

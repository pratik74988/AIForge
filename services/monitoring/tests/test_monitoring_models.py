"""Phase O0 tests for the monitoring foundation.

Covers ORM CRUD, defaults, unique constraints, ownership scoping, and cascade
semantics for the seven new monitoring tables on SQLite, plus an Alembic
``upgrade -> downgrade -> upgrade`` roundtrip that preserves the existing
Phase 8 ``deployments`` monitoring columns.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from alembic import command
from alembic.config import Config

from db.base import Base
from db.models import (
    AlertEvent,
    AlertRule,
    DeploymentRecord,
    GroundTruthRecord,
    MonitoringConfig,
    MonitoringReport,
    PredictionRecord,
    Project,
    ReferenceDataset,
    RegisteredModelRecord,
    User,
)
from db.session import build_engine, reset_engine, session_scope

_SERVICES_DIR = Path(__file__).resolve().parents[2]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _create_core(session) -> tuple[User, Project, DeploymentRecord]:
    alice = User(email="alice@example.com", password_hash="hashed-pw")
    session.add(alice)
    session.flush()

    project = Project(user_id=alice.id, name="churn-prediction")
    session.add(project)
    session.flush()

    model = RegisteredModelRecord(
        project_id=project.id,
        user_id=alice.id,
        mlflow_model_name="aiforge-churn-model",
    )
    session.add(model)
    session.flush()

    deployment = DeploymentRecord(
        project_id=project.id,
        user_id=alice.id,
        registered_model_id=model.id,
        model_version=1,
        kserve_deployment_name="aiforge-churn-v1",
        status="READY",
    )
    session.add(deployment)
    session.flush()
    return alice, project, deployment


def _fresh_engine(tmp_path, monkeypatch, name: str):
    db_url = f"sqlite:///{(tmp_path / name).as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture
def session(tmp_path, monkeypatch):
    _fresh_engine(tmp_path, monkeypatch, "monitoring_models.db")
    try:
        with session_scope() as session:
            yield session
    finally:
        reset_engine()


def test_monitoring_tables_exist_and_deployment_keeps_phase8_columns(session):
    inspector = inspect(session.bind)
    tables = set(inspector.get_table_names())
    expected = {
        "reference_datasets",
        "monitoring_configs",
        "prediction_records",
        "ground_truth_records",
        "monitoring_reports",
        "alert_rules",
        "alert_events",
    }
    assert expected.issubset(tables), tables
    # Phase 8 columns preserved by the migration chain.
    deployment_columns = {col["name"] for col in inspector.get_columns("deployments")}
    for col in ("monitoring_enabled", "reference_dataset_uri", "drift_status", "performance_status"):
        assert col in deployment_columns, deployment_columns


def test_monitoring_config_crud_defaults_and_unique_deployment(session):
    alice, project, deployment = _create_core(session)

    config = MonitoringConfig(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
    )
    session.add(config)
    session.flush()

    assert config.id is not None
    assert config.enabled is False
    assert config.capture_enabled is False
    assert config.capture_sampling_rate == 1.0
    assert config.excluded_columns == []
    assert config.schedule_interval_minutes == 60
    assert config.created_at is not None
    assert config.updated_at is not None

    # Relationship back-populates.
    assert deployment.monitoring_config is config
    assert config.deployment is deployment

    # One config per deployment.
    with pytest.raises(IntegrityError):
        session.add(
            MonitoringConfig(
                deployment_id=deployment.id,
                project_id=project.id,
                user_id=alice.id,
            )
        )
        session.flush()
    session.rollback()


def test_monitoring_config_ownership_scoping(session):
    alice, project, deployment = _create_core(session)

    bob = User(email="bob@example.com", password_hash="hashed-pw")
    session.add(bob)
    session.flush()

    session.add(
        MonitoringConfig(
            deployment_id=deployment.id,
            project_id=project.id,
            user_id=alice.id,
            enabled=True,
        )
    )
    session.flush()

    from sqlalchemy import select

    alice_configs = session.execute(
        select(MonitoringConfig).where(MonitoringConfig.user_id == alice.id)
    ).scalars().all()
    bob_configs = session.execute(
        select(MonitoringConfig).where(MonitoringConfig.user_id == bob.id)
    ).scalars().all()
    assert len(alice_configs) == 1
    assert bob_configs == []


def test_reference_dataset_crud_and_unique_versioning(session):
    alice, project, deployment = _create_core(session)

    v1 = ReferenceDataset(
        project_id=project.id,
        user_id=alice.id,
        deployment_id=deployment.id,
        name="training-baseline",
        version=1,
        source_type="training_snapshot",
        artifact_uri="mlflow-artifacts://monitoring/reference/v1.parquet",
        fingerprint_sha256="a" * 64,
        row_count=1000,
        target_column="target",
        task_type="classification",
        schema_json={"target": "double"},
    )
    session.add(v1)
    session.flush()

    assert v1.version == 1
    assert v1.fingerprint_sha256 == "a" * 64

    # Same project/name/version is not allowed.
    with pytest.raises(IntegrityError):
        session.add(
            ReferenceDataset(
                project_id=project.id,
                user_id=alice.id,
                name="training-baseline",
                version=1,
                source_type="training_snapshot",
                artifact_uri="mlflow-artifacts://monitoring/reference/v1-dup.parquet",
                fingerprint_sha256="b" * 64,
                row_count=1000,
            )
        )
        session.flush()
    session.rollback()

    # New version of the same baseline is allowed.
    v2 = ReferenceDataset(
        project_id=project.id,
        user_id=alice.id,
        deployment_id=deployment.id,
        name="training-baseline",
        version=2,
        source_type="manual_upload",
        artifact_uri="mlflow-artifacts://monitoring/reference/v2.parquet",
        fingerprint_sha256="c" * 64,
        row_count=1000,
    )
    session.add(v2)
    session.flush()
    assert v2.id != v1.id


def test_prediction_record_crud_and_unique(session):
    alice, project, deployment = _create_core(session)

    expires = _utcnow() + timedelta(days=30)
    record = PredictionRecord(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        prediction_id="pred-001",
        model_version=1,
        protocol="v2",
        features_json={"age": 42},
        prediction_value={"label": 1},
        predicted_at=_utcnow(),
        expires_at=expires,
    )
    session.add(record)
    session.flush()

    assert record.prediction_id == "pred-001"
    assert record.deployment is deployment

    # Same deployment + prediction_id is not allowed.
    with pytest.raises(IntegrityError):
        session.add(
            PredictionRecord(
                deployment_id=deployment.id,
                project_id=project.id,
                user_id=alice.id,
                prediction_id="pred-001",
                predicted_at=_utcnow(),
                expires_at=expires,
            )
        )
        session.flush()
    session.rollback()


def test_ground_truth_record_links_prediction(session):
    alice, project, deployment = _create_core(session)

    record = PredictionRecord(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        prediction_id="pred-gt-1",
        predicted_at=_utcnow(),
        expires_at=_utcnow() + timedelta(days=30),
    )
    session.add(record)
    session.flush()

    truth = GroundTruthRecord(
        deployment_id=deployment.id,
        prediction_record_id=record.id,
        prediction_id="pred-gt-1",
        actual_value={"label": 1},
        recorded_at=_utcnow(),
    )
    session.add(truth)
    session.flush()

    assert truth.prediction_record is record
    assert record.ground_truth_records == [truth]

    # Same deployment + prediction_id not allowed.
    with pytest.raises(IntegrityError):
        session.add(
            GroundTruthRecord(
                deployment_id=deployment.id,
                prediction_id="pred-gt-1",
                actual_value={"label": 0},
                recorded_at=_utcnow(),
            )
        )
        session.flush()
    session.rollback()

    # Same prediction record can only be labeled once.
    record_two = PredictionRecord(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        prediction_id="pred-gt-2",
        predicted_at=_utcnow(),
        expires_at=_utcnow() + timedelta(days=30),
    )
    session.add(record_two)
    session.flush()
    session.add(
        GroundTruthRecord(
            deployment_id=deployment.id,
            prediction_record_id=record_two.id,
            prediction_id="pred-gt-2",
            actual_value={"label": 0},
            recorded_at=_utcnow(),
        )
    )
    session.flush()

    with pytest.raises(IntegrityError):
        session.add(
            GroundTruthRecord(
                deployment_id=deployment.id,
                prediction_record_id=record_two.id,
                prediction_id="pred-gt-2",
                actual_value={"label": 1},
                recorded_at=_utcnow(),
            )
        )
        session.flush()
    session.rollback()


def test_monitoring_report_crud(session):
    alice, project, deployment = _create_core(session)

    report = MonitoringReport(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        reference_dataset_id=None,
        report_type="data_drift",
        status="RUNNING",
        trigger="manual",
        window_start=_utcnow() - timedelta(hours=1),
        window_end=_utcnow(),
        reference_rows=1000,
        current_rows=950,
        drift_detected=True,
        drift_share=0.17,
        summary_json={"drifted_columns": ["age"]},
    )
    session.add(report)
    session.flush()

    assert report.status == "RUNNING"
    assert report.drift_share == 0.17
    assert report.completed_at is None

    report.status = "COMPLETED"
    report.completed_at = _utcnow()
    session.flush()
    assert report.status == "COMPLETED"


def test_alert_rule_and_event_crud(session):
    alice, project, deployment = _create_core(session)

    rule = AlertRule(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        name="High error rate",
        category="operational",
        metric_key="error_rate",
        operator="gt",
        threshold=0.05,
        severity="warning",
    )
    session.add(rule)
    session.flush()

    event = AlertEvent(
        alert_rule_id=rule.id,
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        status="FIRING",
        severity="warning",
        metric_value=0.12,
        threshold=0.05,
        message="error_rate 0.12 > 0.05",
        triggered_at=_utcnow(),
    )
    session.add(event)
    session.flush()

    assert rule.alert_events == [event]
    assert event.alert_rule is rule


def test_deployment_delete_cascades_owned_monitoring_records(session):
    alice, project, deployment = _create_core(session)

    config = MonitoringConfig(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        enabled=True,
    )
    session.add(config)
    report = MonitoringReport(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        report_type="data_quality",
        status="PENDING",
        trigger="manual",
    )
    session.add(report)
    rule = AlertRule(
        deployment_id=deployment.id,
        project_id=project.id,
        user_id=alice.id,
        name="rule",
        category="operational",
        metric_key="error_rate",
        operator="gt",
        threshold=0.5,
        severity="info",
    )
    session.add(rule)
    session.flush()

    config_id, report_id, rule_id = config.id, report.id, rule.id

    session.delete(deployment)
    session.flush()

    from sqlalchemy import select

    assert session.execute(select(MonitoringConfig).where(MonitoringConfig.id == config_id)).scalar_one_or_none() is None
    assert session.execute(select(MonitoringReport).where(MonitoringReport.id == report_id)).scalar_one_or_none() is None
    assert session.execute(select(AlertRule).where(AlertRule.id == rule_id)).scalar_one_or_none() is None
    # The deployment itself is gone.
    assert session.get(DeploymentRecord, deployment.id) is None


def test_alembic_monitoring_migration_roundtrip_sqlite(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'alembic_roundtrip.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()

    cfg = Config(str(_SERVICES_DIR / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "head")
    # Downgrade only the new monitoring migration, keeping Phase 8 columns.
    command.downgrade(cfg, "a1b2c3d4e5f6")
    command.upgrade(cfg, "head")

    engine = build_engine(db_url)
    try:
        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        expected = {
            "users",
            "projects",
            "deployments",
            "reference_datasets",
            "monitoring_configs",
            "prediction_records",
            "ground_truth_records",
            "monitoring_reports",
            "alert_rules",
            "alert_events",
        }
        assert expected.issubset(tables), tables
        deployment_columns = {col["name"] for col in inspector.get_columns("deployments")}
        for col in ("monitoring_enabled", "reference_dataset_uri", "drift_status", "performance_status"):
            assert col in deployment_columns, deployment_columns
        config_columns = {col["name"] for col in inspector.get_columns("monitoring_configs")}
        assert "capture_features" in config_columns, config_columns
    finally:
        engine.dispose()
        reset_engine()

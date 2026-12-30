"""Ownership-scoped repository for monitoring entities (Phase O0).

Every lookup filters on the verified ``user_id`` so cross-tenant access
returns ``None`` (mapped to ``404`` by the API layer in later phases). The
repository never accepts raw PromQL and never handles secrets in plain text:
ingest tokens are stored hashed.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from secrets import token_urlsafe
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.models import (
    AlertEvent,
    AlertRule,
    GroundTruthRecord,
    MonitoringConfig,
    MonitoringReport,
    PredictionRecord,
    ReferenceDataset,
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _hash_ingest_token(raw_token: str) -> str:
    return sha256(raw_token.encode("utf-8")).hexdigest()


class MonitoringRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    # ------------------------------------------------------------------
    # Monitoring configuration (one per deployment)
    # ------------------------------------------------------------------

    def get_config_by_deployment(
        self, deployment_id: str, user_id: str
    ) -> MonitoringConfig | None:
        stmt = select(MonitoringConfig).where(
            MonitoringConfig.deployment_id == deployment_id,
            MonitoringConfig.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def create_config(
        self,
        *,
        deployment_id: str,
        project_id: str,
        user_id: str,
        enabled: bool = False,
        capture_enabled: bool = False,
        capture_sampling_rate: float = 1.0,
        excluded_columns: list[str] | None = None,
        schedule_interval_minutes: int = 60,
        capture_retention_days: int = 30,
        report_retention_days: int = 90,
        reference_dataset_id: str | None = None,
    ) -> MonitoringConfig:
        config = MonitoringConfig(
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            enabled=enabled,
            capture_enabled=capture_enabled,
            capture_sampling_rate=capture_sampling_rate,
            excluded_columns=excluded_columns or [],
            schedule_interval_minutes=schedule_interval_minutes,
            capture_retention_days=capture_retention_days,
            report_retention_days=report_retention_days,
            reference_dataset_id=reference_dataset_id,
        )
        self.session.add(config)
        self.session.flush()
        return config

    def update_config(
        self,
        deployment_id: str,
        user_id: str,
        **changes,
    ) -> MonitoringConfig | None:
        config = self.get_config_by_deployment(deployment_id, user_id)
        if config is None:
            return None
        for field, value in changes.items():
            if hasattr(config, field):
                setattr(config, field, value)
        self.session.commit()
        return config

    def rotate_ingest_token(
        self, deployment_id: str, project_id: str, user_id: str
    ) -> str:
        """Generate a new raw ingest token, store its hash, return the raw token once.

        Creates a disabled config when none exists yet so the token is bound to
        the deployment before capture is enabled.
        """
        raw_token = token_urlsafe(32)
        config = self.get_config_by_deployment(deployment_id, user_id)
        if config is None:
            config = self.create_config(
                deployment_id=deployment_id,
                project_id=project_id,
                user_id=user_id,
            )
        config.ingest_token_hash = _hash_ingest_token(raw_token)
        self.session.commit()
        return raw_token

    # ------------------------------------------------------------------
    # Reference datasets
    # ------------------------------------------------------------------

    def list_reference_datasets(
        self,
        project_id: str,
        user_id: str,
        deployment_id: str | None = None,
    ) -> list[ReferenceDataset]:
        stmt = select(ReferenceDataset).where(
            ReferenceDataset.project_id == project_id,
            ReferenceDataset.user_id == user_id,
        )
        if deployment_id is not None:
            stmt = stmt.where(ReferenceDataset.deployment_id == deployment_id)
        stmt = stmt.order_by(ReferenceDataset.name, ReferenceDataset.version)
        return list(self.session.execute(stmt).scalars().all())

    def get_reference_dataset(
        self, reference_dataset_id: str, user_id: str
    ) -> ReferenceDataset | None:
        stmt = select(ReferenceDataset).where(
            ReferenceDataset.id == reference_dataset_id,
            ReferenceDataset.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def create_reference_dataset(
        self,
        *,
        project_id: str,
        user_id: str,
        name: str,
        version: int = 1,
        source_type: str = "training_snapshot",
        deployment_id: str | None = None,
        artifact_uri: str,
        fingerprint_sha256: str,
        row_count: int,
        target_column: str | None = None,
        task_type: str | None = None,
        schema_json: dict | None = None,
    ) -> ReferenceDataset:
        dataset = ReferenceDataset(
            project_id=project_id,
            user_id=user_id,
            deployment_id=deployment_id,
            name=name,
            version=version,
            source_type=source_type,
            artifact_uri=artifact_uri,
            fingerprint_sha256=fingerprint_sha256,
            row_count=row_count,
            target_column=target_column,
            task_type=task_type,
            schema_json=schema_json,
        )
        self.session.add(dataset)
        self.session.flush()
        return dataset

    # ------------------------------------------------------------------
    # Monitoring reports
    # ------------------------------------------------------------------

    def create_report(
        self,
        *,
        deployment_id: str,
        project_id: str,
        user_id: str,
        report_type: str,
        trigger: str,
        reference_dataset_id: str | None = None,
        status: str = "PENDING",
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        reference_rows: int | None = None,
        current_rows: int | None = None,
        ground_truth_rows: int | None = None,
        drift_detected: bool | None = None,
        drift_share: float | None = None,
        performance_degraded: bool | None = None,
        summary_json: dict | None = None,
        html_artifact_uri: str | None = None,
        json_artifact_uri: str | None = None,
        error_message: str | None = None,
        completed_at: datetime | None = None,
    ) -> MonitoringReport:
        report = MonitoringReport(
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            reference_dataset_id=reference_dataset_id,
            report_type=report_type,
            status=status,
            trigger=trigger,
            window_start=window_start,
            window_end=window_end,
            reference_rows=reference_rows,
            current_rows=current_rows,
            ground_truth_rows=ground_truth_rows,
            drift_detected=drift_detected,
            drift_share=drift_share,
            performance_degraded=performance_degraded,
            summary_json=summary_json,
            html_artifact_uri=html_artifact_uri,
            json_artifact_uri=json_artifact_uri,
            error_message=error_message,
            completed_at=completed_at,
        )
        self.session.add(report)
        self.session.flush()
        return report

    def get_report(self, report_id: str, user_id: str) -> MonitoringReport | None:
        stmt = select(MonitoringReport).where(
            MonitoringReport.id == report_id,
            MonitoringReport.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def list_reports(
        self,
        deployment_id: str,
        user_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[MonitoringReport]:
        stmt = (
            select(MonitoringReport)
            .where(
                MonitoringReport.deployment_id == deployment_id,
                MonitoringReport.user_id == user_id,
            )
            .order_by(MonitoringReport.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.execute(stmt).scalars().all())

    def update_report(
        self,
        report_id: str,
        user_id: str,
        **changes,
    ) -> MonitoringReport | None:
        report = self.get_report(report_id, user_id)
        if report is None:
            return None
        for field, value in changes.items():
            if hasattr(report, field):
                setattr(report, field, value)
        self.session.flush()
        return report

    # ------------------------------------------------------------------
    # Alert rules and events
    # ------------------------------------------------------------------

    def list_alert_rules(
        self, deployment_id: str, user_id: str
    ) -> list[AlertRule]:
        stmt = (
            select(AlertRule)
            .where(
                AlertRule.deployment_id == deployment_id,
                AlertRule.user_id == user_id,
            )
            .order_by(AlertRule.created_at.desc())
        )
        return list(self.session.execute(stmt).scalars().all())

    def get_alert_rule(self, rule_id: str, user_id: str) -> AlertRule | None:
        stmt = select(AlertRule).where(
            AlertRule.id == rule_id,
            AlertRule.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def create_alert_rule(
        self,
        *,
        deployment_id: str,
        project_id: str,
        user_id: str,
        name: str,
        category: str,
        metric_key: str,
        operator: str,
        threshold: float,
        severity: str,
        cooldown_minutes: int = 30,
        enabled: bool = True,
    ) -> AlertRule:
        rule = AlertRule(
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            name=name,
            category=category,
            metric_key=metric_key,
            operator=operator,
            threshold=threshold,
            severity=severity,
            cooldown_minutes=cooldown_minutes,
            enabled=enabled,
        )
        self.session.add(rule)
        self.session.flush()
        return rule

    def update_alert_rule(
        self, rule_id: str, user_id: str, **changes
    ) -> AlertRule | None:
        rule = self.get_alert_rule(rule_id, user_id)
        if rule is None:
            return None
        for field, value in changes.items():
            if hasattr(rule, field):
                setattr(rule, field, value)
        self.session.flush()
        return rule

    def delete_alert_rule(self, rule_id: str, user_id: str) -> bool:
        rule = self.get_alert_rule(rule_id, user_id)
        if rule is None:
            return False
        self.session.delete(rule)
        self.session.flush()
        return True

    def create_alert_event(
        self,
        *,
        alert_rule_id: str,
        deployment_id: str,
        project_id: str,
        user_id: str,
        status: str,
        severity: str,
        metric_value: float,
        threshold: float,
        message: str,
        triggered_at: datetime | None = None,
    ) -> AlertEvent:
        event = AlertEvent(
            alert_rule_id=alert_rule_id,
            deployment_id=deployment_id,
            project_id=project_id,
            user_id=user_id,
            status=status,
            severity=severity,
            metric_value=metric_value,
            threshold=threshold,
            message=message,
            triggered_at=triggered_at or _utcnow(),
        )
        self.session.add(event)
        self.session.flush()
        return event

    def list_alert_events(
        self,
        deployment_id: str,
        user_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AlertEvent]:
        stmt = (
            select(AlertEvent)
            .where(
                AlertEvent.deployment_id == deployment_id,
                AlertEvent.user_id == user_id,
            )
            .order_by(AlertEvent.triggered_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.execute(stmt).scalars().all())

    # ------------------------------------------------------------------
    # Prediction capture (Phase O5)
    # ------------------------------------------------------------------

    def create_prediction_records(
        self,
        *,
        deployment_id: str,
        project_id: str,
        user_id: str,
        records: list[dict],
    ) -> list[PredictionRecord]:
        """Batch-insert sanitized prediction records.

        Each dict in ``records`` must contain: ``prediction_id``,
        ``model_version``, ``protocol``, ``features_json``,
        ``prediction_value``, ``predicted_at``, ``expires_at``.
        """
        created: list[PredictionRecord] = []
        for record in records:
            pred = PredictionRecord(
                deployment_id=deployment_id,
                project_id=project_id,
                user_id=user_id,
                prediction_id=record["prediction_id"],
                model_version=record.get("model_version"),
                protocol=record.get("protocol"),
                features_json=record.get("features_json"),
                prediction_value=record.get("prediction_value"),
                predicted_at=record["predicted_at"],
                expires_at=record["expires_at"],
            )
            self.session.add(pred)
            created.append(pred)
        self.session.flush()
        self.session.commit()
        return created

    def get_prediction_record_by_id(
        self, deployment_id: str, prediction_id: str, user_id: str
    ) -> PredictionRecord | None:
        stmt = select(PredictionRecord).where(
            PredictionRecord.deployment_id == deployment_id,
            PredictionRecord.prediction_id == prediction_id,
            PredictionRecord.user_id == user_id,
        )
        return self.session.execute(stmt).scalar_one_or_none()

    def create_ground_truth_record(
        self,
        *,
        deployment_id: str,
        prediction_id: str,
        actual_value: dict | None,
        user_id: str,
    ) -> GroundTruthRecord | None:
        """Record a ground-truth label for an existing prediction.

        Returns ``None`` if the prediction record is not found or already
        labeled (the ``prediction_record_id`` unique constraint prevents
        double-labeling).
        """
        pred = self.get_prediction_record_by_id(
            deployment_id, prediction_id, user_id
        )
        if pred is None:
            return None

        event = GroundTruthRecord(
            deployment_id=deployment_id,
            prediction_record_id=pred.id,
            prediction_id=prediction_id,
            actual_value=actual_value,
            recorded_at=_utcnow(),
        )
        self.session.add(event)
        try:
            self.session.flush()
            self.session.commit()
        except IntegrityError:
            self.session.rollback()
            return None
        return event

    # ------------------------------------------------------------------
    # Convenience accessor used by callers that already hold a session
    # ------------------------------------------------------------------

    @classmethod
    def from_session(cls, session: Session) -> "MonitoringRepository":
        return cls(session)

from __future__ import annotations

import os
import threading
import uuid
from collections import defaultdict

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from db.models import DeploymentRecord, User

ACTIVE_QUOTA_STATUSES = ("PENDING", "STAGING", "DEPLOYING", "READY")
_ACTIVE_NAME_CONSTRAINT = "uq_deployments_active_kserve_name"

_SQLITE_USER_LOCKS_GUARD = threading.Lock()
_SQLITE_USER_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)


class DeploymentQuotaExceededError(Exception):
    """Raised when a user attempts to exceed their active deployment limit."""

    def __init__(self, *, limit: int, active_count: int) -> None:
        self.limit = limit
        self.active_count = active_count
        self.message = (
            f"You have reached your active deployment limit of {limit}. "
            "Delete an existing deployment before creating another."
        )
        super().__init__(self.message)


class DeploymentNameConflictError(Exception):
    """Raised when an active deployment name is already reserved in the namespace."""

    def __init__(self, *, deployment_name: str, namespace: str) -> None:
        self.deployment_name = deployment_name
        self.namespace = namespace
        self.message = (
            f"Deployment '{deployment_name}' already exists in namespace '{namespace}'."
        )
        super().__init__(self.message)


def _is_active_name_unique_violation(exc: IntegrityError) -> bool:
    """Match only the active deployment name uniqueness constraint."""
    orig = exc.orig
    constraint = getattr(getattr(orig, "diag", None), "constraint_name", None)
    if constraint is not None:
        return constraint == _ACTIVE_NAME_CONSTRAINT

    detail = str(orig or exc)
    return (
        _ACTIVE_NAME_CONSTRAINT in detail
        or "UNIQUE constraint failed: deployments.namespace, deployments.kserve_deployment_name"
        in detail
    )


def get_max_active_deployments_per_user() -> int:
    """Return the configured per-user active deployment quota (default: 2)."""
    raw = os.getenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2").strip()
    try:
        value = int(raw)
    except ValueError:
        value = 2
    return max(1, value)


def _get_sqlite_lock(user_id: str) -> threading.Lock:
    with _SQLITE_USER_LOCKS_GUARD:
        return _SQLITE_USER_LOCKS[user_id]


def get_user_active_deployment_count(db: Session, user_id: str) -> int:
    """Count active (non-deleted, non-failed, non-timeout) deployments across all projects."""
    count = db.scalar(
        select(func.count(DeploymentRecord.id)).where(
            DeploymentRecord.user_id == user_id,
            DeploymentRecord.deleted_at.is_(None),
            DeploymentRecord.status.in_(ACTIVE_QUOTA_STATUSES),
        )
    )
    return int(count or 0)


def reserve_deployment_slot(
    db: Session,
    *,
    user_id: str,
    project_id: str,
    registered_model_id: str,
    model_version: int,
    kserve_deployment_name: str,
    namespace: str,
    limit: int | None = None,
) -> DeploymentRecord:
    """Atomically verify quota and reserve a PENDING deployment record."""
    effective_limit = limit if limit is not None else get_max_active_deployments_per_user()
    dialect = db.get_bind().dialect.name

    def _reserve_locked() -> DeploymentRecord:
        # Row-level lock on the user row serializes concurrent requests in PostgreSQL.
        stmt = select(User.id).where(User.id == user_id)
        if dialect == "postgresql":
            stmt = stmt.with_for_update()
        db.execute(stmt).first()

        # Check if this deployment name is already active in the namespace.
        existing = db.scalar(
            select(DeploymentRecord).where(
                DeploymentRecord.namespace == namespace,
                DeploymentRecord.kserve_deployment_name == kserve_deployment_name,
                DeploymentRecord.deleted_at.is_(None),
            )
        )
        if existing is not None:
            if (
                existing.user_id == user_id
                and existing.registered_model_id == registered_model_id
                and existing.model_version == model_version
                and existing.status in ACTIVE_QUOTA_STATUSES
            ):
                return existing
            raise FileExistsError(
                f"Deployment '{kserve_deployment_name}' already exists in namespace '{namespace}'."
            )

        active_count = get_user_active_deployment_count(db, user_id)
        if active_count >= effective_limit:
            raise DeploymentQuotaExceededError(
                limit=effective_limit,
                active_count=active_count,
            )

        record = DeploymentRecord(
            id=str(uuid.uuid4()),
            project_id=project_id,
            user_id=user_id,
            registered_model_id=registered_model_id,
            model_version=model_version,
            kserve_deployment_name=kserve_deployment_name,
            namespace=namespace,
            status="PENDING",
        )
        db.add(record)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            if _is_active_name_unique_violation(exc):
                raise DeploymentNameConflictError(
                    deployment_name=kserve_deployment_name,
                    namespace=namespace,
                ) from exc
            raise
        db.refresh(record)
        return record

    if dialect == "sqlite":
        with _get_sqlite_lock(user_id):
            return _reserve_locked()
    return _reserve_locked()


def release_deployment_reservation(
    db: Session,
    record: DeploymentRecord,
    *,
    failure_reason: str | None = None,
) -> None:
    """Release a reserved quota slot when deployment start fails."""
    record.status = "FAILED"
    record.failure_reason = failure_reason
    db.commit()


def remove_failed_reservation(db: Session, record: DeploymentRecord) -> None:
    """Delete an unstarted reservation row when deployment fails validation/conflict."""
    db.delete(record)
    db.commit()

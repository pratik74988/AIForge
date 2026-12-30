import uuid
from hashlib import sha256
from unittest.mock import MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from db.base import Base
from db.models import (
    DeploymentRecord,
    MonitoringConfig,
    Project,
    RegisteredModelRecord,
    User,
)
from db.session import build_engine, reset_engine, session_scope
from serving.models import DeploymentInfo, DeploymentRequest
from serving.serving_service import DeploymentTracker, ServingService


@pytest.fixture
def deployment_env(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'monitoring_lookup.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    user_id = str(uuid.uuid4())
    project_id = str(uuid.uuid4())
    model_id = str(uuid.uuid4())
    deployment_id = str(uuid.uuid4())

    with session_scope() as db:
        db.add(User(id=user_id, email="owner@example.com", password_hash="hash"))
        db.add(Project(id=project_id, user_id=user_id, name="default"))
        db.add(
            RegisteredModelRecord(
                id=model_id,
                project_id=project_id,
                user_id=user_id,
                mlflow_model_name="test-model",
            )
        )
        db.add(
            DeploymentRecord(
                id=deployment_id,
                project_id=project_id,
                user_id=user_id,
                registered_model_id=model_id,
                model_version=1,
                kserve_deployment_name="test-deployment",
                namespace="default",
                status="PENDING",
            )
        )

    yield deployment_id, project_id, user_id
    reset_engine()


def _make_service(deployment_id):
    resolver = MagicMock()
    stager = MagicMock()
    deployer = MagicMock()
    stager.stage_model.return_value = "pvc://aiforge-model-artifacts/test-deployment"
    deployer.deploy.return_value = DeploymentInfo(
        deployment_name="test-deployment",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deployment",
        status="READY",
    )
    tracker = DeploymentTracker()
    tracker.upsert(
        DeploymentInfo(
            deployment_id=deployment_id,
            deployment_name="test-deployment",
            namespace="default",
            model_name="test-model",
            model_version=1,
            model_uri="models:/test-model/1",
            storage_uri="",
            status="PENDING",
        )
    )
    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
        deployment_tracker=tracker,
    )
    return service, tracker, deployer


def _request(deployment_id):
    return DeploymentRequest(
        model_name="test-model",
        version=1,
        deployment_name="test-deployment",
        deployment_id=deployment_id,
    )


def test_missing_monitoring_config_uses_defaults(deployment_env):
    deployment_id, _, _ = deployment_env
    service, tracker, deployer = _make_service(deployment_id)

    service._run_deployment_job(_request(deployment_id), 1, "models:/test-model/1")

    kwargs = deployer.deploy.call_args.kwargs
    assert kwargs["capture_enabled"] is False
    assert kwargs["capture_features_enabled"] is False
    assert kwargs["excluded_columns"] is None
    assert kwargs["ingest_token"] is None
    assert tracker.get("default", "test-deployment").status == "READY"


def test_monitoring_config_generates_ingest_token_and_passes_capture_settings(
    deployment_env,
):
    deployment_id, project_id, user_id = deployment_env
    service, tracker, deployer = _make_service(deployment_id)

    with session_scope() as db:
        db.add(
            MonitoringConfig(
                deployment_id=deployment_id,
                project_id=project_id,
                user_id=user_id,
                enabled=True,
                capture_enabled=True,
                capture_features=True,
                excluded_columns=["email", "phone"],
                ingest_token_hash=None,
            )
        )

    service._run_deployment_job(_request(deployment_id), 1, "models:/test-model/1")

    kwargs = deployer.deploy.call_args.kwargs
    assert kwargs["capture_enabled"] is True
    assert kwargs["capture_features_enabled"] is True
    assert kwargs["excluded_columns"] == ["email", "phone"]
    ingest_token = kwargs["ingest_token"]
    assert isinstance(ingest_token, str) and len(ingest_token) > 0
    assert tracker.get("default", "test-deployment").status == "READY"

    with session_scope() as db:
        config = db.execute(
            select(MonitoringConfig).where(
                MonitoringConfig.deployment_id == deployment_id
            )
        ).scalar_one()
        assert config.ingest_token_hash == sha256(ingest_token.encode("utf-8")).hexdigest()


def test_database_error_propagates_to_deployment_failure_handler(
    deployment_env, monkeypatch
):
    deployment_id, _, _ = deployment_env
    service, tracker, deployer = _make_service(deployment_id)

    def _broken_session_scope():
        raise OperationalError(
            "SELECT monitoring_configs",
            {},
            RuntimeError("database is locked"),
        )

    monkeypatch.setattr("db.session.session_scope", _broken_session_scope)

    service._run_deployment_job(_request(deployment_id), 1, "models:/test-model/1")

    deployer.deploy.assert_not_called()
    tracked = tracker.get("default", "test-deployment")
    assert tracked.status == "FAILED"
    assert "database is locked" in tracked.failure_reason

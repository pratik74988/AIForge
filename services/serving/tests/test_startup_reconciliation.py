from unittest.mock import MagicMock
import time
import uuid
import pytest

from kubernetes.client.exceptions import ApiException
from db.base import Base
from db.session import build_engine, reset_engine, session_scope
from db.models import User, Project, RegisteredModelRecord, ModelVersionRecord, DeploymentRecord
from serving.models import DeploymentInfo, DeploymentRequest, DeploymentStatus
from serving.serving_service import ServingService, DeploymentTracker
from registry.models import ModelVersion


@pytest.fixture
def db_session(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'reconcile.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()
    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with session_scope() as session:
        user = User(id=str(uuid.uuid4()), email="test@example.com", password_hash="hash")
        project = Project(id=str(uuid.uuid4()), user_id=user.id, name="default")
        model = RegisteredModelRecord(
            id=str(uuid.uuid4()),
            project_id=project.id,
            user_id=user.id,
            mlflow_model_name="test-model",
        )
        version_rec = ModelVersionRecord(
            id=str(uuid.uuid4()),
            registered_model_id=model.id,
            version=1,
            source_run_id="run-1",
        )
        session.add_all([user, project, model, version_rec])
        session.commit()

        yield session, user.id, project.id, model.id

    reset_engine()


@pytest.fixture
def service_components():
    resolver = MagicMock()
    stager = MagicMock()
    deployer = MagicMock()

    model_version = ModelVersion(
        name="test-model",
        version=1,
        status="READY",
        source_run_id="run-1",
        source_experiment_id="1",
        source="runs:/run-1/model",
        model_uri="models:/test-model/1",
    )
    resolver.resolve.return_value = model_version
    resolver.registry.get_model_version.return_value = model_version
    stager.stage_model.return_value = "pvc://aiforge-model-artifacts/test-deploy"

    service = ServingService(
        registry_resolver=resolver,
        artifact_stager=stager,
        model_deployer=deployer,
        deployment_tracker=DeploymentTracker(),
        poll_interval_seconds=0.01,
    )
    return service, resolver, stager, deployer


def test_reconcile_ready_kserve_resource(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="READY",
        endpoint="http://test-deploy.default.example.com",
    )

    reconciled = service.reconcile_startups(session)
    assert len(reconciled) == 1
    assert reconciled[0].status == "READY"
    assert reconciled[0].endpoint == "http://test-deploy.default.example.com"
    assert record.status == "READY"


def test_reconcile_provisioning_kserve_resource(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="DEPLOYING",
        status_message="Provisioning KServe predictor.",
    )

    reconciled = service.reconcile_startups(session)
    assert len(reconciled) == 1
    assert reconciled[0].status == "DEPLOYING"


def test_reconcile_failed_kserve_resource(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="FAILED",
        failure_reason="OOMKilled",
    )

    reconciled = service.reconcile_startups(session)
    assert len(reconciled) == 1
    assert reconciled[0].status == "FAILED"
    assert reconciled[0].failure_reason == "OOMKilled"
    assert record.status == "FAILED"


def test_reconcile_missing_resource_interrupted_staging(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, stager, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="STAGING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.side_effect = LookupError("Not found")
    deployer.deploy.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="DEPLOYING",
    )

    reconciled = service.reconcile_startups(session)
    for _ in range(50):
        if stager.stage_model.called and deployer.deploy.called:
            break
        time.sleep(0.02)

    assert len(reconciled) == 1
    stager.stage_model.assert_called()
    deployer.deploy.assert_called()


def test_reconcile_temporary_kubernetes_api_failure(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.side_effect = ApiException(status=503, reason="Service Unavailable")

    reconciled = service.reconcile_startups(session)
    assert len(reconciled) == 1
    assert record.status == "DEPLOYING"


def test_reconcile_duplicate_recovery_attempts(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    deployer.get_deployment.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="READY",
        endpoint="http://endpoint",
    )

    reconciled_first = service.reconcile_startups(session)
    reconciled_second = service.reconcile_startups(session)
    assert len(reconciled_first) == 1
    assert reconciled_second == []


def test_quota_remains_correct_after_recovery(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    from serving.quota import get_user_active_deployment_count

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="DEPLOYING",
    )
    session.add(record)
    session.commit()

    count_before = get_user_active_deployment_count(session, user_id)
    assert count_before == 1

    deployer.get_deployment.return_value = DeploymentInfo(
        deployment_name="test-deploy",
        namespace="default",
        model_name="test-model",
        model_version=1,
        model_uri="models:/test-model/1",
        storage_uri="pvc://aiforge-model-artifacts/test-deploy",
        status="DEPLOYING",
    )

    service.reconcile_startups(session)
    count_after = get_user_active_deployment_count(session, user_id)
    assert count_after == 1


def test_terminal_deployments_not_restarted(db_session, service_components):
    session, user_id, project_id, model_id = db_session
    service, _, _, deployer = service_components

    dep_id = str(uuid.uuid4())
    record = DeploymentRecord(
        id=dep_id,
        project_id=project_id,
        user_id=user_id,
        registered_model_id=model_id,
        model_version=1,
        kserve_deployment_name="test-deploy",
        namespace="default",
        status="READY",
        endpoint="http://ready",
    )
    session.add(record)
    session.commit()

    reconciled = service.reconcile_startups(session)
    assert reconciled == []
    deployer.get_deployment.assert_not_called()

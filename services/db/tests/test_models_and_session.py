import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError

from api.main import app
from db.base import Base
from db.config import normalize_database_url
from db.models import (
    DeploymentRecord,
    ModelVersionRecord,
    Project,
    ProjectTrainingRun,
    RegisteredModelRecord,
    User,
)
from db.session import build_engine, get_db, reset_engine, session_scope


def test_normalize_database_url_converts_postgres_schemes():
    assert normalize_database_url("postgres://u:p@host:5432/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("postgresql://u:p@host:5432/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("postgresql+psycopg://u:p@host:5432/db") == (
        "postgresql+psycopg://u:p@host:5432/db"
    )


def test_orm_models_relationships_and_constraints(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'test_app.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()

    engine = build_engine(db_url)
    Base.metadata.create_all(engine)

    with session_scope() as session:
        user = User(email="alice@example.com", password_hash="hashed-pw")
        session.add(user)
        session.flush()

        project = Project(
            user_id=user.id,
            name="churn-prediction",
            description="Customer churn project",
        )
        session.add(project)
        session.flush()

        run = ProjectTrainingRun(
            project_id=project.id,
            user_id=user.id,
            mlflow_run_id="run-abc-123",
            experiment_id="1",
            status="FINISHED",
        )
        model = RegisteredModelRecord(
            project_id=project.id,
            user_id=user.id,
            mlflow_model_name="aiforge-churn-model",
            description="Churn classifier",
        )
        session.add_all([run, model])
        session.flush()

        version = ModelVersionRecord(
            registered_model_id=model.id,
            version=1,
            source_run_id=run.mlflow_run_id,
        )
        deployment = DeploymentRecord(
            project_id=project.id,
            user_id=user.id,
            registered_model_id=model.id,
            model_version=1,
            kserve_deployment_name="aiforge-churn-v1",
            namespace="default",
            status="READY",
            endpoint="http://aiforge-churn-v1.default.example.com",
        )
        session.add_all([version, deployment])

    with session_scope() as session:
        loaded_project = session.query(Project).filter_by(name="churn-prediction").one()
        assert len(loaded_project.training_runs) == 1
        assert len(loaded_project.registered_models) == 1
        assert len(loaded_project.deployments) == 1

    # Duplicate project name for same user violates unique constraint
    with pytest.raises(IntegrityError):
        with session_scope() as session:
            existing_user = session.query(User).filter_by(email="alice@example.com").one()
            session.add(Project(user_id=existing_user.id, name="churn-prediction"))

    reset_engine()


def test_get_db_dependency_and_health_endpoint(tmp_path, monkeypatch):
    db_url = f"sqlite:///{(tmp_path / 'health.db').as_posix()}"
    monkeypatch.setenv("AIFORGE_DATABASE_URL", db_url)
    reset_engine()

    gen = get_db()
    session = next(gen)
    assert session.bind is not None
    gen.close()

    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["database"] == "ok"

    reset_engine()

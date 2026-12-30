"""PostgreSQL quota concurrency audit tests.

These tests only run when AIFORGE_POSTGRES_TEST_URL points to an isolated
PostgreSQL test database. They never touch the configured application DB.
"""

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from auth.ownership import mark_deployment_deleted
from db.models import DeploymentRecord, Project, RegisteredModelRecord, User
from serving.models import DeploymentInfo
from serving.quota import (
    ACTIVE_QUOTA_STATUSES,
    DeploymentNameConflictError,
    DeploymentQuotaExceededError,
    get_user_active_deployment_count,
    release_deployment_reservation,
    reserve_deployment_slot,
)

PG_TEST_URL = os.getenv("AIFORGE_POSTGRES_TEST_URL", "").strip()
pytestmark = pytest.mark.skipif(
    not PG_TEST_URL.startswith(("postgresql://", "postgres://", "postgresql+psycopg://")),
    reason="AIFORGE_POSTGRES_TEST_URL must point to an isolated PostgreSQL test database",
)


@pytest.fixture(scope="module")
def pg_session_factory():
    if "aiforge" not in PG_TEST_URL:
        raise RuntimeError("Refusing to run PostgreSQL audit outside an isolated test database")
    engine = create_engine(PG_TEST_URL, pool_size=12, max_overflow=8, pool_pre_ping=True)
    with engine.connect() as conn:
        assert conn.dialect.name == "postgresql"
        conn.execute(text("SELECT 1"))
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    yield factory
    engine.dispose()


@pytest.fixture
def pg_user(pg_session_factory):
    """Create a unique user/project/model; clean up only rows created by this test."""
    suffix = uuid.uuid4().hex[:12]
    email = f"m3-audit-{suffix}@example.com"
    model_name = f"m3-audit-model-{suffix}"
    user_id = str(uuid.uuid4())
    project_id = str(uuid.uuid4())
    model_id = str(uuid.uuid4())

    with pg_session_factory() as db:
        db.add(User(id=user_id, email=email, password_hash="test-hash"))
        db.add(Project(id=project_id, user_id=user_id, name=f"Proj-{suffix}"))
        db.add(
            RegisteredModelRecord(
                id=model_id,
                project_id=project_id,
                user_id=user_id,
                mlflow_model_name=model_name,
            )
        )
        db.commit()

    ctx = {
        "user_id": user_id,
        "project_id": project_id,
        "model_id": model_id,
        "model_name": model_name,
        "suffix": suffix,
    }
    yield ctx

    with pg_session_factory() as db:
        db.execute(
            text("DELETE FROM deployments WHERE user_id = :uid"),
            {"uid": user_id},
        )
        db.execute(
            text("DELETE FROM registered_models WHERE id = :mid"),
            {"mid": model_id},
        )
        db.execute(text("DELETE FROM projects WHERE id = :pid"), {"pid": project_id})
        db.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})
        db.commit()


def _reserve(pg_session_factory, ctx, name: str, limit: int = 2):
    with pg_session_factory() as db:
        return reserve_deployment_slot(
            db,
            user_id=ctx["user_id"],
            project_id=ctx["project_id"],
            registered_model_id=ctx["model_id"],
            model_version=1,
            kserve_deployment_name=name,
            namespace="default",
            limit=limit,
        )


def _active_count(pg_session_factory, user_id: str) -> int:
    with pg_session_factory() as db:
        return get_user_active_deployment_count(db, user_id)


def _concurrent_reserve(pg_session_factory, ctx, names: list[str], limit: int = 2):
    barrier = threading.Barrier(len(names))

    def attempt(name: str) -> str:
        barrier.wait(timeout=15)
        try:
            _reserve(pg_session_factory, ctx, name, limit=limit)
            return "ok"
        except DeploymentQuotaExceededError:
            return "quota"

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return list(pool.map(attempt, names))


def test_pg_six_concurrent_reservations_enforce_limit_two(pg_session_factory, pg_user, monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    names = [f"conc-{pg_user['suffix']}-{i}" for i in range(6)]

    results = _concurrent_reserve(pg_session_factory, pg_user, names, limit=2)

    assert results.count("ok") == 2
    assert results.count("quota") == 4
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2


def test_pg_two_users_reserving_simultaneously(pg_session_factory, pg_user, monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    second_user = dict(pg_user)
    second_user["user_id"] = str(uuid.uuid4())
    second_user["project_id"] = str(uuid.uuid4())
    second_user["model_id"] = str(uuid.uuid4())
    second_user["suffix"] = pg_user["suffix"] + "-b"
    second_user["model_name"] = pg_user["model_name"] + "-b"

    with pg_session_factory() as db:
        db.add(User(id=second_user["user_id"], email=f"m3-audit-{second_user['suffix']}@example.com", password_hash="test-hash"))
        db.add(Project(id=second_user["project_id"], user_id=second_user["user_id"], name=f"Proj-{second_user['suffix']}"))
        db.add(
            RegisteredModelRecord(
                id=second_user["model_id"],
                project_id=second_user["project_id"],
                user_id=second_user["user_id"],
                mlflow_model_name=second_user["model_name"],
            )
        )
        db.commit()

    try:
        names = [
            (pg_user, f"u1-{pg_user['suffix']}-0"),
            (pg_user, f"u1-{pg_user['suffix']}-1"),
            (second_user, f"u2-{pg_user['suffix']}-0"),
            (second_user, f"u2-{pg_user['suffix']}-1"),
        ]
        barrier = threading.Barrier(len(names))

        def attempt(item):
            ctx, name = item
            barrier.wait(timeout=15)
            try:
                _reserve(pg_session_factory, ctx, name, limit=2)
                return "ok"
            except DeploymentQuotaExceededError:
                return "quota"

        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            results = list(pool.map(attempt, names))

        assert results == ["ok", "ok", "ok", "ok"]
        assert _active_count(pg_session_factory, pg_user["user_id"]) == 2
        assert _active_count(pg_session_factory, second_user["user_id"]) == 2
    finally:
        with pg_session_factory() as db:
            db.execute(text("DELETE FROM deployments WHERE user_id = :uid"), {"uid": second_user["user_id"]})
            db.execute(text("DELETE FROM registered_models WHERE id = :mid"), {"mid": second_user["model_id"]})
            db.execute(text("DELETE FROM projects WHERE id = :pid"), {"pid": second_user["project_id"]})
            db.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": second_user["user_id"]})
            db.commit()


def test_pg_failed_deployment_releases_reservation(pg_session_factory, pg_user):
    r1 = _reserve(pg_session_factory, pg_user, f"fail-1-{pg_user['suffix']}")
    _reserve(pg_session_factory, pg_user, f"fail-2-{pg_user['suffix']}")
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2

    with pg_session_factory() as db:
        rec = db.scalar(select(DeploymentRecord).where(DeploymentRecord.id == r1.id))
        release_deployment_reservation(db, rec, failure_reason="Simulated failure")

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 1
    _reserve(pg_session_factory, pg_user, f"fail-3-{pg_user['suffix']}")
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2


def test_pg_deleted_deployment_releases_reservation(pg_session_factory, pg_user):
    r1 = _reserve(pg_session_factory, pg_user, f"del-1-{pg_user['suffix']}")
    _reserve(pg_session_factory, pg_user, f"del-2-{pg_user['suffix']}")
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2

    with pg_session_factory() as db:
        rec = db.scalar(select(DeploymentRecord).where(DeploymentRecord.id == r1.id))
        mark_deployment_deleted(db, rec)

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 1
    _reserve(pg_session_factory, pg_user, f"del-3-{pg_user['suffix']}")
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2


def test_pg_concurrent_requests_with_one_already_active(pg_session_factory, pg_user):
    _reserve(pg_session_factory, pg_user, f"pre-{pg_user['suffix']}")
    names = [f"after-{pg_user['suffix']}-{i}" for i in range(4)]

    results = _concurrent_reserve(pg_session_factory, pg_user, names, limit=2)

    assert results.count("ok") == 1
    assert results.count("quota") == 3
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2


def test_pg_repeated_reservation_same_deployment(pg_session_factory, pg_user, monkeypatch):
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    name = f"same-{pg_user['suffix']}"
    first = _reserve(pg_session_factory, pg_user, name)
    barrier = threading.Barrier(5)

    def attempt(_):
        barrier.wait(timeout=15)
        with pg_session_factory() as db:
            rec = reserve_deployment_slot(
                db,
                user_id=pg_user["user_id"],
                project_id=pg_user["project_id"],
                registered_model_id=pg_user["model_id"],
                model_version=1,
                kserve_deployment_name=name,
                namespace="default",
                limit=2,
            )
            return rec.id

    with ThreadPoolExecutor(max_workers=5) as pool:
        ids = list(pool.map(attempt, range(5)))

    assert set(ids) == {first.id}
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 1


def test_pg_rollback_after_reservation_failure(pg_session_factory, pg_user, monkeypatch):
    # Trigger a quota failure, roll back explicitly, and verify no lock/count leak.
    _reserve(pg_session_factory, pg_user, f"rb-1-{pg_user['suffix']}")
    _reserve(pg_session_factory, pg_user, f"rb-2-{pg_user['suffix']}")

    with pg_session_factory() as db:
        with pytest.raises(DeploymentQuotaExceededError):
            reserve_deployment_slot(
                db,
                user_id=pg_user["user_id"],
                project_id=pg_user["project_id"],
                registered_model_id=pg_user["model_id"],
                model_version=1,
                kserve_deployment_name=f"rb-fail-{pg_user['suffix']}",
                namespace="default",
                limit=2,
            )
        db.rollback()

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2

    # Simulate an unexpected failure after FOR UPDATE lock acquisition; rollback
    # must release the lock and leave quota accounting intact.
    import serving.quota as quota_module
    with pg_session_factory() as db:
        with monkeypatch.context() as mp:
            mp.setattr(
                quota_module,
                "get_user_active_deployment_count",
                lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("simulated txn failure")),
            )
            with pytest.raises(RuntimeError, match="simulated txn failure"):
                reserve_deployment_slot(
                    db,
                    user_id=pg_user["user_id"],
                    project_id=pg_user["project_id"],
                    registered_model_id=pg_user["model_id"],
                    model_version=1,
                    kserve_deployment_name=f"rb-error-{pg_user['suffix']}",
                    namespace="default",
                    limit=2,
                )
        db.rollback()

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2

    with pg_session_factory() as db:
        rec = db.scalar(
            select(DeploymentRecord).where(
                DeploymentRecord.kserve_deployment_name == f"rb-1-{pg_user['suffix']}"
            )
        )
        release_deployment_reservation(db, rec, failure_reason="Freed slot")

    _reserve(pg_session_factory, pg_user, f"rb-after-{pg_user['suffix']}")
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 2


def test_pg_quota_counts_only_active_statuses(pg_session_factory, pg_user):
    assert set(ACTIVE_QUOTA_STATUSES) == {"PENDING", "STAGING", "DEPLOYING", "READY"}
    now = datetime.now(UTC)
    with pg_session_factory() as db:
        for idx, status in enumerate(["PENDING", "STAGING", "DEPLOYING", "READY", "FAILED", "TIMEOUT", "DELETED"]):
            db.add(
                DeploymentRecord(
                    id=str(uuid.uuid4()),
                    project_id=pg_user["project_id"],
                    user_id=pg_user["user_id"],
                    registered_model_id=pg_user["model_id"],
                    model_version=1,
                    kserve_deployment_name=f"status-{pg_user['suffix']}-{idx}",
                    namespace="default",
                    status=status,
                    deleted_at=now if status == "DELETED" else None,
                )
            )
        db.commit()

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 4


def test_pg_parent_row_lock_serializes_concurrent_transactions(pg_session_factory, pg_user):
    """Verify FOR UPDATE on the User row blocks a concurrent reservation until commit."""
    from sqlalchemy import select as sa_select

    from db.models import User as UserModel

    lock_acquired = threading.Event()
    second_started = threading.Event()
    second_finished = threading.Event()
    outcomes: list[str] = []

    def hold_lock():
        with pg_session_factory() as db:
            db.execute(
                sa_select(UserModel.id).where(UserModel.id == pg_user["user_id"]).with_for_update()
            ).first()
            db.add(
                DeploymentRecord(
                    id=str(uuid.uuid4()),
                    project_id=pg_user["project_id"],
                    user_id=pg_user["user_id"],
                    registered_model_id=pg_user["model_id"],
                    model_version=1,
                    kserve_deployment_name=f"lock-hold-{pg_user['suffix']}",
                    namespace="default",
                    status="PENDING",
                )
            )
            lock_acquired.set()
            second_started.wait(timeout=10)
            # Keep lock held briefly to ensure the second transaction is blocked.
            threading.Event().wait(0.2)
            db.commit()

    def contend():
        second_started.set()
        try:
            _reserve(pg_session_factory, pg_user, f"lock-second-{pg_user['suffix']}", limit=1)
            outcomes.append("ok")
        except DeploymentQuotaExceededError:
            outcomes.append("quota")
        finally:
            second_finished.set()

    t1 = threading.Thread(target=hold_lock)
    t2 = threading.Thread(target=contend)
    t1.start()
    assert lock_acquired.wait(timeout=10)
    t2.start()
    t1.join(timeout=15)
    t2.join(timeout=15)
    assert second_finished.is_set()
    assert outcomes == ["quota"]
    assert _active_count(pg_session_factory, pg_user["user_id"]) == 1


def test_pg_duplicate_name_conflict_is_rejected(pg_session_factory, pg_user):
    first = _reserve(pg_session_factory, pg_user, f"dup-{pg_user['suffix']}")
    # Attempt duplicate name from another session with different model -> FileExistsError
    with pg_session_factory() as db:
        with pytest.raises(FileExistsError):
            reserve_deployment_slot(
                db,
                user_id=first.user_id,
                project_id=first.project_id,
                registered_model_id=str(uuid.uuid4()),
                model_version=2,
                kserve_deployment_name=f"dup-{pg_user['suffix']}",
                namespace="default",
                limit=2,
            )
        db.rollback()

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 1


@pytest.fixture
def pg_api_context(pg_session_factory, monkeypatch):
    """Configure the FastAPI app against the isolated PostgreSQL test DB."""
    from fastapi.testclient import TestClient

    from api.main import app
    from auth.ownership import record_registered_model_ownership
    from db.session import get_session_factory, reset_engine

    monkeypatch.setenv("AIFORGE_DATABASE_URL", PG_TEST_URL)
    monkeypatch.setenv("AIFORGE_JWT_SECRET", "test-secret-key-at-least-32-chars-long")
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    reset_engine()
    # Verify the app engine really targets PostgreSQL test DB, never the app DB.
    assert get_session_factory().kw["bind"].dialect.name == "postgresql"

    with TestClient(app) as client:
        suffix = uuid.uuid4().hex[:12]
        reg = client.post(
            "/api/auth/register",
            json={"email": f"m3-api-{suffix}@example.com", "password": "Password123!"},
        )
        assert reg.status_code == 201
        user_id = reg.json()["user"]["id"]
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        proj = client.post("/api/projects", headers=headers, json={"name": f"ApiProj-{suffix}"})
        assert proj.status_code == 201
        project_id = proj.json()["id"]

        model_name = f"m3-api-model-{suffix}"
        with get_session_factory()() as db:
            model = record_registered_model_ownership(
                db,
                user_id=user_id,
                project_id=project_id,
                mlflow_model_name=model_name,
                description="Audit model",
                version=1,
                source_run_id=f"run-{suffix}",
            )
            model_id = model.id

        yield client, headers, {
            "user_id": user_id,
            "project_id": project_id,
            "model_id": model_id,
            "model_name": model_name,
            "suffix": suffix,
        }

    reset_engine()
    with pg_session_factory() as db:
        db.execute(text("DELETE FROM deployments WHERE user_id = :uid"), {"uid": user_id})
        db.execute(text("DELETE FROM registered_models WHERE id = :mid"), {"mid": model_id})
        db.execute(text("DELETE FROM projects WHERE id = :pid"), {"pid": project_id})
        db.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user_id})
        db.commit()


def test_pg_api_five_concurrent_deploy_requests_enforce_quota(pg_api_context):
    client, headers, ctx = pg_api_context
    names = [f"api-conc-{ctx['suffix']}-{i}" for i in range(5)]
    barrier = threading.Barrier(len(names))

    def fake_deploy(request):
        return DeploymentInfo(
            deployment_id=str(uuid.uuid4()),
            deployment_name=request.deployment_name,
            namespace=request.namespace,
            model_name=request.model_name,
            model_version=1,
            model_uri=f"models:/{request.model_name}/1",
            storage_uri="",
            status="PENDING",
        )

    def attempt(name):
        barrier.wait(timeout=15)
        resp = client.post(
            "/api/models/deploy",
            headers=headers,
            json={
                "model_name": ctx["model_name"],
                "version": 1,
                "deployment_name": name,
            },
        )
        return resp.status_code, resp.text

    with (
        patch("api.routes.deploy_registered_model", side_effect=fake_deploy),
        ThreadPoolExecutor(max_workers=len(names)) as pool,
    ):
        responses = list(pool.map(attempt, names))

    statuses = [status for status, _ in responses]
    assert statuses.count(202) == 2, responses
    assert statuses.count(429) == 3, responses
    assert client.get("/api/deployments/quota", headers=headers).json() == {
        "limit": 2,
        "active_count": 2,
        "remaining": 0,
    }


def test_pg_api_failed_deploy_releases_reservation(pg_api_context):
    client, headers, ctx = pg_api_context
    with patch("api.routes.deploy_registered_model", side_effect=RuntimeError("Staging failed")):
        resp = client.post(
            "/api/models/deploy",
            headers=headers,
            json={
                "model_name": ctx["model_name"],
                "version": 1,
                "deployment_name": f"api-fail-{ctx['suffix']}",
            },
        )
    assert resp.status_code == 500
    assert client.get("/api/deployments/quota", headers=headers).json() == {
        "limit": 2,
        "active_count": 0,
        "remaining": 2,
    }


def test_pg_concurrent_reservations_two_users_same_name(pg_session_factory, pg_user, monkeypatch):
    """Two users racing on the same (namespace, name) yield one winner and one clean 409 error."""
    monkeypatch.setenv("MAX_ACTIVE_DEPLOYMENTS_PER_USER", "2")
    other_user = dict(pg_user)
    other_user["user_id"] = str(uuid.uuid4())
    other_user["project_id"] = str(uuid.uuid4())
    other_user["model_id"] = str(uuid.uuid4())
    other_user["suffix"] = pg_user["suffix"] + "-other"
    other_user["model_name"] = pg_user["model_name"] + "-other"

    with pg_session_factory() as db:
        db.add(User(id=other_user["user_id"], email=f"m3-audit-{other_user['suffix']}@example.com", password_hash="test-hash"))
        db.add(Project(id=other_user["project_id"], user_id=other_user["user_id"], name=f"Proj-{other_user['suffix']}"))
        db.add(
            RegisteredModelRecord(
                id=other_user["model_id"],
                project_id=other_user["project_id"],
                user_id=other_user["user_id"],
                mlflow_model_name=other_user["model_name"],
            )
        )
        db.commit()

    shared_name = f"shared-{pg_user['suffix']}"
    barrier = threading.Barrier(2)

    def attempt(ctx):
        barrier.wait(timeout=15)
        try:
            _reserve(pg_session_factory, ctx, shared_name, limit=2)
            return "ok"
        except DeploymentNameConflictError:
            return "conflict"

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, [pg_user, other_user]))

        assert sorted(results) == ["conflict", "ok"]
        with pg_session_factory() as db:
            active = db.scalars(
                select(DeploymentRecord).where(
                    DeploymentRecord.namespace == "default",
                    DeploymentRecord.kserve_deployment_name == shared_name,
                    DeploymentRecord.deleted_at.is_(None),
                )
            ).all()
        assert len(active) == 1
    finally:
        with pg_session_factory() as db:
            db.execute(text("DELETE FROM deployments WHERE user_id = :uid"), {"uid": other_user["user_id"]})
            db.execute(text("DELETE FROM registered_models WHERE id = :mid"), {"mid": other_user["model_id"]})
            db.execute(text("DELETE FROM projects WHERE id = :pid"), {"pid": other_user["project_id"]})
            db.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": other_user["user_id"]})
            db.commit()


def test_pg_api_two_users_same_deployment_name_returns_409(pg_api_context, pg_session_factory):
    """Concurrent API deploys with the same name from two users return one 202 and one structured 409."""
    from auth.ownership import record_registered_model_ownership

    client, headers, ctx = pg_api_context
    suffix = uuid.uuid4().hex[:12]
    email = f"m3-api-other-{suffix}@example.com"
    second_model_name = f"m3-api-other-model-{suffix}"
    second_user_id = None
    second_project_id = None
    second_model_id = None

    reg = client.post(
        "/api/auth/register",
        json={"email": email, "password": "Password123!"},
    )
    assert reg.status_code == 201
    second_user_id = reg.json()["user"]["id"]
    other_headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

    proj = client.post(
        "/api/projects", headers=other_headers, json={"name": f"OtherProj-{suffix}"}
    )
    assert proj.status_code == 201
    second_project_id = proj.json()["id"]

    with pg_session_factory() as db:
        model = record_registered_model_ownership(
            db,
            user_id=second_user_id,
            project_id=second_project_id,
            mlflow_model_name=second_model_name,
            description="Other audit model",
            version=1,
            source_run_id=f"run-other-{suffix}",
        )
        second_model_id = model.id

    shared_name = f"api-shared-{ctx['suffix']}"
    barrier = threading.Barrier(2)
    insert_barrier = threading.Barrier(2)

    from sqlalchemy import event

    def _sync_insert(mapper, connection, target):
        if target.kserve_deployment_name == shared_name:
            insert_barrier.wait(timeout=15)

    event.listen(DeploymentRecord, "before_insert", _sync_insert)

    def fake_deploy(request):
        return DeploymentInfo(
            deployment_id=str(uuid.uuid4()),
            deployment_name=request.deployment_name,
            namespace=request.namespace,
            model_name=request.model_name,
            model_version=1,
            model_uri=f"models:/{request.model_name}/1",
            storage_uri="",
            status="PENDING",
        )

    def attempt(item):
        client_, headers_, model_name_ = item
        barrier.wait(timeout=15)
        resp = client_.post(
            "/api/models/deploy",
            headers=headers_,
            json={
                "model_name": model_name_,
                "version": 1,
                "deployment_name": shared_name,
            },
        )
        return resp.status_code, resp.json()

    try:
        with (
            patch("api.routes.deploy_registered_model", side_effect=fake_deploy),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            responses = list(
                pool.map(
                    attempt,
                    [
                        (client, headers, ctx["model_name"]),
                        (client, other_headers, second_model_name),
                    ],
                )
            )

        statuses = sorted(status for status, _ in responses)
        assert statuses == [202, 409], responses
        conflict_body = next(body for status, body in responses if status == 409)
        assert conflict_body["detail"]["code"] == "DEPLOYMENT_NAME_CONFLICT"
        assert conflict_body["detail"]["deployment_name"] == shared_name
        assert conflict_body["detail"]["namespace"] == "default"

        with pg_session_factory() as db:
            active = db.scalars(
                select(DeploymentRecord).where(
                    DeploymentRecord.namespace == "default",
                    DeploymentRecord.kserve_deployment_name == shared_name,
                    DeploymentRecord.deleted_at.is_(None),
                )
            ).all()
        assert len(active) == 1
    finally:
        event.remove(DeploymentRecord, "before_insert", _sync_insert)
        with pg_session_factory() as db:
            db.execute(text("DELETE FROM deployments WHERE user_id = :uid"), {"uid": second_user_id})
            db.execute(text("DELETE FROM registered_models WHERE id = :mid"), {"mid": second_model_id})
            db.execute(text("DELETE FROM projects WHERE id = :pid"), {"pid": second_project_id})
            db.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": second_user_id})
            db.commit()


def test_pg_unrelated_integrity_error_not_converted(pg_session_factory, pg_user):
    """FK violations during reservation must remain IntegrityError, not a name conflict."""
    with pg_session_factory() as db:
        with pytest.raises(IntegrityError):
            reserve_deployment_slot(
                db,
                user_id=pg_user["user_id"],
                project_id=pg_user["project_id"],
                registered_model_id=str(uuid.uuid4()),
                model_version=1,
                kserve_deployment_name=f"fk-error-{pg_user['suffix']}",
                namespace="default",
                limit=2,
            )
        db.rollback()

    assert _active_count(pg_session_factory, pg_user["user_id"]) == 0

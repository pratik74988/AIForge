from contextlib import asynccontextmanager
import os
from pathlib import Path
import sys

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from auth.routes import router as auth_router
from monitoring.routes import router as monitoring_router
from projects.routes import router as projects_router
from .routes import router

_REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_REPO_ROOT / ".env")

_DEFAULT_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def _get_cors_origins() -> list[str]:
    raw = os.getenv("AIFORGE_CORS_ORIGINS", "")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or _DEFAULT_ORIGINS


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        from orchestration.bootstrap import create_serving_service
        from db.session import session_scope
        serving_service = create_serving_service()
        with session_scope() as db:
            serving_service.reconcile_startups(db)
    except Exception as exc:
        print(
            f"Warning: startup deployment reconciliation skipped: {exc}",
            file=sys.stderr,
        )
    yield


app = FastAPI(
    title="AIForge API",
    description="API for dataset analysis, ML planning, compliance, and compilation.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(auth_router)
app.include_router(projects_router)
app.include_router(monitoring_router)
app.include_router(router)


@app.get("/")
def root():
    return {"message": "AIForge API is running"}
# AIForge

**AIForge** is an AI-assisted MLOps platform that helps users move from a dataset and a plain-language machine-learning goal to a proposed, validated, compiled and locally executed ML pipeline, with experiment tracking, model registration and Kubernetes/KServe deployment support.

The repository is under active development. Local development runs the API and frontend on the Windows host, PostgreSQL through Docker Compose, and Prometheus, Grafana and KServe through a local Kubernetes cluster.

## What it does

- **Authentication and projects:** JWT-based registration/login, project CRUD and ownership-scoped resources backed by PostgreSQL.
- **Dataset analysis:** Upload a CSV and generate a structured `DatasetProfile` of its columns and data characteristics.
- **AI-assisted planning:** Provide a machine-learning objective in plain language and generate a proposed `TrainingSpec` using LiteLLM and Markdown knowledge-base retrieval, with a bounded compliance-revision loop.
- **Compliance validation:** Deterministic policy checks independent of LLM output; backend endpoints re-run compliance before compilation or training.
- **Approval-gated compilation:** Require explicit user approval and successful compliance checks before compiling a pipeline specification through the template registry.
- **Local execution and tracking:** Split data and execute scikit-learn templates locally; log runs, metrics and artifacts to MLflow.
- **Model registry and serving:** Register MLflow model versions and aliases, stage artifacts to a Kubernetes PVC, and deploy through KServe using the custom skops runtime.
- **Operational and ML monitoring:** Prometheus/Grafana manifests for cluster and inference metrics, plus application `/api/monitoring/*` endpoints for ingestion, drift/performance reports and alerts (the in-process Evidently scheduler is opt-in).

Compliance warnings set `requires_human_approval`, and compilation and training treat that flag as a hard block even when `user_approved` is true. There is no complete authorized human-approval workflow (approver role, identity or audit record); this behavior remains fail-closed.

## Workflow

```text
CSV dataset
    |
    v
Dataset analysis and profiling
    |
    v
User requirement + dataset profile
    |
    v
AI-assisted pipeline planning
    |
    v
Training specification
    |
    v
Deterministic compliance validation + explicit approval
    |
    v
Pipeline compilation
    |
    v
Local execution -> MLflow tracking / model registry -> KServe deployment
```

Pipeline compilation returns JSON-safe metadata about the selected template, algorithm, preprocessing steps, hyperparameters and evaluation metrics. Training is exposed separately via `POST /api/pipeline/train`; execution is local, not distributed.

## Repository structure

```text
AIForge/
├── .env.example              # Example environment variables
├── .gitignore
├── AGENTS.md                 # Repository working rules
├── README.md
├── docker-compose.yml        # Local PostgreSQL service
├── start.ps1                 # One-command Windows startup
├── status.ps1                # Read-only status report
├── stop.ps1                  # Stop AIForge-managed processes
├── startup.txt               # Startup notes and quick reference
├── folder-structure.txt      # Shallow repository outline
├── dataset-analyzer/         # Dataset profiling package
├── frontend/                 # React 19 + Vite user interface
├── knowledge-base/           # Curated ML guidance used by planner retrieval
├── ml-templates/
│   ├── registry/             # Framework/task/algorithm template registry
│   ├── sklearn/              # Reusable scikit-learn templates
│   └── xgboost/              # Placeholder
├── platform/
│   ├── monitoring/           # Prometheus and Grafana Kubernetes manifests
│   └── {argo-workflows,argocd,helm,kserve,terraform}/  # Placeholders
├── samples/                  # Sample CSV datasets
├── services/
│   ├── api/                  # FastAPI app, routes and orchestration
│   ├── alembic/              # Database migrations
│   ├── auth/, projects/, db/ # Auth, ownership and SQLAlchemy persistence
│   ├── planner/, policy/     # LLM planning and deterministic compliance
│   ├── compiler/, execution/ # Pipeline compilation and local execution
│   ├── tracking/, registry/  # MLflow tracking and model registration
│   ├── serving/              # KServe adapters, K8s manifests and skops runtime
│   ├── orchestration/        # Cross-component wiring
│   └── monitoring/           # Monitoring API and configuration
└── apps/, docs/, evals/, schemas/, tests/  # Supporting / placeholder directories
```

## Technology stack

| Area | Technologies |
|---|---|
| Frontend | React 19, Vite 8, JavaScript, CSS, Vitest, ESLint |
| API | FastAPI, Python 3.12+, Pydantic, Uvicorn, JWT |
| Data analysis | Pandas, NumPy, Pandera |
| Planning | LiteLLM, Markdown knowledge-base retrieval |
| ML templates | scikit-learn, MLflow, Joblib/skops |
| Persistence | PostgreSQL (SQLAlchemy 2.x, Alembic, psycopg3); local SQLite fallback only when PostgreSQL is not required |
| Local orchestration | Docker Compose (PostgreSQL), PowerShell startup scripts |
| Kubernetes | Docker Desktop Kubernetes, KServe, Prometheus, Grafana |

## Prerequisites

- Windows with PowerShell, Python **3.12+**, Node.js/npm, Git and [`uv`](https://docs.astral.sh/uv/).
- **Docker Desktop** running (with Kubernetes enabled if you want KServe/Prometheus/Grafana and model deployment).
- A local Kubernetes cluster with the `monitoring` namespace (Prometheus/Grafana), the `aiforge-model-artifacts` PVC and KServe installed. Existing deployments and PVCs are reused, not recreated.
- Prepared local environments: `services/.venv` (Python dependencies) and `frontend/node_modules` (npm dependencies). The startup scripts do **not** install dependencies.
- A configured `.env` (copy from `.env.example` and set `AIFORGE_LLM_API_KEY`, `AIFORGE_LLM_MODEL`, `AIFORGE_JWT_SECRET`, etc.).

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/pratik74988/AIForge
cd AIForge
```

### 2. Configure environment variables

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS/Linux**
```bash
cp .env.example .env
```

Edit `.env` with your values. `AIFORGE_DATABASE_URL` is derived from `POSTGRES_*` by `start.ps1`; `AIFORGE_MLFLOW_TRACKING_URI=sqlite:///./mlflow.db` is resolved relative to the FastAPI working directory (`services/`), which preserves existing `services/mlflow.db` and `services/mlruns` data.

### 3. One-command startup (Windows PowerShell)

From the repository root:

```powershell
.\start.ps1     # start or reuse the full local stack
.\status.ps1    # read-only health, Alembic, port and Kubernetes report
.\stop.ps1      # stop only AIForge-managed processes and stop PostgreSQL
```

`start.ps1` performs these steps in order:

1. Checks Docker Desktop, `.env`, `services/.venv`, `frontend/node_modules`, and ports; never prints environment values or secrets.
2. Starts or reuses the Compose PostgreSQL container (`aiforge-postgres`, named volume `aiforge_postgres_data`) and waits for `healthy`.
3. Runs read-only Kubernetes checks for Prometheus/Grafana and the model-artifacts PVC.
4. Runs `alembic upgrade head` against PostgreSQL before starting FastAPI (blocking on failure).
5. Starts an MLflow server on `127.0.0.1:5000` **only if** `AIFORGE_MLFLOW_TRACKING_URI` requires HTTP `:5000`, using the existing `services/mlflow.db` and `services/mlruns`.
6. Starts idempotent `kubectl port-forward` processes for Prometheus (`9090`) and Grafana (`3000`), reusing any existing matching forwards.
7. Starts **one** FastAPI instance from `services/` via `services/.venv/Scripts/uvicorn.exe` on `0.0.0.0:8000` and waits for `/api/health` to report `database=ok`.
8. Starts the Vite frontend on `127.0.0.1:5173` and waits for it to respond.

URLs after startup:

- Frontend: `http://127.0.0.1:5173`
- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

`start.ps1` options: `-SkipMigrations`, `-SkipFrontend`, `-SkipK8sPortForwards`, `-TimeoutSec <seconds>`. `stop.ps1` options: `-KeepPostgres`, `-TimeoutSec <seconds>`.

The scripts track only processes they launch in `.aiforge/pids.json` (logs in `.aiforge/logs/`). They never run `docker compose down -v`, `kubectl delete`, `kubectl apply`, downgrades, or dependency installs; PostgreSQL data, MLflow data, PVCs and active KServe deployments are preserved. See `startup.txt` for the full Windows onboarding and startup reference.

### 4. Manual startup (alternative)

If you prefer separate terminals:

```powershell
# Terminal 1 - database and migrations (from repository root)
docker compose up -d --no-rebuild postgres
cd services
.\.venv\Scripts\alembic.exe upgrade head

# Terminal 2 - FastAPI (working directory must be services/)
cd services
.\.venv\Scripts\uvicorn.exe api.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 3 - Vite frontend
cd frontend
npm install
npm run dev

# Optional - Kubernetes port-forwards (existing resources only)
kubectl -n monitoring port-forward svc/prometheus 9090:9090
kubectl -n monitoring port-forward svc/grafana 3000:3000
```

Backend modules use flat imports (`auth`, `db`, `planner`, …), so always launch Uvicorn/Alembic with `services/` as the working directory, not the repository root. If `services/.venv` is not prepared, install the local editable packages first (`dataset-analyzer`, `ml-templates/registry`, `ml-templates/sklearn`).

### 5. Configuration and ports

| Setting / port | Purpose |
|---|---|
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` (5432) | Compose PostgreSQL; `start.ps1` derives `AIFORGE_DATABASE_URL` from these and sets `AIFORGE_REQUIRE_POSTGRES=true` |
| `AIFORGE_JWT_SECRET`, `AIFORGE_ENV`, `AIFORGE_CORS_ORIGINS` | JWT signing and CORS (defaults allow `localhost`/`127.0.0.1` on `5173` and `4173`) |
| `AIFORGE_LLM_MODEL`, `AIFORGE_LLM_API_KEY` | Planner LLM provider configuration |
| `AIFORGE_MLFLOW_TRACKING_URI` | `sqlite:///./mlflow.db` (relative to `services/`), `file:./mlruns`, or `http://127.0.0.1:5000` (starts MLflow server) |
| `AIFORGE_MODEL_ARTIFACTS_PVC`, `AIFORGE_KSERVE_RUNTIME_IMAGE`, `AIFORGE_KUBERNETES_NAMESPACE` | KServe artifact staging and deployment |
| `AIFORGE_PROMETHEUS_URL` (127.0.0.1:9090) | Server-side PromQL proxy via `kubectl port-forward` |
| `AIFORGE_INGEST_URL` | Host-reachable ingest endpoint injected into KServe predictor pods (`host.docker.internal:8000`) |
| `AIFORGE_MONITORING_SCHEDULER_ENABLED`, `AIFORGE_MONITORING_ARTIFACTS_DIR` | Optional in-process Evidently evaluation scheduler and local artifact directory |
| 8000 / 5173 | FastAPI / Vite frontend |
| 9090 / 3000 | Prometheus / Grafana port-forwards (Kubernetes ClusterIP services) |

### 6. Run tests and checks

Run each package's tests from its own directory:

```powershell
cd services && uv run pytest
cd dataset-analyzer && uv run pytest
cd ml-templates/sklearn && uv run pytest
cd ml-templates/registry && uv run pytest
cd frontend && npm test
cd frontend && npm run lint
cd frontend && npm run build
```

There is no CI workflow configured. Target changed Python files with Ruff if available (`services/.venv/Scripts/ruff.exe check <files>`).

## API endpoints

All endpoints except `/api/auth/register`, `/api/auth/login` and `/api/health` require a JWT bearer token.

| Group | Examples | Purpose |
|---|---|---|
| Auth | `/api/auth/register`, `/api/auth/login`, `/api/auth/logout`, `/api/auth/me` | User registration, login, logout and identity |
| Projects | `/api/projects`, `/api/projects/{project_id}`, `/api/projects/{project_id}/dashboard` | User-owned projects and dashboard |
| Health | `/api/health` | API and database connectivity check |
| Workflow | `/api/analyze`, `/api/pipeline/plan`, `/api/pipeline/plan/status/{request_id}`, `/api/pipeline/validate`, `/api/pipeline/compile`, `/api/pipeline/train` | Profiling, planning, compliance, approval-gated compilation and training |
| Experiments | `/api/experiments/runs`, `/api/experiments/runs/{run_id}`, `/api/experiments/runs/{run_id}/artifacts/{artifact_path:path}` | MLflow run history and owned artifact downloads |
| Model registry | `/api/models`, `/api/models/register`, `/api/models/{model_name}/versions/{version}`, alias endpoints | Registered models, versions and aliases |
| Deployments | `/api/models/deploy`, `/api/deployments/{deployment_name}`, `/api/deployments/quota` | KServe deployment lifecycle and per-user quota |
| Monitoring | `/api/monitoring/*` | Capture ingestion, metrics proxy, drift/performance reports and alerts |

### Example: health check

```bash
curl http://127.0.0.1:8000/api/health
```

A successful response looks like:

```json
{
  "status": "ok",
  "service": "aiforge-api",
  "database": "ok"
}
```

### Example: analyze a CSV

```bash
curl -X POST "http://127.0.0.1:8000/api/analyze" \
  -H "Authorization: Bearer <token>" \
  -F "file=@your_dataset.csv" \
  -F "target=target_column"
```

`target` is optional. Replace the filename and target column with your own dataset.

### Pipeline request shapes

`POST /api/pipeline/plan`:

```json
{
  "dataset_profile": {},
  "user_requirement": "Predict the target column from the available features"
}
```

`dataset_profile` must match the `DatasetProfile` returned by `/api/analyze`; the empty object only illustrates the outer shape.

`POST /api/pipeline/validate` expects `{"spec": {}}` matching `TrainingSpec`. `POST /api/pipeline/compile` expects `{"spec": {}, "user_approved": true}`. Compilation is blocked unless `user_approved` is `true`, and the backend re-runs compliance checks rather than trusting a prior UI result. Compliance warnings still block compilation/training because there is no complete authorized human-approval workflow.

## Development notes

- `start.ps1` and the manual workflow run the frontend and backend as separate local processes; Kubernetes holds Prometheus, Grafana, the model-artifacts PVC and KServe deployments.
- CSV uploads are checked by filename extension and parsed with Pandas. Do not expose this endpoint publicly without upload-size limits and additional input/security controls.
- Changing allowlists (tasks, algorithms, metrics, preprocessing, split strategies) requires coordinated updates to planner prompts/schema, policy, compiler, templates, API, frontend and tests.
- Keep documentation and tests updated when adding endpoints, changing request schemas, or introducing integrations.

## Troubleshooting

**`.\start.ps1` reports Docker daemon not reachable**
- Start Docker Desktop and wait until the engine is ready, then re-run `.\start.ps1`.

**Port 8000 or 5173 is already in use**
- `start.ps1` refuses to start on a port owned by an unmanaged process. Check `.\status.ps1`, stop the duplicate process manually (e.g. a second Uvicorn instance), then re-run `.\start.ps1`.

**PostgreSQL is not healthy**
- Confirm the `aiforge-postgres` container and `aiforge_postgres_data` volume exist (`docker compose ps`). `start.ps1` never removes them.

**The API does not start**
- Confirm Python 3.12+ and `services/.venv` are present, and that `AIFORGE_DATABASE_URL` points to PostgreSQL. Check `.aiforge/logs/api.err.log`.
- Run Uvicorn from `services/` so flat imports resolve.

**The frontend cannot reach the API**
- Confirm the backend is running on `127.0.0.1:8000`, `frontend/.env` / `VITE_API_URL` is correct, and the frontend origin is listed in `AIFORGE_CORS_ORIGINS`.

**Planning fails**
- Confirm the dataset profile came from `/api/analyze` and matches `DatasetProfile`, and that `AIFORGE_LLM_MODEL` / `AIFORGE_LLM_API_KEY` are configured.

**Compilation is blocked**
- Confirm `user_approved` is `true`, submit a valid `TrainingSpec`, and resolve compliance errors and any `requires_human_approval` warnings (there is no authorized override workflow yet).

**Kubernetes monitoring or deployments unavailable**
- Confirm Docker Desktop Kubernetes is enabled, the `monitoring` namespace and `aiforge-model-artifacts` PVC exist, and `kubectl config current-context` points to the local cluster. Run `.\status.ps1` for details.

## Project status

**Active development.**

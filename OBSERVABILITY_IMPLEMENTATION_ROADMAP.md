# AIForge Observability & ML Monitoring — Implementation Roadmap

> **Document type:** Architectural Specification & Phase-by-Phase Execution Plan  
> **Status:** Planning Only (No code, infrastructure, or dependency changes made)  
> **Target branch:** `ml-model`  
> **Scope:** Prometheus, Grafana, Evidently AI, AIForge Backend/Frontend, PostgreSQL, Docker Desktop Kubernetes  
> **Audience:** Autonomous coding agents (e.g., OpenCode) and human engineers executing one phase at a time without prior conversation context.

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Current Repository Assessment](#2-current-repository-assessment)
3. [Target Architecture & Data Flow](#3-target-architecture--data-flow)
4. [Explicit Architectural Decisions & Trade-offs](#4-explicit-architectural-decisions--trade-offs)
5. [Database Schema & Alembic Migration Design](#5-database-schema--alembic-migration-design)
6. [API Contract Design](#6-api-contract-design)
7. [Phase-by-Phase Implementation Plan (Phases O0–O10)](#7-phase-by-phase-implementation-plan-phases-o0o10)
8. [Infrastructure Deployment Strategy (Local K8s & Production)](#8-infrastructure-deployment-strategy-local-k8s--production)
9. [Security & Multi-Tenancy Design](#9-security--multi-tenancy-design)
10. [Testing & Acceptance Strategy](#10-testing--acceptance-strategy)
11. [Risks & Mitigations](#11-risks--mitigations)
12. [Recommended Implementation Order & Dependency Graph](#12-recommended-implementation-order--dependency-graph)
13. [Final Definition of Project Completion](#13-final-definition-of-project-completion)

---

## 1. Executive Summary

AIForge has completed its eight-phase platform upgrade, delivering a modular multi-user, project-based MLOps platform with:
- End-to-end CSV profiling → LLM planning with automatic 2-attempt deterministic compliance retry → pipeline compilation → local execution → MLflow tracking & model registry → KServe serving with custom Skops runtime and PVC artifact staging.
- PostgreSQL persistence (SQLAlchemy 2.x + Alembic) with Argon2/JWT auth, strict per-user project isolation, and transactional active deployment quota (`MAX_ACTIVE_DEPLOYMENTS_PER_USER=2`).
- Component-based React 19 + Vite 8 frontend with Vitest unit tests, deployment polling, project dashboard, and a Phase 8 monitoring placeholder.

**What does NOT exist yet:**
- Prometheus metrics exposition on the custom KServe Skops runtime.
- Dynamic Prometheus scraping / service discovery for `InferenceService` pods.
- Grafana deployment, provisioned datasources, or dashboards.
- Evidently AI integration, reference dataset versioning, prediction capture, or ground-truth label ingestion.
- Monitoring APIs (`/api/monitoring/*`), alerting rules, notification dispatch, or historical report storage.

This roadmap defines **11 dependency-driven phases (`O0`–`O10`)** to implement production-grade, multi-tenant observability and ML monitoring while preserving AIForge's existing architecture, custom Skops runtime, MLflow tracking/registry, and Docker Desktop Kubernetes resource limits.

### Responsibility Matrix

| Component | Primary Responsibility | Explicitly NOT Responsible For |
| --- | --- | --- |
| **Prometheus** | Operational time-series metrics collection, scraping, short-to-medium term TSDB retention, PromQL queries | ML drift calculations, storing raw feature payloads, user auth/multi-tenancy enforcement |
| **Grafana** | Operator/admin infrastructure dashboards, cluster/pod troubleshooting, PromQL exploration | Primary end-user AIForge UI, direct exposure to ordinary tenants |
| **Evidently AI** | Data quality, data drift, prediction drift, and model performance analysis (JSON summaries + HTML reports) | Serving live inference traffic, storing time-series operational metrics |
| **PostgreSQL** | Monitoring configs, reference dataset metadata, capture batch metadata, ground-truth labels, report metadata/summaries, alert rules & alert history, ownership/tenancy | Storing raw high-frequency operational metrics or large binary model/dataset blobs |
| **MLflow / Artifact Store** | Versioned reference dataset snapshots, trained models, experiment metrics/params | Live serving telemetry, user authentication/authorization |
| **AIForge Backend (`services/monitoring/`)** | Auth + ownership enforcement, safe server-side PromQL proxy, ingestion APIs, Evidently orchestration, alert evaluation, lifecycle reconciliation | Passing raw PromQL from client to Prometheus or exposing raw admin consoles |
| **AIForge Frontend (`frontend/src/features/monitoring/`)** | User-facing, deployment-scoped monitoring dashboards (Operational, Data Drift, Prediction Drift, Performance, Alerts, History, Config) | Replacing Grafana for cluster-wide infra ops |

---

## 2. Current Repository Assessment

All paths below reflect the verified repository state on branch `ml-model`.

### 2.1 Serving & Custom KServe Runtime
- `services/serving/runtime/main.py` — Parses `kserve.model_server.parser`, instantiates `SkopsModel(name=model_name, model_path=model_path)` using env vars `MODEL_NAME` and `MODEL_PATH` (default `/mnt/models/model.skops`), and starts `ModelServer().start([model])`.
- `services/serving/runtime/model.py` — `SkopsModel(kserve.Model)` loads trusted Skops pipelines (`TRUSTED_TYPES = {"numpy.dtype"}`), enforces `feature_names_in_`, validates input DataFrames (raising `kserve.errors.InvalidInput`), and supports both **KServe V2** (`InferRequest` → `InferResponse`) and **KServe V1** (`{"instances": [...]}` → `{"predictions": [...]}`). **No Prometheus metrics or prediction logging exist.**
- `services/serving/runtime/requirements.txt` — Pins `kserve==0.21.0`, `scikit-learn==1.9.1`, `numpy==2.5.3`, `pandas==2.3.3`, `skops==0.14.0`. (`prometheus-client` is not explicitly pinned yet.)
- `services/serving/runtime/Dockerfile` — `python:3.12-slim` image, `EXPOSE 8080 8081`, entrypoint `python -m serving.runtime.main`. (No separate metrics port exposed yet.)
- `services/serving/adapters/kserve/kserve_deployer.py` — Creates `serving.kserve.io/v1beta1` `InferenceService` with `serving.kserve.io/deploymentMode: Standard`.
  - Current annotations: `serving.kserve.io/deploymentMode`, `aiforge.io/model-name`, `aiforge.io/model-version`, `aiforge.io/model-uri`, `aiforge.io/storage-uri`.
  - **Gap:** Does NOT inject `aiforge.io/deployment-id`, `aiforge.io/project-id`, `prometheus.io/scrape`, `prometheus.io/path`, or `prometheus.io/port`.
  - Current container env vars: `STORAGE_URI`, `MODEL_NAME`, `MODEL_VERSION`, `MODEL_PATH`.
  - Current volume mount: PVC `aiforge-model-artifacts` mounted read-only at `/aiforge/models` with `subPath: <deployment_name>`.
- `services/serving/serving_service.py` — Coordinates `RegistryResolver`, `KubernetesArtifactStager`, `KServeDeployer`, `DeploymentTracker`, and `reconcile_startups(db)` / `_resume_monitoring_job(...)`.

### 2.2 Database Models & Migrations
- `docker-compose.yml` — Local `postgres:16-alpine` service (`aiforge-postgres`), named volume `aiforge_postgres_data`, `pg_isready` healthcheck.
- `services/db/config.py` — Reads `AIFORGE_DATABASE_URL` or `DATABASE_URL`, normalizes `postgres://`/`postgresql://` to `postgresql+psycopg://`, falls back to SQLite unless `AIFORGE_REQUIRE_POSTGRES=true`.
- `services/db/models.py` — SQLAlchemy 2.x ORM models using `Uuid(as_uuid=False)` PKs: `users`, `projects`, `project_training_runs`, `registered_models`, `model_versions`, `deployments`.
  - **Existing Phase 8 monitoring fields on `deployments`:**
    - `monitoring_enabled: Boolean` (default `false`)
    - `reference_dataset_uri: String(512)` (nullable)
    - `drift_status: String(32)` (nullable)
    - `performance_status: String(32)` (nullable)
- `services/alembic/versions/`
  - `895256767cd7_initial_schema.py` — Initial 6 tables.
  - `a1b2c3d4e5f6_add_deployment_monitoring_prep_fields.py` — Adds the 4 monitoring columns above to `deployments`.
  - **Note:** Migration `a1b2c3d4e5f6` must be applied to the running PostgreSQL container when Docker Desktop is active.

### 2.3 API, Auth, Projects & Quota
- `services/api/main.py` — FastAPI app with `lifespan` calling `serving_service.reconcile_startups(db)`, env-driven CORS (`AIFORGE_CORS_ORIGINS`), mounts `auth_router`, `projects_router`, and `router`.
- `services/api/routes.py` — All workflow/experiment/model/deployment endpoints protected by `Depends(get_current_user)` and PostgreSQL ownership helpers in `services/auth/ownership.py`.
- `services/projects/routes.py` & `services/projects/schemas.py` — `/api/projects*` CRUD and `/api/projects/{project_id}/dashboard`. `ProjectDeploymentSummary` already exposes `monitoring_enabled`, `reference_dataset_uri`, `drift_status`, and `performance_status`.
- `services/serving/quota.py` — Transactional active deployment quota (`MAX_ACTIVE_DEPLOYMENTS_PER_USER=2`), counting `PENDING`, `STAGING`, `DEPLOYING`, `READY` using PostgreSQL `SELECT ... FOR UPDATE` on the `users` row.
- `services/monitoring/` — **Placeholder only** (`.gitkeep`).

### 2.4 MLflow Tracking & Reference Dataset Gap
- `services/tracking/models/dataset_reference.py` — Pydantic `DatasetReference(dataset_id, version, uri, fingerprint)` already exists!
- `services/tracking/adapters/mlflow/mlflow_tracking_backend.py` — Logs `metadata/training_spec.json`, optional `metadata/dataset_reference.json`, `model/` (skops), `outputs/predictions.csv`, and `outputs/cluster_labels.csv`.
  - **Gap:** `train_dataframe()` in `services/api/orchestrator.py` does NOT currently pass `dataset_reference` or save the training dataset snapshot for future drift baselines.

### 2.5 Frontend
- `frontend/package.json` — React 19, Vite 8, `lucide-react`, plus Vitest (`npm test` → `vitest run`) and ESLint (`npm run lint`).
- `frontend/src/features/monitoring/MonitoringDashboard.jsx` — Static placeholder displaying 3 distinct sections (Operational Metrics, Data Drift, Model Performance) with `—` values.
- `frontend/src/features/projects/ProjectDashboard.jsx` — Has `Deployments` tab with a `Monitoring` button per deployment navigating to `MonitoringDashboard`.
- `frontend/src/services/api.js` — Centralized `apiRequest()` with Bearer token injection, `401` logout callback, and structured `{ code, message }` error parsing.

### 2.6 Kubernetes Environment Constraints
- Local cluster: Docker Desktop Kubernetes (`desktop-control-plane`), single node, ~7.55 GiB (`7916528Ki`) allocatable memory, 8 vCPU.
- Existing `InferenceService` predictor pods currently request `1 CPU / 2Gi RAM` each (`aiforge-7c9714f0`, `aiforge-90012c4a`), leaving ~2.5 GiB unallocated when 2 deployments are running.
- **Implication:** Prometheus, Grafana, and Evidently evaluation must be **lean and resource-bounded** for local dev (do NOT deploy the full `kube-prometheus-stack` with Alertmanager/Thanos/Loki by default on Docker Desktop!).

---

## 3. Target Architecture & Data Flow

```mermaid
flowchart TB
    subgraph Client["AIForge Frontend (React 19 + Vite 8)"]
        UI["Project → Deployments → MonitoringDashboard"]
    end

    subgraph Backend["AIForge Backend (FastAPI)"]
        AUTH["Auth + Ownership (JWT + PostgreSQL)"]
        MON_API["Monitoring API (/api/monitoring/*)"]
        PROM_PROXY["Scoped PromQL Client"]
        INGEST["Inference & Ground-Truth Ingestion"]
        EVID_SVC["Evidently Worker / Scheduler"]
        ALERT_SVC["Deterministic Alert Evaluator"]
    end

    subgraph Storage["Persistence Layer"]
        PG[("PostgreSQL\nconfigs, metadata, ground truth,\nreports, alert rules & events")]
        MLF[("MLflow + Artifact Store\nmodels, versioned ref datasets,\nEvidently HTML/JSON artifacts")]
        PVC[("Kubernetes PVC\naiforge-model-artifacts")]
    end

    subgraph K8s["Kubernetes Cluster (Docker Desktop / Prod)"]
        ISVC["KServe InferenceService Pod\nSkopsModel Runtime :8080\nMetrics :9090 /metrics"]
        PROM["Prometheus\n(K8s SD scraping :9090)"]
        GRAF["Grafana (Admin/Ops Only)\nProvisioned Dashboards"]
        CADV["kubelet / cAdvisor\n(CPU, Mem, Pod Restarts)"]
    end

    UI -->|"Bearer JWT"| AUTH --> MON_API
    MON_API --> PROM_PROXY -->|"Server-injected deployment_id"| PROM
    MON_API --> PG
    MON_API -->|"Signed/Scoped artifact read"| MLF
    ISVC -->|"Scrape every 15s"| PROM
    CADV -->|"Scrape"| PROM
    GRAF -->|"Internal ClusterIP"| PROM
    ISVC -.->|"Non-blocking async batch\n(opt-in, PII-filtered)"| INGEST
    INGEST --> PG
    INGEST --> MLF
    EVID_SVC -->|"Reads ref dataset"| MLF
    EVID_SVC -->|"Reads capture batch & ground truth"| PG
    EVID_SVC -->|"Writes report summary"| PG
    EVID_SVC -->|"Writes HTML/JSON report"| MLF
    ALERT_SVC -->|"Evaluates PromQL + Evidently"| PROM
    ALERT_SVC --> PG
```

### Separation of Data Planes
1. **Serving / Data Plane:** KServe `InferenceService` executes `SkopsModel.predict()`. Metrics updates are in-memory atomic counter/histogram increments (<50µs). Optional prediction capture runs asynchronously via a bounded in-memory queue that drops events on overflow — **monitoring can never block, crash, or degrade live inference**.
2. **Operational Telemetry Plane:** Prometheus scrapes `:9090/metrics` on labeled predictor pods + kubelet/cAdvisor metrics. Grafana queries Prometheus internally for operator troubleshooting.
3. **ML Evaluation Plane:** Evidently compares a versioned **reference dataset** (from training/MLflow) against **captured inference micro-batches** (for Data Quality, Data Drift, Prediction Drift) and joined **ground-truth labels** (for Model Performance).
4. **Control / Multi-Tenant Plane:** AIForge API enforces JWT authentication and PostgreSQL ownership on every read/write, injects mandatory `deployment_id` label selectors on every PromQL query, and persists monitoring configurations, report indexes, and alerts.

---

## 4. Explicit Architectural Decisions & Trade-offs

These resolve every design question in Section 5 of the initiative brief.

### Decision 1: Inference Telemetry Exposition in Custom KServe Runtime
- **Decision:** Add `prometheus-client>=0.21.0` to `services/serving/runtime/requirements.txt` and start a dedicated Prometheus HTTP server on port **`9090`** (`/metrics`) inside `services/serving/runtime/main.py` via `start_http_server(int(os.getenv("METRICS_PORT", "9090")))`.
- **Why port `9090` instead of KServe's `:8080/metrics`:**
  - Keeps inference traffic (`:8080`) completely isolated from scraping traffic (`:9090`).
  - Avoids exposing Prometheus metrics publicly through the KServe Ingress/router URL.
  - Allows Kubernetes `NetworkPolicy` to permit only Prometheus to scrape `:9090`.
- **Metric Names & Low-Cardinality Labels:**
  - `aiforge_inference_requests_total{deployment_id, model_version, protocol, outcome}` (Counter)
  - `aiforge_inference_request_duration_seconds{deployment_id, model_version, protocol}` (Histogram with ML-appropriate buckets: `0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5`)
  - `aiforge_inference_batch_size{deployment_id, model_version, protocol}` (Histogram: `1, 2, 5, 10, 25, 50, 100, 250`)
  - `aiforge_inference_errors_total{deployment_id, model_version, protocol, error_type}` (Counter; `error_type` bounded enum: `invalid_input`, `model_error`, `not_ready`, `internal`)
  - `aiforge_model_loaded{deployment_id, model_version}` (Gauge: `1` when `ready`, `0` otherwise)
  - `aiforge_capture_dropped_total{deployment_id}` (Counter for monitoring self-health)
- **Forbidden Labels (Cardinality Guardrail):** Never use `request_id`, `prediction_id`, `user_email`, `input_feature_value`, `timestamp`, or unbounded `model_name` strings in Prometheus labels.

### Decision 2: Dynamic Prometheus Discovery of `InferenceService` Pods
- **Decision:** Use **annotation-based Kubernetes pod service discovery** (`kubernetes_sd_configs: [{ role: pod }]`) in Prometheus with `relabel_configs` matching `prometheus.io/scrape="true"` and `app.kubernetes.io/managed-by="aiforge"` (or `serving.kserve.io/inferenceservice` present).
- **Why not Prometheus Operator `ServiceMonitor`/`PodMonitor` CRDs:**
  - Docker Desktop Kubernetes does not ship Prometheus Operator CRDs, and installing `kube-prometheus-stack` consumes ~1.2–2 GiB RAM.
  - Plain Kubernetes SD works identically on Docker Desktop K8s and managed Kubernetes, requires zero CRDs, and automatically discovers new/restarted/deleted `InferenceService` pods within 15 seconds.
- **Note for Production:** An optional `PodMonitor` manifest can be added alongside plain K8s SD if a cluster already runs Prometheus Operator.

### Decision 3: Associating Metrics with AIForge Deployment IDs & Model Versions
- **Decision:** Update `KServeDeployer._build_resource()` to accept optional `deployment_id` and `project_id` metadata and inject:
  - **Pod template annotations:** `prometheus.io/scrape: "true"`, `prometheus.io/path: "/metrics"`, `prometheus.io/port: "9090"`
  - **Pod template labels:** `aiforge.io/managed: "true"`, `aiforge.io/deployment-id: "<uuid>"`
  - **Container env vars:** `AIFORGE_DEPLOYMENT_ID`, `AIFORGE_MODEL_VERSION`
- **Trade-off:** Using the immutable PostgreSQL `deployments.id` UUID (not user-facing email or mutable name) guarantees:
  - Zero PII leakage in Prometheus.
  - Stable identity even if KServe recreates pods (`ReplicaSet` rollouts) with new pod names.
  - Clean 1:1 mapping from `DeploymentRecord.id` in PostgreSQL to Prometheus series `{deployment_id="<uuid>"}`.

### Decision 4: Evidently Execution Model
- **Decision:** Run Evidently via a **hybrid on-demand + scheduled background worker** (`services/monitoring/worker.py`, executed as a lightweight standalone process or FastAPI lifespan-managed scheduler controlled by `AIFORGE_MONITORING_SCHEDULER_ENABLED`), **never inside the KServe inference container**.
- **Rationale:**
  - Installing `evidently` inside the KServe runtime image would bloat it by hundreds of MB and consume extra RAM per predictor pod.
  - Running a single shared worker/service in the backend tier lets users trigger **on-demand evaluation** (`POST /api/monitoring/deployments/{id}/evaluate`) AND schedule periodic runs (`schedule_interval_minutes`, default `60`, disabled until `monitoring_enabled=true`).
  - Trade-off: In local dev, the scheduler thread can run in-process with `max_workers=1` to save memory; in production, the same `worker.py` entrypoint runs as a separate Kubernetes Deployment/CronJob.

### Decision 5: Reference Dataset Storage & Versioning
- **Decision:** Store reference dataset snapshots as **Parquet (or compressed CSV) artifacts in MLflow** under the training run's `monitoring/reference/` artifact path (reusing existing MLflow artifact storage — **no MinIO introduced**), indexed in PostgreSQL table `reference_datasets` with SHA-256 `fingerprint`, `schema_json`, `row_count`, `target_column`, `version`, and `mlflow_artifact_uri`.
- **Rationale:**
  - Reuses existing `services/tracking/models/dataset_reference.py` and MLflow `download_artifact()`.
  - Supports both auto-captured training baseline (from `train_dataframe()`) and explicit user upload (`POST /api/monitoring/deployments/{id}/reference-dataset`).
  - Immutable versioning allows comparing drift against the exact training baseline or a newer approved baseline without mutating prior reports.

### Decision 6: Privacy-Preserving Prediction & Ground-Truth Collection
- **Decision:**
  - **Opt-in per deployment** (`monitoring_enabled=false` by default, configurable `capture_sampling_rate` in `[0.0, 1.0]`, default `1.0` when enabled or `0.1` for high-traffic prod).
  - **Column allowlist / PII exclusion:** `monitoring_configs.excluded_columns` strips sensitive columns (e.g., `email`, `phone`, `ssn`, `customer_name`) **inside the runtime before enqueueing**.
  - **Opaque `prediction_id`:** Runtime generates (or accepts caller-supplied) `prediction_id` UUID returned in response headers (`X-AIForge-Prediction-Id`). Ground-truth ingestion joins on `(deployment_id, prediction_id)` — no PII needed.
  - **Bounded non-blocking delivery:** Runtime pushes sanitized records into a `queue.Queue(maxsize=1000)` flushed asynchronously by a daemon thread in micro-batches (e.g., every 5s or 50 records) to `POST /api/internal/monitoring/ingest` authenticated by a **per-deployment ingestion token** (hashed in DB, rotated on demand). On queue full or API outage, drop the batch and increment `aiforge_capture_dropped_total` — **never fail inference**.
  - **Retention:** Prediction payloads expire after `capture_retention_days` (default `30` days).

### Decision 7: Evidently Report Storage & Presentation
- **Decision:** **Split storage:**
  - **PostgreSQL (`monitoring_reports`):** Small structured metadata + JSON summary (`overall_drift_detected`, `drift_share`, `drifted_columns`, `quality_summary`, `performance_metrics`, `row_counts`, `status`, timestamps).
  - **MLflow / local artifact directory:** Full Evidently HTML report and full JSON payload (downloaded on demand via authenticated `GET /api/monitoring/reports/{report_id}/artifact?format=html|json`).
- **Presentation:** AIForge frontend renders clean native React cards/tables from the PostgreSQL JSON summary. Full Evidently HTML is opened only behind an explicit **"View Full Report"** button inside a sandboxed `<iframe sandbox="" srcDoc={...}>` (or authenticated download) — never trusting unsanitized HTML directly in the app DOM.

### Decision 8: Grafana Provisioning & Maintenance
- **Decision:** Version-control Grafana provisioning files under `platform/monitoring/grafana/`:
  - `provisioning/datasources/prometheus.yml` (points to internal `http://prometheus.monitoring.svc.cluster.local:9090`).
  - `provisioning/dashboards/dashboards.yml` + static JSON dashboard files (`aiforge-serving-ops.json`, `aiforge-cluster-health.json`).
- **Access Model:** Grafana runs as a **ClusterIP-only** service (accessed locally via `kubectl port-forward` by platform admins, or behind admin SSO in prod). **Ordinary AIForge users never receive raw Grafana credentials or unrestricted Explore access.**

### Decision 9: Efficient Monitoring Queries from AIForge
- **Decision:**
  - Backend `PrometheusClient` (`services/monitoring/prometheus_client.py`) executes **fixed, parameterized PromQL templates** (never arbitrary user strings) with server-injected `deployment_id="<uuid>"` and bounded time ranges (`15m`, `1h`, `6h`, `24h`, `7d`).
  - Short-TTL in-memory response cache (10–15 seconds keyed by `(deployment_id, range)`) prevents UI polling from hammering Prometheus.
  - Evidently historical trends query indexed PostgreSQL `monitoring_reports` rows directly — zero file scanning required for charts.

### Decision 10: Behavior When a Deployment Is Deleted
- **Decision:** Preserve auditability while halting active cost/collection:
  - Soft-deleted `DeploymentRecord` (`deleted_at IS NOT NULL`) retains its historical `monitoring_reports`, `alert_events`, and `reference_datasets` links in PostgreSQL (read-only access via project history).
  - Scheduled Evidently evaluations and active alert evaluations **immediately skip** deployments where `deleted_at IS NOT NULL` or `status == "DELETED"`.
  - Prometheus naturally drops the scrape target when the KServe pod terminates; historical TSDB samples age out via Prometheus retention (`--storage.tsdb.retention.time=15d`).
  - Prediction capture batches respect `capture_retention_days` TTL cleanup.

### Decision 11: Behavior During API Restarts & Kubernetes Recovery
- **Decision:**
  - Monitoring configuration, capture batches, ground truth, report history, and alert state live in **PostgreSQL** (never solely in memory).
  - On FastAPI startup (`lifespan` in `services/api/main.py`), extend `reconcile_startups(db)` to:
    1. Reconcile in-progress deployments (already implemented).
    2. Resume monitoring schedules for active `READY` deployments with `monitoring_enabled=true`.
    3. Mark any interrupted `RUNNING` `monitoring_reports` jobs older than the worker timeout as `FAILED` so they do not stay stuck forever.
  - If Prometheus or Grafana restarts, live inference pods remain unaffected; scraping automatically resumes when Prometheus comes back up.

---

## 5. Database Schema & Alembic Migration Design

All new tables live in `services/db/models.py` (using `Uuid(as_uuid=False)` PKs and deterministic naming conventions from `services/db/base.py`). Existing Phase 8 columns on `deployments` are preserved and reused.

```mermaid
erDiagram
    deployments ||--o| monitoring_configs : configures
    deployments ||--o{ reference_datasets : baselines
    deployments ||--o{ prediction_records : captures
    prediction_records ||--o| ground_truth_records : labels
    deployments ||--o{ monitoring_reports : evaluates
    deployments ||--o{ alert_rules : watches
    alert_rules ||--o{ alert_events : triggers
```

### New Tables

1. **`reference_datasets`**
   - `id` (UUID PK), `project_id` (FK `projects.id` CASCADE, indexed), `user_id` (FK `users.id` CASCADE, indexed), `deployment_id` (FK `deployments.id` SET NULL, nullable, indexed)
   - `name` (`String(255)`), `version` (`Integer`, default `1`), `source_type` (`String(32)`: `training_snapshot` | `manual_upload`)
   - `artifact_uri` (`String(1024)`), `fingerprint_sha256` (`String(64)`), `row_count` (`Integer`), `target_column` (`String(255)`, nullable), `task_type` (`String(32)`, nullable), `schema_json` (`JSON`)
   - `created_at` (`DateTime(tz)`)
   - UniqueConstraint: `(project_id, name, version)`

2. **`monitoring_configs`**
   - `id` (UUID PK), `deployment_id` (FK `deployments.id` CASCADE, **unique**, indexed), `project_id` (FK `projects.id` CASCADE), `user_id` (FK `users.id` CASCADE)
   - `enabled` (`Boolean`, default `false`)
   - `capture_enabled` (`Boolean`, default `false`), `capture_sampling_rate` (`Float`, default `1.0`)
   - `excluded_columns` (`JSON`, default `[]`), `ingest_token_hash` (`String(255)`, nullable)
   - `reference_dataset_id` (FK `reference_datasets.id` SET NULL, nullable)
   - `schedule_interval_minutes` (`Integer`, default `60`)
   - `capture_retention_days` (`Integer`, default `30`), `report_retention_days` (`Integer`, default `90`)
   - `last_evaluated_at` (`DateTime(tz)`, nullable)
   - `created_at`, `updated_at`

3. **`prediction_records`**
   - `id` (UUID PK), `deployment_id` (FK `deployments.id` CASCADE, indexed), `project_id` (FK `projects.id` CASCADE), `user_id` (FK `users.id` CASCADE)
   - `prediction_id` (`String(128)`, not null), `model_version` (`Integer`), `protocol` (`String(16)`)
   - `features_json` (`JSON`, PII-filtered), `prediction_value` (`JSON`), `predicted_at` (`DateTime(tz)`, indexed)
   - `expires_at` (`DateTime(tz)`, indexed)
   - UniqueConstraint: `(deployment_id, prediction_id)`
   - Index: `(deployment_id, predicted_at)`

4. **`ground_truth_records`**
   - `id` (UUID PK), `deployment_id` (FK `deployments.id` CASCADE, indexed), `prediction_record_id` (FK `prediction_records.id` CASCADE, unique)
   - `prediction_id` (`String(128)`, not null), `actual_value` (`JSON`), `recorded_at` (`DateTime(tz)`, indexed)
   - UniqueConstraint: `(deployment_id, prediction_id)`

5. **`monitoring_reports`**
   - `id` (UUID PK), `deployment_id` (FK `deployments.id` CASCADE, indexed), `project_id` (FK `projects.id` CASCADE), `user_id` (FK `users.id` CASCADE)
   - `reference_dataset_id` (FK `reference_datasets.id` SET NULL, nullable)
   - `report_type` (`String(32)`: `data_quality` | `data_drift` | `prediction_drift` | `model_performance` | `full`)
   - `status` (`String(32)`: `PENDING` | `RUNNING` | `COMPLETED` | `FAILED`)
   - `trigger` (`String(32)`: `manual` | `scheduled`)
   - `window_start`, `window_end` (`DateTime(tz)`), `reference_rows` (`Integer`), `current_rows` (`Integer`), `ground_truth_rows` (`Integer`)
   - `drift_detected` (`Boolean`, nullable), `drift_share` (`Float`, nullable)
   - `performance_degraded` (`Boolean`, nullable)
   - `summary_json` (`JSON`, nullable), `html_artifact_uri` (`String(1024)`, nullable), `json_artifact_uri` (`String(1024)`, nullable)
   - `error_message` (`Text`, nullable)
   - `created_at`, `completed_at`
   - Index: `(deployment_id, created_at)`

6. **`alert_rules`**
   - `id` (UUID PK), `deployment_id` (FK `deployments.id` CASCADE, indexed), `project_id` (FK `projects.id` CASCADE), `user_id` (FK `users.id` CASCADE)
   - `name` (`String(150)`), `category` (`String(32)`: `operational` | `data_drift` | `prediction_drift` | `model_performance`)
   - `metric_key` (`String(64)` e.g. `error_rate`, `latency_p95_ms`, `drift_share`, `primary_metric_drop`)
   - `operator` (`String(8)`: `gt` | `gte` | `lt` | `lte`), `threshold` (`Float`)
   - `severity` (`String(16)`: `info` | `warning` | `critical`), `cooldown_minutes` (`Integer`, default `30`)
   - `enabled` (`Boolean`, default `true`), `last_triggered_at` (`DateTime(tz)`, nullable)
   - `created_at`, `updated_at`

7. **`alert_events`**
   - `id` (UUID PK), `alert_rule_id` (FK `alert_rules.id` CASCADE, indexed), `deployment_id` (FK `deployments.id` CASCADE, indexed), `project_id` (FK `projects.id` CASCADE), `user_id` (FK `users.id` CASCADE)
   - `status` (`String(16)`: `FIRING` | `ACKNOWLEDGED` | `RESOLVED`), `severity` (`String(16)`)
   - `metric_value` (`Float`), `threshold` (`Float`), `message` (`Text`)
   - `triggered_at` (`DateTime(tz)`, indexed), `acknowledged_at` (`DateTime(tz)`, nullable), `resolved_at` (`DateTime(tz)`, nullable)

---

## 6. API Contract Design

All user endpoints live under `/api/monitoring` and require `Depends(get_current_user)` + strict PostgreSQL ownership verification (`404` on missing or cross-user resources). Internal ingestion uses a per-deployment hashed bearer token (`X-AIForge-Ingest-Token`).

| Method & Path | Auth | Purpose |
| --- | --- | --- |
| `GET /api/monitoring/deployments/{deployment_id}/config` | JWT + Owner | Get monitoring config (never returns `ingest_token_hash`). |
| `PUT /api/monitoring/deployments/{deployment_id}/config` | JWT + Owner | Enable/disable monitoring, set sampling, excluded columns, schedule, retention. |
| `POST /api/monitoring/deployments/{deployment_id}/ingest-token/rotate` | JWT + Owner | Generate & return a new raw ingest token once; store Argon2/SHA-256 hash. |
| `POST /api/monitoring/deployments/{deployment_id}/reference-dataset` | JWT + Owner | Upload/register a new versioned reference dataset snapshot. |
| `GET /api/monitoring/deployments/{deployment_id}/reference-datasets` | JWT + Owner | List reference dataset versions linked to the deployment/project. |
| `GET /api/monitoring/deployments/{deployment_id}/metrics?range=1h` | JWT + Owner | Scoped Prometheus operational metrics (`request_rate`, `latency_p50/p95/p99`, `error_rate`, `cpu`, `memory`, `pod_status`). |
| `POST /api/internal/monitoring/ingest` | Ingest Token | Receive sanitized prediction micro-batch from KServe runtime. |
| `POST /api/monitoring/deployments/{deployment_id}/ground-truth` | JWT + Owner | Upload JSON batch (or CSV) of `{prediction_id, actual_value}` labels. |
| `POST /api/monitoring/deployments/{deployment_id}/evaluate` | JWT + Owner | Trigger an on-demand Evidently report (`202 Accepted` + `report_id`). |
| `GET /api/monitoring/deployments/{deployment_id}/reports` | JWT + Owner | Paginated list of historical Evidently report summaries. |
| `GET /api/monitoring/reports/{report_id}` | JWT + Owner | Detailed report summary JSON (separate drift & performance sections). |
| `GET /api/monitoring/reports/{report_id}/artifact?format=html\|json` | JWT + Owner | Authenticated download/view of full Evidently HTML or JSON report. |
| `GET/POST /api/monitoring/deployments/{deployment_id}/alert-rules` | JWT + Owner | List or create alert rules. |
| `PUT/DELETE /api/monitoring/alert-rules/{rule_id}` | JWT + Owner | Update or delete an owned alert rule. |
| `GET /api/monitoring/deployments/{deployment_id}/alerts` | JWT + Owner | List active & historical alert events (`status`, `category` filters). |
| `POST /api/monitoring/alerts/{event_id}/acknowledge` | JWT + Owner | Mark alert event `ACKNOWLEDGED`. |
| `POST /api/monitoring/alerts/{event_id}/resolve` | JWT + Owner | Mark alert event `RESOLVED`. |

---

## 7. Phase-by-Phase Implementation Plan (Phases O0–O10)

### Phase O0: Architecture, Monitoring Contracts & Schema Foundation
1. **Objective:** Establish `services/monitoring/` package contracts, Pydantic schemas, environment config, and Alembic schema for all monitoring entities.
2. **Features:** Config loader (`AIFORGE_PROMETHEUS_URL`, `AIFORGE_MONITORING_SCHEDULER_ENABLED`, `AIFORGE_MONITORING_ARTIFACTS_DIR`), Pydantic request/response schemas, ORM models, migration.
3. **Existing files to modify:** `services/db/models.py`, `.env.example`.
4. **New files to create:** `services/monitoring/{__init__.py,config.py,schemas.py,repository.py}`, `services/alembic/versions/<rev>_add_monitoring_tables.py`, `services/monitoring/tests/test_monitoring_models.py`.
5. **DB changes:** Add the 7 tables from Section 5; keep existing Phase 8 `deployments` columns synced as denormalized latest-status cache.
6. **API changes:** None (foundation only).
7. **Frontend changes:** None.
8. **Infra changes:** None.
9. **Dependencies:** Phase 4–8 complete; apply pending migration `a1b2c3d4e5f6` on live PostgreSQL first.
10. **Tests:** ORM CRUD/FK/cascade/unique-constraint tests; Alembic `upgrade → downgrade → upgrade` roundtrip on SQLite and live PostgreSQL.
11. **Definition of done:** All monitoring tables exist cleanly in migrations and pass roundtrip + unit tests.
12. **Risks:** Column type drift between SQLite tests and PostgreSQL (`JSON` vs `JSONB` — use SQLAlchemy generic `JSON` for compatibility, or `with_variant(JSONB(), "postgresql")`).

---

### Phase O1: Custom KServe Runtime Instrumentation
1. **Objective:** Instrument `SkopsModel` and `serving/runtime/main.py` with low-cardinality Prometheus metrics and an optional, non-blocking prediction capture hook.
2. **Features:** Metrics server on `:9090/metrics`; counters/histograms/gauges per Decision 1; `X-AIForge-Prediction-Id` response header; non-blocking bounded capture queue (`queue.Queue(maxsize=1000)` + PII exclusion allowlist + daemon flush thread).
3. **Existing files to modify:** `services/serving/runtime/requirements.txt` (add `prometheus-client>=0.21.0`), `services/serving/runtime/Dockerfile` (`EXPOSE 8080 8081 9090`), `services/serving/runtime/main.py`, `services/serving/runtime/model.py`, `services/serving/runtime/tests/test_model.py`.
4. **New files to create:** `services/serving/runtime/metrics.py`, `services/serving/runtime/capture.py`, `services/serving/runtime/tests/test_runtime_metrics.py`.
5. **DB changes:** None.
6. **API changes:** Runtime exposes `GET :9090/metrics` (Prometheus text exposition format). Inference V1/V2 payloads stay 100% backward compatible.
7. **Frontend changes:** None.
8. **Infra changes:** Rebuild `aiforge/skops-runtime:dev` image (`docker build -f services/serving/runtime/Dockerfile -t aiforge/skops-runtime:dev services/`).
9. **Dependencies:** Phase O0 (metric taxonomy & label contract).
10. **Tests:** Unit tests verifying V1/V2 counter increments, latency observation, error classification (`invalid_input`, `model_error`), queue overflow drop counting without failing `predict()`, and PII column stripping; live curl to `:9090/metrics` inside container.
11. **Definition of done:** Custom runtime exposes valid Prometheus metrics on `:9090/metrics` and inference passes with capture enabled, disabled, or backend unreachable.
12. **Risks:** Blocking inference on HTTP flush (mitigated by bounded queue + daemon thread + short timeout `2s`); high-cardinality labels (mitigated by strict label allowlist).

---

### Phase O2: KServe Metadata Injection & Prometheus Discovery
1. **Objective:** Deploy lean Prometheus in Kubernetes with dynamic pod discovery for AIForge `InferenceService` pods.
2. **Features:** Inject `aiforge.io/deployment-id`, `aiforge.io/project-id`, `prometheus.io/{scrape,path,port}` into `InferenceService` pod specs; Prometheus ConfigMap with K8s SD + kubelet/cAdvisor scrape jobs; RBAC `ServiceAccount`/`ClusterRole`/`ClusterRoleBinding` (read-only pod/node/service discovery).
3. **Existing files to modify:** `services/serving/adapters/kserve/kserve_deployer.py`, `services/serving/serving_service.py` (pass `deployment_id` & `project_id`), `services/serving/tests/test_kserve_deployer.py`.
4. **New files to create:** `platform/monitoring/k8s/namespace.yaml`, `platform/monitoring/k8s/prometheus-rbac.yaml`, `platform/monitoring/k8s/prometheus-configmap.yaml`, `platform/monitoring/k8s/prometheus-deployment.yaml`, `services/monitoring/prometheus_client.py`, `services/monitoring/tests/test_prometheus_client.py`.
5. **DB changes:** None.
6. **API changes:** None (internal `PrometheusClient` wraps fixed PromQL templates with mandatory `deployment_id` injection and 10–15s TTL cache).
7. **Frontend changes:** None.
8. **Infra changes:** Deploy `monitoring` namespace with Prometheus (`requests: 100m/256Mi`, `limits: 500m/512Mi`, `--storage.tsdb.retention.time=15d`, `emptyDir` or optional small 2Gi PVC).
9. **Dependencies:** Phase O1.
10. **Tests:** Unit tests for KServe manifest annotations/labels and `PrometheusClient` query-injection safety; live K8s test confirming Prometheus auto-discovers a newly created test `InferenceService` pod (`UP`) and removes it after deletion.
11. **Definition of done:** Prometheus runs within budget on Docker Desktop K8s and automatically scrapes dynamic `InferenceService` pods with `deployment_id` labels.
12. **Risks:** Docker Desktop K8s memory pressure (mitigated by single-replica 256Mi–512Mi cap and 15s scrape interval).

---

### Phase O3: Grafana Provisioning & Operational Dashboards
1. **Objective:** Provision an internal, ops-only Grafana instance with version-controlled datasources and dashboards.
2. **Features:** Pre-provisioned Prometheus datasource; dashboards for (a) AIForge Serving Overview (request rate, latency quantiles, error rate, active pods, dropped capture events) and (b) Kubernetes Node & Pod Resources (CPU, memory, restarts, OOMs).
3. **Existing files to modify:** None (or `README.md` / `platform/monitoring/README.md` docs).
4. **New files to create:** `platform/monitoring/k8s/grafana-deployment.yaml` (ClusterIP only, `requests: 50m/128Mi`, `limits: 250m/256Mi`), `platform/monitoring/grafana/provisioning/datasources/prometheus.yml`, `platform/monitoring/grafana/provisioning/dashboards/dashboards.yml`, `platform/monitoring/grafana/dashboards/aiforge-serving-ops.json`, `platform/monitoring/grafana/dashboards/aiforge-cluster-health.json`.
5. **DB changes:** None.
6. **API changes:** None.
7. **Frontend changes:** None (Grafana is NOT embedded or linked directly for ordinary users).
8. **Infra changes:** Deploy Grafana in `monitoring` namespace using K8s Secret for admin credentials (never hardcoded in YAML).
9. **Dependencies:** Phase O2.
10. **Tests:** Validate JSON dashboard syntax; deploy to local K8s and verify datasource health + live panels via `kubectl port-forward`.
11. **Definition of done:** Grafana starts healthy with provisioned dashboards displaying live Prometheus metrics and zero external/public exposure.
12. **Risks:** Secret leakage (use K8s `Secret` / `.env` placeholder only, never commit real passwords).

---

### Phase O4: Reference Dataset Management & Versioning
1. **Objective:** Store, fingerprint, and version immutable reference datasets for ML drift and quality comparisons.
2. **Features:** Save optional reference dataset snapshot during `train_dataframe()` to MLflow artifacts (`monitoring/reference/reference.parquet`) + register `reference_datasets` row; support manual CSV/Parquet upload endpoint for baseline updates; enforce schema compatibility check against model `feature_names_in_`.
3. **Existing files to modify:** `services/api/orchestrator.py`, `services/api/routes.py` (attach `DatasetReference` and snapshot on training), `services/tracking/adapters/mlflow/mlflow_tracking_backend.py` (helper to persist reference artifact).
4. **New files to create:** `services/monitoring/reference_service.py`, `services/monitoring/tests/test_reference_service.py`.
5. **DB changes:** Uses `reference_datasets` and updates `deployments.reference_dataset_uri` / `monitoring_configs.reference_dataset_id`.
6. **API changes:** `POST /api/monitoring/deployments/{deployment_id}/reference-dataset`, `GET /api/monitoring/deployments/{deployment_id}/reference-datasets`.
7. **Frontend changes:** Deferred to Phase O8 (or minimal baseline selector modal).
8. **Infra changes:** None (reuses MLflow artifact storage; no MinIO).
9. **Dependencies:** Phase O0.
10. **Tests:** Upload valid CSV, reject empty/invalid/oversized CSV, verify SHA-256 fingerprint, monotonic versioning (`v1`, `v2`), and cross-user `404` isolation.
11. **Definition of done:** Deployments can resolve an immutable versioned reference dataset artifact with verified schema metadata.
12. **Risks:** Large CSV uploads consuming memory/disk (enforce upload size cap & row sampling limit, e.g., 50,000 rows max for reference snapshots).

---

### Phase O5: Prediction Data & Ground-Truth Ingestion
1. **Objective:** Ingest sanitized inference micro-batches and delayed ground-truth labels linked by opaque `prediction_id`.
2. **Features:** Per-deployment ingest token generation/rotation (hashed at rest); `POST /api/internal/monitoring/ingest` validating token, schema, sampling, and `expires_at` TTL; `POST /api/monitoring/deployments/{deployment_id}/ground-truth` supporting JSON batch and CSV upload.
3. **Existing files to modify:** `services/api/main.py` (mount `monitoring_router`), `services/monitoring/repository.py`.
4. **New files to create:** `services/monitoring/ingestion_service.py`, `services/monitoring/routes.py` (initial ingest + config + ground-truth endpoints), `services/monitoring/tests/test_ingestion.py`.
5. **DB changes:** Uses `monitoring_configs`, `prediction_records`, `ground_truth_records`.
6. **API changes:** `PUT /config`, `POST /ingest-token/rotate`, `POST /api/internal/monitoring/ingest`, `POST /ground-truth`.
7. **Frontend changes:** None yet (wired in Phase O8).
8. **Infra changes:** Inject `AIFORGE_INGEST_URL` and ingest token K8s Secret (optional) when deploying with `monitoring_enabled=true`.
9. **Dependencies:** Phases O0, O1, O4.
10. **Tests:** Verify invalid/revoked ingest token → `401`, PII excluded columns dropped, duplicate `prediction_id` idempotent upsert, ground-truth join by `(deployment_id, prediction_id)`, cross-user rejection → `404`.
11. **Definition of done:** Runtime micro-batches and ground-truth labels persist cleanly with privacy guarantees and idempotency.
12. **Risks:** Database bloat from high-volume predictions (mitigated by configurable sampling rate + `expires_at` TTL pruning in Phase O10).

---

### Phase O6: Evidently AI Evaluation Engine & Drift Worker
1. **Objective:** Integrate Evidently AI to run Data Quality, Data Drift, Prediction Drift, and Model Performance evaluations on-demand and on schedule.
2. **Features:** Add `evidently` dependency to `services/pyproject.toml` (only in backend, NOT runtime image!); compute **separate** drift (`drift_detected`, `drift_share`, per-column scores) and performance (`accuracy`/`f1`/`roc_auc` or `mae`/`rmse`/`r2`, `performance_degraded`) results; save HTML + full JSON reports to artifact store and summaries to `monitoring_reports`; update denormalized `deployments.drift_status` & `deployments.performance_status`.
3. **Existing files to modify:** `services/pyproject.toml`, `services/uv.lock`, `services/api/main.py` (optional scheduler startup behind `AIFORGE_MONITORING_SCHEDULER_ENABLED`).
4. **New files to create:** `services/monitoring/evidently_service.py`, `services/monitoring/worker.py`, `services/monitoring/tests/test_evidently_service.py`.
5. **DB changes:** Writes `monitoring_reports`, updates `monitoring_configs.last_evaluated_at`, `deployments.drift_status`, `deployments.performance_status`.
6. **API changes:** `POST /api/monitoring/deployments/{deployment_id}/evaluate` (`202 Accepted`), `GET /reports`, `GET /reports/{report_id}`, `GET /reports/{report_id}/artifact`.
7. **Frontend changes:** None yet.
8. **Infra changes:** Local dev runs lightweight in-process scheduler (`max_workers=1`); optional K8s worker Deployment manifest `platform/monitoring/k8s/evidently-worker.yaml` for production.
9. **Dependencies:** Phases O0, O4, O5.
10. **Tests:** Synthetic reference vs drifted current DataFrame produces `drift_detected=True` and non-zero `drift_share`; identical datasets produce `drift_detected=False`; classification/regression ground-truth join computes performance metrics separately from drift; graceful `FAILED` status when `< min_rows`.
11. **Definition of done:** On-demand and scheduled Evidently runs complete reliably, store summary + HTML/JSON artifacts, and strictly separate data drift from performance degradation.
12. **Risks:** Evidently version API churn (pin exact version tested in `services/pyproject.toml` and wrap behind `evidently_service.py` adapter boundary).

---

### Phase O7: AIForge Monitoring APIs (Multi-Tenant & Isolated)
1. **Objective:** Complete all `/api/monitoring/*` endpoints with full authentication, ownership enforcement, caching, and safe artifact serving.
2. **Features:** Wire `GET /metrics?range=15m|1h|6h|24h|7d` using `PrometheusClient` (strict server-side `deployment_id` filter); finalize report listing/detail/artifact download; finalize config & reference dataset endpoints; ensure zero raw PromQL exposure or cross-user leakage.
3. **Existing files to modify:** `services/monitoring/routes.py`, `services/monitoring/schemas.py`.
4. **New files to create:** `services/monitoring/tests/test_monitoring_routes.py`.
5. **DB changes:** None.
6. **API changes:** Full contract from Section 6 finalized.
7. **Frontend changes:** Add `frontend/src/services/monitoringService.js`.
8. **Infra changes:** None.
9. **Dependencies:** Phases O2, O4, O5, O6.
10. **Tests:** Auth `401` tests, Alice/Bob cross-user `404` tests on every endpoint, PromQL injection attempt rejected (`range` allowlist), HTML artifact served with `X-Content-Type-Options: nosniff` and `Content-Disposition: attachment` or safe header.
11. **Definition of done:** Every endpoint in Section 6 works end-to-end with verified multi-tenant isolation.
12. **Risks:** Large HTML report streaming (stream file responses cleanly with `FileResponse`).

---

### Phase O8: Frontend Monitoring Dashboards
1. **Objective:** Replace the Phase 8 placeholder `MonitoringDashboard.jsx` with live, deployment-scoped monitoring views.
2. **Features:**
   - Time-range selector (`15m`, `1h`, `6h`, `24h`, `7d`) + auto-refresh toggle.
   - **Operational Metrics Panel:** Request rate, latency p50/p95/p99, error rate, CPU/memory, pod status, lightweight SVG sparklines.
   - **Data Quality & Data Drift Panel:** Overall drift badge, drift share, per-feature drift table.
   - **Prediction Drift Panel:** Prediction distribution shift summary.
   - **Model Performance Panel:** Separate ground-truth performance cards + degradation indicator + ground-truth upload modal.
   - **Report History & Full Report Viewer:** Paginated historical runs, expandable JSON summary, sandboxed Evidently HTML report modal (`<iframe sandbox="" />`).
   - **Monitoring Config Modal:** Toggle monitoring/capture, sampling rate, excluded PII columns, schedule interval, ingest token rotation (shown once).
3. **Existing files to modify:** `frontend/src/features/monitoring/MonitoringDashboard.jsx`, `frontend/src/features/projects/ProjectDashboard.jsx`, `frontend/src/styles/global.css`.
4. **New files to create:** `frontend/src/services/monitoringService.js`, `frontend/src/features/monitoring/{OperationalMetricsPanel.jsx,DataDriftPanel.jsx,ModelPerformancePanel.jsx,ReportHistoryTable.jsx,MonitoringConfigModal.jsx,GroundTruthModal.jsx,MonitoringDashboard.test.jsx}`.
5. **DB changes:** None.
6. **API changes:** Consumes `/api/monitoring/*`.
7. **Frontend changes:** Full `Project → Deployments → Select Model → Monitoring Dashboard` workflow.
8. **Infra changes:** None.
9. **Dependencies:** Phase O7.
10. **Tests:** Vitest component tests (`MonitoringDashboard.test.jsx`) mocking `monitoringService.js`, verifying loading/empty/error states, separate drift vs performance display, config save, and report modal; `npm run lint` and `npm run build`.
11. **Definition of done:** Users can monitor, configure, upload ground truth, trigger evaluations, and inspect historical Evidently reports entirely within AIForge.
12. **Risks:** Rendering untrusted HTML (mitigated via `<iframe sandbox="" srcDoc={html} />` without `allow-scripts` unless explicitly isolated).

---

### Phase O9: Alerting & Notification Infrastructure
1. **Objective:** Add deterministic, deployment-scoped alert rules, event lifecycle, deduplication, and pluggable notification hooks.
2. **Features:** Evaluate operational rules (from Prometheus) and ML rules (from latest completed `monitoring_reports`: `drift_share`, `primary_metric_drop`); cooldown deduplication; `FIRING → ACKNOWLEDGED → RESOLVED` lifecycle; notification interface (`Notifier` ABC with logging/webhook implementations, disabled by default).
3. **Existing files to modify:** `services/monitoring/routes.py`, `services/monitoring/worker.py`, `frontend/src/features/monitoring/MonitoringDashboard.jsx`.
4. **New files to create:** `services/monitoring/alerting.py`, `services/monitoring/notifications.py`, `services/monitoring/tests/test_alerting.py`, `frontend/src/features/monitoring/AlertsPanel.jsx`.
5. **DB changes:** Uses `alert_rules` and `alert_events`.
6. **API changes:** Alert rule CRUD + alert listing + acknowledge/resolve endpoints from Section 6.
7. **Frontend changes:** Add `AlertsPanel` tab/section inside `MonitoringDashboard` with rule creation, severity badges, and acknowledge/resolve buttons.
8. **Infra changes:** Optional `AIFORGE_ALERT_WEBHOOK_URL` env var placeholder in `.env.example`.
9. **Dependencies:** Phases O2, O6, O7, O8.
10. **Tests:** Threshold crossings fire alerts; cooldown suppresses duplicates; metric recovery auto-resolves; cross-user ack/delete returns `404`; webhook failure logs without crashing worker.
11. **Definition of done:** Both operational and ML drift/performance alerts fire deterministically, deduplicate cleanly, and manage lifecycle inside AIForge.
12. **Risks:** Alert fatigue (default `cooldown_minutes=30` and explicit hysteresis/recovery checks).

---

### Phase O10: Historical Reports, Retention, Recovery & Operational Hardening
1. **Objective:** Harden retention, deletion semantics, API/Kubernetes recovery, resource limits, security headers, and end-to-end verification.
2. **Features:** Retention pruning job (delete expired `prediction_records`, prune old report artifacts per `report_retention_days`, archive/resolve orphaned `FIRING` alerts on deleted deployments); extend `ServingService.reconcile_startups(db)` to recover interrupted `RUNNING` evaluation jobs and re-register active monitoring schedules; run full security & resource audit.
3. **Existing files to modify:** `services/serving/serving_service.py`, `services/api/main.py`, `services/monitoring/worker.py`, `.env.example`.
4. **New files to create:** `services/monitoring/retention.py`, `services/monitoring/tests/test_retention_and_recovery.py`, `platform/monitoring/README.md`.
5. **DB changes:** None (adds indexes only if query profiling justifies).
6. **API changes:** Optional admin-safe `GET /api/monitoring/health` exposing Prometheus reachability + worker status (no sensitive URLs/secrets).
7. **Frontend changes:** Clear read-only banner when viewing historical monitoring data for a deleted deployment.
8. **Infra changes:** Verify Prometheus/Grafana memory/CPU limits on Docker Desktop K8s; document optional `NetworkPolicy` blocking external access to `:9090` and Grafana.
9. **Dependencies:** Phases O0–O9.
10. **Tests:** Retention pruning unit tests, deleted-deployment preservation tests, restart recovery test (`RUNNING` report → `FAILED`), full backend `pytest`, full frontend `vitest` + `eslint` + `vite build`, and live Docker Desktop K8s end-to-end acceptance run.
11. **Definition of done:** Monitoring survives API restarts, pod restarts, and deployment deletions cleanly with bounded storage/memory and passing end-to-end tests.
12. **Risks:** Silent retention failure (log pruned counts and expose last cleanup timestamp in health endpoint).

---

## 8. Infrastructure Deployment Strategy (Local K8s & Production)

### Local Development (Docker Desktop Kubernetes)
| Component | Deployment Location | CPU Request / Limit | Memory Request / Limit | Storage |
| --- | --- | --- | --- | --- |
| **PostgreSQL** | Docker Compose (`aiforge-postgres`) | host | host | Named volume `aiforge_postgres_data` |
| **Prometheus** | K8s `monitoring` namespace (1 replica) | `100m` / `500m` | `256Mi` / `512Mi` | `emptyDir` (or 2Gi PVC), `15d` retention |
| **Grafana** | K8s `monitoring` namespace (1 replica, ClusterIP) | `50m` / `250m` | `128Mi` / `256Mi` | `emptyDir` (dashboards provisioned from ConfigMap) |
| **Evidently Worker** | In-process FastAPI scheduler (`max_workers=1`) | host | host | MLflow artifact store |
| **Skops Runtime** | Per `InferenceService` (existing) | existing | existing | +~20 MiB overhead for `prometheus-client` |

- Total extra K8s memory footprint for Prometheus + Grafana: **~384 MiB request / ~768 MiB limit**, leaving headroom on the single-node `7916528Ki` Docker Desktop cluster.
- When developing the FastAPI backend on the Windows host while Prometheus runs in K8s, access Prometheus via `kubectl -n monitoring port-forward svc/prometheus 9090:9090` and set `AIFORGE_PROMETHEUS_URL=http://127.0.0.1:9090`.

### Production Evolution (Same Contracts, Zero Rewrite)
- Managed PostgreSQL with SSL (`sslmode=require`) + automated backups.
- Prometheus Operator (`PodMonitor` + persistent volume) or managed Prometheus (AMP / GCM).
- Grafana behind corporate SSO / OAuth with admin-only access.
- Dedicated `evidently-worker` Kubernetes Deployment (or CronJob) with horizontal isolation from the API.
- Object storage (S3/GCS/Azure Blob) as MLflow's artifact backend — `reference_datasets` and `monitoring_reports` URIs already stay backend-agnostic!

---

## 9. Security & Multi-Tenancy Design

1. **Zero Direct Exposure:** Prometheus and Grafana are `ClusterIP` services only. Ordinary AIForge users interact strictly with `/api/monitoring/*`.
2. **Server-Side PromQL Isolation:** Clients pass only an allowlisted `range` enum (`15m`, `1h`, `6h`, `24h`, `7d`). The backend builds fixed PromQL templates and **always injects `deployment_id="<verified-owned-uuid>"`**.
3. **Strict Ownership Checks:** Every `/api/monitoring/*` route resolves `current_user.id` from the verified JWT and checks `user_id == current_user.id` in PostgreSQL, returning `404 Not Found` on cross-user lookups.
4. **Scoped Ingest Tokens:** Runtime prediction capture uses a per-deployment random token stored **hashed** in `monitoring_configs.ingest_token_hash`, rotatable without exposing other users' data.
5. **PII Protection:** Runtime excludes configured sensitive columns before enqueueing; `prediction_id` is an opaque UUID; no emails, passwords, or raw tokens ever appear in Prometheus labels or logs.
6. **Safe HTML Report Viewing:** Evidently HTML reports are served with `X-Content-Type-Options: nosniff` and rendered in the frontend inside `<iframe sandbox="" srcDoc={html} />`.
7. **Secrets Management:** Grafana admin passwords, webhook URLs, JWT secrets, and DB URLs stay in environment variables / K8s Secrets / `.env` (never committed).

---

## 10. Testing & Acceptance Strategy

1. **Unit Tests (`services/monitoring/tests/`, `services/serving/runtime/tests/`):**
   - Runtime metric increments, error labels, capture queue overflow non-blocking behavior, PII column stripping.
   - `PrometheusClient` query construction, TTL caching, timeout/unreachable handling.
   - Reference dataset hashing, versioning, schema validation.
   - Evidently drift & performance calculation on synthetic drifted vs non-drifted datasets.
   - Alert rule threshold evaluation, cooldown deduplication, auto-resolution.
   - Retention pruning & restart recovery.
2. **API & Isolation Tests (`services/monitoring/tests/test_monitoring_routes.py`):**
   - Unauthenticated `401` on every user endpoint.
   - Invalid ingest token `401` on `/api/internal/monitoring/ingest`.
   - Alice/Bob cross-user `404` on configs, metrics, reports, artifacts, ground truth, and alerts.
3. **Frontend Tests (`frontend/src/features/monitoring/*.test.jsx` via Vitest):**
   - Render Operational, Data Drift, Prediction Drift, Performance, Alerts, History, and Config flows.
   - Verify loading, empty, error, and deleted-deployment read-only states.
   - Verify `npm run lint` and `npm run build` pass with zero errors.
4. **Live Environment Acceptance Tests (Docker Desktop K8s):**
   - Deploy Prometheus + Grafana in `monitoring` namespace.
   - Deploy temporary `InferenceService` (without modifying existing `aiforge-7c9714f0` / `aiforge-90012c4a`).
   - Confirm Prometheus discovers pod (`UP`), live V1/V2 inference increments `aiforge_inference_requests_total`, Grafana panels populate, Evidently detects synthetic drift, alert fires, and deleting the temporary deployment stops scraping while preserving historical report access.

---

## 11. Risks & Mitigations

| Risk | Severity | Mitigation |
| --- | --- | --- |
| Docker Desktop K8s OOM with Prometheus + Grafana + 2×`2Gi` KServe pods | High | Cap Prometheus at `512Mi` and Grafana at `256Mi`; keep single-replica local manifests; no Alertmanager/Loki locally. |
| Prediction capture slows or breaks live inference | High | Bounded in-memory queue (`maxsize=1000`), daemon flush thread, `2s` timeout, drop-on-full with `aiforge_capture_dropped_total`. |
| High-cardinality Prometheus label explosion | High | Strict label allowlist (`deployment_id`, `model_version`, `protocol`, `outcome`, `error_type`); zero per-request or feature labels. |
| Cross-tenant metric/report leakage | Critical | Never accept raw PromQL; inject verified `deployment_id` server-side; enforce PostgreSQL ownership returning `404`. |
| Evidently API breaking changes across releases | Medium | Pin tested version in `services/pyproject.toml` and isolate all Evidently imports behind `services/monitoring/evidently_service.py`. |
| Database bloat from `prediction_records` | Medium | Opt-in capture, configurable sampling rate, PII filtering, and automated `expires_at` TTL pruning in Phase O10. |
| Stored XSS via Evidently HTML reports | Medium | Serve with `X-Content-Type-Options: nosniff` and render inside `<iframe sandbox="" srcDoc={...} />`. |

---

## 12. Recommended Implementation Order & Dependency Graph

```mermaid
flowchart LR
    O0["O0: Contracts & DB"] --> O1["O1: Runtime Metrics"]
    O1 --> O2["O2: K8s SD & Prometheus"]
    O2 --> O3["O3: Grafana Ops"]
    O0 --> O4["O4: Ref Datasets"]
    O1 --> O5["O5: Prediction & GT Ingest"]
    O4 --> O5
    O4 --> O6["O6: Evidently Worker"]
    O5 --> O6
    O2 --> O7["O7: Monitoring APIs"]
    O6 --> O7
    O7 --> O8["O8: Frontend Dashboards"]
    O2 --> O9["O9: Alerting"]
    O6 --> O9
    O7 --> O9
    O8 --> O9
    O8 --> O10["O10: Retention & Hardening"]
    O9 --> O10
```

**Execution guidance for future sessions:**
1. First apply pending Phase 8 migration `a1b2c3d4e5f6` once Docker Desktop PostgreSQL is running.
2. Execute one phase at a time (`O0` → `O1` → ... → `O10`), running targeted pytest, Vitest, ESLint, and Vite build after each phase.
3. Preserve all existing `InferenceService` resources, `mlflow.db`, PVCs, and database records; run live K8s verification only against temporary test deployments that are cleaned up afterward.

---

## 13. Final Definition of Project Completion

The AIForge Observability & ML Monitoring initiative is complete when:
- Custom KServe runtime exposes low-cardinality Prometheus metrics on `:9090/metrics` and supports opt-in, non-blocking, PII-filtered prediction capture.
- Prometheus dynamically scrapes created/restarted/deleted `InferenceService` pods within Docker Desktop K8s resource limits.
- Grafana is provisioned via version-controlled manifests/dashboards for internal admin/ops troubleshooting only.
- Reference datasets are versioned and fingerprinted in MLflow + PostgreSQL without introducing unnecessary object stores.
- Delayed ground-truth labels join via opaque `prediction_id` and compute **model performance separately from data/prediction drift** via Evidently AI (both on-demand and scheduled).
- All `/api/monitoring/*` endpoints enforce JWT authentication and strict cross-user ownership (`404` on foreign resources).
- Users view operational metrics, data/prediction drift, model performance, alerts, historical reports, and monitoring config directly in AIForge (`Project → Deployments → Select Model → Monitoring Dashboard`).
- Deterministic operational and ML alerts fire, deduplicate via cooldown, and support `FIRING → ACKNOWLEDGED → RESOLVED`.
- Retention pruning, deleted-deployment read-only history, and API/K8s restart recovery are tested and operational.
- Full backend `pytest`, frontend `vitest`, `eslint`, `vite build`, and live K8s acceptance checks pass.

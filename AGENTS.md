# AGENTS.md — AIForge Repository Instructions

## Purpose and scope

AIForge is an AI-assisted MLOps platform. Its intended workflow is:

CSV dataset → dataset profiling → LLM-assisted planning (`TrainingSpec`) →
deterministic compliance validation → explicit approval → compilation →
local execution and experiment tracking → model registration → optional serving.

These instructions apply to the whole repository. Source code, project
configuration, and tests are authoritative when documentation is outdated. Do not
assume a directory, endpoint, environment variable, or command exists without
checking the implementation.

## Current capabilities and boundaries

Implemented areas include:

- CSV dataset profiling and structured `DatasetProfile` output.
- Planning through LiteLLM, Markdown knowledge retrieval, and a bounded
  compliance-revision loop.
- Deterministic compliance checks and backend enforcement before compilation or
  training.
- Pipeline compilation through the template registry and scikit-learn templates.
- Local dataset splitting and execution; execution is not distributed.
- MLflow experiment tracking and model registration/version/alias support.
- Kubernetes artifact staging, KServe deployment adapters, and a skops serving
  runtime, supported by development manifests and a runtime Dockerfile.
- JWT authentication, projects, resource ownership, SQLAlchemy persistence, and
  Alembic migrations.
- A React/Vite frontend that communicates with the backend over HTTP.
- A development PostgreSQL Docker Compose service.

Compliance warnings currently set `requires_human_approval`, and compilation and
training treat that flag as a hard block even when `user_approved` is true. There
is no complete authorized human-approval workflow (approver role, identity, or
audit record). Preserve this fail-closed behavior and do not describe human
approval as a finished workflow. Changing it requires an explicit task and
coordinated policy, API, persistence, frontend, and test changes.

Planned, incomplete, or placeholder capabilities include monitoring, drift or
alert detection, Argo CD, Argo Workflows, Helm, Terraform, XGBoost templates,
vector-database/RAG retrieval, CI workflows, automated frontend tests, distributed
execution, and production deployment manifests or API/frontend containers. A
placeholder directory or environment variable is not evidence that a capability
exists. Do not present these as implemented or add them incidentally to unrelated
work.

## Architecture boundaries

Respect component ownership and existing dependency directions:

- `dataset-analyzer`: factual dataset profiling only. It produces a
  `DatasetProfile` and must not choose models, plan training, or touch
  infrastructure.
- `services/planner`: uses the dataset profile, user requirement, and Knowledge
  Base guidance to produce planning results and a structured `TrainingSpec`. It
  must not train models, bypass policy, or manage infrastructure.
- `services/policy`: deterministic compliance and approval rules. It must remain
  independent of LLM output and must not call an LLM. Backend endpoints must
  re-run compliance before compilation or training; never trust a client-supplied
  compliance result.
- `services/compiler`: compiles an approved `TrainingSpec` and compliance result
  into a pipeline using templates resolved through the template registry. Keep
  algorithm-specific behavior in templates rather than compiler branches.
- `services/execution`: splits data and executes compiled pipelines locally,
  returning structured results. Do not imply distributed or asynchronous
  execution exists.
- `services/orchestration`: wire services through existing bootstrap factories and
  own cross-component workflows. Do not create parallel composition paths.
- `services/tracking` and `services/registry`: implement experiment tracking and
  model registration behind their interfaces. MLflow holds experiment/model data;
  the application database holds ownership and related records.
- `services/serving`: resolve models through the registry, stage artifacts, deploy
  through KServe adapters, and provide the skops runtime. Keep Kubernetes-specific
  code in serving adapters/runtime, not in planner or orchestration logic.
- `services/api`, `services/auth`, `services/projects`, and `services/db`:
  FastAPI routing, authentication, ownership isolation, persistence, and
  migrations. Endpoints for user/project resources must use existing authentication
  dependencies and ownership helpers.
- `frontend`: React/Vite UI that calls the backend through existing HTTP service
  modules. Do not couple frontend components to backend internals.

Pydantic models and service interfaces are component contracts. Preserve existing
interfaces and response shapes unless a change is necessary and justified.

## Repository map

- `dataset-analyzer/`: standalone profiling package.
- `services/api/`: FastAPI application and routes.
- `services/{auth,projects,db,planner,policy,compiler,execution,tracking,registry,serving,orchestration}/`:
  backend domain packages, models, adapters, composition, and tests.
- `services/alembic/`: database migrations.
- `services/serving/runtime/`: skops serving runtime and runtime Dockerfile.
- `services/serving/k8s/`: development Kubernetes/KServe manifests.
- `ml-templates/registry/`: framework/task/algorithm to template-class registry.
- `ml-templates/sklearn/`: reusable scikit-learn templates and tests.
- `knowledge-base/`: Markdown guidance used by planner retrieval.
- `frontend/`: React/Vite application and frontend tests (none currently
  configured).
- `services/monitoring/`, `platform/`, `docs/`, `schemas/`, root `tests/`, and
  `ml-templates/xgboost/`: placeholders only unless implementation is present.
- `apps/api/` and `apps/web/`: placeholder directories, not the active application
  layout. Do not treat them as authoritative or delete them without explicit
  authorization.

## Working rules

1. Investigate before changing anything. Read the relevant source, tests, and
   configuration, and check recent repository state. Do not invent modules, APIs,
   endpoints, configuration variables, or commands.
2. Before substantial changes, explain the intended approach, affected components,
   and interface or behavior changes.
3. Make focused, minimal changes. Prefer extending existing patterns over broad
   refactors or new abstractions. Introduce an abstraction only for a concrete need.
4. Preserve existing interfaces, Pydantic contracts, dependency injection, adapter
   boundaries, ownership checks, and data models unless change is justified.
5. Treat allowlists and contracts as cross-layer concerns. Changes to tasks,
   algorithms, metrics, preprocessing operations, or split strategies may require
   coordinated updates to planner prompts and schema, policy, compiler, templates,
   API, frontend, and tests.
6. Do not bypass backend compliance validation or ownership enforcement. Do not
   make policy depend on LLM behavior. Do not move framework-specific algorithm
   logic into planner, policy, or compiler branches.
7. Do not modify dependency declarations, lockfiles, or installed packages without
   explicit authorization. This includes installing, upgrading, removing, or
   syncing dependencies and running commands that would do so. If authorized, use
   the existing project tooling and report what changed.
8. When database models change, add or update an Alembic migration and relevant
   tests. Never apply migrations to a shared or production database without
   explicit authorization.

## Tests, linting, and builds

Use package-specific commands. Run targeted tests for changed behavior, then the
relevant package suite when practical.

Before running commands that might install or sync dependencies, check whether the
relevant environment is already prepared. The `uv run` commands below may install
or sync dependencies if it is not. If dependencies are missing, do not install or
sync them; ask for explicit authorization first.

- Backend, from `services/`: `uv run pytest`
- Targeted backend test: `cd services && uv run pytest path/to/test_file.py -k pattern`
- Dataset analyzer: `cd dataset-analyzer && uv run pytest`
- scikit-learn templates: `cd ml-templates/sklearn && uv run pytest`
- Template registry: `cd ml-templates/registry && uv run pytest`

Run each package's tests from its own directory so pytest does not collect the
entire repository into the wrong environment. The README's root-level
`uv run --project <path> pytest` forms are not the canonical commands.

Backend development command, run from `services/`:

```bash
cd services && uv run uvicorn api.main:app --reload
```

Backend modules use flat imports such as `auth`, `db`, and `planner`. Do not
change the package layout to accommodate a different startup command.

Frontend, from `frontend/`:

```bash
npm run dev
npm run lint
npm run build
npm run preview
```

There is no configured frontend test runner and no CI workflow. Python packages
list Ruff as a development dependency, but there is no repository-wide Ruff
configuration; if Ruff is available, target changed Python files and report the
exact command.

Do not claim a check passed unless it was run. Report tests or checks that passed,
failed, were skipped, or could not run, including checks requiring external
services such as MLflow, Kubernetes, or live LLM credentials. Prefer mocks and
temporary resources in tests rather than live services.

## Configuration and security

- Treat `.env` files as sensitive. Do not open, print, copy, edit, or commit real
  environment files unless explicitly authorized; use `.env.example` and source
  code to understand configuration.
- Never expose or commit API keys, JWT secrets, passwords, tokens, database URLs,
  private keys, or user data.
- Verify environment-variable names in the code that consumes them. Configuration
  is read in multiple modules, and `.env.example` may be incomplete. When changing
  a setting, update every relevant consumer and avoid adding conflicting fallbacks
  or defaults.
- When adding configuration, use a clear name and add a non-secret placeholder to
  `.env.example`. The frontend reads `VITE_API_URL` and falls back to a local API
  URL; do not hardcode environment-specific URLs into components.
- Preserve authentication, ownership scoping, CORS, input validation, and upload
  limits. Do not log credentials or sensitive user data. Do not use real
  credentials in tests.
- Do not weaken existing validation as a shortcut for handling malformed input.

## Version control and destructive operations

- Inspect `git status` and existing diffs before editing. Preserve unrelated
  uncommitted or untracked work.
- Do not commit, amend, push, rebase, reset, revert, clean, stash, change branches,
  or rewrite history without explicit authorization.
- Do not delete or overwrite user data, uploaded datasets, local databases,
  `mlruns/`, generated artifacts, or migration history. Database files and runtime
  state are local ignored data, not disposable repository content.
- Do not run destructive shell commands or operations that mutate Kubernetes
  resources, PVC contents, Docker volumes, shared databases, or remote services
  without explicit authorization.
- Do not modify secrets, `.env` files, or dependency files without explicit
  authorization. Keep generated artifacts and local state out of version control.

## Definition of done

- Run the relevant tests and available lint/build checks for the changed area.
- Report exactly what changed and what was verified, skipped, or blocked.
- Update tests and documentation when behavior, APIs, configuration, or
  user-visible workflows change.
- Do not describe planned or placeholder capabilities as complete.

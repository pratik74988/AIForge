
---
name: AIForge Architecture
description: Understand AIForge's MLOps architecture, component responsibilities, data flow, and cross-layer contracts before investigating or changing architecture-related code.
---

# AIForge Architecture Skill

## First: Understand the repository

1. Read the root `AGENTS.md` before investigating.
2. Inspect the relevant source code. Do not assume documentation perfectly reflects implementation.
3. Distinguish implemented capabilities from planned or incomplete capabilities.
4. Never invent architectural components or claim a feature exists without source evidence.

## Intended system workflow

CSV dataset
→ Dataset Analyzer
→ DatasetProfile
→ LLM Planner
→ TrainingSpec
→ Deterministic Compliance & Governance
→ Pipeline Compiler
→ CompiledPipeline
→ Execution
→ MLflow Tracking
→ Model Registry
→ KServe Deployment

## Component ownership

- Dataset Analyzer: computes dataset facts and produces DatasetProfile. It does not make training decisions.
- Planner: uses requirements, DatasetProfile, and knowledge sources to propose a TrainingSpec. It does not execute training.
- Policy: performs deterministic validation independently of LLM decisions. It controls approval and rejection.
- Compiler: converts an approved TrainingSpec into a CompiledPipeline using registered templates. Avoid framework-specific branching in the compiler.
- Execution: runs compiled pipelines and returns execution results.
- Orchestration: coordinates planning, governance, compilation, execution, and tracking.
- Tracking: persists experiment runs, metrics, parameters, and artifacts through MLflow.
- Registry: manages model versions and lifecycle.
- Serving: deploys registered models through KServe.
- API: exposes backend capabilities and coordinates application workflows.
- Frontend: provides the user-facing workflow and communicates with backend APIs.

## Cross-layer contract rules

When investigating or changing a feature:

1. Trace the feature from its API entry point through every responsible layer.
2. Check agreement between Pydantic schemas, planner prompts, policy allowlists, compiler templates, execution behavior, tracking, serving, and frontend.
3. Do not treat schema acceptance or registry availability as governance approval.
4. Never bypass deterministic compliance checks.
5. Keep unsupported capabilities fail-closed.
6. Update relevant tests at each affected contract boundary.
7. Preserve existing API and model interfaces unless a coordinated change is explicitly intended.

## Current capability boundaries

- Clustering has lower-level schema, template, compiler, and execution support, but governance deliberately rejects it.
- Human approval for compliance warnings does not have a complete authorized approval workflow. Do not invent or bypass one.
- Monitoring, drift detection, and automated retraining are planned or incomplete. Verify current implementation before claiming support.

## Investigation output

For architecture-related tasks, report:

- Relevant components and source paths.
- Actual data flow.
- Component ownership.
- Cross-layer dependencies.
- Confirmed inconsistencies.
- Missing implementation or tests.
- Risks and recommended scope.

Clearly distinguish confirmed facts, inferences, and unknowns.

## Implementation discipline

- Follow root AGENTS.md.
- Prefer minimal, coordinated changes.
- Do not silently expand scope.
- Do not weaken security, governance, or validation.
- Do not modify files outside the explicitly authorized scope.

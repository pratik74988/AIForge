from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class CreateProjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=150)
    description: str | None = Field(default=None, max_length=2000)

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Project name must not be empty.")
        return cleaned


class ProjectSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    user_id: str
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime
    training_runs_count: int = 0
    registered_models_count: int = 0
    active_deployments_count: int = 0
    failed_deployments_count: int = 0


class ProjectRunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    id: str
    mlflow_run_id: str
    experiment_id: str
    status: str
    created_at: datetime


class ProjectModelVersionSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    version: int
    source_run_id: str
    created_at: datetime


class ProjectModelSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    mlflow_model_name: str
    description: str | None = None
    created_at: datetime
    versions: list[ProjectModelVersionSummary] = Field(default_factory=list)


class ProjectDeploymentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    registered_model_id: str
    model_name: str | None = None
    model_version: int
    kserve_deployment_name: str
    namespace: str
    endpoint: str | None = None
    status: str
    failure_reason: str | None = None
    monitoring_enabled: bool = False
    reference_dataset_uri: str | None = None
    drift_status: str | None = None
    performance_status: str | None = None
    created_at: datetime
    updated_at: datetime


class ProjectDashboardResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectSummary
    overview: dict[str, int]
    training_runs: list[ProjectRunSummary]
    registered_models: list[ProjectModelSummary]
    deployments: list[ProjectDeploymentSummary]

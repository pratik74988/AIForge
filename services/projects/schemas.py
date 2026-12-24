from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class ProjectCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=150)
    description: str | None = Field(default=None, max_length=2000)


class ProjectOverviewStats(BaseModel):
    model_config = ConfigDict(extra="forbid")

    training_runs: int = 0
    registered_models: int = 0
    active_deployments: int = 0
    failed_deployments: int = 0


class ProjectResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime
    stats: ProjectOverviewStats = Field(default_factory=ProjectOverviewStats)


class ProjectRunItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    mlflow_run_id: str
    experiment_id: str
    status: str
    created_at: datetime


class ProjectModelVersionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: int
    source_run_id: str
    created_at: datetime


class ProjectModelItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    mlflow_model_name: str
    description: str | None = None
    created_at: datetime
    versions: list[ProjectModelVersionItem] = Field(default_factory=list)


class ProjectDeploymentItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    registered_model_id: str
    model_name: str
    model_version: int
    kserve_deployment_name: str
    namespace: str
    endpoint: str | None = None
    status: str
    failure_reason: str | None = None
    created_at: datetime
    updated_at: datetime


class ProjectDashboardResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectResponse
    training_runs: list[ProjectRunItem] = Field(default_factory=list)
    registered_models: list[ProjectModelItem] = Field(default_factory=list)
    deployments: list[ProjectDeploymentItem] = Field(default_factory=list)

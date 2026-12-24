
from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict


class DeploymentStatus(str, Enum):
    """Well-defined lifecycle states for model deployments."""

    PENDING = "PENDING"
    STAGING = "STAGING"
    DEPLOYING = "DEPLOYING"
    READY = "READY"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


TERMINAL_DEPLOYMENT_STATUSES = {
    DeploymentStatus.READY.value,
    DeploymentStatus.FAILED.value,
    DeploymentStatus.TIMEOUT.value,
}


class DeploymentInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deployment_id: str | None = None
    deployment_name: str
    namespace: str
    model_name: str
    model_version: int
    model_uri: str
    storage_uri: str
    status: str
    endpoint: str | None = None
    failure_reason: str | None = None
    status_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

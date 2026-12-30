
from pydantic import BaseModel, ConfigDict, Field, model_validator


class DeploymentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = Field(min_length=1, max_length=255)
    version: int | None = Field(default=None, ge=1)
    alias: str | None = Field(default=None, min_length=1, max_length=255)

    deployment_name: str = Field(min_length=1, max_length=253)
    namespace: str = Field(default="default", min_length=1)
    deployment_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_model_reference(self):
        if (self.version is None) == (self.alias is None):
            raise ValueError(
                "Specify exactly one of version or alias."
            )
        return self

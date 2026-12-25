"""
Pydantic models for the AIForge TrainingSpec contract.

TrainingSpec is the machine-readable contract produced by the Planner
and consumed by Governance and the Pipeline Compiler.

The models intentionally describe ML intent rather than framework-specific
implementation details. Template-specific interpretation belongs to the
Template Registry and Pipeline Compiler.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Any
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

_MEMORY_SPEC_PATTERN = re.compile(
    r"(?P<value>[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*(?P<unit>gib|gb|g)?",
    re.IGNORECASE,
)

_MEMORY_FORMAT_ERROR = (
    "Memory specification must be a positive, finite decimal value with "
    "an optional GiB, GB, or G unit (whitespace allowed around the unit; "
    "bare numbers are interpreted as GB), e.g. '16GB', '16 GiB', '8g', "
    "'8.5 GB', or '8'."
)


class TaskType(str, Enum):
    """Supported machine-learning task types."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    CLUSTERING = "clustering"


class SplitStrategy(str, Enum):
    """Strategies available for splitting a dataset."""

    RANDOM = "random"
    STRATIFIED = "stratified"
    GROUP = "group"
    TIME = "time"



class TaskSpec(BaseModel):
    """Defines the machine-learning problem to solve."""

    model_config = ConfigDict(extra="forbid")

    type: TaskType
    target: str | None = None

    @field_validator("target")
    @classmethod
    def validate_target(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only target names."""
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("Target name must not be empty.")

        return value

    @model_validator(mode="after")
    def validate_target_for_task(self):
        """Require targets for supervised tasks only."""
        if self.type in {TaskType.CLASSIFICATION, TaskType.REGRESSION}:
            if self.target is None:
                raise ValueError(
                    f"Target is required for {self.type.value} tasks."
                )

        if self.type == TaskType.CLUSTERING and self.target is not None:
            raise ValueError(
                "Target must be omitted for clustering tasks."
            )

        return self


class FeatureSpec(BaseModel):
    """
    Defines the resolved dataset features available to the pipeline.

    ``numerical`` and ``categorical`` are resolved by the Planner from
    DatasetProfile and are consumed by the Pipeline Compiler.

    ``include`` and ``exclude`` describe feature selection intent.
    """

    model_config = ConfigDict(extra="forbid")

    include: list[str] | None = None
    exclude: list[str] = Field(default_factory=list)

    numerical: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)

    @field_validator("include", "exclude", "numerical", "categorical")
    @classmethod
    def validate_feature_names(
        cls,
        value: list[str] | None,
    ) -> list[str] | None:
        """Reject empty or whitespace-only feature names."""
        if value is None:
            return None

        cleaned = [name.strip() for name in value]

        if any(not name for name in cleaned):
            raise ValueError("Feature names must not be empty.")

        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Feature names must be unique.")

        return cleaned

    @model_validator(mode="after")
    def validate_feature_type_overlap(self):
        """Ensure a feature cannot be both numerical and categorical."""
        overlap = set(self.numerical) & set(self.categorical)

        if overlap:
            raise ValueError(
                "Features cannot be both numerical and categorical: "
                f"{sorted(overlap)}"
            )

        return self

class PreprocessingStep(BaseModel):
    """
    Describes one semantic preprocessing operation.

    ``operation`` is intentionally framework-agnostic. For example,
    ``scale`` with ``method=standard`` can be compiled into a
    ``StandardScaler`` by the sklearn template.

    The ``columns`` field accepts either:
    - ``"numeric"``
    - ``"categorical"``
    - ``"all"``
    - an explicit list of column names
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    columns: str | list[str] | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name", "operation")
    @classmethod
    def validate_non_empty_string(cls, value: str) -> str:
        """Reject empty or whitespace-only values."""
        value = value.strip()

        if not value:
            raise ValueError("Value must not be empty.")

        return value

    @field_validator("columns")
    @classmethod
    def validate_columns(
        cls,
        value: str | list[str] | None,
    ) -> str | list[str] | None:
        """Validate semantic column groups and explicit column names."""
        if value is None:
            return None

        if isinstance(value, str):
            value = value.strip()

            if not value:
                raise ValueError("Column group must not be empty.")

            allowed_groups = {"numeric", "categorical", "all"}

            if value not in allowed_groups:
                raise ValueError(
                    "String columns must be one of: "
                    "'numeric', 'categorical', or 'all'. "
                    "Use a list for explicit column names."
                )

            return value

        cleaned = [column.strip() for column in value]

        if any(not column for column in cleaned):
            raise ValueError("Column names must not be empty.")

        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Column names must be unique.")

        return cleaned


class PreprocessingSpec(BaseModel):
    """Defines the ordered preprocessing pipeline."""

    model_config = ConfigDict(extra="forbid")

    steps: list[PreprocessingStep] = Field(default_factory=list)



class SplitSpec(BaseModel):
    """Defines how the dataset should be divided for training and evaluation."""

    model_config = ConfigDict(extra="forbid")

    strategy: SplitStrategy
    test_size: float = Field(gt=0, lt=1)
    validation_size: float = Field(default=0.0, ge=0, lt=1)

    group_column: str | None = None
    time_column: str | None = None

    @field_validator("group_column", "time_column")
    @classmethod
    def validate_column_names(cls, value: str | None) -> str | None:
        """Reject empty or whitespace-only column names."""
        if value is None:
            return None

        value = value.strip()

        if not value:
            raise ValueError("Split column name must not be empty.")

        return value

    @field_validator("validation_size")
    @classmethod
    def validate_total_split_size(cls, value: float, info: Any) -> float:
        """Ensure training retains a non-zero portion of the dataset."""
        test_size = info.data.get("test_size")

        if test_size is not None and test_size + value >= 1:
            raise ValueError(
                "test_size + validation_size must be less than 1."
            )

        return value

    @model_validator(mode="after")
    def validate_strategy_columns(self):
        """Require and restrict columns according to split strategy."""

        if self.strategy == SplitStrategy.GROUP:
            if self.group_column is None:
                raise ValueError(
                    "group_column is required for GROUP split strategy."
                )

            if self.time_column is not None:
                raise ValueError(
                    "time_column is only valid for TIME split strategy."
                )

        elif self.strategy == SplitStrategy.TIME:
            if self.time_column is None:
                raise ValueError(
                    "time_column is required for TIME split strategy."
                )

            if self.group_column is not None:
                raise ValueError(
                    "group_column is only valid for GROUP split strategy."
                )

        else:
            if self.group_column is not None:
                raise ValueError(
                    "group_column is only valid for GROUP split strategy."
                )

            if self.time_column is not None:
                raise ValueError(
                    "time_column is only valid for TIME split strategy."
                )

        return self



class ModelSpec(BaseModel):
    """
    Defines the model implementation selected by the Planner.

    ``template`` identifies the implementation family registered in the
    Template Registry, while ``algorithm`` identifies the model within
    that template.
    """

    model_config = ConfigDict(extra="forbid")

    template: str = Field(min_length=1)
    algorithm: str = Field(min_length=1)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("template", "algorithm")
    @classmethod
    def validate_non_empty_string(cls, value: str) -> str:
        """Reject empty or whitespace-only identifiers."""
        value = value.strip()

        if not value:
            raise ValueError("Model identifier must not be empty.")

        return value


class EvaluationSpec(BaseModel):
    """Defines how model performance should be evaluated."""

    model_config = ConfigDict(extra="forbid")

    primary_metric: str = Field(min_length=1)
    metrics: list[str] = Field(min_length=1)

    @field_validator("primary_metric")
    @classmethod
    def validate_primary_metric(cls, value: str) -> str:
        """Normalize and validate the primary metric name."""
        value = value.strip()

        if not value:
            raise ValueError("Primary metric must not be empty.")

        return value

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, value: list[str]) -> list[str]:
        """Normalize metric names and remove accidental duplicates."""
        cleaned = [metric.strip() for metric in value]

        if any(not metric for metric in cleaned):
            raise ValueError("Metric names must not be empty.")

        if len(cleaned) != len(set(cleaned)):
            raise ValueError("Metric names must be unique.")

        return cleaned

    @field_validator("metrics")
    @classmethod
    def ensure_primary_metric_is_in_metrics(
        cls,
        value: list[str],
        info: Any,
    ) -> list[str]:
        """Ensure the primary metric is also part of the evaluated metrics."""
        primary_metric = info.data.get("primary_metric")

        if primary_metric is not None and primary_metric not in value:
            raise ValueError(
                "primary_metric must also be included in metrics."
            )

        return value


class ResourceSpec(BaseModel):
    """Describes optional resource requirements for training."""

    model_config = ConfigDict(extra="forbid")

    cpu: float | None = Field(default=None, gt=0)
    memory: str | None = None
    gpu: bool = False
    max_runtime_minutes: int | None = Field(default=None, gt=0)

    @field_validator("memory")
    @classmethod
    def validate_memory(cls, value: str | None) -> str | None:
        """Accept only positive, finite decimal memory values with supported units."""
        if value is None:
            return None

        value = value.strip()
        match = _MEMORY_SPEC_PATTERN.fullmatch(value)

        if match is None:
            raise ValueError(_MEMORY_FORMAT_ERROR)

        amount = float(match.group("value"))

        if not math.isfinite(amount) or amount <= 0:
            raise ValueError(_MEMORY_FORMAT_ERROR)

        return value


class ReproducibilitySpec(BaseModel):
    """Defines reproducibility-related training settings."""

    model_config = ConfigDict(extra="forbid")

    random_seed: int = Field(default=42, ge=0)


class TrainingSpec(BaseModel):
    """
    Machine-readable contract produced by the AIForge Planner.

    TrainingSpec records the Planner's decisions about what should be
    trained and how it should be evaluated. It does not execute training,
    perform governance checks, or contain framework-specific pipeline code.

    The downstream flow is:

        TrainingSpec
            -> Governance / Validation
            -> Pipeline Compiler
            -> Template Registry
            -> Training execution
    """

    model_config = ConfigDict(extra="forbid")

    spec_version: str = Field(default="1.0", min_length=1)

    task: TaskSpec
    features: FeatureSpec = Field(default_factory=FeatureSpec)
    preprocessing: PreprocessingSpec = Field(
        default_factory=PreprocessingSpec
    )
    split: SplitSpec
    model: ModelSpec
    evaluation: EvaluationSpec
    resources: ResourceSpec = Field(default_factory=ResourceSpec)
    reproducibility: ReproducibilitySpec = Field(
        default_factory=ReproducibilitySpec
    )

    @field_validator("spec_version")
    @classmethod
    def validate_spec_version(cls, value: str) -> str:
        """Reject empty or whitespace-only schema versions."""
        value = value.strip()

        if not value:
            raise ValueError("spec_version must not be empty.")

        return value
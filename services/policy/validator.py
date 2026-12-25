import math
import re
from typing import Any

from planner.models.training_spec import TrainingSpec

from policy.models.compliance_result import (
    ComplianceResult,
    ComplianceViolation,
)
from policy.model_policies import SUPPORTED_MODEL_POLICIES
from policy.policies import (
    CLASSIFICATION_METRICS,
    HUMAN_APPROVAL_CPU_THRESHOLD,
    HUMAN_APPROVAL_MEMORY_GB_THRESHOLD,
    MAX_CPU,
    MAX_MEMORY_GB,
    REGRESSION_METRICS,
    SUPPORTED_PREPROCESSING_OPERATIONS,
    SUPPORTED_SPLIT_STRATEGIES,
    SUPPORTED_TEMPLATES,
)
from policy.approval_policy import requires_human_approval

_MEMORY_SPEC_PATTERN = re.compile(
    r"(?P<value>[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*(?P<unit>gib|gb|g)?",
    re.IGNORECASE,
)


class ComplianceValidator:
    """Deterministically validates a TrainingSpec.

    The validator reports violations but never modifies the TrainingSpec.
    """

    def validate(self, spec: TrainingSpec) -> ComplianceResult:
        errors: list[ComplianceViolation] = []
        warnings: list[ComplianceViolation] = []

        self._check_model(spec, errors)
        self._check_preprocessing(spec, errors)
        self._check_metrics(spec, errors)
        self._check_split(spec, errors)
        self._check_resources(spec, errors, warnings)

        approved = len(errors) == 0
        human_approval_required = (
            approved and requires_human_approval(warnings)
        )

        return ComplianceResult(
            approved=approved,
            requires_human_approval=human_approval_required,
            errors=errors,
            warnings=warnings,
        )

    def _check_model(
        self,
        spec: TrainingSpec,
        errors: list[ComplianceViolation],
    ) -> None:
        template = spec.model.template
        algorithm = spec.model.algorithm
        task = getattr(spec.task.type, "value", spec.task.type)

        if template not in SUPPORTED_TEMPLATES:
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_TEMPLATE",
                    message=f"Template '{template}' is not supported.",
                )
            )
            return

        template_policies = SUPPORTED_MODEL_POLICIES.get(template)

        if template_policies is None:
            errors.append(
                ComplianceViolation(
                    code="MISSING_TEMPLATE_POLICY",
                    message=(
                        f"No model policy is defined for "
                        f"template '{template}'."
                    ),
                )
            )
            return

        if task not in template_policies:
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_TASK",
                    message=(
                        f"Task type '{task}' is not supported "
                        f"by template '{template}'."
                    ),
                )
            )
            return

        supported_algorithms = template_policies[task]

        if algorithm not in supported_algorithms:
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_ALGORITHM",
                    message=(
                        f"Algorithm '{algorithm}' is not supported "
                        f"for task '{task}' with template '{template}'."
                    ),
                )
            )

    def _check_preprocessing(
        self,
        spec: TrainingSpec,
        errors: list[ComplianceViolation],
    ) -> None:
        for step in spec.preprocessing.steps:
            operation = step.operation
            parameters = step.parameters

            if operation not in SUPPORTED_PREPROCESSING_OPERATIONS:
                errors.append(
                    ComplianceViolation(
                        code="UNSUPPORTED_PREPROCESSING",
                        message=(
                            f"Preprocessing operation '{operation}' "
                            "is not supported."
                        ),
                    )
                )
                continue

            self._check_preprocessing_columns(spec, step, errors)

            if operation == "impute":
                self._check_imputation(parameters, errors)

            elif operation == "encode":
                self._check_encoding(parameters, errors)

            elif operation == "scale":
                self._check_scaling(parameters, errors)

    @staticmethod
    def _check_preprocessing_columns(
        spec: TrainingSpec,
        step: Any,
        errors: list[ComplianceViolation],
    ) -> None:
        """Validate a step's column selector against declared feature groups."""
        columns = step.columns
        operation = step.operation
        numerical = set(spec.features.numerical)
        categorical = set(spec.features.categorical)

        def reject(message: str) -> None:
            errors.append(
                ComplianceViolation(
                    code="INVALID_PREPROCESSING_COLUMNS",
                    message=(
                        f"Preprocessing step '{step.name}' has invalid "
                        f"columns for '{operation}': {message}"
                    ),
                )
            )

        if columns is None:
            reject("columns must be specified.")
            return

        if columns == "numeric":
            selected_numerical, selected_categorical = numerical, set()
        elif columns == "categorical":
            selected_numerical, selected_categorical = set(), categorical
        elif columns == "all":
            selected_numerical, selected_categorical = numerical, categorical
        elif isinstance(columns, list):
            if not columns:
                reject("columns must not be empty.")
                return
            requested = set(columns)
            unknown = requested - numerical - categorical
            if unknown:
                reject(f"Unknown preprocessing columns: {sorted(unknown)}.")
                return
            selected_numerical = requested & numerical
            selected_categorical = requested & categorical
        else:
            reject(f"Unsupported column selector: {columns!r}.")
            return

        if not selected_numerical and not selected_categorical:
            reject("selector resolves to zero features.")
            return

        if operation == "impute":
            if selected_numerical and selected_numerical != numerical:
                reject("partial numerical feature selection is not supported.")
            if selected_categorical and selected_categorical != categorical:
                reject(
                    "partial categorical feature selection is not supported."
                )
        elif operation == "encode":
            if selected_numerical:
                reject("encoding cannot target numerical columns.")
            if selected_categorical != categorical:
                reject("encoding must target all categorical features.")
        elif operation == "scale":
            if selected_categorical:
                reject("scaling cannot target categorical columns.")
            if selected_numerical != numerical:
                reject("scaling must target all numerical features.")

    @staticmethod
    def _check_imputation(
        parameters: dict,
        errors: list[ComplianceViolation],
    ) -> None:
        supported_strategies = {
            "mean",
            "median",
            "most_frequent",
            "constant",
        }

        strategy = parameters.get("strategy")

        if strategy not in supported_strategies:
            errors.append(
                ComplianceViolation(
                    code="INVALID_IMPUTATION_STRATEGY",
                    message=(
                        f"Imputation strategy '{strategy}' is not supported."
                    ),
                )
            )

    @staticmethod
    def _check_encoding(
        parameters: dict,
        errors: list[ComplianceViolation],
    ) -> None:
        supported_methods = {
            "one_hot",
        }

        method = parameters.get("method")

        if method not in supported_methods:
            errors.append(
                ComplianceViolation(
                    code="INVALID_ENCODING_METHOD",
                    message=(
                        f"Encoding method '{method}' is not supported."
                    ),
                )
            )

    @staticmethod
    def _check_scaling(
        parameters: dict,
        errors: list[ComplianceViolation],
    ) -> None:
        supported_methods = {
            "standard",
            "minmax",
            "robust",
            "none",
        }

        method = parameters.get("method")

        if method not in supported_methods:
            errors.append(
                ComplianceViolation(
                    code="INVALID_SCALING_METHOD",
                    message=(
                        f"Scaling method '{method}' is not supported."
                    ),
                )
            )

    def _check_metrics(
        self,
        spec: TrainingSpec,
        errors: list[ComplianceViolation],
    ) -> None:
        task = getattr(spec.task.type, "value", spec.task.type)

        if task == "classification":
            supported_metrics = CLASSIFICATION_METRICS

        elif task == "regression":
            supported_metrics = REGRESSION_METRICS

        else:
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_TASK",
                    message=f"Task type '{task}' is not supported.",
                )
            )
            return

        metrics = self._get_metrics(spec)
        primary_metric = spec.evaluation.primary_metric

        for metric in metrics:
            if metric not in supported_metrics:
                errors.append(
                    ComplianceViolation(
                        code="INVALID_METRIC",
                        message=(
                            f"Metric '{metric}' is not valid for "
                            f"task '{task}'."
                        ),
                    )
                )

        if primary_metric not in metrics:
            errors.append(
                ComplianceViolation(
                    code="PRIMARY_METRIC_NOT_SELECTED",
                    message=(
                        f"Primary metric '{primary_metric}' must be "
                        "included in evaluation.metrics."
                    ),
                )
            )

        if primary_metric not in supported_metrics:
            errors.append(
                ComplianceViolation(
                    code="INVALID_PRIMARY_METRIC",
                    message=(
                        f"Primary metric '{primary_metric}' is not valid "
                        f"for task '{task}'."
                    ),
                )
            )

    def _check_split(
        self,
        spec: TrainingSpec,
        errors: list[ComplianceViolation],
    ) -> None:
        split = spec.split

        strategy = getattr(split.strategy, "value", split.strategy)
        test_size = getattr(split, "test_size", None)

        if strategy not in SUPPORTED_SPLIT_STRATEGIES:
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_SPLIT_STRATEGY",
                    message=(
                        f"Split strategy '{strategy}' is not supported."
                    ),
                )
            )
            return

        task = getattr(spec.task.type, "value", spec.task.type)
        if strategy == "stratified" and task != "classification":
            errors.append(
                ComplianceViolation(
                    code="UNSUPPORTED_SPLIT_FOR_TASK",
                    message=(
                        "Stratified splitting is only supported for "
                        "classification tasks."
                    ),
                )
            )
            return

        if test_size is None:
            errors.append(
                ComplianceViolation(
                    code="MISSING_TEST_SIZE",
                    message=(
                        f"Split strategy '{strategy}' requires test_size."
                    ),
                )
            )
            return

        if not 0 < test_size < 1:
            errors.append(
                ComplianceViolation(
                    code="INVALID_TEST_SIZE",
                    message="test_size must be between 0 and 1.",
                )
            )

    def _check_resources(
        self,
        spec: TrainingSpec,
        errors: list[ComplianceViolation],
        warnings: list[ComplianceViolation],
    ) -> None:
        resources = spec.resources

        cpu = self._get_resource_value(resources, "cpu")
        memory_spec = getattr(resources, "memory", None)
        memory: float | None = None

        if cpu is not None:
            if cpu > MAX_CPU:
                errors.append(
                    ComplianceViolation(
                        code="CPU_LIMIT_EXCEEDED",
                        message=(
                            f"Requested CPU ({cpu}) exceeds limit ({MAX_CPU})."
                        ),
                    )
                )

            elif cpu > HUMAN_APPROVAL_CPU_THRESHOLD:
                warnings.append(
                    ComplianceViolation(
                        code="CPU_HUMAN_APPROVAL_REQUIRED",
                        message=(
                            f"Requested CPU ({cpu}) exceeds the "
                            f"human-approval threshold "
                            f"({HUMAN_APPROVAL_CPU_THRESHOLD})."
                        ),
                    )
                )

        if memory_spec is not None:
            try:
                memory = self._get_memory_gb(memory_spec)

            except (TypeError, ValueError):
                errors.append(
                    ComplianceViolation(
                        code="INVALID_MEMORY_SPECIFICATION",
                        message=(
                            f"Invalid memory specification ({memory_spec!r}). "
                            "Use a positive, finite decimal value with an "
                            "optional GiB, GB, or G unit (bare numbers are "
                            "interpreted as GB)."
                        ),
                    )
                )
                memory = None

        if memory is not None:
            if memory > MAX_MEMORY_GB:
                errors.append(
                    ComplianceViolation(
                        code="MEMORY_LIMIT_EXCEEDED",
                        message=(
                            f"Requested memory ({memory} GB) exceeds "
                            f"limit ({MAX_MEMORY_GB} GB)."
                        ),
                    )
                )

            elif memory > HUMAN_APPROVAL_MEMORY_GB_THRESHOLD:
                warnings.append(
                    ComplianceViolation(
                        code="MEMORY_HUMAN_APPROVAL_REQUIRED",
                        message=(
                            f"Requested memory ({memory} GB) exceeds the "
                            f"human-approval threshold "
                            f"({HUMAN_APPROVAL_MEMORY_GB_THRESHOLD} GB)."
                        ),
                    )
                )

    @staticmethod
    def _get_metrics(spec: TrainingSpec) -> list[str]:
        evaluation: Any = spec.evaluation
        metrics = getattr(evaluation, "metrics", [])

        if isinstance(metrics, str):
            return [metrics]

        return list(metrics)

    @staticmethod
    def _get_memory_gb(memory: Any) -> float | None:
        """Return memory in GB, or None only when memory is not specified."""
        if memory is None:
            return None

        return ComplianceValidator._parse_memory_gb(memory)

    @staticmethod
    def _parse_memory_gb(memory: Any) -> float:
        """Parse a memory specification into GB; raise ValueError if invalid."""
        if not isinstance(memory, str):
            raise ValueError("Memory specification must be a string.")

        value = memory.strip()
        match = _MEMORY_SPEC_PATTERN.fullmatch(value)

        if match is None:
            raise ValueError(f"Invalid memory specification: {memory!r}")

        amount = float(match.group("value"))

        if not math.isfinite(amount) or amount <= 0:
            raise ValueError(f"Invalid memory specification: {memory!r}")

        return amount

    @staticmethod
    def _get_resource_value(
        resources: Any,
        name: str,
    ) -> float | None:
        value = getattr(resources, name, None)

        if value is None:
            return None

        try:
            return float(value)

        except (TypeError, ValueError):
            return None
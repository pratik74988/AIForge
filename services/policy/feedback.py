from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from policy.model_policies import SUPPORTED_MODEL_POLICIES
from policy.models.compliance_result import ComplianceResult, ComplianceViolation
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


class ComplianceFeedbackItem(BaseModel):
    """Structured feedback describing a compliance finding for planner revision."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    category: str
    severity: str
    description: str
    relevant_field: str
    required_correction: str


_RULE_METADATA: dict[str, tuple[str, str, str]] = {
    "UNSUPPORTED_TEMPLATE": (
        "model",
        "model.template",
        f"Use a supported template from: {sorted(SUPPORTED_TEMPLATES)}.",
    ),
    "MISSING_TEMPLATE_POLICY": (
        "model",
        "model.template",
        f"Select a template with a defined policy: {sorted(SUPPORTED_MODEL_POLICIES)}.",
    ),
    "UNSUPPORTED_TASK": (
        "task",
        "task.type",
        "Use a supported task type ('classification' or 'regression').",
    ),
    "UNSUPPORTED_ALGORITHM": (
        "model",
        "model.algorithm",
        "Select a supported algorithm for the task (classification: "
        f"{sorted(SUPPORTED_MODEL_POLICIES['sklearn']['classification'])}; "
        "regression: "
        f"{sorted(SUPPORTED_MODEL_POLICIES['sklearn']['regression'])}).",
    ),
    "UNSUPPORTED_PREPROCESSING": (
        "preprocessing",
        "preprocessing.steps[].operation",
        "Use only supported preprocessing operations: "
        f"{sorted(SUPPORTED_PREPROCESSING_OPERATIONS)}.",
    ),
    "INVALID_IMPUTATION_STRATEGY": (
        "preprocessing",
        "preprocessing.steps[].parameters.strategy",
        "Set imputation strategy to one of: ['constant', 'mean', 'median', 'most_frequent'].",
    ),
    "INVALID_ENCODING_METHOD": (
        "preprocessing",
        "preprocessing.steps[].parameters.method",
        "Set encoding method to one of: ['one_hot'].",
    ),
    "INVALID_SCALING_METHOD": (
        "preprocessing",
        "preprocessing.steps[].parameters.method",
        "Set scaling method to one of: ['minmax', 'none', 'robust', 'standard'].",
    ),
    "INVALID_PREPROCESSING_COLUMNS": (
        "preprocessing",
        "preprocessing.steps[].columns",
        "Set columns to 'numeric', 'categorical', 'all', or declared "
        "feature names matching the operation's required feature group "
        "and selecting at least one feature.",
    ),
    "INVALID_METRIC": (
        "evaluation",
        "evaluation.metrics",
        "Use only valid metrics for the task "
        f"(classification: {sorted(CLASSIFICATION_METRICS)}; "
        f"regression: {sorted(REGRESSION_METRICS)}).",
    ),
    "PRIMARY_METRIC_NOT_SELECTED": (
        "evaluation",
        "evaluation.primary_metric",
        "Ensure evaluation.primary_metric is included inside evaluation.metrics.",
    ),
    "INVALID_PRIMARY_METRIC": (
        "evaluation",
        "evaluation.primary_metric",
        "Choose a valid primary_metric for the selected task type and include it in evaluation.metrics.",
    ),
    "UNSUPPORTED_SPLIT_STRATEGY": (
        "split",
        "split.strategy",
        f"Use a supported split strategy: {sorted(SUPPORTED_SPLIT_STRATEGIES)}.",
    ),
    "UNSUPPORTED_SPLIT_FOR_TASK": (
        "split",
        "split.strategy",
        "Use stratified splitting only for classification tasks.",
    ),
    "MISSING_TEST_SIZE": (
        "split",
        "split.test_size",
        "Provide a split.test_size float strictly between 0 and 1 (for example 0.2).",
    ),
    "INVALID_TEST_SIZE": (
        "split",
        "split.test_size",
        "Set split.test_size strictly between 0 and 1 (for example 0.2).",
    ),
    "CPU_LIMIT_EXCEEDED": (
        "resources",
        "resources.cpu",
        f"Reduce resources.cpu to at most {MAX_CPU} "
        f"(or <= {HUMAN_APPROVAL_CPU_THRESHOLD} to avoid human approval).",
    ),
    "MEMORY_LIMIT_EXCEEDED": (
        "resources",
        "resources.memory",
        f"Reduce resources.memory to at most {MAX_MEMORY_GB}GB "
        f"(or <= {HUMAN_APPROVAL_MEMORY_GB_THRESHOLD}GB to avoid human approval).",
    ),
    "CPU_HUMAN_APPROVAL_REQUIRED": (
        "resources",
        "resources.cpu",
        f"CPU above {HUMAN_APPROVAL_CPU_THRESHOLD} requires human approval; "
        f"reduce resources.cpu to <= {HUMAN_APPROVAL_CPU_THRESHOLD} if standard approval is desired.",
    ),
    "MEMORY_HUMAN_APPROVAL_REQUIRED": (
        "resources",
        "resources.memory",
        f"Memory above {HUMAN_APPROVAL_MEMORY_GB_THRESHOLD}GB requires human approval; "
        f"reduce resources.memory to <= {HUMAN_APPROVAL_MEMORY_GB_THRESHOLD}GB if standard approval is desired.",
    ),
}


def violation_to_feedback(
    violation: ComplianceViolation,
    severity: str = "error",
) -> ComplianceFeedbackItem:
    """Convert a deterministic ComplianceViolation into structured planner feedback."""
    category, relevant_field, required_correction = _RULE_METADATA.get(
        violation.code,
        (
            "policy",
            "proposed_spec",
            "Revise the TrainingSpec to resolve the reported policy violation.",
        ),
    )

    return ComplianceFeedbackItem(
        rule_id=violation.code,
        category=category,
        severity=severity,
        description=violation.message,
        relevant_field=relevant_field,
        required_correction=required_correction,
    )


def build_compliance_feedback(
    compliance_result: ComplianceResult,
    include_warnings: bool = True,
) -> list[ComplianceFeedbackItem]:
    """Build structured feedback items from a deterministic ComplianceResult."""
    items = [
        violation_to_feedback(err, severity="error")
        for err in compliance_result.errors
    ]
    if include_warnings:
        items.extend(
            violation_to_feedback(warn, severity="warning")
            for warn in compliance_result.warnings
        )
    return items

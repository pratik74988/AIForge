from __future__ import annotations

from collections.abc import Callable
from enum import Enum
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dataset_analyzer.profile.models import DatasetProfile
from planner.context import PlanningContext
from planner.models.recommendation import Recommendation
from planner.models.training_spec import TrainingSpec
from policy.compliance import check_compliance
from policy.feedback import ComplianceFeedbackItem, build_compliance_feedback
from policy.models.compliance_result import ComplianceResult, ComplianceViolation

MAX_PLANNER_ATTEMPTS = 2


class WorkflowStage(str, Enum):
    """Automatic planning & compliance workflow stages."""

    GENERATING_PLAN = "GENERATING_PLAN"
    VALIDATING_COMPLIANCE = "VALIDATING_COMPLIANCE"
    REVISING_PLAN = "REVISING_PLAN"
    COMPLIANT = "COMPLIANT"
    REQUIRES_APPROVAL = "REQUIRES_APPROVAL"
    REJECTED = "REJECTED"


class PlanningProgress(BaseModel):
    """Live progress snapshot for an in-flight planning request."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    stage: WorkflowStage
    attempt_number: int
    max_attempts: int = MAX_PLANNER_ATTEMPTS
    message: str


class PlanningAttemptRecord(BaseModel):
    """Audit record for a single planner + compliance attempt."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int
    proposed_spec: TrainingSpec
    recommendations: list[Recommendation] = Field(default_factory=list)
    requires_approval: bool = True
    compliance: ComplianceResult
    feedback_sent: list[ComplianceFeedbackItem] = Field(default_factory=list)


class OrchestratedPlanResult(BaseModel):
    """Complete result of automated planning and deterministic compliance validation."""

    model_config = ConfigDict(extra="forbid")

    status: WorkflowStage
    attempts_used: int
    max_attempts: int = MAX_PLANNER_ATTEMPTS
    proposed_spec: TrainingSpec
    recommendations: list[Recommendation] = Field(default_factory=list)
    requires_approval: bool = True
    compliance: ComplianceResult
    original_spec: TrainingSpec
    revised_spec: TrainingSpec | None = None
    attempts: list[PlanningAttemptRecord] = Field(default_factory=list)
    remaining_errors: list[ComplianceViolation] = Field(default_factory=list)
    remaining_warnings: list[ComplianceViolation] = Field(default_factory=list)


class PlanningProgressTracker:
    """Thread-safe tracker for live planning workflow status."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_id: dict[str, PlanningProgress] = {}

    def set_stage(
        self,
        request_id: str | None,
        stage: WorkflowStage,
        attempt_number: int,
        message: str,
        max_attempts: int = MAX_PLANNER_ATTEMPTS,
    ) -> None:
        if not request_id:
            return
        with self._lock:
            self._by_id[request_id] = PlanningProgress(
                request_id=request_id,
                stage=stage,
                attempt_number=attempt_number,
                max_attempts=max_attempts,
                message=message,
            )

    def get(self, request_id: str) -> PlanningProgress | None:
        with self._lock:
            item = self._by_id.get(request_id)
            return item.model_copy(deep=True) if item is not None else None


def resolve_feature_types(
    spec: TrainingSpec,
    profile: DatasetProfile,
) -> TrainingSpec:
    """Fill missing numerical/categorical feature lists from the dataset profile."""
    feature_spec = spec.features
    excluded = set(feature_spec.exclude)
    target = spec.task.target

    if feature_spec.include:
        candidates = set(feature_spec.include)
    else:
        candidates = {
            column.name
            for column in profile.columns
            if column.name != target
        }

    candidates -= excluded
    candidates.discard(target)

    numerical = list(feature_spec.numerical)
    categorical = list(feature_spec.categorical)
    already_assigned = set(numerical) | set(categorical)

    for column in profile.columns:
        if column.name not in candidates or column.name in already_assigned:
            continue

        semantic_type = str(column.semantic_type).lower().split(".")[-1]
        if semantic_type in {
            "numeric",
            "numerical",
            "continuous",
            "integer",
            "float",
        }:
            numerical.append(column.name)
        elif semantic_type in {
            "categorical",
            "category",
            "boolean",
            "ordinal",
        }:
            categorical.append(column.name)

    resolved_features = feature_spec.model_copy(
        update={
            "numerical": numerical,
            "categorical": categorical,
        }
    )
    return spec.model_copy(update={"features": resolved_features})


class PlanningOrchestrator:
    """Own the bounded planner -> deterministic compliance -> revision loop."""

    def __init__(
        self,
        planner: Any,
        compliance_checker: Callable[[TrainingSpec], ComplianceResult] = check_compliance,
        max_attempts: int = MAX_PLANNER_ATTEMPTS,
        progress_tracker: PlanningProgressTracker | None = None,
    ) -> None:
        if max_attempts < 1 or max_attempts > MAX_PLANNER_ATTEMPTS:
            raise ValueError(
                f"max_attempts must be between 1 and {MAX_PLANNER_ATTEMPTS}."
            )
        self.planner = planner
        self.compliance_checker = compliance_checker
        self.max_attempts = max_attempts
        self.progress_tracker = progress_tracker or PlanningProgressTracker()

    @staticmethod
    def _determine_terminal_stage(compliance: ComplianceResult) -> WorkflowStage:
        if not compliance.approved:
            return WorkflowStage.REJECTED
        if compliance.requires_human_approval:
            return WorkflowStage.REQUIRES_APPROVAL
        return WorkflowStage.COMPLIANT

    def plan(
        self,
        profile: DatasetProfile,
        user_requirement: str,
        request_id: str | None = None,
    ) -> OrchestratedPlanResult:
        attempts: list[PlanningAttemptRecord] = []
        previous_spec: TrainingSpec | None = None
        pending_feedback: list[ComplianceFeedbackItem] = []

        for attempt_number in range(1, self.max_attempts + 1):
            if attempt_number == 1:
                self.progress_tracker.set_stage(
                    request_id=request_id,
                    stage=WorkflowStage.GENERATING_PLAN,
                    attempt_number=1,
                    max_attempts=self.max_attempts,
                    message="Generating initial TrainingSpec from dataset profile.",
                )
                context = PlanningContext(
                    user_requirement=user_requirement,
                    dataset_profile=profile,
                    attempt_number=1,
                )
            else:
                self.progress_tracker.set_stage(
                    request_id=request_id,
                    stage=WorkflowStage.REVISING_PLAN,
                    attempt_number=attempt_number,
                    max_attempts=self.max_attempts,
                    message=(
                        "Revising TrainingSpec using structured compliance feedback "
                        f"(attempt {attempt_number} of {self.max_attempts})."
                    ),
                )
                context = PlanningContext(
                    user_requirement=user_requirement,
                    dataset_profile=profile,
                    attempt_number=attempt_number,
                    previous_spec=(
                        previous_spec.model_dump(mode="json")
                        if previous_spec is not None
                        else None
                    ),
                    compliance_feedback=tuple(
                        item.model_dump(mode="json")
                        for item in pending_feedback
                    ),
                )

            planner_result = self.planner.plan(context)
            resolved_spec = resolve_feature_types(
                planner_result.proposed_spec,
                profile,
            )

            self.progress_tracker.set_stage(
                request_id=request_id,
                stage=WorkflowStage.VALIDATING_COMPLIANCE,
                attempt_number=attempt_number,
                max_attempts=self.max_attempts,
                message=(
                    "Running deterministic compliance validation "
                    f"(attempt {attempt_number} of {self.max_attempts})."
                ),
            )
            compliance = self.compliance_checker(resolved_spec)

            attempts.append(
                PlanningAttemptRecord(
                    attempt_number=attempt_number,
                    proposed_spec=resolved_spec,
                    recommendations=list(planner_result.recommendations),
                    requires_approval=planner_result.requires_approval,
                    compliance=compliance,
                    feedback_sent=list(pending_feedback),
                )
            )

            if compliance.approved:
                final_stage = self._determine_terminal_stage(compliance)
                self.progress_tracker.set_stage(
                    request_id=request_id,
                    stage=final_stage,
                    attempt_number=attempt_number,
                    max_attempts=self.max_attempts,
                    message=(
                        "Human approval required due to policy warnings."
                        if final_stage == WorkflowStage.REQUIRES_APPROVAL
                        else "TrainingSpec passed deterministic compliance checks."
                    ),
                )
                break

            previous_spec = resolved_spec
            pending_feedback = build_compliance_feedback(
                compliance,
                include_warnings=True,
            )
        else:
            final_stage = WorkflowStage.REJECTED
            self.progress_tracker.set_stage(
                request_id=request_id,
                stage=final_stage,
                attempt_number=len(attempts),
                max_attempts=self.max_attempts,
                message="TrainingSpec rejected after maximum compliance revision attempts.",
            )

        final_attempt = attempts[-1]
        original_spec = attempts[0].proposed_spec
        revised_spec = attempts[1].proposed_spec if len(attempts) > 1 else None

        return OrchestratedPlanResult(
            status=final_stage,
            attempts_used=len(attempts),
            max_attempts=self.max_attempts,
            proposed_spec=final_attempt.proposed_spec,
            recommendations=final_attempt.recommendations,
            requires_approval=(
                final_attempt.requires_approval
                or final_attempt.compliance.requires_human_approval
            ),
            compliance=final_attempt.compliance,
            original_spec=original_spec,
            revised_spec=revised_spec,
            attempts=attempts,
            remaining_errors=list(final_attempt.compliance.errors),
            remaining_warnings=list(final_attempt.compliance.warnings),
        )

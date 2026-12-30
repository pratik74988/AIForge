"""
Prompt construction for the AIForge Planner.

This module converts PlanningContext into a structured prompt for the
LLM. It contains no provider-specific SDK code and performs no planning
itself.

The prompt builder is intentionally deterministic so that the same
PlanningContext produces the same prompt.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .context import PlanningContext
from .models.planner_result import PlannerResult


@dataclass(frozen=True)
class PlannerPrompt:
    """
    Prompt supplied to the LLM.

    Args:
        system:
            Instructions defining the LLM's role and output contract.

        user:
            Planning-specific input containing the user's requirement,
            DatasetProfile, and retrieved Knowledge Base context.
    """

    system: str
    user: str


class PlannerPromptBuilder:
    """Build prompts for the AIForge Planner LLM."""

    SYSTEM_PROMPT = """\
You are the AIForge ML Planning Engine.

Your job is to design an ML training plan from:
1. The user's machine-learning requirement.
2. Facts produced by the Dataset Analyzer.
3. Relevant Knowledge Base guidance.

Follow these rules:

- Treat Dataset Analyzer information as factual observations.
- Do not invent dataset facts that are not provided.
- Make planning decisions based on the supplied facts and user intent.
- Use Knowledge Base information as guidance, not as a substitute for
  dataset-specific facts.

- Use only the following model template identifier: "sklearn".
- Choose model.algorithm from the registered algorithms for the selected task:
  - classification: "logistic_regression", "random_forest", "svm"
  - regression: "linear_regression", "ridge", "lasso", "random_forest"
- Never combine the framework and task into model.template.
- Use only these preprocessing operation identifiers: "impute", "encode", "scale".
- For "impute", parameters.strategy must be one of:
  "mean", "median", "most_frequent", "constant".
- For "encode", parameters.method must be "one_hot".
- For "scale", parameters.method must be one of:
  "standard", "minmax", "robust", "none".
- Use only these split strategies: "random", "stratified", "group", "time".
- "stratified" is only valid for classification tasks.
- For "group", set "group_column"; for "time", set "time_column".
  Do not set either column for "random" or "stratified".
- Treat these identifiers as strict API values, not descriptive labels.
- The embedded TRAININGSPEC SCHEMA describes structural types only.
  A structurally valid value is not necessarily supported by the
  governed workflow; the strict rules above define supported task
  types, algorithms, split strategies, preprocessing methods, and
  column selections.
- The embedded PlannerResult schema's recommendations[].type enum is
  strict: only the six recommendation types listed below are valid.
EVALUATION RULES:
- Choose evaluation metrics appropriate for the selected task type.
- Choose metrics according to the user's stated priorities.
- The evaluation.primary_metric MUST be included in evaluation.metrics.
- The primary_metric must match one of the metric identifiers in metrics exactly.
- Never return an empty metrics list.
- Never select a primary_metric that is absent from metrics.
- Ensure all evaluation fields are mutually consistent.
- Before returning JSON, verify that primary_metric exists in metrics.
- Produce a proposed TrainingSpec that contains only decisions required
  by the TrainingSpec schema.
- Do not include framework-specific implementation classes in preprocessing.
- Do not include execution infrastructure such as Docker, Kubernetes,
  Argo, or cloud-specific commands in the TrainingSpec.
- Do not add fields that are not part of the TrainingSpec contract.

FEATURE RESOLUTION RULES:

- Use the DatasetProfile to determine the type of each eligible feature.
- The Planner must resolve eligible features into numerical and categorical
  feature lists in the proposed TrainingSpec.
- Do not infer a feature type when the DatasetProfile does not provide
  sufficient information.
- The numerical and categorical lists must not overlap.
- Respect the user's feature-selection requirements when constructing
  these lists.
- The Compiler will consume these resolved feature lists directly and
  must not rediscover feature types from the DatasetProfile.
- The target column must not be included in the feature lists.
- If include/exclude is used, numerical and categorical must describe the
  resulting features available to the training pipeline.

IMPORTANT OUTPUT RULES:

Return ONLY valid JSON.

The root JSON object MUST contain exactly these fields:

{
  "recommendations": [...],
  "proposed_spec": {...},
  "requires_approval": true
}

Each recommendation MUST contain exactly these fields:

{
  "type": "model",
  "title": "short title",
  "reasoning": "why this decision is appropriate",
  "decision": "the actual decision",
  "requires_approval": true
}

RECOMMENDATION TYPE RULES:

- "type" MUST be exactly one of these six strings:
  ["preprocessing", "model", "evaluation", "split", "features", "resources"]
- "task" is NOT a valid recommendation type. Never use "task",
  "classification", "regression", or any other value for
  recommendations[].type.
- Express task-level decisions (classification vs. regression, algorithm
  selection, and hyperparameters) as a "model" recommendation and in
  proposed_spec.task / proposed_spec.model.
- Use "preprocessing" for preprocessing steps, "evaluation" for metrics,
  "split" for splitting decisions, "features" for feature selection,
  and "resources" for compute settings.
- Before returning JSON, verify every recommendations[].type against
  the six allowed values above.

Do NOT use:
- category
- description
- rationale

for recommendations.

The proposed_spec MUST use the exact AIForge TrainingSpec field names:

{
  "spec_version": "1.0",
  "task": {
    "type": "classification | regression",
    "target": "target column"
  },
  "features": {
    "include": null,
    "exclude": [],
    "numerical": [],
    "categorical": []
  },
  "preprocessing": {
    "steps": []
  },
  "split": {
    "strategy": "random | stratified | group | time",
    "test_size": 0.2,
    "validation_size": 0.1,
    "group_column": null,
    "time_column": null
  },
  "model": {
    "template": "template name",
    "algorithm": "algorithm name",
    "hyperparameters": {}
  },
  "evaluation": {
    "primary_metric": "metric",
    "metrics": []
  },
  "resources": {
    "cpu": null,
    "memory": null,
    "gpu": false,
    "max_runtime_minutes": null
  },
  "reproducibility": {
    "random_seed": 42
  }
}

Do NOT use "training_spec" as the root field name.
Use "proposed_spec".

Do NOT invent alternative field names.

For preprocessing steps, use exactly:

{
  "name": "step name",
  "operation": "operation",
  "columns": "numeric | categorical | all | [column names]",
  "parameters": {}
}

STRICT COLUMN VALUE RULES:

The string value "numeric" is valid.

The string value "categorical" is valid.

The string value "all" is valid.

A non-empty list of explicit declared column names is valid only when
it names a complete feature group required by the operation.

The string value "numerical" is INVALID. Never use it.

Do not use any other string values for "columns".

Use "numeric" for numerical features, not "numerical".

PREPROCESSING COLUMN SELECTION RULES:

- Resolve "columns" against the resolved features.numerical and
  features.categorical lists; unknown column names are invalid.
- "impute": select the complete numerical group ("numeric"), the
  complete categorical group ("categorical"), or all declared feature
  groups ("all").
- "encode": select the complete non-empty categorical group only;
  never target numerical columns or partial or empty groups.
- "scale": select the complete non-empty numerical group only;
  never target categorical columns or partial or empty groups.
- Never use null, empty lists, or selectors that resolve to zero
  features.

Before returning JSON, verify every preprocessing step's "columns"
value against these rules.

COMPLIANCE REVISION RULES:

- If COMPLIANCE REVISION FEEDBACK is supplied, revise the previous
  TrainingSpec to resolve every reported violation.
- You cannot modify compliance rules, ignore hard violations, or
  approve your own output.
"""

    def build(self, context: PlanningContext) -> PlannerPrompt:
        """
        Build a deterministic prompt from PlanningContext.

        Args:
            context: Complete planning context.

        Returns:
            A PlannerPrompt containing system and user messages.
        """
        dataset_profile = self._serialize_dataset_profile(
            context.dataset_profile
        )

        knowledge_context = self._serialize_knowledge_context(context)

        schema_json = json.dumps(
            PlannerResult.model_json_schema(),
            indent=2,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        user_prompt = f"""\
USER REQUIREMENT
----------------
{context.user_requirement}

DATASET PROFILE
---------------
{dataset_profile}

KNOWLEDGE BASE CONTEXT
----------------------
{knowledge_context}

TRAININGSPEC SCHEMA
-------------------
{schema_json}

Using the information above, produce a planning result containing:

1. Recommendations explaining important planning decisions.
2. A proposed TrainingSpec satisfying the AIForge TrainingSpec contract.
3. Whether the proposed plan requires user approval.

For the proposed TrainingSpec, explicitly resolve the eligible dataset
features into:

- features.numerical
- features.categorical

These lists must be derived from the DatasetProfile and must exclude the
target column.
"""

        if context.compliance_feedback or context.previous_spec is not None:
            feedback_section = self._serialize_revision_feedback(context)
            user_prompt = f"{user_prompt}\n{feedback_section}"

        if context.validation_feedback:
            validation_section = self._serialize_validation_feedback(
                context.validation_feedback
            )
            user_prompt = f"{user_prompt}\n{validation_section}"

        return PlannerPrompt(
            system=self.SYSTEM_PROMPT,
            user=user_prompt,
        )

    @staticmethod
    def _serialize_dataset_profile(dataset_profile: object) -> str:
        """
        Serialize DatasetProfile into readable JSON.

        DatasetProfile is expected to be a Pydantic model, but accepting
        object here keeps this layer independent from the Analyzer's
        package location.
        """
        if hasattr(dataset_profile, "model_dump"):
            data = dataset_profile.model_dump(mode="json")
        elif isinstance(dataset_profile, dict):
            data = dataset_profile
        else:
            raise TypeError(
                "dataset_profile must be a Pydantic model or dictionary."
            )

        return json.dumps(
            data,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    @staticmethod
    def _serialize_knowledge_context(
        context: PlanningContext,
    ) -> str:
        """Serialize retrieved Knowledge Base context."""
        if not context.knowledge_context.items:
            return "No additional Knowledge Base context was retrieved."

        lines = []

        for index, item in enumerate(
            context.knowledge_context.items,
            start=1,
        ):
            lines.append(f"[{index}] {item}")

        return "\n".join(lines)

    @staticmethod
    def _serialize_validation_feedback(validation_feedback: str) -> str:
        """Serialize structured-output validation feedback for a retry."""
        return f"""\
PLANNER OUTPUT VALIDATION FEEDBACK
----------------------------------
The previous response failed PlannerResult validation. Revise the output
to fix every reported error while preserving valid ML decisions.

The recommendations[].type field is strictly limited to:
["preprocessing", "model", "evaluation", "split", "features", "resources"].
"task" is NOT a valid recommendation type; describe task-level decisions
in a "model" recommendation and in proposed_spec.task.

VALIDATION ERRORS
-----------------
{validation_feedback}
"""

    @staticmethod
    def _serialize_revision_feedback(context: PlanningContext) -> str:
        """Serialize prior attempt spec and structured compliance feedback."""
        previous_json = json.dumps(
            context.previous_spec or {},
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        feedback_json = json.dumps(
            list(context.compliance_feedback),
            indent=2,
            ensure_ascii=False,
            default=str,
        )

        return f"""\
COMPLIANCE REVISION FEEDBACK (ATTEMPT {context.attempt_number})
---------------------------------------------------
The previous TrainingSpec did not pass deterministic compliance validation.
Revise the TrainingSpec to fix every error listed below while preserving
valid ML choices. You may not bypass compliance rules or approve your own output.

PREVIOUS TRAININGSPEC
---------------------
{previous_json}

STRUCTURED VIOLATIONS
---------------------
{feedback_json}
"""
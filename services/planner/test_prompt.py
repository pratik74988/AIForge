"""Tests for Planner prompt construction."""

import pytest

from .context import KnowledgeContext, PlanningContext
from .prompt import PlannerPrompt, PlannerPromptBuilder


def make_context() -> PlanningContext:
    """Create a representative planning context."""
    return PlanningContext(
        user_requirement=(
            "Predict customer churn and prioritize recall."
        ),
        dataset_profile={
            "target": {
                "name": "churn",
                "task": "classification",
                "imbalance_ratio": 4.8,
            },
            "quality": {
                "duplicate_rows": 10,
            },
        },
        knowledge_context=KnowledgeContext(
            items=(
                "Stratified splitting is appropriate for imbalanced "
                "classification.",
                "Recall should be considered when missing positive "
                "cases is costly.",
            ),
        ),
    )


def test_build_returns_planner_prompt() -> None:
    """Builder should return a PlannerPrompt."""
    prompt = PlannerPromptBuilder().build(make_context())

    assert isinstance(prompt, PlannerPrompt)


def test_system_prompt_contains_planner_instructions() -> None:
    """System prompt should define the Planner's role."""
    prompt = PlannerPromptBuilder().build(make_context())

    assert "AIForge ML Planning Engine" in prompt.system
    assert "Dataset Analyzer" in prompt.system
    assert "TrainingSpec" in prompt.system


def test_user_requirement_is_included() -> None:
    """User requirement must be passed to the LLM."""
    prompt = PlannerPromptBuilder().build(make_context())

    assert "Predict customer churn and prioritize recall." in prompt.user


def test_dataset_profile_is_included() -> None:
    """Dataset Analyzer facts must be included."""
    prompt = PlannerPromptBuilder().build(make_context())

    assert '"churn"' in prompt.user
    assert '"classification"' in prompt.user
    assert "4.8" in prompt.user


def test_knowledge_context_is_included() -> None:
    """Retrieved Knowledge Base information must be included."""
    prompt = PlannerPromptBuilder().build(make_context())

    assert "Stratified splitting" in prompt.user
    assert "missing positive cases" in prompt.user


def test_empty_knowledge_context_is_handled() -> None:
    """Planner should still work when no KB context exists."""
    context = PlanningContext(
        user_requirement="Predict churn.",
        dataset_profile={"target": "churn"},
    )

    prompt = PlannerPromptBuilder().build(context)

    assert "No additional Knowledge Base context was retrieved." in prompt.user


def test_prompt_is_deterministic() -> None:
    """Identical contexts should produce identical prompts."""
    builder = PlannerPromptBuilder()

    first = builder.build(make_context())
    second = builder.build(make_context())

    assert first == second


def test_invalid_dataset_profile_type_is_rejected() -> None:
    """Unsupported DatasetProfile representations should fail clearly."""
    context = PlanningContext(
        user_requirement="Predict churn.",
        dataset_profile="not-a-dataset-profile",
    )

    with pytest.raises(
        TypeError,
        match="dataset_profile must be a Pydantic model or dictionary",
    ):
        PlannerPromptBuilder().build(context)

def test_prompt_includes_resolved_feature_fields():
    prompt = PlannerPromptBuilder().build(make_context())

    assert '"numerical": []' in prompt.system
    assert '"categorical": []' in prompt.system
    assert "features.numerical" in prompt.user
    assert "features.categorical" in prompt.user


def test_prompt_requires_feature_types_to_come_from_dataset_profile():
    prompt = PlannerPromptBuilder().build(make_context())

    assert "Use the DatasetProfile to determine the type" in prompt.system
    assert "must not overlap" in prompt.system
    assert "must not be included in the feature lists" in prompt.system


def test_prompt_includes_training_spec_schema():
    prompt = PlannerPromptBuilder().build(make_context())

    assert "TRAININGSPEC SCHEMA" in prompt.user
    assert '"numerical"' in prompt.user
    assert '"categorical"' in prompt.user


def test_prompt_includes_structured_compliance_feedback_on_revision() -> None:
    context = PlanningContext(
        user_requirement="Predict customer churn.",
        dataset_profile={"target": {"name": "churn", "task": "classification"}},
        attempt_number=2,
        previous_spec={"model": {"template": "sklearn", "algorithm": "bad_algo"}},
        compliance_feedback=(
            {
                "rule_id": "UNSUPPORTED_ALGORITHM",
                "category": "model",
                "severity": "error",
                "description": "Algorithm 'bad_algo' is not supported.",
                "relevant_field": "model.algorithm",
                "required_correction": "Choose logistic_regression or random_forest.",
            },
        ),
    )

    prompt = PlannerPromptBuilder().build(context)

    assert "COMPLIANCE REVISION FEEDBACK (ATTEMPT 2)" in prompt.user
    assert "UNSUPPORTED_ALGORITHM" in prompt.user
    assert "model.algorithm" in prompt.user
    assert '"bad_algo"' in prompt.user
    assert "COMPLIANCE REVISION RULES" in prompt.system


def test_system_prompt_advertises_exact_split_strategies():
    prompt = PlannerPromptBuilder().build(make_context())

    for strategy in ("random", "stratified", "group", "time"):
        assert strategy in prompt.system
    assert '"random | stratified | group | time"' in prompt.system
    assert "train_test" not in prompt.system


def test_system_prompt_excludes_clustering():
    prompt = PlannerPromptBuilder().build(make_context())

    assert '"classification | regression"' in prompt.system
    assert "clustering" not in prompt.system
    assert "kmeans" not in prompt.system
    assert "dbscan" not in prompt.system


def test_system_prompt_keeps_encoding_and_scaling_options():
    prompt = PlannerPromptBuilder().build(make_context())

    assert '"one_hot"' in prompt.system
    assert "ordinal" not in prompt.system
    for method in ("standard", "minmax", "robust", "none"):
        assert method in prompt.system


def test_system_prompt_includes_split_companion_columns():
    prompt = PlannerPromptBuilder().build(make_context())

    assert '"group_column": null' in prompt.system
    assert '"time_column": null' in prompt.system


def test_system_prompt_clarifies_column_groups():
    prompt = PlannerPromptBuilder().build(make_context())

    assert "PREPROCESSING COLUMN SELECTION RULES" in prompt.system
    assert "complete numerical group" in prompt.system
    assert "complete non-empty categorical group" in prompt.system
    assert "complete non-empty numerical group" in prompt.system
    assert "Never use null, empty lists, or selectors" in prompt.system
    assert "partial" in prompt.system


def test_system_prompt_preserves_compliance_and_approval_rules():
    prompt = PlannerPromptBuilder().build(make_context())

    assert "COMPLIANCE REVISION RULES" in prompt.system
    assert "approve your own output" in prompt.system
    assert '"requires_approval": true' in prompt.system


def test_system_prompt_distinguishes_schema_from_governed_support():
    prompt = PlannerPromptBuilder().build(make_context())

    assert "TRAININGSPEC SCHEMA describes structural types only" in prompt.system
    assert "governed workflow" in prompt.system


def test_system_prompt_restricts_recommendation_types():
    prompt = PlannerPromptBuilder().build(make_context())

    assert (
        '["preprocessing", "model", "evaluation", "split", "features", "resources"]'
        in prompt.system
    )
    assert '"task" is NOT a valid recommendation type' in prompt.system
    assert '"model" recommendation' in prompt.system
    assert 'recommendations[].type enum is' in prompt.system


def test_prompt_includes_validation_feedback_on_retry() -> None:
    context = PlanningContext(
        user_requirement="Predict churn.",
        dataset_profile={"target": {"name": "churn"}},
        validation_feedback=(
            "recommendations.1.type: "
            "Input should be 'preprocessing', 'model', 'evaluation', "
            "'split', 'features' or 'resources'"
        ),
    )

    prompt = PlannerPromptBuilder().build(context)

    assert "PLANNER OUTPUT VALIDATION FEEDBACK" in prompt.user
    assert "recommendations.1.type" in prompt.user
    assert '"task" is NOT a valid recommendation type' in prompt.user
"""Tests for structured Planner response parsing."""

import json

import pytest

from .exceptions import LLMResponseError, PlannerValidationError
from .models.planner_result import PlannerResult
from planner.models.test_training_spec import make_valid_training_spec
from .response_parser import PlannerResponseParser


def make_valid_response() -> dict:
    """Create a valid structured Planner response."""
    return {
        "recommendations": [],
        "proposed_spec": make_valid_training_spec().model_dump(
            mode="python"
        ),
        "requires_approval": True,
    }


def test_parse_dictionary() -> None:
    """A valid dictionary should produce a PlannerResult."""
    parser = PlannerResponseParser()

    result = parser.parse(make_valid_response())

    assert isinstance(result, PlannerResult)
    assert result.proposed_spec.task.target == "churn"


def test_parse_json_string() -> None:
    """A valid JSON string should produce a PlannerResult."""
    parser = PlannerResponseParser()

    response = json.dumps(make_valid_response())

    result = parser.parse(response)

    assert isinstance(result, PlannerResult)
    assert result.proposed_spec.model.template == "sklearn"


def test_parse_existing_planner_result() -> None:
    """An existing PlannerResult should be accepted."""
    parser = PlannerResponseParser()

    original = PlannerResult(
        proposed_spec=make_valid_training_spec(),
    )

    result = parser.parse(original)

    assert result == original


def test_empty_string_is_rejected() -> None:
    """Empty LLM responses should raise LLMResponseError."""
    parser = PlannerResponseParser()

    with pytest.raises(LLMResponseError, match="must not be empty"):
        parser.parse("")


def test_whitespace_string_is_rejected() -> None:
    """Whitespace-only responses should be rejected."""
    parser = PlannerResponseParser()

    with pytest.raises(LLMResponseError, match="must not be empty"):
        parser.parse("   \n")


def test_invalid_json_is_rejected() -> None:
    """Malformed JSON should raise LLMResponseError."""
    parser = PlannerResponseParser()

    with pytest.raises(
        LLMResponseError,
        match="not valid JSON",
    ):
        parser.parse("{invalid json")


def test_non_object_json_is_rejected() -> None:
    """The JSON root must be an object."""
    parser = PlannerResponseParser()

    with pytest.raises(
        LLMResponseError,
        match="must contain an object",
    ):
        parser.parse('["classification", "churn"]')


def test_invalid_training_spec_is_rejected() -> None:
    """Schema-invalid Planner output must be rejected."""
    parser = PlannerResponseParser()

    response = make_valid_response()
    del response["proposed_spec"]["model"]

    with pytest.raises(
        PlannerValidationError,
        match="failed PlannerResult validation",
    ):
        parser.parse(response)


def test_unknown_fields_are_rejected() -> None:
    """Unexpected LLM fields must not enter PlannerResult."""
    parser = PlannerResponseParser()

    response = make_valid_response()
    response["confidence"] = 0.99

    with pytest.raises(
        PlannerValidationError,
        match="failed PlannerResult validation",
    ):
        parser.parse(response)


def test_invalid_recommendation_type_is_rejected_with_structured_error() -> None:
    """An unsupported recommendation type must fail with enum error details."""
    parser = PlannerResponseParser()

    response = make_valid_response()
    response["recommendations"] = [
        {
            "type": "model",
            "title": "Choose logistic regression",
            "reasoning": "The target is binary.",
            "decision": "Use logistic_regression.",
        },
        {
            "type": "task",
            "title": "Select classification task",
            "reasoning": "The target column is categorical.",
            "decision": "Use classification.",
        },
    ]

    with pytest.raises(
        PlannerValidationError,
        match="recommendations.1.type",
    ) as exc_info:
        parser.parse(response)

    assert exc_info.value.is_invalid_recommendation_type is True


def test_other_validation_errors_are_not_classified_as_recommendation_type() -> None:
    """Only recommendations[].type enum failures flag recommendation retries."""
    parser = PlannerResponseParser()

    response = make_valid_response()
    del response["proposed_spec"]["model"]

    with pytest.raises(PlannerValidationError) as exc_info:
        parser.parse(response)

    assert exc_info.value.is_invalid_recommendation_type is False


def test_unsupported_response_type_is_rejected() -> None:
    """Unsupported provider response objects should be rejected."""
    parser = PlannerResponseParser()

    with pytest.raises(
        LLMResponseError,
        match="Unsupported LLM response type",
    ):
        parser.parse(12345)

def test_parser_preserves_resolved_feature_types():
    response = {
        "recommendations": [],
        "proposed_spec": {
            "spec_version": "1.0",
            "task": {
                "type": "classification",
                "target": "target",
            },
            "features": {
                "include": None,
                "exclude": [],
                "numerical": ["age", "income"],
                "categorical": ["city", "occupation"],
            },
            "preprocessing": {
                "steps": [],
            },
            "split": {
                "strategy": "random",
                "test_size": 0.2,
                "validation_size": 0.1,
            },
            "model": {
                "template": "sklearn",
                "algorithm": "random_forest",
                "hyperparameters": {},
            },
            "evaluation": {
                "primary_metric": "accuracy",
                "metrics": ["accuracy"],
            },
            "resources": {},
            "reproducibility": {
                "random_seed": 42,
            },
        },
        "requires_approval": False,
    }

    result = PlannerResponseParser().parse(response)

    assert result.proposed_spec.features.numerical == [
        "age",
        "income",
    ]
    assert result.proposed_spec.features.categorical == [
        "city",
        "occupation",
    ]

def test_parser_rejects_overlapping_feature_types():
    response = {
        "recommendations": [],
        "proposed_spec": {
            "spec_version": "1.0",
            "task": {
                "type": "classification",
                "target": "target",
            },
            "features": {
                "include": None,
                "exclude": [],
                "numerical": ["age"],
                "categorical": ["age"],
            },
            "preprocessing": {
                "steps": [],
            },
            "split": {
                "strategy": "random",
                "test_size": 0.2,
                "validation_size": 0.1,
            },
            "model": {
                "template": "sklearn",
                "algorithm": "random_forest",
                "hyperparameters": {},
            },
            "evaluation": {
                "primary_metric": "accuracy",
                "metrics": ["accuracy"],
            },
            "resources": {},
            "reproducibility": {
                "random_seed": 42,
            },
        },
        "requires_approval": False,
    }

    with pytest.raises(
        PlannerValidationError,
        match="Features cannot be both numerical and categorical",
    ):
        PlannerResponseParser().parse(response)
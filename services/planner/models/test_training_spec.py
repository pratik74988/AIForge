"""Tests for the AIForge TrainingSpec Pydantic models."""

import pytest
from pydantic import ValidationError

from planner.models.training_spec import (
    EvaluationSpec,
    FeatureSpec,
    ModelSpec,
    PreprocessingSpec,
    PreprocessingStep,
    ReproducibilitySpec,
    ResourceSpec,
    SplitSpec,
    SplitStrategy,
    TaskSpec,
    TaskType,
    TrainingSpec,
)


def make_valid_training_spec() -> TrainingSpec:
    """Create a minimal valid TrainingSpec for testing."""
    return TrainingSpec(
        task=TaskSpec(
            type=TaskType.CLASSIFICATION,
            target="churn",
        ),
        features=FeatureSpec(
            exclude=["customer_id"],
        ),
        preprocessing=PreprocessingSpec(
            steps=[
                PreprocessingStep(
                    name="scale_numeric",
                    operation="scale",
                    columns="numeric",
                    parameters={"method": "standard"},
                )
            ]
        ),
        split=SplitSpec(
            strategy=SplitStrategy.STRATIFIED,
            test_size=0.2,
            validation_size=0.1,
        ),
        model=ModelSpec(
            template="sklearn",
            algorithm="logistic_regression",
            hyperparameters={
                "C": 1.0,
                "penalty": "l2",
                "class_weight": "balanced",
            },
        ),
        evaluation=EvaluationSpec(
            primary_metric="recall",
            metrics=["recall", "precision", "f1"],
        ),
    )


def test_minimal_valid_training_spec() -> None:
    """A correctly constructed TrainingSpec should validate."""
    spec = make_valid_training_spec()

    assert spec.spec_version == "1.0"
    assert spec.task.type == TaskType.CLASSIFICATION
    assert spec.task.target == "churn"
    assert spec.model.template == "sklearn"
    assert spec.model.algorithm == "logistic_regression"
    assert spec.evaluation.primary_metric == "recall"


def test_training_spec_serializes_to_dict() -> None:
    """TrainingSpec should serialize into a plain dictionary."""
    spec = make_valid_training_spec()

    data = spec.model_dump()

    assert data["spec_version"] == "1.0"
    assert data["task"]["type"] == "classification"
    assert data["model"]["template"] == "sklearn"
    assert data["model"]["algorithm"] == "logistic_regression"


def test_default_values() -> None:
    """Optional sections should receive their defined defaults."""
    spec = make_valid_training_spec()

    assert spec.features.include is None
    assert spec.preprocessing.steps
    assert spec.resources.cpu is None
    assert spec.resources.memory is None
    assert spec.resources.gpu is False
    assert spec.resources.max_runtime_minutes is None
    assert spec.reproducibility.random_seed == 42


def test_empty_target_is_rejected() -> None:
    """A target name must not be empty."""
    with pytest.raises(ValidationError):
        TaskSpec(
            type=TaskType.CLASSIFICATION,
            target="   ",
        )


def test_duplicate_feature_names_are_rejected() -> None:
    """Feature lists must not contain duplicate names."""
    with pytest.raises(ValidationError):
        FeatureSpec(
            exclude=["age", "age"],
        )


def test_empty_feature_name_is_rejected() -> None:
    """Feature names must not be empty."""
    with pytest.raises(ValidationError):
        FeatureSpec(
            exclude=["age", "  "],
        )


def test_semantic_column_groups_are_accepted() -> None:
    """Supported semantic column groups should validate."""
    for group in ("numeric", "categorical", "all"):
        step = PreprocessingStep(
            name="test",
            operation="impute",
            columns=group,
        )

        assert step.columns == group


def test_invalid_semantic_column_group_is_rejected() -> None:
    """Unknown string column groups should be rejected."""
    with pytest.raises(ValidationError):
        PreprocessingStep(
            name="test",
            operation="impute",
            columns="text",
        )


def test_explicit_column_names_are_accepted() -> None:
    """Preprocessing steps should support explicit feature names."""
    step = PreprocessingStep(
        name="impute_income",
        operation="impute",
        columns=["income", "salary"],
        parameters={"strategy": "median"},
    )

    assert step.columns == ["income", "salary"]


def test_invalid_split_sizes_are_rejected() -> None:
    """Test and validation portions must leave data for training."""
    with pytest.raises(ValidationError):
        SplitSpec(
            strategy=SplitStrategy.RANDOM,
            test_size=0.7,
            validation_size=0.3,
        )


def test_invalid_individual_split_size_is_rejected() -> None:
    """Individual split proportions must be within valid bounds."""
    with pytest.raises(ValidationError):
        SplitSpec(
            strategy=SplitStrategy.RANDOM,
            test_size=1.0,
            validation_size=0.0,
        )


def test_primary_metric_must_be_evaluated() -> None:
    """The primary metric must also appear in the metrics list."""
    with pytest.raises(ValidationError):
        EvaluationSpec(
            primary_metric="recall",
            metrics=["precision", "f1"],
        )


def test_duplicate_metrics_are_rejected() -> None:
    """Evaluation metrics should not be duplicated."""
    with pytest.raises(ValidationError):
        EvaluationSpec(
            primary_metric="recall",
            metrics=["recall", "f1", "recall"],
        )


def test_empty_model_identifiers_are_rejected() -> None:
    """Template and algorithm identifiers must not be empty."""
    with pytest.raises(ValidationError):
        ModelSpec(
            template="   ",
            algorithm="logistic_regression",
        )

    with pytest.raises(ValidationError):
        ModelSpec(
            template="sklearn",
            algorithm="   ",
        )


def test_negative_random_seed_is_rejected() -> None:
    """Random seeds must be non-negative."""
    with pytest.raises(ValidationError):
        ReproducibilitySpec(random_seed=-1)


def test_invalid_cpu_resource_is_rejected() -> None:
    """CPU requirements must be positive when specified."""
    with pytest.raises(ValidationError):
        ResourceSpec(cpu=0)


def test_invalid_runtime_is_rejected() -> None:
    """Maximum runtime must be positive when specified."""
    with pytest.raises(ValidationError):
        ResourceSpec(max_runtime_minutes=0)


def test_unknown_training_spec_fields_are_rejected() -> None:
    """The contract must reject fields that are not part of the schema."""
    with pytest.raises(ValidationError):
        TrainingSpec(
            task=TaskSpec(
                type=TaskType.CLASSIFICATION,
                target="churn",
            ),
            split=SplitSpec(
                strategy=SplitStrategy.STRATIFIED,
                test_size=0.2,
            ),
            model=ModelSpec(
                template="sklearn",
                algorithm="logistic_regression",
            ),
            evaluation=EvaluationSpec(
                primary_metric="recall",
                metrics=["recall"],
            ),
            unexpected_field="not_allowed",
        )


def test_training_spec_round_trip() -> None:
    """A serialized TrainingSpec should reconstruct successfully."""
    spec = make_valid_training_spec()

    data = spec.model_dump()
    reconstructed = TrainingSpec.model_validate(data)

    assert reconstructed == spec

import pytest

from planner.models.training_spec import FeatureSpec


def test_feature_spec_accepts_numerical_and_categorical_features():
    features = FeatureSpec(
        numerical=["age", "income"],
        categorical=["city", "occupation"],
    )

    assert features.numerical == ["age", "income"]
    assert features.categorical == ["city", "occupation"]


def test_feature_spec_rejects_overlap_between_feature_types():
    with pytest.raises(
        ValueError,
        match="Features cannot be both numerical and categorical",
    ):
        FeatureSpec(
            numerical=["age", "income"],
            categorical=["age", "city"],
        )


def test_feature_spec_rejects_empty_numerical_feature_name():
    with pytest.raises(
        ValueError,
        match="Feature names must not be empty",
    ):
        FeatureSpec(
            numerical=["age", "  "],
        )


def test_feature_spec_rejects_duplicate_numerical_features():
    with pytest.raises(
        ValueError,
        match="Feature names must be unique",
    ):
        FeatureSpec(
            numerical=["age", "age"],
        )


def test_feature_spec_rejects_duplicate_categorical_features():
    with pytest.raises(
        ValueError,
        match="Feature names must be unique",
    ):
        FeatureSpec(
            categorical=["city", "city"],
        )


def test_feature_spec_defaults_to_empty_feature_type_lists():
    features = FeatureSpec()

    assert features.numerical == []
    assert features.categorical == []


def test_none_memory_is_accepted() -> None:
    """Omitting memory or passing None should remain valid."""
    assert ResourceSpec().memory is None
    assert ResourceSpec(memory=None).memory is None


def test_valid_memory_formats_are_accepted() -> None:
    """Supported units, bare numbers, case, and whitespace should validate."""
    cases = {
        "16GiB": "16GiB",
        "16GB": "16GB",
        "16G": "16G",
        "16": "16",
        "8g": "8g",
        "16gib": "16gib",
        "16gB": "16gB",
        "8.5 GB": "8.5 GB",
        " 16 GiB ": "16 GiB",
        "16   GiB": "16   GiB",
        ".5GB": ".5GB",
        "64": "64",
    }

    for raw, expected in cases.items():
        spec = ResourceSpec(memory=raw)

        assert spec.memory == expected


def test_invalid_memory_units_and_junk_are_rejected() -> None:
    """Unsupported units, junk suffixes, and signs should be rejected."""
    for value in (
        "unlimited",
        "9999TB",
        "512MB",
        "64GBextra",
        "64 G B",
        "16kb",
        "GB",
        "16 GB extra",
        "1_000GB",
        "+8GB",
    ):
        with pytest.raises(ValidationError):
            ResourceSpec(memory=value)


def test_empty_memory_is_rejected() -> None:
    """Empty memory specifications should name the accepted format and units."""
    with pytest.raises(ValidationError) as exc_info:
        ResourceSpec(memory="   ")

    assert "GiB, GB, or G" in str(exc_info.value)


def test_non_positive_memory_is_rejected() -> None:
    """Zero and negative memory specifications should be rejected."""
    for value in ("0GB", "0", "0.0GiB", ".0GB", "-8GB", "-1", "-0.5G"):
        with pytest.raises(ValidationError):
            ResourceSpec(memory=value)


def test_non_finite_memory_is_rejected() -> None:
    """NaN, infinity, and overflowing values should be rejected."""
    for value in (
        "nan",
        "nanGB",
        "inf",
        "infGB",
        "-infGB",
        "1e999GB",
        "1e999",
        "9" * 400 + "GB",
    ):
        with pytest.raises(ValidationError):
            ResourceSpec(memory=value)
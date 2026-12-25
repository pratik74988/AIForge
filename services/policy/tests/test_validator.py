from copy import deepcopy

import pytest

from planner.models.training_spec import (
    SplitSpec,
    TaskType,
    TrainingSpec,
    PreprocessingStep,
)

from policy.compliance import check_compliance
from policy.validator import ComplianceValidator
from policy.models.compliance_result import ComplianceViolation


def make_valid_spec() -> TrainingSpec:
    return TrainingSpec.model_validate(
        {
            "spec_version": "1.0",
            "task": {
                "type": "classification",
                "target": "target",
            },
            "features": {
                "numerical": ["age", "income"],
                "categorical": ["city"],
            },
            "preprocessing": {
                "steps": [
                    {
                        "name": "numeric_imputation",
                        "operation": "impute",
                        "columns": "numeric",
                        "parameters": {
                            "strategy": "median",
                        },
                    },
                    {
                        "name": "categorical_encoding",
                        "operation": "encode",
                        "columns": "categorical",
                        "parameters": {
                            "method": "one_hot",
                        },
                    },
                    {
                        "name": "numerical_scaling",
                        "operation": "scale",
                        "columns": "numeric",
                        "parameters": {
                            "method": "standard",
                        },
                    },
                ],
            },
            "split": {
                "strategy": "random",
                "test_size": 0.2,
            },
            "model": {
                "template": "sklearn",
                "algorithm": "logistic_regression",
                "hyperparameters": {},
            },
            "evaluation": {
                "metrics": ["accuracy", "f1_macro"],
                "primary_metric": "accuracy",
            },
            "resources": {},
            "reproducibility": {},
        }
    )


def test_valid_training_spec_is_approved():
    spec = make_valid_spec()

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.errors == []


def test_unsupported_template_is_rejected():
    spec = make_valid_spec()
    spec.model.template = "pytorch"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_TEMPLATE"
        for error in result.errors
    )


def test_unsupported_algorithm_is_rejected():
    spec = make_valid_spec()
    spec.model.algorithm = "xgboost"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_ALGORITHM"
        for error in result.errors
    )


def test_invalid_task_algorithm_combination_is_rejected():
    spec = make_valid_spec()
    spec.model.algorithm = "linear_regression"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_ALGORITHM"
        for error in result.errors
    )


def test_unsupported_preprocessing_is_rejected():
    spec = make_valid_spec()

    spec.preprocessing.steps.append(
        PreprocessingStep(
            name="unknown_step",
            operation="magic_transform",
            columns="numeric",
            parameters={},
        )
    )

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_PREPROCESSING"
        for error in result.errors
    )


def test_invalid_metric_for_classification_is_rejected():
    spec = make_valid_spec()
    spec.evaluation.metrics = ["r2"]

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_METRIC"
        for error in result.errors
    )


def test_validator_does_not_modify_training_spec():
    spec = make_valid_spec()
    before = deepcopy(spec.model_dump())

    ComplianceValidator().validate(spec)

    after = spec.model_dump()

    assert after == before

def test_primary_metric_must_be_in_metrics():
    spec = make_valid_spec()
    spec.evaluation.primary_metric = "roc_auc"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "PRIMARY_METRIC_NOT_SELECTED"
        for error in result.errors
    )


def test_primary_metric_must_be_valid_for_task():
    spec = make_valid_spec()
    spec.evaluation.metrics = ["accuracy", "r2"]
    spec.evaluation.primary_metric = "r2"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_METRIC"
        for error in result.errors
    )
    assert any(
        error.code == "INVALID_PRIMARY_METRIC"
        for error in result.errors
    )


def test_valid_primary_metric_is_accepted():
    spec = make_valid_spec()
    spec.evaluation.metrics = ["accuracy", "f1_macro"]
    spec.evaluation.primary_metric = "f1_macro"

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.errors == []


def test_unsupported_task_is_rejected():
    spec = make_valid_spec()
    spec.task.type = "unsupported_task"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_TASK"
        for error in result.errors
    )

def test_random_split_with_test_size_is_valid():
    spec = make_valid_spec()

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.errors == []


def test_missing_test_size_is_rejected():
    spec = make_valid_spec()
    spec.split.test_size = None

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "MISSING_TEST_SIZE"
        for error in result.errors
    )


def test_invalid_test_size_is_rejected():
    spec = make_valid_spec()
    spec.split.test_size = 1.0

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_TEST_SIZE"
        for error in result.errors
    )




def test_unsupported_split_strategy_is_rejected():
    spec = make_valid_spec()
    spec.split.strategy = "time_series"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_SPLIT_STRATEGY"
        for error in result.errors
    )


@pytest.mark.parametrize(
    ("strategy", "group_column", "time_column"),
    [
        ("random", None, None),
        ("stratified", None, None),
        ("group", "group_id", None),
        ("time", None, "timestamp"),
    ],
)
def test_supported_split_strategies_are_accepted(
    strategy, group_column, time_column
):
    spec = make_valid_spec()
    spec.split = SplitSpec(
        strategy=strategy,
        test_size=0.2,
        group_column=group_column,
        time_column=time_column,
    )

    result = check_compliance(spec)

    assert result.approved is True
    assert result.errors == []
    assert result.requires_human_approval is False


def test_stratified_split_rejects_regression_task():
    spec = make_valid_spec()
    spec.task.type = TaskType.REGRESSION
    spec.split = SplitSpec(strategy="stratified", test_size=0.2)

    result = check_compliance(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_SPLIT_FOR_TASK"
        for error in result.errors
    )


def test_train_test_split_strategy_is_rejected():
    spec = make_valid_spec()
    spec.split.strategy = "train_test"

    result = check_compliance(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_SPLIT_STRATEGY"
        for error in result.errors
    )

def test_valid_imputation_strategy_is_accepted():
    spec = make_valid_spec()

    result = ComplianceValidator().validate(spec)

    assert result.approved is True


def test_invalid_imputation_strategy_is_rejected():
    spec = make_valid_spec()

    spec.preprocessing.steps[0] = PreprocessingStep(
        name="numeric_imputation",
        operation="impute",
        columns="numeric",
        parameters={
            "strategy": "banana",
        },
    )

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_IMPUTATION_STRATEGY"
        for error in result.errors
    )


def test_valid_encoding_method_is_accepted():
    spec = make_valid_spec()

    result = ComplianceValidator().validate(spec)

    assert result.approved is True


@pytest.mark.parametrize("method", ["teleport", "ordinal"])
def test_invalid_encoding_method_is_rejected(method):
    spec = make_valid_spec()

    spec.preprocessing.steps[1] = PreprocessingStep(
        name="categorical_encoding",
        operation="encode",
        columns="categorical",
        parameters={
            "method": method,
        },
    )

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_ENCODING_METHOD"
        for error in result.errors
    )


@pytest.mark.parametrize("method", ["standard", "minmax", "robust", "none"])
def test_valid_scaling_method_is_accepted(method):
    spec = make_valid_spec()
    spec.preprocessing.steps[2] = PreprocessingStep(
        name="numerical_scaling",
        operation="scale",
        columns="numeric",
        parameters={"method": method},
    )

    result = check_compliance(spec)

    assert result.approved is True
    assert result.errors == []


def test_invalid_scaling_method_is_rejected():
    spec = make_valid_spec()

    spec.preprocessing.steps[2] = PreprocessingStep(
        name="numerical_scaling",
        operation="scale",
        columns="numeric",
        parameters={
            "method": "banana",
        },
    )

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_SCALING_METHOD"
        for error in result.errors
    )

@pytest.mark.parametrize(
    ("step_index", "columns", "numerical", "categorical"),
    [
        (0, None, ["age", "income"], ["city"]),
        (0, [], ["age", "income"], ["city"]),
        (0, "numeric", [], ["city"]),
        (1, "categorical", ["age"], []),
        (0, "all", [], []),
        (0, ["unknown"], ["age", "income"], ["city"]),
        (0, ["age"], ["age", "income"], ["city"]),
        (1, ["city"], ["age", "income"], ["city", "occupation"]),
        (1, "all", ["age", "income"], ["city"]),
        (2, "all", ["age", "income"], ["city"]),
        (1, "numeric", ["age", "income"], ["city"]),
        (2, "categorical", ["age", "income"], ["city"]),
    ],
)
def test_invalid_preprocessing_columns_are_rejected(
    step_index, columns, numerical, categorical
):
    spec = make_valid_spec()
    spec.features.numerical = numerical
    spec.features.categorical = categorical
    spec.preprocessing.steps[step_index].columns = columns

    result = check_compliance(spec)

    assert result.approved is False
    assert any(
        error.code == "INVALID_PREPROCESSING_COLUMNS"
        for error in result.errors
    )


@pytest.mark.parametrize(
    ("step_index", "columns", "numerical", "categorical"),
    [
        (0, "all", ["age", "income"], ["city"]),
        (0, "numeric", ["age", "income"], []),
        (1, "all", [], ["city"]),
        (2, "all", ["age"], []),
    ],
)
def test_valid_preprocessing_columns_are_accepted(
    step_index, columns, numerical, categorical
):
    spec = make_valid_spec()
    spec.features.numerical = numerical
    spec.features.categorical = categorical
    spec.preprocessing.steps = [spec.preprocessing.steps[step_index]]
    spec.preprocessing.steps[0].columns = columns

    result = check_compliance(spec)

    assert result.approved is True
    assert result.errors == []


def test_clustering_spec_is_rejected_by_governance():
    spec = TrainingSpec.model_validate(
        {
            "spec_version": "1.0",
            "task": {"type": "clustering"},
            "features": {"numerical": ["x", "y"], "categorical": []},
            "preprocessing": {"steps": []},
            "split": {"strategy": "random", "test_size": 0.2},
            "model": {
                "template": "sklearn",
                "algorithm": "kmeans",
                "hyperparameters": {},
            },
            "evaluation": {
                "primary_metric": "silhouette_score",
                "metrics": ["silhouette_score"],
            },
        }
    )

    result = check_compliance(spec)

    assert result.approved is False
    assert any(
        error.code == "UNSUPPORTED_TASK" for error in result.errors
    )


def test_model_policy_is_used_for_algorithm_validation():
    spec = make_valid_spec()

    spec.model.algorithm = "linear_regression"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False

    error = next(
        error
        for error in result.errors
        if error.code == "UNSUPPORTED_ALGORITHM"
    )

    assert "linear_regression" in error.message
    assert "classification" in error.message
    assert "sklearn" in error.message


def test_cpu_limit_is_rejected():
    spec = make_valid_spec()
    spec.resources.cpu = 17

    result = validate(spec)

    assert result.approved is False
    assert any(
        error.code == "CPU_LIMIT_EXCEEDED"
        for error in result.errors
    )


def test_cpu_limit_is_rejected():
    spec = make_valid_spec()
    spec.resources.cpu = 17

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "CPU_LIMIT_EXCEEDED"
        for error in result.errors
    )


def test_memory_limit_is_rejected():
    spec = make_valid_spec()
    spec.resources.memory = "65GB"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert any(
        error.code == "MEMORY_LIMIT_EXCEEDED"
        for error in result.errors
    )


def test_cpu_at_limit_is_allowed():
    spec = make_valid_spec()
    spec.resources.cpu = 16

    result = ComplianceValidator().validate(spec)

    assert result.approved is True


def test_memory_at_limit_is_allowed():
    spec = make_valid_spec()
    spec.resources.memory = "64GB"

    result = ComplianceValidator().validate(spec)

    assert result.approved is True


def test_multiple_resource_violations_are_reported():
    spec = make_valid_spec()
    spec.resources.cpu = 17
    spec.resources.memory = "65GB"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False

    error_codes = {error.code for error in result.errors}

    assert "CPU_LIMIT_EXCEEDED" in error_codes
    assert "MEMORY_LIMIT_EXCEEDED" in error_codes


def test_valid_spec_does_not_require_human_approval():
    spec = make_valid_spec()

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is False
    assert result.errors == []
    assert result.warnings == []


def test_rejected_spec_does_not_require_human_approval():
    spec = make_valid_spec()
    spec.model.algorithm = "unsupported_algorithm"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert result.requires_human_approval is False
    assert len(result.errors) > 0


def test_warning_requires_human_approval(monkeypatch):
    spec = make_valid_spec()

    def fake_approval_policy(warnings):
        return True

    monkeypatch.setattr(
        "policy.validator.requires_human_approval",
        fake_approval_policy,
    )

    validator = ComplianceValidator()

    # Inject a warning-producing condition without changing
    # the TrainingSpec contract.
    monkeypatch.setattr(
        validator,
        "_check_resources",
        lambda spec, errors, warnings: warnings.append(
            ComplianceViolation(
                code="RESOURCE_WARNING",
                message="Human review required.",
            )
        ),
    )

    result = validator.validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is True
    assert result.errors == []
    assert len(result.warnings) == 1

def test_high_cpu_requires_human_approval():
    spec = make_valid_spec()
    spec.resources.cpu = 12

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is True
    assert any(
        warning.code == "CPU_HUMAN_APPROVAL_REQUIRED"
        for warning in result.warnings
    )


def test_high_memory_requires_human_approval():
    spec = make_valid_spec()
    spec.resources.memory = "48GB"

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is True
    assert any(
        warning.code == "MEMORY_HUMAN_APPROVAL_REQUIRED"
        for warning in result.warnings
    )


def test_resource_above_hard_limit_is_rejected_not_approval_required():
    spec = make_valid_spec()
    spec.resources.cpu = 20

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert result.requires_human_approval is False
    assert any(
        error.code == "CPU_LIMIT_EXCEEDED"
        for error in result.errors
    )


def test_resources_below_approval_threshold_need_no_approval():
    spec = make_valid_spec()
    spec.resources.cpu = 4
    spec.resources.memory = "16GB"

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is False
    assert result.warnings == []


def test_none_memory_is_allowed():
    spec = make_valid_spec()
    spec.resources.memory = None

    result = ComplianceValidator().validate(spec)

    assert result.approved is True
    assert result.requires_human_approval is False
    assert result.errors == []
    assert result.warnings == []


def test_valid_memory_formats_are_accepted():
    for memory in (
        "16GiB",
        "16GB",
        "16G",
        "16",
        "8g",
        "16gib",
        " 8.5 GiB ",
        ".5GB",
        "32GB",
    ):
        spec = make_valid_spec()
        spec.resources.memory = memory

        result = ComplianceValidator().validate(spec)

        assert result.approved is True, memory
        assert result.requires_human_approval is False, memory
        assert result.errors == []
        assert result.warnings == []


def test_memory_above_max_limit_is_rejected_for_supported_units():
    for memory in ("65GB", "65GiB", "65G", "65", " 65.5 GB "):
        spec = make_valid_spec()
        spec.resources.memory = memory

        result = ComplianceValidator().validate(spec)

        assert result.approved is False, memory
        assert result.requires_human_approval is False, memory
        error_codes = {error.code for error in result.errors}

        assert "MEMORY_LIMIT_EXCEEDED" in error_codes
        assert "INVALID_MEMORY_SPECIFICATION" not in error_codes


def test_memory_above_approval_threshold_warns_for_supported_units():
    for memory in ("48GB", "48GiB", "48G", "48", " 48.5 GB "):
        spec = make_valid_spec()
        spec.resources.memory = memory

        result = ComplianceValidator().validate(spec)

        assert result.approved is True, memory
        assert result.requires_human_approval is True, memory
        assert result.errors == []
        assert any(
            warning.code == "MEMORY_HUMAN_APPROVAL_REQUIRED"
            for warning in result.warnings
        )


def test_invalid_memory_specification_is_rejected():
    invalid_values = (
        "unlimited",
        "9999TB",
        "512MB",
        "64GBextra",
        "64 G B",
        "",
        "   ",
        "0GB",
        "-8GB",
        "nan",
        "nanGB",
        "inf",
        "infGB",
        "1e999GB",
        "1e999",
        64,
        65.0,
        float("nan"),
        float("inf"),
        object(),
    )

    for memory in invalid_values:
        spec = make_valid_spec()
        spec.resources.memory = memory

        result = ComplianceValidator().validate(spec)

        assert result.approved is False, repr(memory)
        assert result.requires_human_approval is False, repr(memory)
        error_codes = {error.code for error in result.errors}

        assert "INVALID_MEMORY_SPECIFICATION" in error_codes, repr(memory)
        assert "MEMORY_LIMIT_EXCEEDED" not in error_codes, repr(memory)
        assert "MEMORY_HUMAN_APPROVAL_REQUIRED" not in {
            warning.code for warning in result.warnings
        }, repr(memory)


def test_invalid_memory_does_not_suppress_cpu_violations():
    spec = make_valid_spec()
    spec.resources.cpu = 17
    spec.resources.memory = "unlimited"

    result = ComplianceValidator().validate(spec)

    assert result.approved is False
    assert result.requires_human_approval is False
    error_codes = {error.code for error in result.errors}

    assert "CPU_LIMIT_EXCEEDED" in error_codes
    assert "INVALID_MEMORY_SPECIFICATION" in error_codes
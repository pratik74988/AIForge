import pandas as pd
import pytest

from compiler.compiler import PipelineCompiler
from planner.models.planner_result import PlannerResult
from planner.models.training_spec import (
    EvaluationSpec,
    FeatureSpec,
    ModelSpec,
    PreprocessingSpec,
    PreprocessingStep,
    SplitSpec,
    TaskSpec,
    TaskType,
)
from policy.compliance import check_compliance
from execution.execution_service import ExecutionService
from orchestration.training_orchestrator import TrainingOrchestrator
from tracking.adapters.mlflow import MLflowTrackingBackend
from tracking.tracking_service import TrackingService

def make_planner_result() -> PlannerResult:
    return PlannerResult.model_validate(
        {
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
                    "validation_size": 0.1,
                },
                "model": {
                    "template": "sklearn",
                    "algorithm": "random_forest",
                    "hyperparameters": {
                        "n_estimators": 50,
                    },
                },
                "evaluation": {
                    "metrics": ["accuracy", "f1_macro"],
                    "primary_metric": "f1_macro",
                },
                "resources": {},
                "reproducibility": {
                    "random_seed": 42,
                },
            },
            "requires_approval": False,
        }
    )


def test_planner_result_flows_through_compliance_and_compiler():
    planner_result = make_planner_result()
    spec = planner_result.proposed_spec

    compliance_result = check_compliance(spec)

    assert compliance_result.approved is True
    assert compliance_result.requires_human_approval is False
    assert compliance_result.errors == []

    compiled = PipelineCompiler().compile(
        spec,
        compliance_result,
    )

    assert compiled.template == "sklearn"
    assert compiled.algorithm == "random_forest"
    assert compiled.hyperparameters["n_estimators"] == 50
    assert compiled.primary_metric == "f1_macro"
    assert compiled.evaluation_metrics == [
        "accuracy",
        "f1_macro",
    ]

    assert list(compiled.pipeline.named_steps) == [
        "preprocessing",
        "model",
    ]


def test_planner_result_produces_executable_pipeline():
    planner_result = make_planner_result()
    spec = planner_result.proposed_spec

    compliance_result = check_compliance(spec)
    compiled = PipelineCompiler().compile(
        spec,
        compliance_result,
    )

    X = pd.DataFrame(
        {
            "age": [20, 25, 30, 35, 40, 45],
            "income": [20_000, 30_000, 40_000, 50_000, 60_000, 70_000],
            "city": [
                "Pune",
                "Mumbai",
                "Pune",
                "Mumbai",
                "Pune",
                "Mumbai",
            ],
        }
    )

    y = [0, 0, 0, 1, 1, 1]

    compiled.pipeline.fit(X, y)

    predictions = compiled.pipeline.predict(X)

    assert len(predictions) == len(X)
    assert set(predictions).issubset({0, 1})

def test_full_training_flow_executes_and_tracks_model(tmp_path):
    planner_result = make_planner_result()
    spec = planner_result.proposed_spec

    compliance_result = check_compliance(spec)
    compiled = PipelineCompiler().compile(spec, compliance_result)

    X = pd.DataFrame({
        "age": [20 + i for i in range(40)],
        "income": [20000 + i * 1500 for i in range(40)],
        "city": ["Pune", "Mumbai"] * 20,
    })
    y = pd.Series([0] * 20 + [1] * 20, name="target")

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    tracking_service = TrackingService(
        MLflowTrackingBackend(tracking_uri=tracking_uri)
    )

    orchestrator = TrainingOrchestrator(
        execution_service=ExecutionService(),
        tracking_service=tracking_service,
    )

    result = orchestrator.run(
        X=X,
        y=y,
        spec=spec,
        compiled_pipeline=compiled,
        experiment_name="aiforge-integration-test",
    )

    assert result.execution.result.fitted_pipeline is not None
    assert result.execution.result.metrics
    assert result.tracking.status == "FINISHED"
    assert result.tracking.run_id
    assert result.tracking.metrics


@pytest.mark.parametrize(
    ("strategy", "group_column", "time_column"),
    [
        ("random", None, None),
        ("stratified", None, None),
        ("group", "group_id", None),
        ("time", None, "timestamp"),
    ],
)
def test_governed_split_strategies_are_approved_and_compilable(
    strategy, group_column, time_column
):
    spec = make_planner_result().proposed_spec.model_copy(
        update={
            "split": SplitSpec(
                strategy=strategy,
                test_size=0.2,
                validation_size=0.1,
                group_column=group_column,
                time_column=time_column,
            )
        }
    )

    compliance = check_compliance(spec)

    assert compliance.approved is True
    assert compliance.requires_human_approval is False
    assert compliance.errors == []

    compiled = PipelineCompiler().compile(spec, compliance)

    assert compiled.pipeline is not None


def test_governed_scaling_none_compiles_to_passthrough():
    base = make_planner_result().proposed_spec
    scale_step = base.preprocessing.steps[2]
    spec = base.model_copy(
        update={
            "preprocessing": PreprocessingSpec(
                steps=[
                    base.preprocessing.steps[0],
                    base.preprocessing.steps[1],
                    PreprocessingStep(
                        name=scale_step.name,
                        operation="scale",
                        columns="numeric",
                        parameters={"method": "none"},
                    ),
                ]
            )
        }
    )

    compliance = check_compliance(spec)

    assert compliance.approved is True
    assert compliance.requires_human_approval is False
    assert compliance.errors == []

    compiled = PipelineCompiler().compile(spec, compliance)

    numerical = next(
        transformer
        for name, transformer, _ in compiled.pipeline.named_steps[
            "preprocessing"
        ].transformers
        if name == "numerical"
    )
    assert numerical.named_steps["scaler"] == "passthrough"


@pytest.mark.parametrize(
    ("step_index", "columns", "numerical", "categorical"),
    [
        (0, "all", ["age", "income"], ["city"]),
        (0, "numeric", ["age", "income"], []),
        (1, "all", [], ["city"]),
        (2, "all", ["age"], []),
    ],
)
def test_governed_complete_group_column_selections_compile(
    step_index, columns, numerical, categorical
):
    base = make_planner_result().proposed_spec
    step = base.preprocessing.steps[step_index]
    spec = base.model_copy(
        update={
            "features": FeatureSpec(
                numerical=numerical,
                categorical=categorical,
            ),
            "preprocessing": PreprocessingSpec(
                steps=[
                    PreprocessingStep(
                        name=step.name,
                        operation=step.operation,
                        columns=columns,
                        parameters=dict(step.parameters),
                    )
                ]
            ),
        }
    )

    compliance = check_compliance(spec)

    assert compliance.approved is True
    assert compliance.requires_human_approval is False
    assert compliance.errors == []

    compiled = PipelineCompiler().compile(spec, compliance)

    assert compiled.pipeline is not None


def _make_rejected_spec(case: str):
    base = make_planner_result().proposed_spec

    if case == "train_test":
        spec = base.model_copy(deep=True)
        spec.split.strategy = "train_test"
        return spec

    if case == "stratified_regression":
        return base.model_copy(
            update={
                "task": TaskSpec(type=TaskType.REGRESSION, target="target"),
                "split": SplitSpec(
                    strategy="stratified",
                    test_size=0.2,
                    validation_size=0.1,
                ),
                "model": ModelSpec(
                    template="sklearn",
                    algorithm="ridge",
                    hyperparameters={"alpha": 1.0},
                ),
                "evaluation": EvaluationSpec(
                    primary_metric="r2",
                    metrics=["r2"],
                ),
            }
        )

    replacements = {
        "ordinal_encoding": (
            1,
            "categorical",
            {"method": "ordinal"},
        ),
        "none_columns": (0, None, None),
        "partial_scale_columns": (2, ["age"], None),
        "all_encode_columns": (1, "all", None),
        "unknown_columns": (0, ["unknown"], None),
    }
    step_index, columns, parameters = replacements[case]
    steps = list(base.preprocessing.steps)
    step = steps[step_index]
    steps[step_index] = PreprocessingStep(
        name=step.name,
        operation=step.operation,
        columns=columns,
        parameters=dict(step.parameters) if parameters is None else parameters,
    )
    return base.model_copy(
        update={"preprocessing": PreprocessingSpec(steps=steps)}
    )


@pytest.mark.parametrize(
    ("case", "expected_code"),
    [
        ("train_test", "UNSUPPORTED_SPLIT_STRATEGY"),
        ("stratified_regression", "UNSUPPORTED_SPLIT_FOR_TASK"),
        ("ordinal_encoding", "INVALID_ENCODING_METHOD"),
        ("none_columns", "INVALID_PREPROCESSING_COLUMNS"),
        ("partial_scale_columns", "INVALID_PREPROCESSING_COLUMNS"),
        ("all_encode_columns", "INVALID_PREPROCESSING_COLUMNS"),
        ("unknown_columns", "INVALID_PREPROCESSING_COLUMNS"),
    ],
)
def test_governed_rejected_specs_cannot_pass_policy_or_compile(
    case, expected_code
):
    spec = _make_rejected_spec(case)

    compliance = check_compliance(spec)

    assert compliance.approved is False
    assert expected_code in {error.code for error in compliance.errors}

    with pytest.raises(
        ValueError,
        match="compliance approval was not granted",
    ):
        PipelineCompiler().compile(spec, compliance)
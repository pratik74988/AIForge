from __future__ import annotations

from pathlib import Path
from typing import Any

from dataset_analyzer.profile.models import DatasetProfile
from orchestration.planning_orchestrator import (
    OrchestratedPlanResult,
    resolve_feature_types as _resolve_feature_types,
)
from planner.models.training_spec import TrainingSpec
from policy.compliance import check_compliance
from compiler.compiler import PipelineCompiler


def analyze_dataframe(
    dataframe: Any,
    target: str | None = None,
) -> DatasetProfile:
    from dataset_analyzer.analyzer import DatasetAnalyzer

    return DatasetAnalyzer(dataframe, target=target).analyze()


def plan_pipeline(
    profile: DatasetProfile,
    user_requirement: str,
    request_id: str | None = None,
) -> OrchestratedPlanResult:
    from orchestration.bootstrap import create_planning_orchestrator

    return create_planning_orchestrator().plan(
        profile=profile,
        user_requirement=user_requirement,
        request_id=request_id,
    )


def get_plan_progress(request_id: str):
    from orchestration.bootstrap import get_planning_progress

    return get_planning_progress(request_id)


def validate_spec(spec: TrainingSpec):
    return check_compliance(spec)


def compile_spec(
    spec: TrainingSpec,
    user_approved: bool,
) -> dict:
    if not user_approved:
        raise PermissionError(
            "The proposed plan must be explicitly approved before compilation."
        )

    # Re-run compliance on the backend. Do not trust a result supplied by the UI.
    compliance_result = check_compliance(spec)

    if not compliance_result.approved:
        raise ValueError(
            "Compilation blocked: compliance validation reported errors."
        )

    if compliance_result.requires_human_approval:
        raise PermissionError(
            "Compilation blocked: the compliance policy requires additional "
            "human approval."
        )

    compiled = PipelineCompiler().compile(spec, compliance_result)

    # Return only JSON-safe metadata, not the sklearn pipeline or Python class.
    return {
        "status": "compiled",
        "template": compiled.template,
        "algorithm": compiled.algorithm,
        "preprocessing_steps": compiled.preprocessing_steps,
        "hyperparameters": compiled.hyperparameters,
        "evaluation_metrics": compiled.evaluation_metrics,
        "primary_metric": compiled.primary_metric,
    }

def train_dataframe(
    dataframe: Any,
    spec: TrainingSpec,
    user_approved: bool,
    experiment_name: str = "aiforge",
    user_id: str | None = None,
    project_id: str | None = None,
) -> dict:
    """Compile, execute, and track a training run."""

    if not user_approved:
        raise PermissionError(
            "The proposed plan must be explicitly approved before training."
        )

    # Revalidate on the backend.
    compliance_result = check_compliance(spec)

    if not compliance_result.approved:
        raise ValueError(
            "Training blocked: compliance validation reported errors."
        )

    if compliance_result.requires_human_approval:
        raise PermissionError(
            "Training blocked: additional human approval is required."
        )

    # Compile the approved specification.
    compiled = PipelineCompiler().compile(spec, compliance_result)

    # Separate features and target for supervised tasks.
    target = spec.task.target

    if target is None:
        # Clustering does not require a target column.
        X = dataframe
        y = None
    else:
        if target not in dataframe.columns:
            raise ValueError(
                f"Target column '{target}' was not found in the uploaded dataset."
            )

        X = dataframe.drop(columns=[target])
        y = dataframe[target]

    # Execute and track.
    from orchestration.bootstrap import create_training_orchestrator

    orchestrator = create_training_orchestrator()

    training_run = orchestrator.run(
        X=X,
        y=y,
        spec=spec,
        compiled_pipeline=compiled,
        experiment_name=experiment_name,
        user_id=user_id,
        project_id=project_id,
    )

    result = training_run.execution.result
    tracking = training_run.tracking

    return {
        "status": "completed",
        "metrics": result.metrics,
        "execution_time_seconds": result.execution_time_seconds,
        "tracking": tracking.model_dump(mode="json"),
    }


def list_experiment_runs(
    experiment_name: str = "aiforge",
    max_results: int = 100,
):
    from orchestration.bootstrap import create_tracking_service

    return create_tracking_service().list_runs(
        experiment_name=experiment_name,
        max_results=max_results,
    )


def get_experiment_run(run_id: str):
    from orchestration.bootstrap import create_tracking_service

    return create_tracking_service().get_run(run_id)


def register_model(
    run_id: str,
    model_name: str,
    description: str | None = None,
):
    from orchestration.bootstrap import create_registry_service

    return create_registry_service().register_model(
        run_id=run_id,
        model_name=model_name,
        description=description,
    )


def list_registered_models():
    from orchestration.bootstrap import create_registry_service

    return create_registry_service().list_models()


def get_registered_model(model_name: str):
    from orchestration.bootstrap import create_registry_service

    return create_registry_service().get_model(model_name)


def get_registered_model_version(
    model_name: str,
    version: int,
):
    from orchestration.bootstrap import create_registry_service

    return create_registry_service().get_model_version(
        model_name=model_name,
        version=version,
    )


def set_model_alias(
    model_name: str,
    version: int,
    alias: str,
):
    from orchestration.bootstrap import create_registry_service

    create_registry_service().set_alias(
        model_name=model_name,
        version=version,
        alias=alias,
    )


def delete_model_alias(
    model_name: str,
    alias: str,
):
    from orchestration.bootstrap import create_registry_service

    create_registry_service().delete_alias(
        model_name=model_name,
        alias=alias,
    )

def deploy_registered_model(request):
    from orchestration.bootstrap import create_serving_service

    return create_serving_service().start_deployment(request)


def get_model_deployment(
    deployment_name: str,
    namespace: str = "default",
):
    from orchestration.bootstrap import create_serving_service

    return create_serving_service().get_deployment(
        deployment_name=deployment_name,
        namespace=namespace,
    )


def get_model_deployment_by_id(deployment_id: str):
    from orchestration.bootstrap import create_serving_service

    return create_serving_service().get_deployment_by_id(deployment_id)


def delete_model_deployment(
    deployment_name: str,
    namespace: str = "default",
):
    from orchestration.bootstrap import create_serving_service

    create_serving_service().delete_deployment(
        deployment_name=deployment_name,
        namespace=namespace,
    )
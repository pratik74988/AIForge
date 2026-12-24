
import os
from pathlib import Path

from dotenv import load_dotenv

from execution.execution_service import ExecutionService
from orchestration.planning_orchestrator import (
    PlanningOrchestrator,
    PlanningProgressTracker,
)
from orchestration.training_orchestrator import TrainingOrchestrator
from planner.bootstrap import create_planner
from policy.compliance import check_compliance
from tracking.adapters.mlflow import MLflowTrackingBackend
from tracking.tracking_service import TrackingService
from registry.registry_service import RegistryService

from serving.adapters.kubernetes.kubernetes_artifact_stager import (
    KubernetesArtifactStager,
)
from serving.adapters.kserve.kserve_deployer import KServeDeployer
from serving.registry_resolver import RegistryResolver
from serving.serving_service import DeploymentTracker, ServingService
from registry.adapters.mlflow import MLflowModelRegistry
from registry.registry_service import RegistryService
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEPLOYMENT_TRACKER = DeploymentTracker()
_PLANNING_PROGRESS_TRACKER = PlanningProgressTracker()


def create_planning_orchestrator() -> PlanningOrchestrator:
    """Construct the planning orchestrator with knowledge base and compliance."""
    load_dotenv(_REPO_ROOT / ".env")

    knowledge_base = _REPO_ROOT / "knowledge-base"
    knowledge_path = knowledge_base if knowledge_base.is_dir() else None
    planner = create_planner(knowledge_base_path=knowledge_path)

    return PlanningOrchestrator(
        planner=planner,
        compliance_checker=check_compliance,
        progress_tracker=_PLANNING_PROGRESS_TRACKER,
    )


def get_planning_progress(request_id: str):
    return _PLANNING_PROGRESS_TRACKER.get(request_id)


def create_tracking_service() -> TrackingService:
    """Construct the tracking service using application configuration."""

    load_dotenv(_REPO_ROOT / ".env")

    tracking_uri = os.getenv("AIFORGE_MLFLOW_TRACKING_URI")

    if not tracking_uri:
        tracking_uri = f"sqlite:///{(_REPO_ROOT / 'mlflow.db').as_posix()}"

    tracking_backend = MLflowTrackingBackend(
        tracking_uri=tracking_uri,
    )

    return TrackingService(tracking_backend)


def create_training_orchestrator() -> TrainingOrchestrator:
    """Construct the application services using environment configuration."""

    return TrainingOrchestrator(
        execution_service=ExecutionService(),
        tracking_service=create_tracking_service(),
    )

def create_registry_service() -> RegistryService:
    """Construct the model registry using application configuration."""

    load_dotenv(_REPO_ROOT / ".env")

    tracking_uri = os.getenv("AIFORGE_MLFLOW_TRACKING_URI")

    if not tracking_uri:
        tracking_uri = f"sqlite:///{(_REPO_ROOT / 'mlflow.db').as_posix()}"

    registry_backend = MLflowModelRegistry(
        tracking_uri=tracking_uri,
    )

    return RegistryService(registry_backend)

def create_serving_service() -> ServingService:
    """Construct the model serving service using application configuration."""

    load_dotenv(_REPO_ROOT / ".env")

    tracking_uri = os.getenv("AIFORGE_MLFLOW_TRACKING_URI")
    if not tracking_uri:
        tracking_uri = f"sqlite:///{(_REPO_ROOT / 'mlflow.db').as_posix()}"

    pvc_name = os.getenv("AIFORGE_MODEL_ARTIFACTS_PVC")
    runtime_image = os.getenv("AIFORGE_KSERVE_RUNTIME_IMAGE")
    namespace = os.getenv("AIFORGE_KUBERNETES_NAMESPACE", "default")

    if not pvc_name:
        raise ValueError(
            "AIFORGE_MODEL_ARTIFACTS_PVC must be configured."
        )

    if not runtime_image:
        raise ValueError(
            "AIFORGE_KSERVE_RUNTIME_IMAGE must be configured."
        )

    registry = create_registry_service()
    resolver = RegistryResolver(registry)

    artifact_stager = KubernetesArtifactStager(
        tracking_uri=tracking_uri,
        pvc_name=pvc_name,
        namespace=namespace,
    )

    deployer = KServeDeployer(
        runtime_image=runtime_image,
    )

    return ServingService(
        registry_resolver=resolver,
        artifact_stager=artifact_stager,
        model_deployer=deployer,
        deployment_tracker=_DEPLOYMENT_TRACKER,
    )
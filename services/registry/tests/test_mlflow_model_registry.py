
from pathlib import Path

import pytest
from mlflow import MlflowClient

from registry.adapters.mlflow import MLflowModelRegistry


@pytest.fixture
def registry_environment(tmp_path):
    db_path = (tmp_path / "mlflow.db").as_posix()
    tracking_uri = f"sqlite:///{db_path}"

    artifact_root = (tmp_path / "artifacts").resolve().as_uri()

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )

    experiment_id = client.create_experiment(
        name="registry-test",
        artifact_location=artifact_root,
    )

    registry = MLflowModelRegistry(tracking_uri=tracking_uri)

    return registry, client, experiment_id


def create_run(client, experiment_id, tmp_path, status="FINISHED", with_model=True):
    run = client.create_run(experiment_id=experiment_id)
    run_id = run.info.run_id

    if with_model:
        model_dir = tmp_path / "model"
        model_dir.mkdir(parents=True, exist_ok=True)

        mlmodel_file = model_dir / "MLmodel"
        mlmodel_file.write_text(
            "artifact_path: model\nflavors: {}\n",
            encoding="utf-8",
        )

        client.log_artifact(
            run_id,
            str(mlmodel_file),
            artifact_path="model",
        )

    client.set_terminated(run_id, status=status)
    return run_id


def test_register_model(registry_environment, tmp_path):
    registry, client, experiment_id = registry_environment

    run_id = create_run(client, experiment_id, tmp_path)

    result = registry.register_model(
        run_id=run_id,
        model_name="test-model",
        description="Test model",
    )

    assert result.name == "test-model"
    assert result.version == 1
    assert result.source_run_id == run_id
    assert result.status == "READY"
    assert result.source == f"runs:/{run_id}/model"


def test_register_same_model_creates_new_version(
    registry_environment, tmp_path
):
    registry, client, experiment_id = registry_environment

    run_id = create_run(client, experiment_id, tmp_path)

    first = registry.register_model(run_id, "test-model")
    second = registry.register_model(run_id, "test-model")

    assert first.version == 1
    assert second.version == 2


def test_get_model_and_version(registry_environment, tmp_path):
    registry, client, experiment_id = registry_environment

    run_id = create_run(client, experiment_id, tmp_path)
    registry.register_model(run_id, "test-model")

    model = registry.get_model("test-model")
    version = registry.get_model_version("test-model", 1)

    assert model.name == "test-model"
    assert 1 in model.latest_versions

    assert version.name == "test-model"
    assert version.version == 1
    assert version.source_run_id == run_id
    assert version.source_experiment_id == experiment_id


def test_set_and_delete_alias(registry_environment, tmp_path):
    registry, client, experiment_id = registry_environment

    run_id = create_run(client, experiment_id, tmp_path)
    registry.register_model(run_id, "test-model")

    registry.set_alias("test-model", 1, "champion")

    version = registry.get_model_version("test-model", 1)
    assert "champion" in version.aliases

    registry.delete_alias("test-model", "champion")

    version = registry.get_model_version("test-model", 1)
    assert "champion" not in version.aliases


def test_reject_registration_from_failed_run(
    registry_environment, tmp_path
):
    registry, client, experiment_id = registry_environment

    run_id = create_run(
        client,
        experiment_id,
        tmp_path,
        status="FAILED",
    )

    with pytest.raises(ValueError, match="Only FINISHED runs are allowed"):
        registry.register_model(run_id, "test-model")


def test_reject_run_without_model_artifact(
    registry_environment, tmp_path
):
    registry, client, experiment_id = registry_environment

    run_id = create_run(
        client,
        experiment_id,
        tmp_path,
        with_model=False,
    )

    with pytest.raises(ValueError, match="does not contain a valid MLflow model"):
        registry.register_model(run_id, "test-model")


def test_reject_empty_model_name(registry_environment):
    registry, _, _ = registry_environment

    with pytest.raises(ValueError, match="Model name cannot be empty"):
        registry.register_model("some-run-id", "   ")

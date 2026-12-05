
import pandas as pd
import pytest
from unittest.mock import Mock
from unittest.mock import Mock
from orchestration.training_orchestrator import TrainingOrchestrator
from execution.execution_service import ExecutionRun
from execution.models.execution_result import ExecutionResult
from tracking.models import TrackingResult


@pytest.fixture
def execution_run():
    return ExecutionRun(
        result=ExecutionResult(
            metrics={"accuracy": 0.9},
            execution_time_seconds=1.2,
            fitted_pipeline=Mock(),
        ),
        split=None,
    )


@pytest.fixture
def tracking_result():
    return TrackingResult(
        experiment_id="experiment-1",
        run_id="run-1",
        status="FINISHED",
        metrics={"accuracy": 0.9},
    )


@pytest.fixture
def orchestrator(execution_run, tracking_result):
    execution_service = Mock()
    execution_service.execute.return_value = execution_run

    tracking_service = Mock()
    tracking_service.track.return_value = tracking_result

    return TrainingOrchestrator(
        execution_service=execution_service,
        tracking_service=tracking_service,
    ), execution_service, tracking_service


def test_successful_execution_triggers_tracking(
    orchestrator, execution_run, tracking_result, training_spec
):
    service, execution, tracking = orchestrator

    result = service.run(
        X=pd.DataFrame({"feature": [1, 2]}),
        spec = training_spec,
        compiled_pipeline=Mock(),
    )

    execution.execute.assert_called_once()
    tracking.track.assert_called_once()

    assert result.execution is execution_run
    assert result.tracking is tracking_result


def test_tracking_receives_execution_result_and_spec(
    orchestrator, execution_run, training_spec
):
    service, _, tracking = orchestrator
    spec = training_spec

    service.run(
        X=pd.DataFrame({"feature": [1, 2]}),
        spec=spec,
        compiled_pipeline=Mock(),
    )

    request = tracking.track.call_args.args[0]

    assert request.execution_result is execution_run.result
    assert request.training_spec is spec


def test_clustering_execution_triggers_tracking(orchestrator, training_spec):
    service, execution, tracking = orchestrator

    service.run(
        X=pd.DataFrame({"feature": [1, 2]}),
        spec=training_spec,
        compiled_pipeline=Mock(),
        y=None,
    )

    execution.execute.assert_called_once()
    tracking.track.assert_called_once()


def test_execution_failure_prevents_tracking(orchestrator):
    service, execution, tracking = orchestrator
    execution.execute.side_effect = RuntimeError("Training failed")

    with pytest.raises(RuntimeError, match="Training failed"):
        service.run(
            X=pd.DataFrame({"feature": [1, 2]}),
            spec=Mock(),
            compiled_pipeline=Mock(),
        )

    tracking.track.assert_not_called()


"""Orchestration service for local AIForge execution."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from compiler.models.compiled_pipeline import CompiledPipeline
from execution.data_splitter import DatasetSplit, DatasetSplitter
from execution.executor import LocalExecutor
from execution.models.execution_result import ExecutionResult
from planner.models.training_spec import TaskType, TrainingSpec
from execution.clustering_executor import ClusteringExecutor

@dataclass
class ExecutionRun:
    """Execution output and the partitions used to produce it."""

    result: ExecutionResult
    split: DatasetSplit | None


class ExecutionService:
    """Coordinate dataset splitting and local pipeline execution."""

    def __init__(
        self,
        splitter: DatasetSplitter | None = None,
        executor: LocalExecutor | None = None,
        clustering_executor: ClusteringExecutor | None = None,
    ) -> None:
        self.splitter = splitter or DatasetSplitter()
        self.executor = executor or LocalExecutor()
        self.clustering_executor = clustering_executor or ClusteringExecutor()

    
    @staticmethod
    def _validate_compiled_pipeline(
        spec: TrainingSpec,
        compiled_pipeline: CompiledPipeline,
    ) -> None:
        """Ensure the compiled artifact matches the planned specification."""

        if compiled_pipeline.template != spec.model.template:
            raise ValueError(
                "Compiled template does not match TrainingSpec."
            )

        if compiled_pipeline.algorithm != spec.model.algorithm:
            raise ValueError(
                "Compiled algorithm does not match TrainingSpec."
            )

        if compiled_pipeline.evaluation_metrics != spec.evaluation.metrics:
            raise ValueError(
                "Compiled evaluation metrics do not match TrainingSpec."
            )

        if compiled_pipeline.primary_metric != spec.evaluation.primary_metric:
            raise ValueError(
                "Compiled primary metric does not match TrainingSpec."
            )


    
    def execute(
        self,
        X: pd.DataFrame,
        y: pd.Series | None = None,
        spec: TrainingSpec | None = None,
        compiled_pipeline: CompiledPipeline | None = None,
    ) -> ExecutionRun:
        """Execute supervised or unsupervised ML using a compiled pipeline."""

        if spec is None or compiled_pipeline is None:
            raise ValueError("Both spec and compiled_pipeline are required.")

        self._validate_compiled_pipeline(spec, compiled_pipeline)

        if spec.task.type == TaskType.CLUSTERING:
            result = self.clustering_executor.execute(
                compiled_pipeline=compiled_pipeline,
                X=X,
            )
            return ExecutionRun(result=result, split=None)

        if y is None:
            raise ValueError(
                "A target series y is required for supervised execution."
            )

        split = self.splitter.split(
            X=X,
            y=y,
            spec=spec.split,
            task_type=spec.task.type,
            random_seed=spec.reproducibility.random_seed,
        )

        result = self.executor.execute(
            compiled_pipeline=compiled_pipeline,
            X_train=split.X_train,
            y_train=split.y_train,
            X_test=split.X_test,
            y_test=split.y_test,
        )

        return ExecutionRun(result=result, split=split)




"""Dataset splitting for AIForge local execution."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from planner.models.training_spec import SplitSpec, SplitStrategy, TaskType


@dataclass
class DatasetSplit:
    """Training, validation, and test partitions."""

    X_train: Any
    y_train: Any
    X_validation: Any | None
    y_validation: Any | None
    X_test: Any
    y_test: Any


class DatasetSplitter:
    """Split features and targets according to an approved SplitSpec."""

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        spec: SplitSpec,
        task_type: TaskType,
        random_seed: int = 42,
    ) -> DatasetSplit:
        """Create reproducible dataset partitions."""

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")

        if len(X) < 2:
            raise ValueError("At least two rows are required for splitting.")

        if spec.strategy == SplitStrategy.GROUP:
            return self._split_by_group(X, y, spec, random_seed)

        if spec.strategy == SplitStrategy.TIME:
            return self._split_by_time(X, y, spec)

        stratify = None
        if spec.strategy == SplitStrategy.STRATIFIED:
            if task_type != TaskType.CLASSIFICATION:
                raise ValueError(
                    "Stratified splitting is currently supported only "
                    "for classification."
                )
            stratify = y

        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X,
            y,
            test_size=spec.test_size,
            random_state=random_seed,
            stratify=stratify,
        )

        if spec.validation_size == 0:
            return DatasetSplit(
                X_train=X_train_val,
                y_train=y_train_val,
                X_validation=None,
                y_validation=None,
                X_test=X_test,
                y_test=y_test,
            )

        validation_fraction = spec.validation_size / (1 - spec.test_size)
        validation_stratify = (
            y_train_val
            if spec.strategy == SplitStrategy.STRATIFIED
            else None
        )

        X_train, X_validation, y_train, y_validation = train_test_split(
            X_train_val,
            y_train_val,
            test_size=validation_fraction,
            random_state=random_seed,
            stratify=validation_stratify,
        )

        return DatasetSplit(
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            X_test=X_test,
            y_test=y_test,
        )

    @staticmethod
    def _split_by_group(
        X: pd.DataFrame,
        y: pd.Series,
        spec: SplitSpec,
        random_seed: int,
    ) -> DatasetSplit:
        """Split without allowing a group to cross partition boundaries."""

        column = spec.group_column
        if column not in X.columns:
            raise ValueError(f"Group column '{column}' was not found in X.")

        groups = X[column]
        if groups.isna().any():
            raise ValueError("Group column must not contain missing values.")

        if groups.nunique() < 2:
            raise ValueError("Group splitting requires at least two groups.")

        # The group identifier is metadata, not a model feature.
        features = X.drop(columns=[column])
        indices = pd.RangeIndex(len(X))

        test_splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=spec.test_size,
            random_state=random_seed,
        )
        train_val_idx, test_idx = next(
            test_splitter.split(features, y, groups=groups)
        )

        if spec.validation_size == 0:
            train_idx = train_val_idx
            validation_idx = None
        else:
            relative_validation_size = (
                spec.validation_size / (1 - spec.test_size)
            )
            remaining_groups = groups.iloc[train_val_idx]
            validation_splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=relative_validation_size,
                random_state=random_seed,
            )
            local_train_idx, local_validation_idx = next(
                validation_splitter.split(
                    features.iloc[train_val_idx],
                    y.iloc[train_val_idx],
                    groups=remaining_groups,
                )
            )
            train_idx = train_val_idx[local_train_idx]
            validation_idx = train_val_idx[local_validation_idx]

        def take(idx):
            return features.iloc[idx], y.iloc[idx]

        X_train, y_train = take(train_idx)
        X_test, y_test = take(test_idx)

        if validation_idx is None:
            X_validation = y_validation = None
        else:
            X_validation, y_validation = take(validation_idx)

        return DatasetSplit(
            X_train=X_train,
            y_train=y_train,
            X_validation=X_validation,
            y_validation=y_validation,
            X_test=X_test,
            y_test=y_test,
        )

    @staticmethod
    def _split_by_time(
        X: pd.DataFrame,
        y: pd.Series,
        spec: SplitSpec,
    ) -> DatasetSplit:
        """Split chronologically, keeping later records out of training."""

        column = spec.time_column
        if column not in X.columns:
            raise ValueError(f"Time column '{column}' was not found in X.")

        timestamps = pd.to_datetime(X[column], errors="coerce")
        if timestamps.isna().any():
            raise ValueError(
                "Time column must contain valid, non-missing timestamps."
            )

        order = timestamps.sort_values(kind="stable").index
        ordered_X = X.loc[order].drop(columns=[column])
        ordered_y = y.loc[order]

        row_count = len(ordered_X)
        test_count = max(1, int(round(row_count * spec.test_size)))
        validation_count = (
            int(round(row_count * spec.validation_size))
            if spec.validation_size > 0
            else 0
        )
        train_count = row_count - test_count - validation_count

        if train_count < 1:
            raise ValueError("Split sizes leave no training rows.")

        train_end = train_count
        validation_end = train_count + validation_count

        return DatasetSplit(
            X_train=ordered_X.iloc[:train_end],
            y_train=ordered_y.iloc[:train_end],
            X_validation=(
                ordered_X.iloc[train_end:validation_end]
                if validation_count
                else None
            ),
            y_validation=(
                ordered_y.iloc[train_end:validation_end]
                if validation_count
                else None
            ),
            X_test=ordered_X.iloc[validation_end:],
            y_test=ordered_y.iloc[validation_end:],
        )

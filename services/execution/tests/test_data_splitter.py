
import pandas as pd
import pytest

from execution.data_splitter import DatasetSplitter
from planner.models.training_spec import SplitSpec, SplitStrategy, TaskType

@pytest.fixture
def dataset():
    X = pd.DataFrame({
        "feature": range(100),
    })
    y = pd.Series([0, 1] * 50)
    return X, y


def test_random_split_without_validation(dataset):
    X, y = dataset
    spec = SplitSpec(
        strategy="random",
        test_size=0.2,
    )

    result = DatasetSplitter().split(
        X, y, spec, TaskType.CLASSIFICATION
    )

    assert len(result.X_train) == 80
    assert len(result.X_test) == 20
    assert result.X_validation is None
    assert result.y_validation is None


def test_split_with_validation(dataset):
    X, y = dataset
    spec = SplitSpec(
        strategy="random",
        test_size=0.2,
        validation_size=0.1,
    )

    result = DatasetSplitter().split(
        X, y, spec, TaskType.CLASSIFICATION
    )

    assert len(result.X_train) == 70
    assert len(result.X_validation) == 10
    assert len(result.X_test) == 20


def test_stratified_split_preserves_class_proportions(dataset):
    X, y = dataset
    spec = SplitSpec(
        strategy="stratified",
        test_size=0.2,
    )

    result = DatasetSplitter().split(
        X, y, spec, TaskType.CLASSIFICATION
    )

    assert result.y_test.value_counts().to_dict() == {0: 10, 1: 10}


def test_stratified_split_rejects_regression(dataset):
    X, y = dataset
    spec = SplitSpec(
        strategy="stratified",
        test_size=0.2,
    )

    with pytest.raises(ValueError, match="classification"):
        DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)


def test_split_rejects_mismatched_row_counts():
    X = pd.DataFrame({"feature": [1, 2, 3]})
    y = pd.Series([0, 1])

    with pytest.raises(ValueError, match="same number of rows"):
        DatasetSplitter().split(
            X,
            y,
            SplitSpec(strategy="random", test_size=0.2),
            TaskType.CLASSIFICATION,
        )


# @pytest.mark.parametrize(
#     ("strategy", "column_name"),
#     [
#         (SplitStrategy.GROUP, "customer_id"),
#         (SplitStrategy.TIME, "timestamp"),
#     ],
# )
def test_group_split_rejects_missing_group_column():
    X = pd.DataFrame({"feature": range(20)})
    y = pd.Series(range(20))

    spec = SplitSpec(
        strategy=SplitStrategy.GROUP,
        test_size=0.2,
        group_column="customer_id",
    )

    with pytest.raises(ValueError, match="not found in X"):
        DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)


def test_time_split_rejects_missing_time_column():
    X = pd.DataFrame({"feature": range(20)})
    y = pd.Series(range(20))

    spec = SplitSpec(
        strategy=SplitStrategy.TIME,
        test_size=0.2,
        time_column="timestamp",
    )

    with pytest.raises(ValueError, match="not found in X"):
        DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)


def test_group_split_prevents_group_leakage():
    X = pd.DataFrame({
        "feature": range(100),
        "customer_id": [f"group_{i // 5}" for i in range(100)],
    })
    y = pd.Series(range(100))

    result = DatasetSplitter().split(
        X,
        y,
        SplitSpec(
            strategy="group",
            test_size=0.2,
            group_column="customer_id",
        ),
        TaskType.REGRESSION,
    )

    train_groups = set(X.loc[result.X_train.index, "customer_id"])
    test_groups = set(X.loc[result.X_test.index, "customer_id"])

    assert train_groups.isdisjoint(test_groups)
    assert "customer_id" not in result.X_train.columns


def test_time_split_preserves_chronological_order():
    X = pd.DataFrame({
        "feature": range(100),
        "timestamp": pd.date_range("2025-01-01", periods=100, freq="h"),
    })
    y = pd.Series(range(100))

    result = DatasetSplitter().split(
        X,
        y,
        SplitSpec(
            strategy="time",
            test_size=0.2,
            validation_size=0.1,
            time_column="timestamp",
        ),
        TaskType.REGRESSION,
    )

    assert result.X_train["feature"].max() < (
        result.X_validation["feature"].min()
    )
    assert result.X_validation["feature"].max() < (
        result.X_test["feature"].min()
    )
    assert "timestamp" not in result.X_train.columns

def test_group_split_excludes_group_column():
    X = pd.DataFrame({
        "feature": range(100),
        "customer_id": [f"group_{i // 5}" for i in range(100)],
    })
    y = pd.Series(range(100))

    spec = SplitSpec(
        strategy=SplitStrategy.GROUP,
        test_size=0.2,
        group_column="customer_id",
    )

    result = DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)

    assert "customer_id" not in result.X_train.columns
    assert "customer_id" not in result.X_test.columns


def test_time_split_excludes_time_column():
    X = pd.DataFrame({
        "feature": range(100),
        "timestamp": pd.date_range(
            "2025-01-01", periods=100, freq="h"
        ),
    })
    y = pd.Series(range(100))

    spec = SplitSpec(
        strategy=SplitStrategy.TIME,
        test_size=0.2,
        time_column="timestamp",
    )

    result = DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)

    assert "timestamp" not in result.X_train.columns
    assert "timestamp" not in result.X_test.columns
    assert result.X_train["feature"].max() < result.X_test["feature"].min()


def test_group_split_prevents_group_leakage():
    X = pd.DataFrame({
        "feature": range(100),
        "customer_id": [f"group_{i // 5}" for i in range(100)],
    })
    y = pd.Series(range(100))

    spec = SplitSpec(
        strategy=SplitStrategy.GROUP,
        test_size=0.2,
        group_column="customer_id",
    )

    result = DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)

    train_groups = set(
        f"group_{i // 5}" for i in result.X_train["feature"]
    )
    test_groups = set(
        f"group_{i // 5}" for i in result.X_test["feature"]
    )

    assert train_groups.isdisjoint(test_groups)


def test_time_split_preserves_chronological_order_with_validation():
    X = pd.DataFrame({
        "feature": range(100),
        "timestamp": pd.date_range(
            "2025-01-01", periods=100, freq="h"
        ),
    })
    y = pd.Series(range(100))

    spec = SplitSpec(
        strategy=SplitStrategy.TIME,
        test_size=0.2,
        validation_size=0.1,
        time_column="timestamp",
    )

    result = DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)

    assert result.X_train["feature"].max() < result.X_validation["feature"].min()
    assert result.X_validation["feature"].max() < result.X_test["feature"].min()


def test_random_split_returns_validation_when_requested():
    X = pd.DataFrame({"feature": range(100)})
    y = pd.Series(range(100))

    spec = SplitSpec(
        strategy=SplitStrategy.RANDOM,
        test_size=0.2,
        validation_size=0.1,
    )

    result = DatasetSplitter().split(X, y, spec, TaskType.REGRESSION)

    assert result.X_validation is not None
    assert result.y_validation is not None
    assert len(result.X_train) + len(result.X_validation) + len(result.X_test) == 100
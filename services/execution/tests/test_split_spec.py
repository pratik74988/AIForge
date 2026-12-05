
import pytest
from pydantic import ValidationError

from planner.models.training_spec import SplitSpec


def test_group_split_requires_group_column():
    with pytest.raises(ValidationError, match="group_column"):
        SplitSpec(strategy="group", test_size=0.2)


def test_time_split_requires_time_column():
    with pytest.raises(ValidationError, match="time_column"):
        SplitSpec(strategy="time", test_size=0.2)


def test_group_split_accepts_group_column():
    spec = SplitSpec(
        strategy="group",
        test_size=0.2,
        group_column="customer_id",
    )
    assert spec.group_column == "customer_id"


def test_time_split_accepts_time_column():
    spec = SplitSpec(
        strategy="time",
        test_size=0.2,
        time_column="timestamp",
    )
    assert spec.time_column == "timestamp"


def test_random_split_rejects_group_column():
    with pytest.raises(ValidationError, match="only valid"):
        SplitSpec(
            strategy="random",
            test_size=0.2,
            group_column="customer_id",
        )


def test_split_sizes_must_leave_training_data():
    with pytest.raises(ValidationError, match="must be less than 1"):
        SplitSpec(
            strategy="random",
            test_size=0.6,
            validation_size=0.4,
        )

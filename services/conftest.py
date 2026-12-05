
import pytest

from planner.models.training_spec import (
    TrainingSpec,
    TaskSpec,
    TaskType,
    FeatureSpec,
    SplitSpec,
    ModelSpec,
    EvaluationSpec,
    ResourceSpec,
    ReproducibilitySpec,
    PreprocessingSpec
)

@pytest.fixture
def training_spec():
    return TrainingSpec(
        task=TaskSpec(
            type=TaskType.CLASSIFICATION,
            target="target",
        ),
        features=FeatureSpec(),
        preprocessing=PreprocessingSpec(),
        split=SplitSpec(
            strategy="random",
            test_size=0.2,
        ),
        model=ModelSpec(
            template="classification",
            algorithm="logistic_regression",
        ),
        evaluation=EvaluationSpec(
            primary_metric="accuracy",
            metrics=["accuracy"],
        ),
        resources=ResourceSpec(),
        reproducibility=ReproducibilitySpec(
            random_seed=42,
        ),
    )

from policy.compliance import check_compliance
from policy.feedback import build_compliance_feedback
from policy.tests.test_validator import make_valid_spec


def test_build_compliance_feedback_for_hard_errors():
    spec = make_valid_spec()
    spec.model.algorithm = "unsupported_algo"
    spec.evaluation.primary_metric = "invalid_metric"

    compliance = check_compliance(spec)
    feedback = build_compliance_feedback(compliance)

    assert len(feedback) >= 2
    by_rule = {item.rule_id: item for item in feedback}
    assert "UNSUPPORTED_ALGORITHM" in by_rule
    assert by_rule["UNSUPPORTED_ALGORITHM"].category == "model"
    assert by_rule["UNSUPPORTED_ALGORITHM"].severity == "error"
    assert by_rule["UNSUPPORTED_ALGORITHM"].relevant_field == "model.algorithm"
    assert "logistic_regression" in by_rule["UNSUPPORTED_ALGORITHM"].required_correction

    assert "PRIMARY_METRIC_NOT_SELECTED" in by_rule
    assert by_rule["PRIMARY_METRIC_NOT_SELECTED"].relevant_field == "evaluation.primary_metric"


def test_build_compliance_feedback_includes_warnings_when_enabled():
    spec = make_valid_spec()
    spec.resources.cpu = 12

    compliance = check_compliance(spec)
    feedback = build_compliance_feedback(compliance, include_warnings=True)

    assert len(feedback) == 1
    assert feedback[0].rule_id == "CPU_HUMAN_APPROVAL_REQUIRED"
    assert feedback[0].severity == "warning"
    assert feedback[0].relevant_field == "resources.cpu"


def _feedback_by_rule(spec):
    return {
        item.rule_id: item
        for item in build_compliance_feedback(check_compliance(spec))
    }


def test_feedback_matches_updated_policy():
    encoding_spec = make_valid_spec()
    encoding_spec.preprocessing.steps[1].parameters["method"] = "ordinal"
    encoding = _feedback_by_rule(encoding_spec)["INVALID_ENCODING_METHOD"]
    assert "one_hot" in encoding.required_correction
    assert "ordinal" not in encoding.required_correction

    scaling_spec = make_valid_spec()
    scaling_spec.preprocessing.steps[2].parameters["method"] = "banana"
    scaling = _feedback_by_rule(scaling_spec)["INVALID_SCALING_METHOD"]
    assert "none" in scaling.required_correction

    split_spec = make_valid_spec()
    split_spec.split.strategy = "train_test"
    split = _feedback_by_rule(split_spec)["UNSUPPORTED_SPLIT_STRATEGY"]
    for strategy in ("random", "stratified", "group", "time"):
        assert strategy in split.required_correction
    assert "train_test" not in split.required_correction

    task_spec = make_valid_spec()
    task_spec.task.type = "regression"
    task_spec.split.strategy = "stratified"
    split_for_task = _feedback_by_rule(task_spec)["UNSUPPORTED_SPLIT_FOR_TASK"]
    assert split_for_task.category == "split"
    assert split_for_task.relevant_field == "split.strategy"
    assert "classification" in split_for_task.required_correction

    columns_spec = make_valid_spec()
    columns_spec.preprocessing.steps[0].columns = None
    columns = _feedback_by_rule(columns_spec)["INVALID_PREPROCESSING_COLUMNS"]
    assert columns.category == "preprocessing"
    assert columns.relevant_field == "preprocessing.steps[].columns"
    assert "columns" in columns.required_correction

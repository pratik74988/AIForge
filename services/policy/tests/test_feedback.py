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

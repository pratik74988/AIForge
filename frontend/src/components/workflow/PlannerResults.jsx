import {
  ArrowRight,
  CheckCircle2,
  ChevronRight,
  LoaderCircle,
  Play,
  Sparkles,
  Workflow,
} from "lucide-react";
import { Button } from "../common/Button";
import { JsonView } from "../common/JsonView";
import { Panel } from "../common/Panel";
import { StatusBadge } from "../common/StatusBadge";

export function PlannerRequirements({
  profile,
  requirement,
  plan,
  planProgress,
  busy,
  onChangeRequirement,
  onGeneratePlan,
}) {
  return (
    <Panel
      title="02 / Planning requirements"
      icon={Sparkles}
      right={
        plan && (
          <StatusBadge
            tone={
              plan.status === "REJECTED"
                ? "error"
                : plan.status === "REQUIRES_APPROVAL"
                  ? "warn"
                  : "ok"
            }
          >
            {plan.status || "Plan generated"}
          </StatusBadge>
        )
      }
    >
      <p className="panel-description">
        Describe the objective. The Planner proposes a TrainingSpec and
        automatically runs deterministic compliance validation.
      </p>

      <label className="field-label">YOUR ML OBJECTIVE</label>
      <textarea
        className="text-input requirement-input"
        value={requirement}
        onChange={(e) => onChangeRequirement(e.target.value)}
        placeholder="Describe what you want to predict or discover..."
      />

      <Button
        fullWidth
        disabled={!profile || !requirement.trim() || (!!busy && busy !== "plan")}
        loading={busy === "plan"}
        icon={Sparkles}
        onClick={onGeneratePlan}
      >
        {busy === "plan"
          ? planProgress?.stage === "REVISING_PLAN"
            ? "Revising plan after compliance..."
            : planProgress?.stage === "VALIDATING_COMPLIANCE"
              ? "Validating compliance..."
              : "Generating plan..."
          : "Generate & validate plan"}
        {busy !== "plan" && <ArrowRight size={16} />}
      </Button>

      {!profile && <p className="hint">Analyze a dataset first to unlock planning.</p>}

      {planProgress && (
        <div
          className={`plan-progress-note ${
            planProgress.stage === "REJECTED" ? "rejected" : ""
          }`}
        >
          {busy === "plan" ? (
            <LoaderCircle className="spin" size={15} />
          ) : (
            <CheckCircle2 size={15} />
          )}
          <span>
            <strong>{planProgress.stage}</strong>
            {" · "}Attempt {planProgress.attempt_number} of {planProgress.max_attempts}
            {planProgress.message ? ` — ${planProgress.message}` : ""}
          </span>
        </div>
      )}
    </Panel>
  );
}

export function PlannerResults({
  plan,
  compliance,
  approved,
  busy,
  onToggleApproved,
  onCompile,
}) {
  const spec = plan?.proposed_spec;
  const compliancePassed = compliance?.approved === true;
  const needsHumanApproval = compliance?.requires_human_approval === true;
  const canCompile = compliancePassed && !needsHumanApproval && approved;

  return (
    <Panel
      title="03 / Proposed TrainingSpec"
      icon={Workflow}
      right={spec && <StatusBadge ok>Review required</StatusBadge>}
    >
      {!spec ? (
        <div className="empty-state compact">
          <div className="empty-icon">
            <Workflow size={22} />
          </div>
          <strong>No proposed specification</strong>
          <span>
            Generate a plan to inspect the model, preprocessing, split, and evaluation
            choices.
          </span>
        </div>
      ) : (
        <>
          <div className="spec-summary">
            <div>
              <small>TASK</small>
              <strong>{spec.task?.type || "—"}</strong>
            </div>
            <div>
              <small>MODEL TEMPLATE</small>
              <strong>{spec.model?.template || "—"}</strong>
            </div>
            <div>
              <small>ALGORITHM</small>
              <strong>{spec.model?.algorithm || "—"}</strong>
            </div>
            <div>
              <small>PRIMARY METRIC</small>
              <strong>{spec.evaluation?.primary_metric || "—"}</strong>
            </div>
          </div>

          <details className="artifact-details">
            <summary>
              Advanced Planner Details &amp; Full TrainingSpec{" "}
              <ChevronRight size={15} />
            </summary>
            {plan.recommendations?.length > 0 && (
              <div className="recommendations" style={{ padding: "0 14px 10px" }}>
                <h4>
                  <Sparkles size={15} /> Planner recommendations
                </h4>
                {plan.recommendations.map((item, i) => (
                  <div className="recommendation" key={i}>
                    <span className="recommendation-dot">{i + 1}</span>
                    <div>
                      <strong>
                        {item.title ||
                          item.name ||
                          item.category ||
                          `Recommendation ${i + 1}`}
                      </strong>
                      <p>
                        {item.description ||
                          item.rationale ||
                          item.reason ||
                          item.reasoning ||
                          JSON.stringify(item)}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            )}
            <JsonView value={spec} />
          </details>

          <div className="approval-row">
            <label className="approval-check">
              <input
                type="checkbox"
                checked={approved}
                onChange={(e) => onToggleApproved(e.target.checked)}
              />
              <span>
                I have reviewed and explicitly approve this proposed specification.
              </span>
            </label>
            <Button
              disabled={!canCompile || (!!busy && busy !== "compile")}
              loading={busy === "compile"}
              icon={Play}
              onClick={onCompile}
            >
              {busy === "compile" ? "Compiling..." : "Compile pipeline"}
            </Button>
          </div>

          {!compliance && (
            <p className="hint">Generate a plan to run automatic compliance validation.</p>
          )}
          {compliance && !compliancePassed && (
            <p className="hint">
              Compilation is blocked because hard compliance violations remain after{" "}
              {plan?.attempts_used || 1} attempt(s).
            </p>
          )}
          {needsHumanApproval && (
            <p className="hint">
              Additional policy approval is required. The compile action remains blocked.
            </p>
          )}
        </>
      )}
    </Panel>
  );
}

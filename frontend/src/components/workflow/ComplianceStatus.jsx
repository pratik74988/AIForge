import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  LoaderCircle,
  ShieldCheck,
} from "lucide-react";
import { JsonView } from "../common/JsonView";
import { Panel } from "../common/Panel";
import { StatusBadge } from "../common/StatusBadge";

export function ComplianceStatus({ plan, compliance, planProgress, busy }) {
  const compliancePassed = compliance?.approved === true;
  const needsHumanApproval = compliance?.requires_human_approval === true;

  return (
    <Panel
      title="Compliance & governance"
      icon={ShieldCheck}
      right={
        compliance ? (
          <StatusBadge
            tone={
              compliancePassed && !needsHumanApproval
                ? "ok"
                : plan?.status === "REJECTED"
                  ? "error"
                  : "warn"
            }
          >
            {plan?.status ||
              (compliancePassed
                ? needsHumanApproval
                  ? "REQUIRES_APPROVAL"
                  : "COMPLIANT"
                : "REJECTED")}
          </StatusBadge>
        ) : planProgress ? (
          <StatusBadge ok>{planProgress.stage}</StatusBadge>
        ) : null
      }
    >
      {!compliance ? (
        <div className="empty-state compact">
          <div className="empty-icon">
            {busy === "plan" ? (
              <LoaderCircle className="spin" size={22} />
            ) : (
              <ShieldCheck size={22} />
            )}
          </div>
          <strong>
            {busy === "plan"
              ? planProgress?.stage || "Running planning & compliance"
              : "Automatic compliance validation"}
          </strong>
          <span>
            {busy === "plan"
              ? planProgress?.message ||
                "Compliance executes automatically once a TrainingSpec is proposed."
              : "Compliance automatically validates every TrainingSpec and triggers at most one structured revision on failure."}
          </span>
        </div>
      ) : (
        <>
          <div
            className={`compliance-banner ${
              compliancePassed && !needsHumanApproval ? "pass" : "fail"
            }`}
          >
            {compliancePassed && !needsHumanApproval ? (
              <CheckCircle2 size={18} />
            ) : (
              <AlertTriangle size={18} />
            )}
            <div>
              <strong>
                {plan?.status === "COMPLIANT" ||
                (compliancePassed && !needsHumanApproval)
                  ? "Policy checks passed"
                  : plan?.status === "REQUIRES_APPROVAL" || needsHumanApproval
                    ? "Additional human approval required"
                    : "Plan rejected by compliance"}
              </strong>
              <span>
                {(compliance.errors || []).length} error(s) ·{" "}
                {(compliance.warnings || []).length} warning(s)
                {plan?.attempts_used ? ` · ${plan.attempts_used} attempt(s)` : ""}
              </span>
            </div>
          </div>

          {(compliance.errors || []).map((item, i) => (
            <div className="violation" key={`err-${i}`}>
              <AlertTriangle size={14} />
              <span>
                <strong>{item.code}:</strong>{" "}
                {item.message || item.description || JSON.stringify(item)}
              </span>
            </div>
          ))}

          {(compliance.warnings || []).map((item, i) => (
            <div className="violation warning" key={`warn-${i}`}>
              <AlertTriangle size={14} />
              <span>
                <strong>{item.code} (Warning):</strong>{" "}
                {item.message || item.description || JSON.stringify(item)}
              </span>
            </div>
          ))}

          {needsHumanApproval && (
            <p className="hint">
              Compliance policy requires additional human approval before compilation.
            </p>
          )}

          {plan?.attempts?.length > 0 && (
            <details className="artifact-details">
              <summary>
                Compliance details &amp; attempt history ({plan.attempts.length}/
                {plan.max_attempts || 2}) <ChevronRight size={15} />
              </summary>
              <JsonView value={plan.attempts} />
            </details>
          )}
        </>
      )}
    </Panel>
  );
}

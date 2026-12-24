import { Check } from "lucide-react";

export function WorkflowStrip({ steps, activeStep }) {
  return (
    <div className="workflow-strip">
      {steps.map((step, i) => {
        const Icon = step.icon;
        return (
          <div className="workflow-step" key={step.label}>
            <div
              className={`workflow-icon ${step.done ? "done" : ""} ${
                activeStep === i + 1 ? "current" : ""
              }`}
            >
              {step.done ? <Check size={17} /> : <Icon size={17} />}
            </div>
            <div className="workflow-step-text">
              <small>STEP 0{i + 1}</small>
              <strong>{step.label}</strong>
            </div>
            {i < steps.length - 1 && (
              <div className={`workflow-line ${step.done ? "line-done" : ""}`} />
            )}
          </div>
        );
      })}
    </div>
  );
}

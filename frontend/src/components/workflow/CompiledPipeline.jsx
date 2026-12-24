import { CheckCircle2, ChevronRight } from "lucide-react";
import { JsonView } from "../common/JsonView";
import { Panel } from "../common/Panel";
import { StatusBadge } from "../common/StatusBadge";

export function CompiledPipeline({ compiled }) {
  if (!compiled) return null;

  return (
    <Panel
      title="04 / Compiled pipeline"
      icon={CheckCircle2}
      right={<StatusBadge ok>Compiled</StatusBadge>}
    >
      <div className="compiled-banner">
        <CheckCircle2 size={21} />
        <div>
          <strong>Pipeline compiled successfully</strong>
          <span>
            {compiled.template} / {compiled.algorithm} · Primary metric:{" "}
            {compiled.primary_metric}
          </span>
        </div>
      </div>

      <details className="artifact-details">
        <summary>
          Pipeline Configuration <ChevronRight size={15} />
        </summary>
        <JsonView value={compiled} />
      </details>
    </Panel>
  );
}

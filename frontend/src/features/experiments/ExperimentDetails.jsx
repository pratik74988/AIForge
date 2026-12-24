import { ChevronRight, Download } from "lucide-react";
import { downloadExperimentArtifact } from "../../services/experimentService";
import { formatDate } from "../../utils/format";
import { Button } from "../../components/common/Button";
import { JsonView } from "../../components/common/JsonView";
import { StatusBadge } from "../../components/common/StatusBadge";

export function ExperimentDetails({ selectedRun }) {
  if (!selectedRun) return null;

  return (
    <div className="run-details">
      <div className="run-details-heading">
        <div>
          <span className="field-label">SELECTED EXPERIMENT RUN</span>
          <h3>{selectedRun.run_name || "Training run"}</h3>
          <span className="run-id">{selectedRun.run_id}</span>
        </div>
        <StatusBadge ok={selectedRun.status === "FINISHED"}>
          {selectedRun.status || "UNKNOWN"}
        </StatusBadge>
      </div>

      <div className="spec-summary">
        <div>
          <small>STARTED</small>
          <strong>{formatDate(selectedRun.started_at)}</strong>
        </div>
        <div>
          <small>FINISHED</small>
          <strong>{formatDate(selectedRun.finished_at)}</strong>
        </div>
        <div>
          <small>METRICS</small>
          <strong>{Object.keys(selectedRun.metrics || {}).length}</strong>
        </div>
        <div>
          <small>ARTIFACTS</small>
          <strong>{selectedRun.artifacts?.length || 0}</strong>
        </div>
      </div>

      <h4>Evaluation metrics</h4>
      {Object.keys(selectedRun.metrics || {}).length ? (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(selectedRun.metrics).map(([name, value]) => (
                <tr key={name}>
                  <td>{name}</td>
                  <td>
                    {typeof value === "number" ? value.toFixed(5) : String(value)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="hint">No evaluation metrics recorded.</p>
      )}

      <details className="artifact-details">
        <summary>
          View Model Artifacts ({selectedRun.artifacts?.length || 0}){" "}
          <ChevronRight size={15} />
        </summary>
        <div style={{ padding: "12px" }}>
          {selectedRun.artifacts?.length ? (
            <div className="artifact-list">
              {selectedRun.artifacts.map((artifact, index) => (
                <div
                  className="artifact-download-row"
                  key={`${artifact.name}-${index}`}
                >
                  <div>
                    <strong>{artifact.name}</strong>
                    <span>
                      {artifact.artifact_type || "Artifact"}
                      {artifact.format ? ` · ${artifact.format}` : ""}
                    </span>
                  </div>
                  <Button
                    variant="secondary"
                    icon={Download}
                    onClick={() =>
                      downloadExperimentArtifact(selectedRun.run_id, artifact.name)
                    }
                  >
                    Download
                  </Button>
                </div>
              ))}
            </div>
          ) : (
            <p className="hint">No artifacts recorded for this run.</p>
          )}
        </div>
      </details>

      <details className="artifact-details">
        <summary>
          Experiment Parameters &amp; Run Metadata <ChevronRight size={15} />
        </summary>
        <JsonView
          value={{
            experiment_id: selectedRun.experiment_id,
            run_id: selectedRun.run_id,
            run_name: selectedRun.run_name,
            status: selectedRun.status,
          }}
        />
      </details>
    </div>
  );
}

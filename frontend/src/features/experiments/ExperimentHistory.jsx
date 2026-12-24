import { FileText, FlaskConical, RefreshCw } from "lucide-react";
import { formatDate } from "../../utils/format";
import { Button } from "../../components/common/Button";
import { Panel } from "../../components/common/Panel";
import { StatusBadge } from "../../components/common/StatusBadge";
import { ExperimentDetails } from "./ExperimentDetails";

export function ExperimentHistory({
  experimentName,
  runs,
  selectedRun,
  busy,
  onRefresh,
  onOpenRun,
}) {
  return (
    <Panel
      title="Experiment history"
      icon={FlaskConical}
      right={
        <Button
          variant="secondary"
          disabled={!!busy}
          onClick={onRefresh}
          icon={RefreshCw}
        >
          Refresh
        </Button>
      }
    >
      <p className="panel-description">
        Browse tracked training runs, inspect evaluation metrics, and retrieve
        persisted model artifacts.
      </p>

      <div className="experiment-toolbar">
        <div>
          <span className="field-label">EXPERIMENT</span>
          <strong>{experimentName}</strong>
        </div>
        <div>
          <span className="field-label">TOTAL RUNS</span>
          <strong>{runs.length}</strong>
        </div>
      </div>

      {runs.length === 0 ? (
        <div className="empty-state compact">
          <div className="empty-icon">
            <FlaskConical size={22} />
          </div>
          <strong>No runs found</strong>
          <span>
            Train a model to create your first experiment, or refresh to retrieve
            existing runs.
          </span>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>RUN</th>
                <th>STATUS</th>
                <th>STARTED</th>
                <th>METRICS</th>
                <th>ACTION</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((runItem) => {
                const id = runItem.run_id;
                const metrics = runItem.metrics || {};
                const isFinished = runItem.status === "FINISHED";

                return (
                  <tr key={id}>
                    <td>
                      <strong>
                        {runItem.run_name || id?.slice(0, 8) || "Unnamed"}
                      </strong>
                      <div className="run-id">{id}</div>
                    </td>
                    <td>
                      <StatusBadge ok={isFinished}>
                        {runItem.status || "UNKNOWN"}
                      </StatusBadge>
                    </td>
                    <td>{formatDate(runItem.started_at)}</td>
                    <td>{Object.keys(metrics).length} recorded</td>
                    <td>
                      <Button
                        variant="secondary"
                        disabled={!!busy}
                        icon={FileText}
                        onClick={() => onOpenRun(id)}
                      >
                        Inspect
                      </Button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <ExperimentDetails selectedRun={selectedRun} />
    </Panel>
  );
}

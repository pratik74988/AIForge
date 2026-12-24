import { Layers, RefreshCw } from "lucide-react";
import { formatDate } from "../../utils/format";
import { Button } from "../../components/common/Button";
import { Panel } from "../../components/common/Panel";

export function ModelList({ models, busy, onRefresh }) {
  return (
    <Panel
      title="Registered models"
      icon={Layers}
      right={
        <Button
          variant="secondary"
          disabled={!!busy}
          loading={busy === "refresh-models"}
          icon={RefreshCw}
          onClick={onRefresh}
        >
          Refresh
        </Button>
      }
    >
      <p className="panel-description">
        Models registered in the MLflow Model Registry across experiments.
      </p>

      {models.length === 0 ? (
        <div className="empty-state compact">
          <div className="empty-icon">
            <Layers size={22} />
          </div>
          <strong>No registered models yet</strong>
          <span>
            Train and deploy a model to register it in the MLflow Model Registry.
          </span>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>MODEL NAME</th>
                <th>LATEST VERSIONS</th>
                <th>DESCRIPTION</th>
                <th>UPDATED</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.name}>
                  <td>
                    <strong>{model.name}</strong>
                  </td>
                  <td>
                    {(model.latest_versions || [])
                      .map((v) => `v${v}`)
                      .join(", ") || "—"}
                  </td>
                  <td>{model.description || "—"}</td>
                  <td>{formatDate(model.last_updated_timestamp)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}

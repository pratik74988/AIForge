import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  CloudUpload,
  FlaskConical,
  Gauge,
  Layers,
  Play,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { formatDate } from "../../utils/format";
import { Button } from "../../components/common/Button";
import { Panel } from "../../components/common/Panel";
import { StatusBadge } from "../../components/common/StatusBadge";
import { MonitoringDashboard } from "../monitoring/MonitoringDashboard";

const TABS = [
  { id: "overview", label: "Overview", icon: Gauge },
  { id: "experiments", label: "Experiments", icon: FlaskConical },
  { id: "models", label: "Models", icon: Layers },
  { id: "deployments", label: "Deployments", icon: CloudUpload },
  { id: "monitoring", label: "Monitoring", icon: Activity },
];

export function ProjectDashboard({
  project,
  dashboard,
  busy,
  onRefreshDashboard,
  onStartPipeline,
  onDeleteDeployment,
  onInspectRun,
}) {
  const [tab, setTab] = useState("overview");
  const [selectedDeployment, setSelectedDeployment] = useState(null);
  const overview = dashboard?.overview || {
    training_runs: project?.training_runs_count || 0,
    registered_models: project?.registered_models_count || 0,
    active_deployments: project?.active_deployments_count || 0,
    failed_deployments: project?.failed_deployments_count || 0,
  };
  const runs = dashboard?.training_runs || [];
  const models = dashboard?.registered_models || [];
  const deployments = dashboard?.deployments || [];

  return (
    <div>
      <div className="project-tabs">
        {TABS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${tab === item.id ? "selected" : ""}`}
              onClick={() => setTab(item.id)}
            >
              <Icon size={15} /> {item.label}
            </button>
          );
        })}
        <div style={{ marginLeft: "auto" }}>
          <Button
            variant="secondary"
            icon={RefreshCw}
            loading={busy === "refresh-dashboard"}
            onClick={onRefreshDashboard}
          >
            Refresh
          </Button>
        </div>
      </div>

      {tab === "overview" && (
        <>
          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-icon purple">
                <FlaskConical size={18} />
              </div>
              <div>
                <span>TRAINING RUNS</span>
                <strong>{overview.training_runs}</strong>
                <small>Linked to MLflow</small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon blue">
                <Layers size={18} />
              </div>
              <div>
                <span>REGISTERED MODELS</span>
                <strong>{overview.registered_models}</strong>
                <small>MLflow Model Registry</small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon green">
                <CloudUpload size={18} />
              </div>
              <div>
                <span>ACTIVE DEPLOYMENTS</span>
                <strong>{overview.active_deployments}</strong>
                <small>Pending / Staging / Deploying / Ready</small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon orange">
                <AlertTriangle size={18} />
              </div>
              <div>
                <span>FAILED DEPLOYMENTS</span>
                <strong>{overview.failed_deployments}</strong>
                <small>Require attention or retry</small>
              </div>
            </div>
          </div>

          <Panel title={project?.name || "Project overview"} icon={Gauge}>
            <p className="panel-description">
              {project?.description ||
                "Run the end-to-end AIForge pipeline to train, register, and deploy models in this project."}
            </p>
            <Button icon={Play} onClick={onStartPipeline}>
              Build / Train Pipeline in This Project
            </Button>
          </Panel>
        </>
      )}

      {tab === "experiments" && (
        <Panel title="Project training runs" icon={FlaskConical}>
          {runs.length === 0 ? (
            <div className="empty-state compact">
              <strong>No training runs yet</strong>
              <span>Train a model inside this project to link MLflow runs here.</span>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>MLFLOW RUN ID</th>
                    <th>EXPERIMENT ID</th>
                    <th>STATUS</th>
                    <th>CREATED</th>
                    <th>ACTION</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((run) => (
                    <tr key={run.id}>
                      <td>
                        <strong>{run.mlflow_run_id}</strong>
                      </td>
                      <td>{run.experiment_id}</td>
                      <td>
                        <StatusBadge ok={run.status === "FINISHED"}>
                          {run.status}
                        </StatusBadge>
                      </td>
                      <td>{formatDate(run.created_at)}</td>
                      <td>
                        <Button
                          variant="secondary"
                          onClick={() => onInspectRun(run.mlflow_run_id)}
                        >
                          Inspect
                        </Button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {tab === "models" && (
        <Panel title="Project registered models" icon={Layers}>
          {models.length === 0 ? (
            <div className="empty-state compact">
              <strong>No registered models yet</strong>
              <span>Register a completed training run to track its versions here.</span>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>MODEL NAME</th>
                    <th>VERSIONS</th>
                    <th>SOURCE RUN</th>
                    <th>CREATED</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((model) => (
                    <tr key={model.id}>
                      <td>
                        <strong>{model.mlflow_model_name}</strong>
                      </td>
                      <td>
                        {model.versions.map((v) => `v${v.version}`).join(", ") || "—"}
                      </td>
                      <td>{model.versions[0]?.source_run_id || "—"}</td>
                      <td>{formatDate(model.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {tab === "deployments" && (
        <Panel title="Project deployments" icon={CloudUpload}>
          {deployments.length === 0 ? (
            <div className="empty-state compact">
              <strong>No deployments yet</strong>
              <span>Deploy a registered model version from this project to see status and endpoints.</span>
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>DEPLOYMENT</th>
                    <th>MODEL / VERSION</th>
                    <th>STATUS</th>
                    <th>ENDPOINT / FAILURE</th>
                    <th>ACTION</th>
                  </tr>
                </thead>
                <tbody>
                  {deployments.map((dep) => (
                    <tr key={dep.id}>
                      <td>
                        <strong>{dep.kserve_deployment_name}</strong>
                        <div className="run-id">{dep.namespace}</div>
                      </td>
                      <td>
                        {dep.model_name || "—"} v{dep.model_version}
                      </td>
                      <td>
                        <StatusBadge
                          tone={
                            dep.status === "READY"
                              ? "ok"
                              : dep.status === "FAILED"
                                ? "error"
                                : "warn"
                          }
                        >
                          {dep.status}
                        </StatusBadge>
                      </td>
                      <td>
                        {dep.status === "READY" && dep.endpoint ? (
                          <Button
                            variant="secondary"
                            icon={Check}
                            onClick={() => navigator.clipboard.writeText(dep.endpoint)}
                          >
                            Copy endpoint
                          </Button>
                        ) : (
                          dep.failure_reason || "—"
                        )}
                      </td>
                      <td>
                        <div className="deployment-choice-actions">
                          <Button
                            variant="secondary"
                            icon={Activity}
                            onClick={() => {
                              setSelectedDeployment(dep);
                              setTab("monitoring");
                            }}
                          >
                            Monitoring
                          </Button>
                          <Button
                            variant="secondary"
                            icon={Trash2}
                            disabled={!!busy}
                            onClick={() =>
                              onDeleteDeployment(dep.kserve_deployment_name, dep.namespace)
                            }
                          >
                            Delete
                          </Button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {tab === "monitoring" && (
        <MonitoringDashboard
          project={project}
          deployment={selectedDeployment || deployments[0] || null}
          deployments={deployments}
          onBack={() => setTab("deployments")}
        />
      )}
    </div>
  );
}

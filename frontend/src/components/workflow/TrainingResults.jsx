import { CheckCircle2, ChevronRight, History, Play } from "lucide-react";
import { formatMetricValue } from "../../utils/format";
import { DeploymentStatus } from "../../features/deployments/DeploymentStatus";
import { Button } from "../common/Button";
import { JsonView } from "../common/JsonView";
import { Panel } from "../common/Panel";
import { StatusBadge } from "../common/StatusBadge";

export function TrainingResults({
  compiled,
  file,
  approved,
  experimentName,
  trainingResult,
  busy,
  modelDisposition,
  activeDeployment,
  isPollingDeployment,
  deploymentPollError,
  onChangeExperimentName,
  onTrain,
  onDeploy,
  onKeepSaved,
  onCheckDeployment,
  onCopyEndpoint,
  onViewExperiments,
}) {
  if (!compiled) return null;

  const metricsEntries = Object.entries(trainingResult?.metrics || {});

  return (
    <Panel
      title="05 / Model training & execution"
      icon={Play}
      right={trainingResult && <StatusBadge ok>Completed</StatusBadge>}
    >
      <p className="panel-description">
        Execute the compiled pipeline on your dataset and persist the experiment
        results using MLflow.
      </p>

      {!trainingResult ? (
        <>
          <div className="field-label">EXPERIMENT NAME</div>
          <input
            className="text-input"
            value={experimentName}
            onChange={(e) => onChangeExperimentName(e.target.value)}
            placeholder="aiforge"
          />

          <Button
            fullWidth
            disabled={!file || !approved || (!!busy && busy !== "train")}
            loading={busy === "train"}
            icon={Play}
            onClick={onTrain}
          >
            {busy === "train" ? "Training model..." : "Start model training"}
          </Button>

          {!file && (
            <p className="hint">
              Upload and analyze your CSV before starting training.
            </p>
          )}
        </>
      ) : (
        <>
          <div className="compiled-banner">
            <CheckCircle2 size={21} />
            <div>
              <strong>Training completed successfully</strong>
              <span>Experiment run saved to MLflow.</span>
            </div>
          </div>

          <div className="spec-summary">
            <div>
              <small>EXECUTION TIME</small>
              <strong>
                {Number(trainingResult.execution_time_seconds).toFixed(2)} s
              </strong>
            </div>
            <div>
              <small>RUN STATUS</small>
              <strong>{trainingResult.tracking?.status || "FINISHED"}</strong>
            </div>
            <div>
              <small>METRICS</small>
              <strong>{metricsEntries.length}</strong>
            </div>
            <div>
              <small>ARTIFACTS</small>
              <strong>{trainingResult.tracking?.artifacts?.length || 0}</strong>
            </div>
          </div>

          <h4>Evaluation metrics</h4>
          {metricsEntries.length > 0 ? (
            <div className="metrics-grid">
              {metricsEntries.map(([name, value]) => (
                <div className="metric-chip" key={name}>
                  <small>{name}</small>
                  <strong>{formatMetricValue(value)}</strong>
                </div>
              ))}
            </div>
          ) : (
            <p className="hint">No evaluation metrics recorded.</p>
          )}

          <details className="artifact-details">
            <summary>
              Inspect Raw Training Metrics &amp; Tracking Metadata{" "}
              <ChevronRight size={15} />
            </summary>
            <JsonView value={trainingResult} />
          </details>

          <DeploymentStatus
            modelDisposition={modelDisposition}
            activeDeployment={activeDeployment}
            isPollingDeployment={isPollingDeployment}
            deploymentPollError={deploymentPollError}
            busy={busy}
            onDeploy={onDeploy}
            onKeepSaved={onKeepSaved}
            onCheckDeployment={onCheckDeployment}
            onCopyEndpoint={onCopyEndpoint}
          />

          <p className="hint">Run ID: {trainingResult.tracking?.run_id}</p>

          <Button
            variant="secondary"
            fullWidth
            icon={History}
            onClick={onViewExperiments}
          >
            View experiment history
          </Button>
        </>
      )}
    </Panel>
  );
}

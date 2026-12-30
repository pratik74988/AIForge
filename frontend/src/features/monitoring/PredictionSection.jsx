import { Activity, Database } from "lucide-react";
import { Panel } from "../../components/common/Panel";
import { StatusBadge } from "../../components/common/StatusBadge";
import { formatDate } from "../../utils/format";
import { MonitorError } from "./MonitoringMessages";
import { formatCount, formatPercent, latestReportCount } from "./monitoringUtils";

export function PredictionSection({ config, reports, errors }) {
  const latest = reports[0] || null;
  const captured = latestReportCount(latest, "current_rows");
  const groundTruth = latestReportCount(latest, "ground_truth_rows");
  const referenceRows = latestReportCount(latest, "reference_rows");
  const excludedCount = config?.excluded_columns?.length ?? 0;

  return (
    <>
      <MonitorError message={errors.config} />
      <MonitorError message={errors.reports} />

      <Panel title="Prediction capture status" icon={Activity}>
        {!config ? (
          <div className="empty-state compact">
            <strong>Capture status unavailable</strong>
            <span>
              {errors.config ||
                "Monitoring configuration could not be loaded for this deployment."}
            </span>
          </div>
        ) : (
          <>
            <div className="dataset-summary">
              <div>
                <small>PREDICTION CAPTURE</small>
                <strong>
                  <StatusBadge tone={config.capture_enabled ? "ok" : "warn"}>
                    {config.capture_enabled ? "ENABLED" : "DISABLED"}
                  </StatusBadge>
                </strong>
              </div>
              <div>
                <small>FEATURE CAPTURE</small>
                <strong>
                  <StatusBadge tone={config.capture_features ? "ok" : "warn"}>
                    {config.capture_features ? "ENABLED" : "DISABLED"}
                  </StatusBadge>
                </strong>
              </div>
              <div>
                <small>SAMPLING RATE</small>
                <strong>{formatPercent(config.capture_sampling_rate)}</strong>
              </div>
            </div>
            <p className="hint">
              Monitoring is {config.enabled ? "enabled" : "disabled"}.{" "}
              {excludedCount} excluded column(s) configured. Raw feature payloads
              {config.capture_features
                ? " are captured with excluded columns removed."
                : " are not stored."}
            </p>
          </>
        )}
      </Panel>

      <Panel title="Captured predictions & ground truth" icon={Database}>
        {!latest ? (
          <div className="empty-state compact">
            <div className="empty-icon">
              <Database size={22} />
            </div>
            <strong>Capture counts unavailable</strong>
            <span>
              Counts come from the latest drift evaluation. No evaluation has
              run yet, so this is not a zero-activity reading.
            </span>
          </div>
        ) : (
          <>
            <div className="dataset-summary">
              <div>
                <small>CAPTURED PREDICTIONS</small>
                <strong>{formatCount(captured)}</strong>
              </div>
              <div>
                <small>GROUND TRUTH ROWS</small>
                <strong>{formatCount(groundTruth)}</strong>
              </div>
              <div>
                <small>REFERENCE ROWS</small>
                <strong>{formatCount(referenceRows)}</strong>
              </div>
            </div>
            <p className="hint">
              Reported from the evaluation dated{" "}
              {formatDate(latest.completed_at || latest.created_at)}.{" "}
              {captured === 0
                ? "Zero predictions were captured in that evaluation window."
                : captured === null
                  ? "Captured prediction count was not recorded for that evaluation."
                  : "Captured predictions are used for drift evaluation."}{" "}
              {groundTruth === 0
                ? "No ground-truth labels have been recorded yet."
                : groundTruth === null
                  ? "Ground-truth count was not recorded for that evaluation."
                  : `${groundTruth.toLocaleString()} labeled prediction(s) available.`}{" "}
              Ground truth is attached to captured predictions through the
              ingestion API.
            </p>
          </>
        )}
      </Panel>
    </>
  );
}

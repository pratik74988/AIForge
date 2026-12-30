import { useState } from "react";
import { AlertTriangle, Download, Play } from "lucide-react";
import { Button } from "../../components/common/Button";
import { Panel } from "../../components/common/Panel";
import { StatusBadge } from "../../components/common/StatusBadge";
import {
  downloadReportArtifact,
  triggerEvaluation,
} from "../../services/monitoringService";
import { formatDate } from "../../utils/format";
import { MonitorError, MonitorNotice } from "./MonitoringMessages";
import {
  downloadTextAsFile,
  formatPercent,
  reportDriftInfo,
  reportFilename,
} from "./monitoringUtils";

function DriftedColumns({ report }) {
  const columns = (report?.summary_json?.drifted_columns || []).filter(
    (entry) => entry?.drift_detected === true
  );
  const summary = report?.summary_json || {};

  if (summary.inconclusive) {
    const reason = summary.status_reason || summary.error || "Insufficient data";
    return (
      <p className="hint">
        Evaluation inconclusive: {reason}
        {summary.minimum_rows_required
          ? ` (at least ${summary.minimum_rows_required} rows required).`
          : "."}
      </p>
    );
  }
  if (report?.status === "FAILED") {
    return <p className="hint">{report.error_message || "Evaluation failed."}</p>;
  }
  if (columns.length === 0) {
    return <p className="hint">No drifted columns in the latest evaluation.</p>;
  }
  return (
    <div className="column-pills">
      {columns.map((entry) => (
        <span className="column-pill" key={entry.column}>
          {entry.column}
          {typeof entry.drift_score === "number"
            ? ` · ${entry.drift_score.toFixed(3)}`
            : ""}
        </span>
      ))}
    </div>
  );
}

export function DriftSection({
  deploymentId,
  summary,
  reports,
  referenceDatasets,
  errors,
  onRefresh,
}) {
  const [selectedReferenceId, setSelectedReferenceId] = useState("");
  const [busy, setBusy] = useState("");
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");

  const latest = reports[0] || null;
  const referenceById = new Map(referenceDatasets.map((item) => [item.id, item]));
  const effectiveReferenceId =
    selectedReferenceId || latest?.reference_dataset_id || referenceDatasets[0]?.id || "";

  async function handleEvaluate() {
    if (!effectiveReferenceId) return;
    setBusy("evaluate");
    setActionError("");
    setNotice("");
    try {
      const result = await triggerEvaluation(deploymentId, effectiveReferenceId);
      const info = reportDriftInfo(result);
      setNotice(`Drift evaluation completed: ${info.label.toLowerCase()}.`);
      await onRefresh();
    } catch (err) {
      setActionError(err.message || "Drift evaluation failed.");
    } finally {
      setBusy("");
    }
  }

  async function handleDownload(report, format) {
    setBusy(`download-${report.id}-${format}`);
    setActionError("");
    try {
      const content = await downloadReportArtifact(report.id, format);
      const body = format === "json" ? JSON.stringify(content, null, 2) : content;
      downloadTextAsFile(
        body,
        reportFilename(report.id, format),
        format === "json" ? "application/json" : "text/html"
      );
    } catch (err) {
      setActionError(err.message || `Failed to download ${format} report.`);
    } finally {
      setBusy("");
    }
  }

  return (
    <>
      <MonitorError message={errors.reports} />
      <MonitorError message={actionError} />
      <MonitorNotice message={notice} />

      <Panel title="Latest drift evaluation" icon={AlertTriangle}>
        {!latest ? (
          <div className="empty-state compact">
            <div className="empty-icon">
              <AlertTriangle size={22} />
            </div>
            <strong>No drift evaluations yet</strong>
            <span>
              Register a reference dataset and run an evaluation to see drift
              share and drifted columns.
            </span>
          </div>
        ) : (
          <>
            <div className="dataset-summary">
              <div>
                <small>DRIFT STATE</small>
                <strong>{reportDriftInfo(latest).label}</strong>
              </div>
              <div>
                <small>DRIFT SHARE</small>
                <strong>
                  {latest.status === "COMPLETED" &&
                  !latest.summary_json?.inconclusive &&
                  latest.drift_share !== null &&
                  latest.drift_share !== undefined
                    ? formatPercent(latest.drift_share)
                    : "Inconclusive"}
                </strong>
              </div>
              <div>
                <small>EVALUATED</small>
                <strong>
                  {formatDate(latest.completed_at || latest.created_at)}
                </strong>
              </div>
            </div>

            <p className="field-label">REFERENCE DATASET</p>
            {(() => {
              const ref = referenceById.get(latest.reference_dataset_id);
              return ref ? (
                <p className="panel-description" style={{ marginBottom: 8 }}>
                  <strong>{ref.name}</strong> v{ref.version} ·{" "}
                  {ref.row_count.toLocaleString()} rows · {ref.source_type}
                </p>
              ) : (
                <p className="hint" style={{ marginTop: 0 }}>
                  {latest.reference_dataset_id
                    ? `Reference dataset ${latest.reference_dataset_id} (details unavailable)`
                    : "Reference dataset details unavailable"}
                </p>
              );
            })()}

            <p className="field-label">DRIFTED COLUMNS</p>
            <DriftedColumns report={latest} />

            <div className="deployment-choice-actions" style={{ marginTop: 16 }}>
              {latest.html_artifact_uri && (
                <Button
                  variant="secondary"
                  icon={Download}
                  loading={busy === `download-${latest.id}-html`}
                  onClick={() => handleDownload(latest, "html")}
                >
                  Download HTML report
                </Button>
              )}
              {latest.json_artifact_uri && (
                <Button
                  variant="secondary"
                  icon={Download}
                  loading={busy === `download-${latest.id}-json`}
                  onClick={() => handleDownload(latest, "json")}
                >
                  Download JSON report
                </Button>
              )}
              {!latest.html_artifact_uri && !latest.json_artifact_uri && (
                <span className="hint" style={{ marginTop: 0 }}>
                  No report artifacts available for this evaluation.
                </span>
              )}
            </div>
          </>
        )}

        <p className="field-label">RUN DRIFT EVALUATION</p>
        <div className="monitoring-inline-form">
          <label>
            <span className="field-label" style={{ margin: "0 0 6px" }}>
              REFERENCE DATASET
            </span>
            <select
              className="monitoring-select"
              value={effectiveReferenceId}
              onChange={(event) => setSelectedReferenceId(event.target.value)}
              disabled={referenceDatasets.length === 0}
            >
              {referenceDatasets.length === 0 && (
                <option value="">No reference datasets registered</option>
              )}
              {referenceDatasets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} v{item.version} ({item.row_count} rows)
                </option>
              ))}
            </select>
          </label>
          <Button
            icon={Play}
            loading={busy === "evaluate"}
            disabled={!effectiveReferenceId}
            onClick={handleEvaluate}
          >
            Run evaluation
          </Button>
        </div>
        {errors.reference && (
          <MonitorError message="Reference datasets unavailable for evaluation." />
        )}
      </Panel>

      <Panel title="Evaluation history" icon={Download}>
        {reports.length === 0 ? (
          <div className="empty-state compact">
            <strong>No evaluation history</strong>
            <span>Completed, inconclusive, and failed evaluations appear here.</span>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>CREATED</th>
                  <th>STATUS</th>
                  <th>DRIFT</th>
                  <th>DRIFT SHARE</th>
                  <th>ROWS (REF / CURRENT)</th>
                  <th>REPORTS</th>
                </tr>
              </thead>
              <tbody>
                {reports.map((report) => {
                  const info = reportDriftInfo(report);
                  return (
                    <tr key={report.id}>
                      <td>{formatDate(report.created_at)}</td>
                      <td>
                        <StatusBadge
                          tone={
                            report.status === "COMPLETED"
                              ? "ok"
                              : report.status === "FAILED"
                                ? "error"
                                : "warn"
                          }
                        >
                          {report.status}
                        </StatusBadge>
                      </td>
                      <td>
                        <StatusBadge tone={info.tone}>{info.label}</StatusBadge>
                      </td>
                      <td>
                        {report.drift_share === null ||
                        report.drift_share === undefined
                          ? "—"
                          : formatPercent(report.drift_share)}
                      </td>
                      <td>
                        {report.reference_rows ?? "—"} /{" "}
                        {report.current_rows ?? "—"}
                      </td>
                      <td>
                        <div className="deployment-choice-actions">
                          {report.html_artifact_uri && (
                            <Button
                              variant="secondary"
                              loading={
                                busy === `download-${report.id}-html`
                              }
                              onClick={() => handleDownload(report, "html")}
                            >
                              HTML
                            </Button>
                          )}
                          {report.json_artifact_uri && (
                            <Button
                              variant="secondary"
                              loading={
                                busy === `download-${report.id}-json`
                              }
                              onClick={() => handleDownload(report, "json")}
                            >
                              JSON
                            </Button>
                          )}
                          {!report.html_artifact_uri &&
                            !report.json_artifact_uri &&
                            "—"}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        {summary?.latest_report_id && reports.length > 0 && (
          <p className="table-footer">
            Showing {reports.length} evaluation(s) for this deployment.
          </p>
        )}
      </Panel>
    </>
  );
}

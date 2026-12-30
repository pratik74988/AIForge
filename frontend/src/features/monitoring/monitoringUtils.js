export const METRIC_RANGES = ["15m", "1h", "6h", "24h", "7d"];

export const DRIFT_STATES = {
  drift_detected: { label: "Drift detected", tone: "error" },
  no_drift: { label: "No drift", tone: "ok" },
  inconclusive: { label: "Inconclusive", tone: "warn" },
  not_evaluated: { label: "Not evaluated", tone: "warn" },
};

export function driftStateInfo(state) {
  return DRIFT_STATES[state] || DRIFT_STATES.not_evaluated;
}

export function reportDriftInfo(report) {
  if (!report) return DRIFT_STATES.not_evaluated;
  if (report.status === "FAILED") {
    return { label: "Evaluation failed", tone: "error" };
  }
  if (report.status === "PENDING" || report.status === "RUNNING") {
    return { label: "Evaluation running", tone: "warn" };
  }
  if (
    report.summary_json?.inconclusive ||
    report.drift_detected === null ||
    report.drift_detected === undefined
  ) {
    return DRIFT_STATES.inconclusive;
  }
  return report.drift_detected
    ? DRIFT_STATES.drift_detected
    : DRIFT_STATES.no_drift;
}

export function formatRate(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(3)} req/s`
    : "No data";
}

export function formatPercent(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${(value * 100).toFixed(2)}%`
    : "No data";
}

export function formatLatency(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? `${Math.round(value * 1000)} ms`
    : "No data";
}

export function formatCount(value) {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString()
    : "Unavailable";
}

export function latestReportCount(report, key) {
  if (!report) return null;
  const direct = report[key];
  if (typeof direct === "number" && Number.isFinite(direct)) return direct;
  const summary = report.summary_json;
  const fromSummary = summary?.[key];
  return typeof fromSummary === "number" && Number.isFinite(fromSummary)
    ? fromSummary
    : null;
}

export function downloadTextAsFile(content, filename, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

export function reportFilename(reportId, format) {
  return `monitoring-report-${String(reportId).slice(0, 8)}.${format}`;
}

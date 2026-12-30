import { API_BASE_URL, apiRequest, buildAuthHeaders } from "./api";

export function getMonitoringSummary(deploymentId) {
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/summary`
  );
}

export function getDeploymentMetrics(deploymentId, range = "1h") {
  const params = new URLSearchParams({ range });
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/metrics?${params}`
  );
}

export function getMonitoringConfig(deploymentId) {
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/config`
  );
}

export function updateMonitoringConfig(deploymentId, config) {
  const form = new FormData();
  Object.entries(config).forEach(([key, value]) => {
    if (value !== undefined && value !== null) {
      form.append(key, Array.isArray(value) ? value.join(",") : String(value));
    }
  });
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/config`,
    {
      method: "PUT",
      body: form,
    }
  );
}

export function rotateIngestToken(deploymentId) {
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/ingest-token/rotate`,
    { method: "POST" }
  );
}

export function listReferenceDatasets(deploymentId) {
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/reference-datasets`
  );
}

export function uploadReferenceDataset(deploymentId, { file, name, version = 1, targetColumn, taskType }) {
  const form = new FormData();
  form.append("file", file);
  if (name) form.append("name", name);
  form.append("version", String(version));
  if (targetColumn) form.append("target_column", targetColumn);
  if (taskType) form.append("task_type", taskType);
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/reference-dataset`,
    {
      method: "POST",
      body: form,
    }
  );
}

export function submitGroundTruth(deploymentId, { predictionId, actualValue }) {
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/ground-truth`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prediction_id: predictionId,
        actual_value: actualValue,
      }),
    }
  );
}

export function triggerEvaluation(deploymentId, referenceDatasetId) {
  const params = new URLSearchParams({ reference_dataset_id: referenceDatasetId });
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/evaluate?${params}`,
    { method: "POST" }
  );
}

export function listMonitoringReports(deploymentId, { limit = 50, offset = 0 } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return apiRequest(
    `/api/monitoring/deployments/${encodeURIComponent(deploymentId)}/reports?${params}`
  );
}

export function getMonitoringReport(reportId) {
  return apiRequest(`/api/monitoring/reports/${encodeURIComponent(reportId)}`);
}

export async function downloadReportArtifact(reportId, format = "html") {
  const params = new URLSearchParams({ format });
  const response = await fetch(
    `${API_BASE_URL}/api/monitoring/reports/${encodeURIComponent(reportId)}/artifact?${params}`,
    {
      method: "GET",
      headers: buildAuthHeaders(),
    }
  );
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "Failed to download monitoring report artifact.");
  }
  return format === "json" ? response.json() : response.text();
}

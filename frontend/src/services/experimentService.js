import { API_BASE_URL, apiRequest, buildAuthHeaders } from "./api";

export function listExperimentRuns(experimentName = "aiforge", projectId = null) {
  const params = new URLSearchParams({ experiment_name: experimentName });
  if (projectId) {
    params.set("project_id", projectId);
  }
  return apiRequest(`/api/experiments/runs?${params.toString()}`);
}

export function getExperimentRun(runId) {
  return apiRequest(`/api/experiments/runs/${encodeURIComponent(runId)}`);
}

export function getArtifactDownloadUrl(runId, artifactPath) {
  const encodedPath = artifactPath
    .split("/")
    .map(encodeURIComponent)
    .join("/");
  return `${API_BASE_URL}/api/experiments/runs/${encodeURIComponent(runId)}/artifacts/${encodedPath}`;
}

export async function downloadExperimentArtifact(runId, artifactPath) {
  const url = getArtifactDownloadUrl(runId, artifactPath);
  const response = await fetch(url, {
    headers: buildAuthHeaders(),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "Could not download artifact.");
  }
  const blob = await response.blob();
  const objectUrl = window.URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = objectUrl;
  anchor.download = artifactPath.split("/").pop() || "artifact";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.URL.revokeObjectURL(objectUrl);
}

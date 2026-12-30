import { apiRequest } from "./api";

export function analyzeDataset(file, target) {
  const form = new FormData();
  form.append("file", file);
  if (target?.trim()) {
    form.append("target", target.trim());
  }
  return apiRequest("/api/analyze", {
    method: "POST",
    body: form,
  });
}

export function generatePlan({ datasetProfile, userRequirement, requestId }) {
  return apiRequest("/api/pipeline/plan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      dataset_profile: datasetProfile,
      user_requirement: userRequirement,
      request_id: requestId,
    }),
  });
}

export function getPlanStatus(requestId) {
  return apiRequest(`/api/pipeline/plan/status/${encodeURIComponent(requestId)}`);
}

export function compilePipeline({ spec, userApproved = true }) {
  return apiRequest("/api/pipeline/compile", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      spec,
      user_approved: userApproved,
    }),
  });
}

export function trainPipeline({
  file,
  spec,
  userApproved = true,
  experimentName = "aiforge",
  projectId = null,
}) {
  const form = new FormData();
  form.append("file", file);
  form.append("spec", JSON.stringify(spec));
  form.append("user_approved", userApproved ? "true" : "false");
  form.append("experiment_name", experimentName);
  if (projectId) {
    form.append("project_id", projectId);
  }

  return apiRequest("/api/pipeline/train", {
    method: "POST",
    body: form,
  });
}

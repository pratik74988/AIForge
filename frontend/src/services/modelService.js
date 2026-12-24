import { apiRequest } from "./api";

export function registerModel({ runId, modelName, description }) {
  return apiRequest("/api/models/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      run_id: runId,
      model_name: modelName,
      description,
    }),
  });
}

export function listRegisteredModels() {
  return apiRequest("/api/models");
}

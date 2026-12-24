import { apiRequest } from "./api";

export function deployModelRequest({
  modelName,
  version,
  deploymentName,
  namespace = "default",
}) {
  return apiRequest("/api/models/deploy", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_name: modelName,
      version: Number(version),
      deployment_name: deploymentName,
      namespace,
    }),
  });
}

export function getDeploymentStatus(deploymentName, namespace = "default") {
  return apiRequest(
    `/api/deployments/${encodeURIComponent(deploymentName)}?namespace=${encodeURIComponent(namespace)}`
  );
}

export function deleteDeployment(deploymentName, namespace = "default") {
  return apiRequest(
    `/api/deployments/${encodeURIComponent(deploymentName)}?namespace=${encodeURIComponent(namespace)}`,
    { method: "DELETE" }
  );
}

import { apiRequest } from "./api";

export function listProjects() {
  return apiRequest("/api/projects");
}

export function createProject({ name, description }) {
  return apiRequest("/api/projects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name,
      description: description?.trim() || null,
    }),
  });
}

export function getProjectDashboard(projectId) {
  return apiRequest(`/api/projects/${encodeURIComponent(projectId)}/dashboard`);
}

export function deleteProject(projectId) {
  return apiRequest(`/api/projects/${encodeURIComponent(projectId)}`, {
    method: "DELETE",
  });
}

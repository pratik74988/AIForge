import { useCallback, useState } from "react";
import {
  createProject as createProjectRequest,
  getProjectDashboard,
  listProjects as listProjectsRequest,
} from "../services/projectService";

export function useProjects() {
  const [projects, setProjects] = useState([]);
  const [activeProject, setActiveProject] = useState(null);
  const [dashboard, setDashboard] = useState(null);
  const [loadingProjects, setLoadingProjects] = useState(false);

  const loadProjects = useCallback(async () => {
    setLoadingProjects(true);
    try {
      const data = await listProjectsRequest();
      setProjects(Array.isArray(data) ? data : []);
      return data;
    } finally {
      setLoadingProjects(false);
    }
  }, []);

  const loadDashboard = useCallback(async (projectId) => {
    if (!projectId) {
      setDashboard(null);
      return null;
    }
    const data = await getProjectDashboard(projectId);
    setDashboard(data);
    if (data?.project) {
      setActiveProject(data.project);
    }
    return data;
  }, []);

  const createProject = useCallback(
    async ({ name, description }) => {
      const created = await createProjectRequest({ name, description });
      setProjects((prev) => [created, ...prev]);
      return created;
    },
    []
  );

  const openProject = useCallback(
    async (project) => {
      setActiveProject(project);
      await loadDashboard(project.id);
    },
    [loadDashboard]
  );

  const resetProjects = useCallback(() => {
    setProjects([]);
    setActiveProject(null);
    setDashboard(null);
  }, []);

  return {
    projects,
    activeProject,
    dashboard,
    loadingProjects,
    loadProjects,
    loadDashboard,
    createProject,
    openProject,
    setActiveProject,
    resetProjects,
  };
}

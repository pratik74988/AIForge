import { useState } from "react";
import { FolderOpen, FolderPlus, RefreshCw, Workflow } from "lucide-react";
import { formatDate } from "../../utils/format";
import { Button } from "../../components/common/Button";
import { LoadingState } from "../../components/common/LoadingState";
import { CreateProject } from "./CreateProject";

export function ProjectList({
  user,
  projects,
  loading,
  onCreateProject,
  onOpenProject,
  onRefresh,
  onLogout,
}) {
  const [showCreate, setShowCreate] = useState(false);

  return (
    <div className="projects-shell">
      <header className="topbar">
        <div className="brand" style={{ padding: 0 }}>
          <div className="brand-mark">
            <Workflow size={20} />
          </div>
          <div>
            <strong>
              AI<span>Forge</span>
            </strong>
            <small>PROJECTS</small>
          </div>
        </div>
        <div className="topbar-right">
          {user?.email && <span className="user-email-pill">{user.email}</span>}
          <Button variant="secondary" onClick={onLogout}>
            Sign out
          </Button>
        </div>
      </header>

      <div className="page-content">
        <div className="page-intro">
          <div>
            <div className="eyebrow">MULTI-USER WORKSPACE</div>
            <h1>Your ML projects</h1>
            <p>
              Create a project or open an existing workspace to manage datasets,
              experiments, models, and deployments.
            </p>
          </div>
          <div className="deployment-choice-actions">
            <Button
              variant="secondary"
              icon={RefreshCw}
              onClick={onRefresh}
              disabled={loading}
            >
              Refresh
            </Button>
            <Button icon={FolderPlus} onClick={() => setShowCreate(true)}>
              Create Project
            </Button>
          </div>
        </div>

        {loading && projects.length === 0 ? (
          <LoadingState message="Loading your projects..." />
        ) : projects.length === 0 ? (
          <div className="panel">
            <div className="empty-state">
              <div className="empty-icon">
                <FolderPlus size={24} />
              </div>
              <strong>No projects yet</strong>
              <span>
                Create your first project to isolate training runs, registered
                models, and KServe deployments.
              </span>
              <div style={{ marginTop: 18 }}>
                <Button icon={FolderPlus} onClick={() => setShowCreate(true)}>
                  Create Project
                </Button>
              </div>
            </div>
          </div>
        ) : (
          <div className="projects-grid">
            {projects.map((project) => (
              <div className="panel project-card" key={project.id}>
                <div className="panel-heading">
                  <div className="panel-title">
                    <FolderOpen size={17} />
                    <span>{project.name}</span>
                  </div>
                </div>
                <p className="panel-description">
                  {project.description || "No description provided."}
                </p>
                <div className="project-counts">
                  <div>
                    <small>RUNS</small>
                    <strong>{project.training_runs_count}</strong>
                  </div>
                  <div>
                    <small>MODELS</small>
                    <strong>{project.registered_models_count}</strong>
                  </div>
                  <div>
                    <small>ACTIVE</small>
                    <strong>{project.active_deployments_count}</strong>
                  </div>
                  <div>
                    <small>FAILED</small>
                    <strong>{project.failed_deployments_count}</strong>
                  </div>
                </div>
                <div className="project-card-footer">
                  <small className="hint" style={{ margin: 0 }}>
                    Updated {formatDate(project.updated_at)}
                  </small>
                  <Button
                    icon={FolderOpen}
                    onClick={() => onOpenProject(project)}
                  >
                    Open Project
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <CreateProject
        open={showCreate}
        onClose={() => setShowCreate(false)}
        onCreate={async (payload) => {
          const created = await onCreateProject(payload);
          await onOpenProject(created);
        }}
      />
    </div>
  );
}

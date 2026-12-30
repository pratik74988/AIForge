import { AlertTriangle, CircleDot, X } from "lucide-react";
import { Header } from "./Header";
import { Sidebar } from "./Sidebar";

const PAGE_HEADERS = {
  dashboard: {
    title: "Project workspace",
    subtitle: "Overview of training runs, registered models, deployments, and monitoring readiness.",
  },
  overview: {
    title: "Build your ML pipeline",
    subtitle: "From raw data to a validated, compiled, trained, and deployed ML pipeline.",
  },
  artifacts: {
    title: "Pipeline artifacts",
    subtitle: "Inspect structured intermediate artifacts produced across workflow stages.",
  },
  experiments: {
    title: "Experiment history",
    subtitle: "Browse tracked MLflow training runs, metrics, and downloadable artifacts.",
  },
  models: {
    title: "Registered models",
    subtitle: "Review models registered in MLflow and manage deployment status.",
  },
};

export function MainLayout({
  view,
  user,
  activeProject,
  onSwitchProject,
  onLogout,
  onNavigate,
  steps,
  sidebarStatusText,
  error,
  onClearError,
  children,
}) {
  const heading = PAGE_HEADERS[view] || PAGE_HEADERS.dashboard;

  return (
    <div className="app-shell">
      <Sidebar
        view={view}
        onNavigate={onNavigate}
        onSwitchProject={onSwitchProject}
        steps={steps}
        statusText={sidebarStatusText}
      />

      <main className="main-content">
        <Header
          view={view}
          user={user}
          activeProject={activeProject}
          onSwitchProject={onSwitchProject}
          onLogout={onLogout}
        />

        <div className="page-content">
          <div className="page-intro">
            <div>
              <div className="eyebrow">
                <CircleDot size={12} />{" "}
                {activeProject ? activeProject.name.toUpperCase() : "INTELLIGENT ML WORKFLOW"}
              </div>
              <h1>{heading.title}</h1>
              <p>{heading.subtitle}</p>
            </div>
            <div className="run-indicator">
              <span /> API WORKSPACE
            </div>
          </div>

          {error && (
            <div className="error-banner">
              <AlertTriangle size={17} />
              <span>{error}</span>
              <button type="button" onClick={onClearError}>
                <X size={16} />
              </button>
            </div>
          )}

          {children}

          <footer className="footer">
            <span>
              AIForge <span className="footer-dot">·</span> ML workflow studio
            </span>
            <span>
              <span className="online-dot" /> Local API connection
            </span>
          </footer>
        </div>
      </main>
    </div>
  );
}

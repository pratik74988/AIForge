import { ChevronRight, LogOut } from "lucide-react";
import { Button } from "../common/Button";

const VIEW_LABELS = {
  dashboard: "Project dashboard",
  overview: "Pipeline studio",
  artifacts: "Artifacts",
  experiments: "Experiment history",
  models: "Model registry",
};

export function Header({ view, user, activeProject, onSwitchProject, onLogout }) {
  const initials = user?.email ? user.email.slice(0, 2).toUpperCase() : "AF";

  return (
    <header className="topbar">
      <div className="breadcrumb">
        <button
          type="button"
          className="link-button"
          style={{ color: "#85899c", fontWeight: 500 }}
          onClick={onSwitchProject}
        >
          Projects
        </button>
        {activeProject && (
          <>
            <ChevronRight size={14} />
            <span>{activeProject.name}</span>
          </>
        )}
        <ChevronRight size={14} />
        <strong>{VIEW_LABELS[view] || "Project dashboard"}</strong>
      </div>
      <div className="topbar-right">
        <span className="environment">
          <span /> DEVELOPMENT
        </span>
        {user?.email && <span className="user-email-pill">{user.email}</span>}
        <div className="avatar" title={user?.email || "AIForge"}>
          {initials}
        </div>
        {onLogout && (
          <Button variant="secondary" icon={LogOut} onClick={onLogout}>
            Sign out
          </Button>
        )}
      </div>
    </header>
  );
}

import { ChevronRight, LogOut } from "lucide-react";
import { Button } from "../common/Button";

const VIEW_LABELS = {
  overview: "Pipeline overview",
  artifacts: "Artifacts",
  experiments: "Experiment history",
  models: "Model registry",
};

export function Header({ view, user, onLogout }) {
  const initials = user?.email ? user.email.slice(0, 2).toUpperCase() : "AF";

  return (
    <header className="topbar">
      <div className="breadcrumb">
        Workspace <ChevronRight size={14} />{" "}
        <strong>{VIEW_LABELS[view] || "Pipeline overview"}</strong>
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


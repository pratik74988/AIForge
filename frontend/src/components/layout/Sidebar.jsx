import {
  Check,
  FlaskConical,
  FolderOpen,
  Gauge,
  GitBranch,
  Layers,
  LayoutDashboard,
  Workflow,
} from "lucide-react";

export function Sidebar({
  view,
  onNavigate,
  onSwitchProject,
  steps,
  statusText,
}) {
  const navItems = [
    { id: "dashboard", label: "Project dashboard", icon: LayoutDashboard },
    { id: "overview", label: "Pipeline studio", icon: Gauge },
    { id: "artifacts", label: "Pipeline artifacts", icon: GitBranch },
    { id: "experiments", label: "Experiment history", icon: FlaskConical },
    { id: "models", label: "Model registry", icon: Layers },
  ];

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">
          <Workflow size={22} />
        </div>
        <div>
          <strong>
            AI<span>Forge</span>
          </strong>
          <small>ML WORKFLOW STUDIO</small>
        </div>
      </div>

      {onSwitchProject && (
        <button
          type="button"
          className="nav-item"
          onClick={onSwitchProject}
          style={{ marginBottom: 14 }}
        >
          <FolderOpen size={17} /> All projects
        </button>
      )}

      <div className="workspace-label">WORKSPACE</div>
      {navItems.map((item) => {
        const Icon = item.icon;
        return (
          <button
            key={item.id}
            type="button"
            className={`nav-item ${view === item.id ? "selected" : ""}`}
            onClick={() => onNavigate(item.id)}
          >
            <Icon size={17} /> {item.label}
          </button>
        );
      })}

      <div className="sidebar-divider" />
      <div className="workspace-label">YOUR PIPELINE</div>
      {steps.map((step) => {
        const Icon = step.icon;
        return (
          <div className="side-step" key={step.label}>
            <div className={`side-step-icon ${step.done ? "done" : ""}`}>
              {step.done ? <Check size={14} /> : <Icon size={14} />}
            </div>
            <span>{step.label}</span>
            {step.done && <span className="tiny-check">●</span>}
          </div>
        );
      })}

      <div className="sidebar-bottom">
        <div className="online-dot" />
        <div>
          <strong>Local environment</strong>
          <small>{statusText}</small>
        </div>
      </div>
    </aside>
  );
}

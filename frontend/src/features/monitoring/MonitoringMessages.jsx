import { AlertTriangle, CheckCircle2 } from "lucide-react";

export function MonitorError({ message }) {
  if (!message) return null;
  return (
    <div className="warning-box" role="alert">
      <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
      <span>{message}</span>
    </div>
  );
}

export function MonitorNotice({ message }) {
  if (!message) return null;
  return (
    <div className="monitoring-notice" role="status">
      <CheckCircle2 size={14} />
      <span>{message}</span>
    </div>
  );
}

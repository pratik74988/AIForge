import { AlertTriangle, CheckCircle2, XCircle } from "lucide-react";

export function StatusBadge({ tone, ok, children }) {
  const resolvedTone = tone || (ok ? "ok" : "warn");
  const className =
    resolvedTone === "ok"
      ? "status-ok"
      : resolvedTone === "error"
        ? "status-error"
        : "status-warn";
  const Icon =
    resolvedTone === "ok"
      ? CheckCircle2
      : resolvedTone === "error"
        ? XCircle
        : AlertTriangle;

  return (
    <span className={`status ${className}`}>
      <Icon size={13} />
      {children}
    </span>
  );
}

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  Cpu,
  Database,
  Gauge,
  RefreshCw,
  Settings,
} from "lucide-react";
import { Button } from "../../components/common/Button";
import { LoadingState } from "../../components/common/LoadingState";
import { Panel } from "../../components/common/Panel";
import { StatusBadge } from "../../components/common/StatusBadge";
import {
  getDeploymentMetrics,
  getMonitoringConfig,
  getMonitoringSummary,
  listMonitoringReports,
  listReferenceDatasets,
} from "../../services/monitoringService";
import { formatDate } from "../../utils/format";
import { DriftSection } from "./DriftSection";
import { MonitorError } from "./MonitoringMessages";
import { MonitoringConfigSection } from "./MonitoringConfigSection";
import { PredictionSection } from "./PredictionSection";
import {
  driftStateInfo,
  formatLatency,
  formatPercent,
  formatRate,
  METRIC_RANGES,
} from "./monitoringUtils";
import { ReferenceDatasetsSection } from "./ReferenceDatasetsSection";

const SECTIONS = [
  { id: "overview", label: "Overview", icon: Gauge },
  { id: "drift", label: "Drift", icon: AlertTriangle },
  { id: "predictions", label: "Predictions", icon: Activity },
  { id: "reference", label: "Reference datasets", icon: Database },
  { id: "configuration", label: "Configuration", icon: Settings },
];

function readinessInfo(status) {
  if (status === "READY") return { label: "Ready", tone: "ok" };
  if (status === "FAILED") return { label: "Failed", tone: "error" };
  if (!status) return { label: "Unknown", tone: "warn" };
  return { label: "Provisioning", tone: "warn" };
}

function MetricChip({ label, value }) {
  return (
    <div className="metric-chip">
      <small>{label}</small>
      <strong>{value}</strong>
    </div>
  );
}

export function MonitoringDashboard({
  deployment,
  deployments = [],
  project,
  onBack,
}) {
  const [section, setSection] = useState("overview");
  const [range, setRange] = useState("1h");
  const [selectedId, setSelectedId] = useState(null);
  const [summary, setSummary] = useState(null);
  const [config, setConfig] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [reports, setReports] = useState([]);
  const [referenceDatasets, setReferenceDatasets] = useState([]);
  const [loading, setLoading] = useState(false);
  const [errors, setErrors] = useState({});
  const requestRef = useRef(0);

  const activeDeployment =
    deployments.find((item) => item.id === selectedId) || deployment;
  const deploymentId = activeDeployment?.id || activeDeployment?.deployment_id;

  const loadAll = useCallback(async () => {
    if (!deploymentId) return;
    const requestId = ++requestRef.current;
    setLoading(true);
    setErrors({});
    const [summaryResult, configResult, metricsResult, reportsResult, refsResult] =
      await Promise.allSettled([
        getMonitoringSummary(deploymentId),
        getMonitoringConfig(deploymentId),
        getDeploymentMetrics(deploymentId, range),
        listMonitoringReports(deploymentId),
        listReferenceDatasets(deploymentId),
      ]);
    if (requestId !== requestRef.current) return;

    const nextErrors = {};
    if (summaryResult.status === "fulfilled") setSummary(summaryResult.value);
    else nextErrors.summary =
      summaryResult.reason?.message || "Monitoring summary unavailable.";

    if (configResult.status === "fulfilled") setConfig(configResult.value);
    else nextErrors.config =
      configResult.reason?.message || "Monitoring configuration unavailable.";

    if (metricsResult.status === "fulfilled") setMetrics(metricsResult.value);
    else nextErrors.metrics =
      metricsResult.reason?.message || "Operational metrics unavailable.";

    if (reportsResult.status === "fulfilled")
      setReports(Array.isArray(reportsResult.value) ? reportsResult.value : []);
    else nextErrors.reports =
      reportsResult.reason?.message || "Evaluation history unavailable.";

    if (refsResult.status === "fulfilled")
      setReferenceDatasets(
        Array.isArray(refsResult.value) ? refsResult.value : []
      );
    else nextErrors.reference =
      refsResult.reason?.message || "Reference datasets unavailable.";

    setErrors(nextErrors);
    setLoading(false);
  }, [deploymentId, range]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      loadAll();
    }, 0);
    return () => window.clearTimeout(timer);
  }, [loadAll]);

  if (!deploymentId) {
    return (
      <div>
        <div className="project-tabs">
          {onBack && (
            <Button variant="secondary" icon={ArrowLeft} onClick={onBack}>
              Back to deployments
            </Button>
          )}
        </div>
        <Panel title="Deployment monitoring" icon={Gauge}>
          <div className="empty-state compact">
            <div className="empty-icon">
              <Gauge size={22} />
            </div>
            <strong>No deployment selected</strong>
            <span>Deploy a model to view its monitoring dashboard.</span>
          </div>
        </Panel>
      </div>
    );
  }

  const deploymentStatus = summary?.deployment_status || activeDeployment?.status;
  const readiness = readinessInfo(deploymentStatus);
  const drift = driftStateInfo(summary?.drift_state);
  const prometheusAvailable = metrics?.prometheus_available === true;
  const metricValue = (key, formatter) =>
    !prometheusAvailable ? "Unavailable" : formatter(metrics?.[key]);

  return (
    <div>
      <div className="project-tabs">
        {onBack && (
          <Button variant="secondary" icon={ArrowLeft} onClick={onBack}>
            Back to deployments
          </Button>
        )}
        {deployments.length > 1 && (
          <select
            aria-label="Select deployment"
            className="monitoring-select"
            value={activeDeployment.id}
            onChange={(event) => setSelectedId(event.target.value)}
          >
            {deployments.map((item) => (
              <option key={item.id} value={item.id}>
                {item.kserve_deployment_name} (v{item.model_version})
              </option>
            ))}
          </select>
        )}
        <div className="monitoring-context">
          <strong>
            {activeDeployment.kserve_deployment_name ||
              summary?.kserve_deployment_name ||
              "Deployment"}
          </strong>
          <span className="run-id" style={{ marginTop: 0 }}>
            {project?.name ? `${project.name} · ` : ""}
            {activeDeployment.model_name || "Model"} v
            {summary?.model_version ?? activeDeployment.model_version ?? "—"}
          </span>
        </div>
        <div className="monitoring-actions">
          <StatusBadge tone={readiness.tone}>{deploymentStatus || "UNKNOWN"}</StatusBadge>
          <Button
            variant="secondary"
            icon={RefreshCw}
            loading={loading}
            onClick={loadAll}
          >
            Refresh
          </Button>
        </div>
      </div>

      <div className="project-tabs">
        {SECTIONS.map((item) => {
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-item ${section === item.id ? "selected" : ""}`}
              onClick={() => setSection(item.id)}
            >
              <Icon size={15} /> {item.label}
            </button>
          );
        })}
      </div>

      {loading && (
        <LoadingState message="Loading deployment monitoring data..." />
      )}

      {section === "overview" && (
        <>
          <MonitorError message={errors.summary} />

          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-icon purple">
                <Gauge size={18} />
              </div>
              <div>
                <span>DEPLOYMENT STATUS</span>
                <strong className="stat-status">
                  {deploymentStatus || "—"}
                </strong>
                <small>
                  {activeDeployment.namespace || "default"}
                </small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon blue">
                <Cpu size={18} />
              </div>
              <div>
                <span>MODEL VERSION</span>
                <strong className="stat-status">
                  {summary?.model_version ?? activeDeployment.model_version ?? "—"}
                </strong>
                <small>{activeDeployment.model_name || "Registered model"}</small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon green">
                <Activity size={18} />
              </div>
              <div>
                <span>MODEL READINESS</span>
                <strong className="stat-status">{readiness.label}</strong>
                <small>
                  {prometheusAvailable
                    ? `Pod status: ${metrics.pod_status || "unknown"}`
                    : "Pod status unavailable"}
                </small>
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-icon orange">
                <AlertTriangle size={18} />
              </div>
              <div>
                <span>LATEST DRIFT STATE</span>
                <strong className="stat-status">{drift.label}</strong>
                <small>
                  {summary?.latest_report_at
                    ? `Evaluated ${formatDate(summary.latest_report_at)}`
                    : "Not evaluated"}
                </small>
              </div>
            </div>
          </div>

          <Panel
            title="Operational metrics"
            icon={Cpu}
            right={
              <select
                aria-label="Metrics time range"
                className="monitoring-select"
                value={range}
                onChange={(event) => setRange(event.target.value)}
              >
                {METRIC_RANGES.map((option) => (
                  <option key={option} value={option}>
                    Last {option}
                  </option>
                ))}
              </select>
            }
          >
            <p className="panel-description">
              Deployment-scoped serving metrics from Prometheus. No values are
              substituted when Prometheus is unavailable.
            </p>
            <div className="monitoring-context" style={{ marginBottom: 10 }}>
              <StatusBadge tone={prometheusAvailable ? "ok" : "warn"}>
                {prometheusAvailable
                  ? "Monitoring metrics available"
                  : "Metrics unavailable"}
              </StatusBadge>
              {errors.metrics && (
                <span className="hint" style={{ margin: 0 }}>
                  {errors.metrics}
                </span>
              )}
              {!errors.metrics && metrics?.error && (
                <span className="hint" style={{ margin: 0 }}>
                  {metrics.error}
                </span>
              )}
            </div>
            <div className="metrics-grid">
              <MetricChip
                label="Request rate"
                value={metricValue("request_rate", formatRate)}
              />
              <MetricChip
                label="Error rate"
                value={metricValue("error_rate", formatPercent)}
              />
              <MetricChip
                label="Latency p50"
                value={metricValue("latency_p50", formatLatency)}
              />
              <MetricChip
                label="Latency p95"
                value={metricValue("latency_p95", formatLatency)}
              />
              <MetricChip
                label="Latency p99"
                value={metricValue("latency_p99", formatLatency)}
              />
              <MetricChip
                label="CPU usage"
                value={metricValue("cpu_usage", (v) =>
                  typeof v === "number" && Number.isFinite(v)
                    ? `${v.toFixed(3)} cores`
                    : "No data"
                )}
              />
              <MetricChip
                label="Memory usage"
                value={metricValue("memory_bytes", (v) =>
                  typeof v === "number" && Number.isFinite(v)
                    ? `${(v / (1024 * 1024)).toFixed(1)} MiB`
                    : "No data"
                )}
              />
            </div>
          </Panel>

          <Panel title="Monitoring status" icon={Activity}>
            <div className="dataset-summary">
              <div>
                <small>PREDICTION CAPTURE</small>
                <strong>
                  {config
                    ? config.capture_enabled
                      ? "Enabled"
                      : "Disabled"
                    : "Unavailable"}
                </strong>
              </div>
              <div>
                <small>LATEST REPORT</small>
                <strong>
                  {summary?.latest_report_status || "No evaluations"}
                </strong>
              </div>
              <div>
                <small>CONFIG UPDATED</small>
                <strong>{formatDate(config?.updated_at)}</strong>
              </div>
            </div>
            <p className="hint">
              {config?.enabled
                ? "Monitoring is enabled for this deployment."
                : "Monitoring is disabled for this deployment."}{" "}
              Use the Drift, Predictions, Reference datasets, and Configuration
              sections for details and controls.
            </p>
            {(errors.config || errors.reports || errors.reference) && (
              <MonitorError message="Some monitoring data could not be loaded. Check the relevant sections for details." />
            )}
          </Panel>
        </>
      )}

      {section === "drift" && (
        <DriftSection
          deploymentId={deploymentId}
          summary={summary}
          reports={reports}
          referenceDatasets={referenceDatasets}
          errors={errors}
          onRefresh={loadAll}
        />
      )}

      {section === "predictions" && (
        <PredictionSection config={config} reports={reports} errors={errors} />
      )}

      {section === "reference" && (
        <ReferenceDatasetsSection
          deploymentId={deploymentId}
          datasets={referenceDatasets}
          errors={errors}
          onRefresh={loadAll}
        />
      )}

      {section === "configuration" && (
        <MonitoringConfigSection
          deploymentId={deploymentId}
          config={config}
          referenceDatasets={referenceDatasets}
          errors={errors}
          onConfigSaved={setConfig}
        />
      )}
    </div>
  );
}

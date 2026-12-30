import { useState } from "react";
import { KeyRound, Save, Settings } from "lucide-react";
import { Button } from "../../components/common/Button";
import { ConfirmDialog } from "../../components/common/ConfirmDialog";
import { Panel } from "../../components/common/Panel";
import {
  rotateIngestToken,
  updateMonitoringConfig,
} from "../../services/monitoringService";
import { formatDate } from "../../utils/format";
import { MonitorError, MonitorNotice } from "./MonitoringMessages";

function formFromConfig(config, defaultReferenceId) {
  return {
    enabled: !!config.enabled,
    capture_enabled: !!config.capture_enabled,
    capture_features: !!config.capture_features,
    capture_sampling_rate: String(config.capture_sampling_rate ?? 1),
    excluded_columns: (config.excluded_columns || []).join(", "),
    schedule_interval_minutes: String(config.schedule_interval_minutes ?? 60),
    capture_retention_days: String(config.capture_retention_days ?? 30),
    report_retention_days: String(config.report_retention_days ?? 90),
    reference_dataset_id:
      config.reference_dataset_id || defaultReferenceId || "",

  };
}

function ConfigForm({
  deploymentId,
  config,
  referenceDatasets,
  busy,
  onSaved,
  onBusyChange,
  onError,
  onNotice,
}) {
  const [form, setForm] = useState(() =>
    formFromConfig(config, referenceDatasets[0]?.id)
  );

  function updateField(key, value) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const sampling = Number(form.capture_sampling_rate);
    const schedule = Number(form.schedule_interval_minutes);
    const captureRetention = Number(form.capture_retention_days);
    const reportRetention = Number(form.report_retention_days);
    if (!Number.isFinite(sampling) || sampling < 0 || sampling > 1) {
      onError("Capture sampling rate must be between 0 and 1.");
      return;
    }
    if (
      !Number.isInteger(schedule) ||
      schedule < 1 ||
      !Number.isInteger(captureRetention) ||
      captureRetention < 1 ||
      !Number.isInteger(reportRetention) ||
      reportRetention < 1
    ) {
      onError("Intervals and retention periods must be positive integers.");
      return;
    }

    onBusyChange("save");
    onNotice("");
    try {
      const updated = await updateMonitoringConfig(deploymentId, {
        enabled: form.enabled,
        capture_enabled: form.capture_enabled,
        capture_features: form.capture_features,
        capture_sampling_rate: sampling,
        excluded_columns: form.excluded_columns
          .split(",")
          .map((item) => item.trim())
          .filter(Boolean),
        schedule_interval_minutes: schedule,
        capture_retention_days: captureRetention,
        report_retention_days: reportRetention,
        reference_dataset_id: form.reference_dataset_id || null,
      });
      onSaved(updated);
      onNotice(
        "Monitoring configuration saved. Capture changes trigger a predictor rollout."
      );
    } catch (err) {
      onError(err.message || "Failed to save monitoring configuration.");
    } finally {
      onBusyChange("");
    }
  }

  return (
    <form onSubmit={handleSubmit}>
      <label className="monitoring-toggle">
        <input
          type="checkbox"
          checked={form.enabled}
          onChange={(event) => updateField("enabled", event.target.checked)}
        />
        <span>Enable monitoring for this deployment</span>
      </label>
      <label className="monitoring-toggle">
        <input
          type="checkbox"
          checked={form.capture_enabled}
          onChange={(event) =>
            updateField("capture_enabled", event.target.checked)
          }
        />
        <span>Enable prediction capture</span>
      </label>
      <label className="monitoring-toggle">
        <input
          type="checkbox"
          checked={form.capture_features}
          onChange={(event) =>
            updateField("capture_features", event.target.checked)
          }
        />
        <span>
          Enable feature capture (excluded columns are stripped before storage)
        </span>
      </label>

      <div className="monitoring-form-grid" style={{ marginTop: 14 }}>
        <label>
          <span className="field-label" style={{ margin: "0 0 6px" }}>
            CAPTURE SAMPLING RATE (0–1)
          </span>
          <input
            type="number"
            min="0"
            max="1"
            step="0.05"
            className="text-input"
            value={form.capture_sampling_rate}
            onChange={(event) =>
              updateField("capture_sampling_rate", event.target.value)
            }
          />
        </label>
        <label>
          <span className="field-label" style={{ margin: "0 0 6px" }}>
            EXCLUDED COLUMNS (COMMA-SEPARATED)
          </span>
          <input
            type="text"
            className="text-input"
            placeholder="email, ssn"
            value={form.excluded_columns}
            onChange={(event) =>
              updateField("excluded_columns", event.target.value)
            }
          />
        </label>
        <label>
          <span className="field-label" style={{ margin: "0 0 6px" }}>
            EVALUATION INTERVAL (MINUTES)
          </span>
          <input
            type="number"
            min="1"
            className="text-input"
            value={form.schedule_interval_minutes}
            onChange={(event) =>
              updateField("schedule_interval_minutes", event.target.value)
            }
          />
        </label>
        <label>
          <span className="field-label" style={{ margin: "0 0 6px" }}>
            CAPTURE RETENTION (DAYS)
          </span>
          <input
            type="number"
            min="1"
            className="text-input"
            value={form.capture_retention_days}
            onChange={(event) =>
              updateField("capture_retention_days", event.target.value)
            }
          />
        </label>
        <label>
          <span className="field-label" style={{ margin: "0 0 6px" }}>
            REPORT RETENTION (DAYS)
          </span>
          <input
            type="number"
            min="1"
            className="text-input"
            value={form.report_retention_days}
            onChange={(event) =>
              updateField("report_retention_days", event.target.value)
            }
          />
        </label>
        {(referenceDatasets.length > 0 || form.reference_dataset_id) && (
          <label>
            <span className="field-label" style={{ margin: "0 0 6px" }}>
              DEFAULT REFERENCE DATASET
            </span>
            <select
              className="monitoring-select"
              value={form.reference_dataset_id}
              onChange={(event) =>
                updateField("reference_dataset_id", event.target.value)
              }
            >
              {referenceDatasets.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name} v{item.version}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      <div className="deployment-choice-actions" style={{ marginTop: 16 }}>
        <Button type="submit" icon={Save} loading={busy === "save"}>
          Save settings
        </Button>
      </div>
    </form>
  );
}

export function MonitoringConfigSection({
  deploymentId,
  config,
  referenceDatasets,
  errors,
  onConfigSaved,
}) {
  const [busy, setBusy] = useState("");
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");
  const [confirmRotate, setConfirmRotate] = useState(false);
  const [rotatedToken, setRotatedToken] = useState("");

  async function handleRotate() {
    setBusy("rotate");
    setActionError("");
    setNotice("");
    try {
      const result = await rotateIngestToken(deploymentId);
      setRotatedToken(result.token || "");
      setConfirmRotate(false);
    } catch (err) {
      setActionError(err.message || "Failed to rotate ingest token.");
      setConfirmRotate(false);
    } finally {
      setBusy("");
    }
  }

  return (
    <>
      <MonitorError message={errors.config} />
      <MonitorError message={actionError} />
      <MonitorNotice message={notice} />

      <Panel title="Capture & evaluation settings" icon={Settings}>
        {!config ? (
          <div className="empty-state compact">
            <strong>Monitoring configuration unavailable</strong>
            <span>
              {errors.config ||
                "No configuration is available for this deployment."}
            </span>
          </div>
        ) : (
          <>
            <p className="panel-description">
              Prediction capture is opt-in. Changes to capture settings trigger a
              controlled predictor rollout so the runtime picks up the new
              values.
              {config.updated_at
                ? ` Last updated ${formatDate(config.updated_at)}.`
                : ""}
            </p>
            <ConfigForm
              key={`${deploymentId}-${config.updated_at || "initial"}`}
              deploymentId={deploymentId}
              config={config}
              referenceDatasets={referenceDatasets}
              busy={busy}
              onSaved={onConfigSaved}
              onBusyChange={setBusy}
              onError={setActionError}
              onNotice={setNotice}
            />
          </>
        )}
      </Panel>

      <Panel title="Ingest token rotation" icon={KeyRound}>
        <p className="panel-description">
          Ingest tokens are stored only as hashes and are never shown in
          configuration responses. Rotating a token invalidates the previous
          token used by the predictor and triggers a predictor restart so the
          new token is loaded from its Kubernetes Secret.
        </p>
        <Button
          variant="secondary"
          icon={KeyRound}
          disabled={!config}
          onClick={() => setConfirmRotate(true)}
        >
          Rotate ingest token
        </Button>

        {rotatedToken && (
          <div className="monitoring-token-box" role="status">
            <strong>New ingest token (shown once):</strong>
            <code>{rotatedToken}</code>
            <div className="deployment-choice-actions">
              <Button
                variant="secondary"
                onClick={() =>
                  navigator.clipboard?.writeText(rotatedToken).catch(() => {})
                }
              >
                Copy
              </Button>
              <Button variant="secondary" onClick={() => setRotatedToken("")}>
                Dismiss
              </Button>
            </div>
            <p className="hint" style={{ margin: 0, width: "100%" }}>
              Store this token securely now. It cannot be retrieved again after
              dismissal.
            </p>
          </div>
        )}

        <ConfirmDialog
          open={confirmRotate}
          title="Rotate ingest token?"
          message="The current ingest token will stop working immediately and the predictor will restart to load the new token from its Kubernetes Secret. The new token will be displayed once."
          confirmLabel="Rotate token"
          loading={busy === "rotate"}
          onConfirm={handleRotate}
          onCancel={() => setConfirmRotate(false)}
        />
      </Panel>
    </>
  );
}

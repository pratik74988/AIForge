import { useState } from "react";
import { CloudUpload, Database } from "lucide-react";
import { Button } from "../../components/common/Button";
import { Panel } from "../../components/common/Panel";
import { uploadReferenceDataset } from "../../services/monitoringService";
import { formatDate } from "../../utils/format";
import { MonitorError, MonitorNotice } from "./MonitoringMessages";

const EMPTY_FORM = {
  file: null,
  name: "",
  version: "1",
  targetColumn: "",
  taskType: "",
};

export function ReferenceDatasetsSection({
  deploymentId,
  datasets,
  errors,
  onRefresh,
}) {
  const [form, setForm] = useState(EMPTY_FORM);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState("");
  const [notice, setNotice] = useState("");

  function updateField(key, value) {
    setForm((prev) => ({ ...prev, [key]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!form.file) {
      setActionError("Choose a CSV file to register.");
      return;
    }
    setBusy(true);
    setActionError("");
    setNotice("");
    try {
      const created = await uploadReferenceDataset(deploymentId, {
        file: form.file,
        name: form.name.trim() || undefined,
        version: Number(form.version) || 1,
        targetColumn: form.targetColumn.trim() || undefined,
        taskType: form.taskType || undefined,
      });
      setNotice(`Registered ${created.name} v${created.version}.`);
      setForm(EMPTY_FORM);
      await onRefresh();
    } catch (err) {
      setActionError(err.message || "Reference dataset registration failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <MonitorError message={errors.reference} />
      <MonitorError message={actionError} />
      <MonitorNotice message={notice} />

      <Panel title="Registered reference datasets" icon={Database}>
        {datasets.length === 0 ? (
          <div className="empty-state compact">
            <strong>No reference datasets registered</strong>
            <span>
              Upload a CSV snapshot below to establish a baseline for drift
              evaluations.
            </span>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>NAME</th>
                  <th>VERSION</th>
                  <th>ROWS</th>
                  <th>SOURCE</th>
                  <th>TARGET / TASK</th>
                  <th>REGISTERED</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((item) => (
                  <tr key={item.id}>
                    <td>
                      <strong>{item.name}</strong>
                    </td>
                    <td>v{item.version}</td>
                    <td>{item.row_count.toLocaleString()}</td>
                    <td>{item.source_type}</td>
                    <td>
                      {item.target_column || "—"}
                      {item.task_type ? ` / ${item.task_type}` : ""}
                    </td>
                    <td>{formatDate(item.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <Panel title="Register reference dataset" icon={CloudUpload}>
        <p className="panel-description">
          Upload a CSV baseline snapshot for this deployment. Maximum file size
          is 100 MB; names and versions are unique per project.
        </p>
        <form onSubmit={handleSubmit}>
          <div className="monitoring-form-grid">
            <label>
              <span className="field-label" style={{ margin: "0 0 6px" }}>
                CSV FILE
              </span>
              <input
                type="file"
                accept=".csv,text/csv"
                className="text-input"
                onChange={(event) =>
                  updateField("file", event.target.files?.[0] || null)
                }
              />
            </label>
            <label>
              <span className="field-label" style={{ margin: "0 0 6px" }}>
                NAME <span className="optional">OPTIONAL</span>
              </span>
              <input
                type="text"
                className="text-input"
                placeholder="Defaults to file name"
                value={form.name}
                onChange={(event) => updateField("name", event.target.value)}
              />
            </label>
            <label>
              <span className="field-label" style={{ margin: "0 0 6px" }}>
                VERSION
              </span>
              <input
                type="number"
                min="1"
                className="text-input"
                value={form.version}
                onChange={(event) => updateField("version", event.target.value)}
              />
            </label>
            <label>
              <span className="field-label" style={{ margin: "0 0 6px" }}>
                TARGET COLUMN <span className="optional">OPTIONAL</span>
              </span>
              <input
                type="text"
                className="text-input"
                placeholder="e.g. churn"
                value={form.targetColumn}
                onChange={(event) =>
                  updateField("targetColumn", event.target.value)
                }
              />
            </label>
            <label>
              <span className="field-label" style={{ margin: "0 0 6px" }}>
                TASK TYPE <span className="optional">OPTIONAL</span>
              </span>
              <select
                className="monitoring-select"
                value={form.taskType}
                onChange={(event) => updateField("taskType", event.target.value)}
              >
                <option value="">Not specified</option>
                <option value="classification">Classification</option>
                <option value="regression">Regression</option>
              </select>
            </label>
          </div>
          <div className="deployment-choice-actions" style={{ marginTop: 14 }}>
            <Button type="submit" icon={CloudUpload} loading={busy}>
              Register dataset
            </Button>
          </div>
        </form>
      </Panel>
    </>
  );
}

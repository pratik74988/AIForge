import { AlertTriangle, ChevronRight, Database, FileText } from "lucide-react";
import { JsonView } from "../common/JsonView";
import { Panel } from "../common/Panel";

export function DatasetProfile({ profile }) {
  const columns = profile?.columns || [];

  return (
    <Panel
      title="Dataset intelligence"
      icon={FileText}
      right={profile && <span className="muted-count">{columns.length} columns</span>}
    >
      {!profile ? (
        <div className="empty-state">
          <div className="empty-icon">
            <Database size={23} />
          </div>
          <strong>No dataset profile yet</strong>
          <span>Upload and analyze a CSV to see its structure and quality.</span>
        </div>
      ) : (
        <>
          <div className="dataset-summary">
            <div>
              <small>ROWS</small>
              <strong>{profile.dataset?.rows?.toLocaleString()}</strong>
            </div>
            <div>
              <small>COLUMNS</small>
              <strong>{profile.dataset?.columns}</strong>
            </div>
            <div>
              <small>DUPLICATES</small>
              <strong>{profile.quality?.duplicate_rows ?? "—"}</strong>
            </div>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Column</th>
                  <th>Type</th>
                  <th>Missing</th>
                </tr>
              </thead>
              <tbody>
                {columns.slice(0, 8).map((column) => (
                  <tr key={column.name}>
                    <td title={column.name}>{column.name}</td>
                    <td>
                      <span className="type-pill">
                        {String(column.semantic_type ?? column.raw_dtype ?? "unknown")}
                      </span>
                    </td>
                    <td>
                      {column.missing_percentage == null
                        ? "—"
                        : `${Number(column.missing_percentage).toFixed(1)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {columns.length > 8 && (
              <div className="table-footer">
                Showing 8 of {columns.length} columns
              </div>
            )}
          </div>

          {profile.warnings?.length > 0 && (
            <div className="warning-box">
              <AlertTriangle size={15} />
              <span>
                {profile.warnings.length} dataset warning(s) detected. Review the
                profile details below.
              </span>
            </div>
          )}

          <details className="artifact-details">
            <summary>
              Inspect DatasetProfile details <ChevronRight size={15} />
            </summary>
            <JsonView value={profile} />
          </details>
        </>
      )}
    </Panel>
  );
}

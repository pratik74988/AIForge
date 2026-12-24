import {
  Activity,
  ArrowRight,
  CheckCircle2,
  CloudUpload,
  Database,
} from "lucide-react";
import { Button } from "../common/Button";
import { Panel } from "../common/Panel";
import { StatusBadge } from "../common/StatusBadge";

export function DatasetUpload({
  file,
  target,
  profile,
  busy,
  onSelectFile,
  onChangeTarget,
  onAnalyze,
}) {
  return (
    <Panel
      title="01 / Dataset ingestion"
      icon={Database}
      right={profile && <StatusBadge ok>Analyzed</StatusBadge>}
    >
      <p className="panel-description">
        Upload a CSV to profile its schema, quality, statistics, and relationships.
      </p>

      <label className="field-label">DATASET FILE</label>
      <label className="upload-zone">
        <input
          type="file"
          accept=".csv,text/csv"
          onChange={(e) => onSelectFile(e.target.files?.[0] || null)}
        />
        <div className="upload-icon">
          <CloudUpload size={22} />
        </div>
        <strong>{file ? file.name : "Drop your CSV here or browse"}</strong>
        <span>
          {file
            ? `${(file.size / 1024).toFixed(1)} KB · Selected`
            : "CSV files only · Processed locally by your API"}
        </span>
      </label>

      <label className="field-label">
        TARGET COLUMN <span className="optional">OPTIONAL</span>
      </label>
      <input
        className="text-input"
        value={target}
        onChange={(e) => onChangeTarget(e.target.value)}
        placeholder="e.g. outcome, species, price"
      />

      <Button
        fullWidth
        disabled={!file || (!!busy && busy !== "analyze")}
        loading={busy === "analyze"}
        icon={Activity}
        onClick={onAnalyze}
      >
        {busy === "analyze" ? "Analyzing dataset..." : "Analyze dataset"}
        {busy !== "analyze" && <ArrowRight size={16} />}
      </Button>

      {profile && (
        <div className="success-note">
          <CheckCircle2 size={15} /> Dataset profile created successfully.
        </div>
      )}
    </Panel>
  );
}

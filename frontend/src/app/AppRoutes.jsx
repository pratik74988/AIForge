import {
  ChevronRight,
  Cpu,
  Database,
  GitBranch,
  ShieldCheck,
} from "lucide-react";
import { JsonView } from "../components/common/JsonView";
import { Panel } from "../components/common/Panel";
import { CompiledPipeline } from "../components/workflow/CompiledPipeline";
import { ComplianceStatus } from "../components/workflow/ComplianceStatus";
import { DatasetProfile } from "../components/workflow/DatasetProfile";
import { DatasetUpload } from "../components/workflow/DatasetUpload";
import {
  PlannerRequirements,
  PlannerResults,
} from "../components/workflow/PlannerResults";
import { TrainingResults } from "../components/workflow/TrainingResults";
import { WorkflowStrip } from "../components/workflow/WorkflowStrip";
import { ExperimentHistory } from "../features/experiments/ExperimentHistory";
import { ModelList } from "../features/models/ModelList";
import { ProjectDashboard } from "../features/projects/ProjectDashboard";

export function AppRoutes({
  view,
  activeProject,
  dashboard,
  steps,
  activeStep,
  file,
  target,
  requirement,
  profile,
  plan,
  planProgress,
  compliance,
  compiled,
  approved,
  trainingResult,
  experimentName,
  runs,
  selectedRun,
  models,
  modelDisposition,
  activeDeployment,
  isPollingDeployment,
  deploymentPollError,
  busy,
  onSelectFile,
  onChangeTarget,
  onChangeRequirement,
  onAnalyze,
  onGeneratePlan,
  onToggleApproved,
  onCompile,
  onChangeExperimentName,
  onTrain,
  onDeploy,
  onKeepSaved,
  onCheckDeployment,
  onCopyEndpoint,
  onViewExperiments,
  onRefreshRuns,
  onOpenRun,
  onRefreshModels,
  onRefreshDashboard,
  onStartPipeline,
  onDeleteDeployment,
  onInspectProjectRun,
}) {
  if (view === "dashboard") {
    return (
      <ProjectDashboard
        project={activeProject}
        dashboard={dashboard}
        busy={busy}
        onRefreshDashboard={onRefreshDashboard}
        onStartPipeline={onStartPipeline}
        onDeleteDeployment={onDeleteDeployment}
        onInspectRun={onInspectProjectRun}
      />
    );
  }

  if (view === "artifacts") {
    const artifacts = [
      ["DatasetProfile", profile],
      ["PlannerResult & Attempts", plan],
      ["ComplianceResult", compliance],
      ["CompiledPipeline summary", compiled],
      ["TrainingResult", trainingResult],
    ];
    return (
      <Panel title="Pipeline artifacts" icon={GitBranch}>
        <p className="panel-description">
          Inspect the structured outputs produced by each AIForge module.
        </p>
        {artifacts.map(([name, artifact]) => (
          <details className="artifact-details artifact-row" key={name}>
            <summary>
              {name}
              <span className="artifact-state">
                {artifact ? "Available" : "Not generated"}
              </span>
              <ChevronRight size={15} />
            </summary>
            {artifact ? (
              <JsonView value={artifact} />
            ) : (
              <p className="hint">
                Run the corresponding workflow step to generate this artifact.
              </p>
            )}
          </details>
        ))}
      </Panel>
    );
  }

  if (view === "experiments") {
    return (
      <ExperimentHistory
        experimentName={experimentName}
        runs={runs}
        selectedRun={selectedRun}
        busy={busy}
        onRefresh={onRefreshRuns}
        onOpenRun={onOpenRun}
      />
    );
  }

  if (view === "models") {
    return (
      <ModelList models={models} busy={busy} onRefresh={onRefreshModels} />
    );
  }

  const columns = profile?.columns || [];
  const compliancePassed = compliance?.approved === true;
  const needsHumanApproval = compliance?.requires_human_approval === true;

  return (
    <>
      <WorkflowStrip steps={steps} activeStep={activeStep} />

      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon purple">
            <Database size={18} />
          </div>
          <div>
            <span>DATASET ROWS</span>
            <strong>{profile?.dataset?.rows?.toLocaleString() ?? "—"}</strong>
            <small>{profile ? "Analyzed dataset" : "Awaiting upload"}</small>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon blue">
            <GitBranch size={18} />
          </div>
          <div>
            <span>FEATURE COLUMNS</span>
            <strong>{profile ? columns.length : "—"}</strong>
            <small>{profile ? "Detected columns" : "Awaiting analysis"}</small>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon green">
            <ShieldCheck size={18} />
          </div>
          <div>
            <span>POLICY STATUS</span>
            <strong className="stat-status">
              {!compliance
                ? "Pending"
                : compliancePassed
                  ? needsHumanApproval
                    ? "Review"
                    : "Passed"
                  : "Blocked"}
            </strong>
            <small>
              {!compliance
                ? "Automatic on plan"
                : `${(compliance.errors || []).length} error(s)`}
            </small>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon orange">
            <Cpu size={18} />
          </div>
          <div>
            <span>PIPELINE STATUS</span>
            <strong className="stat-status">
              {trainingResult ? "Trained" : compiled ? "Compiled" : "Draft"}
            </strong>
            <small>
              {trainingResult
                ? "Run logged to MLflow"
                : compiled
                  ? "Ready for training"
                  : "Not compiled"}
            </small>
          </div>
        </div>
      </div>

      <div className="content-grid">
        <div className="left-column">
          <DatasetUpload
            file={file}
            target={target}
            profile={profile}
            busy={busy}
            onSelectFile={onSelectFile}
            onChangeTarget={onChangeTarget}
            onAnalyze={onAnalyze}
          />

          <PlannerRequirements
            profile={profile}
            requirement={requirement}
            plan={plan}
            planProgress={planProgress}
            busy={busy}
            onChangeRequirement={onChangeRequirement}
            onGeneratePlan={onGeneratePlan}
          />
        </div>

        <div className="right-column">
          <DatasetProfile profile={profile} />
          <ComplianceStatus
            plan={plan}
            compliance={compliance}
            planProgress={planProgress}
            busy={busy}
          />
        </div>
      </div>

      <PlannerResults
        plan={plan}
        compliance={compliance}
        approved={approved}
        busy={busy}
        onToggleApproved={onToggleApproved}
        onCompile={onCompile}
      />

      <CompiledPipeline compiled={compiled} />

      <TrainingResults
        compiled={compiled}
        file={file}
        approved={approved}
        experimentName={experimentName}
        trainingResult={trainingResult}
        busy={busy}
        modelDisposition={modelDisposition}
        activeDeployment={activeDeployment}
        isPollingDeployment={isPollingDeployment}
        deploymentPollError={deploymentPollError}
        onChangeExperimentName={onChangeExperimentName}
        onTrain={onTrain}
        onDeploy={onDeploy}
        onKeepSaved={onKeepSaved}
        onCheckDeployment={onCheckDeployment}
        onCopyEndpoint={onCopyEndpoint}
        onViewExperiments={onViewExperiments}
      />
    </>
  );
}

import { useCallback, useEffect, useState } from "react";
import { Cpu, Database, Play, ShieldCheck, Sparkles } from "lucide-react";
import { LoadingState } from "../components/common/LoadingState";
import { MainLayout } from "../components/layout/MainLayout";
import { Login } from "../features/auth/Login";
import { Register } from "../features/auth/Register";
import { ProjectList } from "../features/projects/ProjectList";
import { useAuth } from "../hooks/useAuth";
import {
  TERMINAL_DEPLOYMENT_STATUSES,
  useDeploymentPolling,
} from "../hooks/useDeploymentPolling";
import { useProjects } from "../hooks/useProjects";
import { API_BASE_URL } from "../services/api";
import {
  deleteDeployment,
  deployModelRequest,
  getDeploymentStatus,
} from "../services/deploymentService";
import {
  getExperimentRun,
  listExperimentRuns,
} from "../services/experimentService";
import { listRegisteredModels, registerModel } from "../services/modelService";
import {
  analyzeDataset,
  compilePipeline,
  generatePlan,
  getPlanStatus,
  trainPipeline,
} from "../services/pipelineService";
import { AppRoutes } from "./AppRoutes";

export default function App() {
  const { user, initializing, isAuthenticated, login, register, logout } =
    useAuth();
  const {
    projects,
    activeProject,
    dashboard,
    loadingProjects,
    loadProjects,
    loadDashboard,
    createProject,
    openProject,
    setActiveProject,
    resetProjects,
  } = useProjects();
  const [authMode, setAuthMode] = useState("login");
  const [file, setFile] = useState(null);
  const [target, setTarget] = useState("");
  const [requirement, setRequirement] = useState(
    "Build a reliable machine learning model to predict the target column."
  );
  const [profile, setProfile] = useState(null);
  const [plan, setPlan] = useState(null);
  const [planProgress, setPlanProgress] = useState(null);
  const [compliance, setCompliance] = useState(null);
  const [compiled, setCompiled] = useState(null);
  const [approved, setApproved] = useState(false);
  const [trainingResult, setTrainingResult] = useState(null);
  const [registeredModel, setRegisteredModel] = useState(null);
  const [deploymentInfo, setDeploymentInfo] = useState(null);
  const [modelDisposition, setModelDisposition] = useState("");
  const [runs, setRuns] = useState([]);
  const [selectedRun, setSelectedRun] = useState(null);
  const [models, setModels] = useState([]);
  const [experimentName, setExperimentName] = useState("aiforge");
  const [activeStep, setActiveStep] = useState(0);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [view, setView] = useState("dashboard");

  useEffect(() => {
    if (isAuthenticated) {
      loadProjects().catch(() => {});
    }
  }, [isAuthenticated, loadProjects]);

  const handleDeploymentPollUpdate = useCallback((updated) => {
    setDeploymentInfo(updated);
    if (updated?.status === "READY") {
      setModelDisposition("deployed");
    } else if (updated?.status === "FAILED") {
      setModelDisposition("failed");
    } else if (updated?.status === "TIMEOUT") {
      setModelDisposition("timeout");
    }
  }, []);

  const {
    deployment: polledDeployment,
    isPolling: isPollingDeployment,
    pollError: deploymentPollError,
    refreshNow: refreshDeploymentPolling,
  } = useDeploymentPolling({
    apiBase: API_BASE_URL,
    deploymentName: deploymentInfo?.deployment_name,
    namespace: deploymentInfo?.namespace || "default",
    initialDeployment: deploymentInfo,
    onUpdate: handleDeploymentPollUpdate,
  });

  const activeDeployment = polledDeployment || deploymentInfo;

  async function runAction(label, action) {
    setBusy(label);
    setError("");
    try {
      await action();
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setBusy("");
    }
  }

  function resetDownstream() {
    setPlan(null);
    setPlanProgress(null);
    setRegisteredModel(null);
    setDeploymentInfo(null);
    setModelDisposition("");
    setCompliance(null);
    setCompiled(null);
    setApproved(false);
    setTrainingResult(null);
    setSelectedRun(null);
  }

  function handleSelectFile(nextFile) {
    setFile(nextFile);
    setProfile(null);
    resetDownstream();
  }

  function handleAnalyze() {
    if (!file) {
      setError("Choose a CSV file first.");
      return;
    }
    return runAction("analyze", async () => {
      const result = await analyzeDataset(file, target);
      setProfile(result);
      resetDownstream();
      setActiveStep(1);
      setView("overview");
    });
  }

  function handleGeneratePlan() {
    if (!profile) return;
    return runAction("plan", async () => {
      const requestId =
        typeof crypto !== "undefined" && crypto.randomUUID
          ? crypto.randomUUID()
          : `plan-${Date.now()}`;

      setPlan(null);
      setCompliance(null);
      setCompiled(null);
      setApproved(false);
      setTrainingResult(null);
      setPlanProgress({
        stage: "GENERATING_PLAN",
        attempt_number: 1,
        max_attempts: 2,
        message: "Generating initial TrainingSpec from dataset profile.",
      });
      setActiveStep(2);

      let polling = true;
      const pollTimer = window.setInterval(async () => {
        if (!polling) return;
        try {
          const snapshot = await getPlanStatus(requestId);
          if (polling && snapshot?.stage) {
            setPlanProgress(snapshot);
          }
        } catch {
          // Ignore 404 before backend registers initial stage.
        }
      }, 600);

      try {
        const result = await generatePlan({
          datasetProfile: profile,
          userRequirement: requirement,
          requestId,
        });

        setPlan(result);
        setCompliance(result.compliance || null);
        setPlanProgress({
          stage: result.status,
          attempt_number: result.attempts_used || 1,
          max_attempts: result.max_attempts || 2,
          message:
            result.status === "COMPLIANT"
              ? "TrainingSpec passed automatic compliance checks."
              : result.status === "REQUIRES_APPROVAL"
                ? "Compliance requires additional human approval."
                : "TrainingSpec was rejected after compliance revision.",
        });
        setActiveStep(result.status === "COMPLIANT" ? 3 : 2);
      } finally {
        polling = false;
        window.clearInterval(pollTimer);
      }
    });
  }

  function handleToggleApproved(checked) {
    setApproved(checked);
    setCompiled(null);
    setTrainingResult(null);
  }

  function handleCompile() {
    if (!plan?.proposed_spec || !approved) return;
    return runAction("compile", async () => {
      const result = await compilePipeline({
        spec: plan.proposed_spec,
        userApproved: true,
      });
      setCompiled(result);
      setActiveStep(4);
    });
  }

  async function loadRuns(projectIdOverride = activeProject?.id) {
    const result = await listExperimentRuns(experimentName, projectIdOverride);
    setRuns(result.runs || []);
    return result.runs || [];
  }

  async function loadModels(projectIdOverride = activeProject?.id) {
    const result = await listRegisteredModels(projectIdOverride);
    setModels(result.models || []);
    return result.models || [];
  }

  function handleTrain() {
    if (!file || !plan?.proposed_spec || !compiled || !approved) return;
    return runAction("train", async () => {
      const result = await trainPipeline({
        file,
        spec: plan.proposed_spec,
        userApproved: true,
        experimentName,
        projectId: activeProject?.id || null,
      });
      setTrainingResult(result);
      setActiveStep(5);
      await loadRuns();
      if (activeProject?.id) {
        await loadDashboard(activeProject.id);
      }
    });
  }

  function handleDeploy({ retry = false } = {}) {
    const runId = trainingResult?.tracking?.run_id;
    if (!runId) {
      setError("The training run ID is missing.");
      return;
    }

    if (
      activeDeployment?.status &&
      !TERMINAL_DEPLOYMENT_STATUSES.has(activeDeployment.status)
    ) {
      return;
    }

    return runAction("deploy", async () => {
      let created = null;
      setModelDisposition("deploying");

      try {
        const deploymentName =
          activeDeployment?.deployment_name || `aiforge-${runId.slice(0, 8)}`;
        const namespace = activeDeployment?.namespace || "default";

        if (retry && activeDeployment?.deployment_name) {
          try {
            await deleteDeployment(deploymentName, namespace);
          } catch {
            // Ignore 404 when staging failed prior to InferenceService creation.
          }
          setDeploymentInfo(null);
        }

        let model = registeredModel;
        if (!model) {
          const experimentSlug =
            experimentName
              .toLowerCase()
              .replace(/[^a-z0-9-]+/g, "-")
              .replace(/^-+|-+$/g, "")
              .slice(0, 40) || "model";

          model = await registerModel({
            runId,
            modelName: `aiforge-${experimentSlug}-${runId.slice(0, 8)}`,
            description: `AIForge model trained in experiment ${experimentName}.`,
          });
          setRegisteredModel(model);
        }

        created = await deployModelRequest({
          modelName: model.name,
          version: Number(model.version),
          deploymentName,
          namespace,
        });

        setDeploymentInfo(created);
        if (created.status === "READY") {
          setModelDisposition("deployed");
        } else if (created.status === "FAILED") {
          setModelDisposition("failed");
        } else if (created.status === "TIMEOUT") {
          setModelDisposition("timeout");
        }
      } catch (err) {
        if (!created) {
          setModelDisposition("");
        }
        throw err;
      }
    });
  }

  function handleKeepSaved() {
    setModelDisposition("saved");
    setError("");
  }

  function handleCheckDeployment() {
    if (!activeDeployment?.deployment_name) return;
    return runAction("deployment-status", async () => {
      const result = await getDeploymentStatus(
        activeDeployment.deployment_name,
        activeDeployment.namespace || "default"
      );
      handleDeploymentPollUpdate(result);
      if (!TERMINAL_DEPLOYMENT_STATUSES.has(result.status)) {
        refreshDeploymentPolling();
      }
    });
  }

  async function handleCopyEndpoint() {
    if (!activeDeployment?.endpoint) return;
    await navigator.clipboard.writeText(activeDeployment.endpoint);
  }

  function handleNavigate(nextView) {
    setView(nextView);
    if (nextView === "dashboard" && activeProject?.id) {
      runAction("refresh-dashboard", () => loadDashboard(activeProject.id));
    } else if (nextView === "experiments") {
      runAction("refresh-runs", () => loadRuns());
    } else if (nextView === "models") {
      runAction("refresh-models", () => loadModels());
    }
  }

  function handleOpenProject(project) {
    return runAction("open-project", async () => {
      setFile(null);
      setProfile(null);
      resetDownstream();
      setRuns([]);
      setModels([]);
      await openProject(project);
      setView("dashboard");
    });
  }

  function handleSwitchProject() {
    setActiveProject(null);
    setView("dashboard");
    loadProjects().catch(() => {});
  }

  function handleDeleteProjectDeployment(deploymentName, namespace) {
    return runAction("delete-deployment", async () => {
      await deleteDeployment(deploymentName, namespace);
      if (activeProject?.id) {
        await loadDashboard(activeProject.id);
      }
    });
  }

  function handleInspectProjectRun(runId) {
    setView("experiments");
    return runAction("run-details", async () => {
      await loadRuns();
      const result = await getExperimentRun(runId);
      setSelectedRun(result);
    });
  }

  function handleOpenRun(runId) {
    return runAction("run-details", async () => {
      const result = await getExperimentRun(runId);
      setSelectedRun(result);
    });
  }

  async function handleLogout() {
    setFile(null);
    setProfile(null);
    resetDownstream();
    resetProjects();
    setRuns([]);
    setModels([]);
    setError("");
    setView("dashboard");
    await logout();
  }

  if (initializing) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <LoadingState message="Restoring your AIForge session..." />
        </div>
      </div>
    );
  }

  if (!isAuthenticated) {
    return authMode === "register" ? (
      <Register
        onRegister={register}
        onSwitchToLogin={() => setAuthMode("login")}
      />
    ) : (
      <Login
        onLogin={login}
        onSwitchToRegister={() => setAuthMode("register")}
      />
    );
  }

  if (!activeProject) {
    return (
      <ProjectList
        user={user}
        projects={projects}
        loading={loadingProjects}
        onCreateProject={createProject}
        onOpenProject={handleOpenProject}
        onRefresh={() => loadProjects().catch(() => {})}
        onLogout={handleLogout}
      />
    );
  }

  const steps = [
    { label: "Dataset", icon: Database, done: !!profile },
    { label: "Planning", icon: Sparkles, done: !!plan },
    { label: "Compliance", icon: ShieldCheck, done: !!compliance },
    { label: "Compilation", icon: Cpu, done: !!compiled },
    { label: "Execution", icon: Play, done: !!trainingResult },
  ];

  return (
    <MainLayout
      view={view}
      user={user}
      activeProject={activeProject}
      onSwitchProject={handleSwitchProject}
      onLogout={handleLogout}
      onNavigate={handleNavigate}
      steps={steps}
      sidebarStatusText={
        trainingResult ? "MLflow run recorded" : "API-driven · Ready"
      }
      error={error}
      onClearError={() => setError("")}
    >
      <AppRoutes
        view={view}
        activeProject={activeProject}
        dashboard={dashboard}
        steps={steps}
        activeStep={activeStep}
        file={file}
        target={target}
        requirement={requirement}
        profile={profile}
        plan={plan}
        planProgress={planProgress}
        compliance={compliance}
        compiled={compiled}
        approved={approved}
        trainingResult={trainingResult}
        experimentName={experimentName}
        runs={runs}
        selectedRun={selectedRun}
        models={models}
        modelDisposition={modelDisposition}
        activeDeployment={activeDeployment}
        isPollingDeployment={isPollingDeployment}
        deploymentPollError={deploymentPollError}
        busy={busy}
        onSelectFile={handleSelectFile}
        onChangeTarget={setTarget}
        onChangeRequirement={setRequirement}
        onAnalyze={handleAnalyze}
        onGeneratePlan={handleGeneratePlan}
        onToggleApproved={handleToggleApproved}
        onCompile={handleCompile}
        onChangeExperimentName={setExperimentName}
        onTrain={handleTrain}
        onDeploy={handleDeploy}
        onKeepSaved={handleKeepSaved}
        onCheckDeployment={handleCheckDeployment}
        onCopyEndpoint={handleCopyEndpoint}
        onViewExperiments={() => handleNavigate("experiments")}
        onRefreshRuns={() => runAction("refresh-runs", () => loadRuns())}
        onOpenRun={handleOpenRun}
        onRefreshModels={() => runAction("refresh-models", () => loadModels())}
        onRefreshDashboard={() =>
          runAction("refresh-dashboard", () => loadDashboard(activeProject.id))
        }
        onStartPipeline={() => setView("overview")}
        onDeleteDeployment={handleDeleteProjectDeployment}
        onInspectProjectRun={handleInspectProjectRun}
      />
    </MainLayout>
  );
}

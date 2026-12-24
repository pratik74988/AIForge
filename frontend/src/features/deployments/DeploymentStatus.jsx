import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronRight,
  CloudUpload,
  LoaderCircle,
  RefreshCw,
} from "lucide-react";
import { TERMINAL_DEPLOYMENT_STATUSES } from "../../hooks/useDeploymentPolling";
import { Button } from "../../components/common/Button";
import { JsonView } from "../../components/common/JsonView";

export function DeploymentStatus({
  modelDisposition,
  activeDeployment,
  isPollingDeployment,
  deploymentPollError,
  busy,
  onDeploy,
  onKeepSaved,
  onCheckDeployment,
  onCopyEndpoint,
}) {
  const isActive =
    modelDisposition === "deploying" ||
    (activeDeployment &&
      !TERMINAL_DEPLOYMENT_STATUSES.has(activeDeployment.status));

  return (
    <>
      {!modelDisposition && (
        <div className="deployment-choice">
          <div className="deployment-choice-heading">
            <CloudUpload size={21} />
            <div>
              <strong>Your model is ready. What next?</strong>
              <span>Deploy it for predictions or keep it saved in MLflow.</span>
            </div>
          </div>

          <div className="deployment-choice-actions">
            <Button
              disabled={!!busy}
              loading={busy === "deploy"}
              icon={CloudUpload}
              onClick={() => onDeploy({ retry: false })}
            >
              Deploy model
            </Button>

            <Button
              variant="secondary"
              disabled={!!busy}
              icon={Check}
              onClick={onKeepSaved}
            >
              Keep model saved
            </Button>
          </div>
        </div>
      )}

      {modelDisposition === "saved" && (
        <div className="deployment-result saved">
          <CheckCircle2 size={20} />
          <div>
            <strong>Model saved successfully</strong>
            <span>
              Your model, metrics and artifacts are stored in MLflow. You can
              register and deploy it later.
            </span>
          </div>
        </div>
      )}

      {isActive && (
        <div className="deployment-result deploying">
          <LoaderCircle className="spin" size={20} />
          <div>
            <strong>
              {activeDeployment?.status === "STAGING"
                ? "Staging model artifacts"
                : activeDeployment?.status === "DEPLOYING"
                  ? "Deploying KServe predictor"
                  : "Deploying your model"}
            </strong>
            <span>
              {activeDeployment?.status_message ||
                "AIForge is staging your model and provisioning its KServe predictor."}
            </span>
            {activeDeployment?.deployment_name && (
              <small>
                Deployment: {activeDeployment.deployment_name} · Status:{" "}
                {activeDeployment.status || "PENDING"}
                {isPollingDeployment ? " · Auto-polling" : ""}
              </small>
            )}
            {deploymentPollError && (
              <small className="deployment-error-text">
                Polling paused: {deploymentPollError}
              </small>
            )}
          </div>
        </div>
      )}

      {activeDeployment?.status === "READY" && (
        <div className="deployment-result deployed">
          <CheckCircle2 size={21} />
          <div>
            <strong>Model deployed successfully</strong>
            <span>Your model is ready to receive inference requests.</span>

            <div className="endpoint-box">
              <small>INFERENCE ENDPOINT</small>
              <code>{activeDeployment.endpoint || "Endpoint not provided"}</code>
              {activeDeployment.endpoint && (
                <Button
                  variant="secondary"
                  icon={Check}
                  onClick={onCopyEndpoint}
                >
                  Copy endpoint
                </Button>
              )}
            </div>

            <small>
              Model: {activeDeployment.model_name} · Version:{" "}
              {activeDeployment.model_version}
            </small>
          </div>
        </div>
      )}

      {activeDeployment?.status === "FAILED" && (
        <div className="deployment-result failed">
          <AlertTriangle size={21} />
          <div>
            <strong>Model deployment failed</strong>
            <span>
              {activeDeployment.failure_reason ||
                activeDeployment.status_message ||
                "KServe reported that the deployment failed."}
            </span>
            <small>
              Deployment: {activeDeployment.deployment_name} · Status: FAILED
            </small>
          </div>
        </div>
      )}

      {activeDeployment?.status === "TIMEOUT" && (
        <div className="deployment-result timeout">
          <AlertTriangle size={21} />
          <div>
            <strong>Deployment timed out</strong>
            <span>
              {activeDeployment.failure_reason ||
                activeDeployment.status_message ||
                "The deployment did not become ready within the allotted time."}
            </span>
            <small>
              Deployment: {activeDeployment.deployment_name} · Status: TIMEOUT
            </small>
          </div>
        </div>
      )}

      {activeDeployment &&
        !TERMINAL_DEPLOYMENT_STATUSES.has(activeDeployment.status) &&
        deploymentPollError && (
          <Button
            variant="secondary"
            fullWidth
            disabled={!!busy}
            loading={busy === "deployment-status"}
            icon={RefreshCw}
            onClick={onCheckDeployment}
          >
            Resume status check
          </Button>
        )}

      {(activeDeployment?.status === "FAILED" ||
        activeDeployment?.status === "TIMEOUT") && (
        <Button
          variant="secondary"
          fullWidth
          disabled={!!busy || isPollingDeployment}
          icon={RefreshCw}
          onClick={() => onDeploy({ retry: true })}
        >
          Retry deployment
        </Button>
      )}

      {activeDeployment && (
        <details className="artifact-details">
          <summary>
            Deployment Logs &amp; Technical Metadata <ChevronRight size={15} />
          </summary>
          <JsonView value={activeDeployment} />
        </details>
      )}
    </>
  );
}

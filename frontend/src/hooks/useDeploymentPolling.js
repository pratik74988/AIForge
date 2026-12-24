import { useCallback, useEffect, useRef, useState } from "react";
import { buildAuthHeaders } from "../services/api";

export const TERMINAL_DEPLOYMENT_STATUSES = new Set([
  "READY",
  "FAILED",
  "TIMEOUT",
]);

const DEFAULT_MAX_ATTEMPTS = 60;
const INITIAL_DELAY_MS = 2000;
const MAX_DELAY_MS = 6000;
const MAX_CONSECUTIVE_ERRORS = 4;

/**
 * Reusable deployment status polling hook with bounded backoff and unmount cleanup.
 */
export function useDeploymentPolling({
  apiBase,
  deploymentName,
  namespace = "default",
  initialDeployment = null,
  onUpdate,
  maxAttempts = DEFAULT_MAX_ATTEMPTS,
}) {
  const currentKey = deploymentName
    ? `${namespace}:${deploymentName}:${initialDeployment?.deployment_id || ""}`
    : "";

  const [polledState, setPolledState] = useState({
    key: "",
    deployment: null,
    error: "",
  });
  const [refreshTick, setRefreshTick] = useState(0);

  const onUpdateRef = useRef(onUpdate);
  useEffect(() => {
    onUpdateRef.current = onUpdate;
  }, [onUpdate]);

  const deployment =
    polledState.key === currentKey && polledState.deployment
      ? polledState.deployment
      : initialDeployment;
  const pollError = polledState.key === currentKey ? polledState.error : "";

  const deploymentRef = useRef(deployment);
  useEffect(() => {
    deploymentRef.current = deployment;
  }, [deployment]);

  const status = deployment?.status;
  const isTerminal = !status || TERMINAL_DEPLOYMENT_STATUSES.has(status);
  const isPolling = Boolean(deploymentName && !isTerminal && !pollError);

  const refreshNow = useCallback(() => {
    setPolledState((prev) => ({
      ...prev,
      key: currentKey,
      error: "",
    }));
    setRefreshTick((tick) => tick + 1);
  }, [currentKey]);

  useEffect(() => {
    if (!deploymentName || isTerminal || pollError) {
      return undefined;
    }

    let cancelled = false;
    let timerId = null;
    let currentController = null;
    let attempt = 0;
    let consecutiveErrors = 0;
    let delayMs = INITIAL_DELAY_MS;

    async function pollOnce() {
      if (cancelled) return;

      if (attempt >= maxAttempts) {
        const base = deploymentRef.current;
        const timedOut = base
          ? {
              ...base,
              status: "TIMEOUT",
              failure_reason:
                base.failure_reason ||
                "Status polling timed out before deployment became ready.",
            }
          : null;

        setPolledState({
          key: currentKey,
          deployment: timedOut,
          error: "",
        });
        if (timedOut && onUpdateRef.current) {
          onUpdateRef.current(timedOut);
        }
        return;
      }

      attempt += 1;
      currentController = new AbortController();

      try {
        const url =
          `${apiBase}/api/deployments/${encodeURIComponent(deploymentName)}` +
          `?namespace=${encodeURIComponent(namespace)}`;
        const response = await fetch(url, {
          signal: currentController.signal,
          headers: buildAuthHeaders(),
        });
        const body = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(
            typeof body.detail === "string"
              ? body.detail
              : "Could not retrieve deployment status."
          );
        }

        if (cancelled) return;

        consecutiveErrors = 0;
        setPolledState({
          key: currentKey,
          deployment: body,
          error: "",
        });
        if (onUpdateRef.current) {
          onUpdateRef.current(body);
        }

        if (TERMINAL_DEPLOYMENT_STATUSES.has(body.status)) {
          return;
        }

        delayMs = Math.min(Math.round(delayMs * 1.3), MAX_DELAY_MS);
      } catch (err) {
        if (cancelled || err?.name === "AbortError") {
          return;
        }

        consecutiveErrors += 1;
        if (consecutiveErrors >= MAX_CONSECUTIVE_ERRORS) {
          setPolledState((prev) => ({
            key: currentKey,
            deployment:
              prev.key === currentKey ? prev.deployment : deploymentRef.current,
            error:
              err?.message || "Lost connection while polling deployment status.",
          }));
          return;
        }

        delayMs = Math.min(Math.round(delayMs * 1.5), MAX_DELAY_MS);
      }

      if (!cancelled) {
        timerId = window.setTimeout(pollOnce, delayMs);
      }
    }

    timerId = window.setTimeout(pollOnce, INITIAL_DELAY_MS);

    return () => {
      cancelled = true;
      if (timerId !== null) {
        window.clearTimeout(timerId);
      }
      if (currentController) {
        currentController.abort();
      }
    };
  }, [
    apiBase,
    currentKey,
    deploymentName,
    isTerminal,
    maxAttempts,
    namespace,
    pollError,
    refreshTick,
  ]);

  return {
    deployment,
    isPolling,
    pollError,
    refreshNow,
  };
}

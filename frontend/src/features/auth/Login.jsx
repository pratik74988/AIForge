import { useState } from "react";
import { AlertTriangle, LogIn, Workflow } from "lucide-react";
import { Button } from "../../components/common/Button";

export function Login({ onLogin, onSwitchToRegister }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      await onLogin({ email, password });
    } catch (err) {
      setError(err.message || "Sign in failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="auth-shell">
      <div className="auth-card">
        <div className="brand auth-brand">
          <div className="brand-mark">
            <Workflow size={22} />
          </div>
          <div>
            <strong>
              AI<span>Forge</span>
            </strong>
            <small>ML WORKFLOW STUDIO</small>
          </div>
        </div>

        <h2>Sign in to your workspace</h2>
        <p className="panel-description">
          Access your projects, experiment runs, registered models, and KServe
          deployments.
        </p>

        {error && (
          <div className="error-banner">
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <label className="field-label" htmlFor="login-email">
            EMAIL
          </label>
          <input
            id="login-email"
            type="email"
            required
            autoComplete="email"
            className="text-input"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
          />

          <label className="field-label" htmlFor="login-password">
            PASSWORD
          </label>
          <input
            id="login-password"
            type="password"
            required
            autoComplete="current-password"
            className="text-input"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Enter your password"
          />

          <Button
            type="submit"
            fullWidth
            loading={submitting}
            icon={LogIn}
          >
            Sign in
          </Button>
        </form>

        <p className="auth-switch">
          Need an account?{" "}
          <button
            type="button"
            className="link-button"
            onClick={onSwitchToRegister}
          >
            Create an account
          </button>
        </p>
      </div>
    </div>
  );
}

import { useState } from "react";
import { AlertTriangle, UserPlus, Workflow } from "lucide-react";
import { Button } from "../../components/common/Button";

export function Register({ onRegister, onSwitchToLogin }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    if (password.length < 8) {
      setError("Password must be at least 8 characters long.");
      return;
    }
    if (password !== confirmPassword) {
      setError("Passwords do not match.");
      return;
    }
    setSubmitting(true);
    try {
      await onRegister({ email, password });
    } catch (err) {
      setError(err.message || "Registration failed.");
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

        <h2>Create your AIForge account</h2>
        <p className="panel-description">
          Your projects, training runs, models, and deployments are isolated to
          your account.
        </p>

        {error && (
          <div className="error-banner">
            <AlertTriangle size={16} />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <label className="field-label" htmlFor="register-email">
            EMAIL
          </label>
          <input
            id="register-email"
            type="email"
            required
            autoComplete="email"
            className="text-input"
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
          />

          <label className="field-label" htmlFor="register-password">
            PASSWORD (MIN 8 CHARACTERS)
          </label>
          <input
            id="register-password"
            type="password"
            required
            minLength={8}
            autoComplete="new-password"
            className="text-input"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Create a strong password"
          />

          <label className="field-label" htmlFor="register-confirm">
            CONFIRM PASSWORD
          </label>
          <input
            id="register-confirm"
            type="password"
            required
            minLength={8}
            autoComplete="new-password"
            className="text-input"
            value={confirmPassword}
            onChange={(e) => setConfirmPassword(e.target.value)}
            placeholder="Repeat your password"
          />

          <Button
            type="submit"
            fullWidth
            loading={submitting}
            icon={UserPlus}
          >
            Create account
          </Button>
        </form>

        <p className="auth-switch">
          Already have an account?{" "}
          <button
            type="button"
            className="link-button"
            onClick={onSwitchToLogin}
          >
            Sign in
          </button>
        </p>
      </div>
    </div>
  );
}

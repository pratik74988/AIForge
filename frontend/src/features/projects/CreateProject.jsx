import { useState } from "react";
import { AlertTriangle, FolderPlus } from "lucide-react";
import { Button } from "../../components/common/Button";
import { Modal } from "../../components/common/Modal";

export function CreateProject({ open, onClose, onCreate }) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e) {
    e.preventDefault();
    if (!name.trim()) {
      setError("Project name is required.");
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      await onCreate({ name: name.trim(), description: description.trim() });
      setName("");
      setDescription("");
      onClose();
    } catch (err) {
      setError(err.message || "Could not create project.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <Modal
      open={open}
      title="Create new project"
      onClose={onClose}
      footer={
        <>
          <Button variant="secondary" onClick={onClose} disabled={submitting}>
            Cancel
          </Button>
          <Button
            icon={FolderPlus}
            loading={submitting}
            onClick={handleSubmit}
          >
            Create project
          </Button>
        </>
      }
    >
      {error && (
        <div className="error-banner">
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <label className="field-label" htmlFor="project-name">
          PROJECT NAME
        </label>
        <input
          id="project-name"
          className="text-input"
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. Customer Churn Prediction"
          maxLength={150}
          required
        />

        <label className="field-label" htmlFor="project-description">
          DESCRIPTION <span className="optional">OPTIONAL</span>
        </label>
        <textarea
          id="project-description"
          className="text-input requirement-input"
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          placeholder="Short summary of the ML objective or dataset."
          maxLength={2000}
        />
      </form>
    </Modal>
  );
}

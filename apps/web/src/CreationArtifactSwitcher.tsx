import { useState } from "react";
import { Button, Field, Input, StatusBadge } from "./StudioPrimitives";
import type { CreationArtifact, CreationMedia } from "./api/creationArtifactsClient";

export interface CreationArtifactSwitcherProps {
  artifacts: CreationArtifact[];
  activeId?: string;
  busy?: boolean;
  error?: string;
  onSelect: (artifact: CreationArtifact) => void;
  onCreate: (media: CreationMedia) => void;
  onRename: (artifact: CreationArtifact, label: string) => void;
}

function statusTone(status: string): "ready" | "active" | "warning" | "quiet" {
  if (["succeeded", "validated", "applied", "edited"].includes(status)) return "ready";
  if (["queued", "running"].includes(status)) return "active";
  if (["failed", "cancelled", "quarantined"].includes(status)) return "warning";
  return "quiet";
}

function statusLabel(status: string): string {
  if (["edited", "validated", "applied", "succeeded"].includes(status)) return "Ready";
  if (["queued", "running"].includes(status)) return status === "running" ? "Generating" : "Queued";
  if (["failed", "quarantined"].includes(status)) return "Needs attention";
  if (status === "cancelled" || status === "rejected") return "Cancelled";
  return "Draft";
}

export function CreationArtifactSwitcher({ artifacts, activeId, busy = false, error, onSelect, onCreate, onRename }: CreationArtifactSwitcherProps) {
  const [renamingId, setRenamingId] = useState<string>();
  const [renameValue, setRenameValue] = useState("");
  const beginRename = (artifact: CreationArtifact) => {
    setRenamingId(artifact.id);
    setRenameValue(artifact.label);
  };
  const submitRename = (artifact: CreationArtifact) => {
    const next = renameValue.trim();
    if (next && next !== artifact.label) onRename(artifact, next);
    setRenamingId(undefined);
  };
  return (
    <section className="creation-artifact-switcher" aria-label="Creation documents">
      <div className="creation-artifact-switcher-heading">
        <div>
          <p className="eyebrow">PROJECT CREATIONS</p>
          <h2>Drafts</h2>
        </div>
        <div className="creation-artifact-actions">
          <Button variant="secondary" className="tiny" onClick={() => onCreate("image")} disabled={busy}>New image</Button>
          <Button variant="secondary" className="tiny" onClick={() => onCreate("video")} disabled={busy}>New video</Button>
        </div>
      </div>
      {error && <p className="creation-artifact-error" role="alert">{error}</p>}
      {artifacts.length === 0 ? (
        <p className="creation-artifact-empty">Create an Image or Video draft to keep a durable creative revision in this Project.</p>
      ) : (
        <ul className="creation-artifact-list">
          {artifacts.map((artifact) => {
            const selected = artifact.id === activeId;
            return (
              <li key={artifact.id} className={selected ? "active" : undefined}>
                <button type="button" className="creation-artifact-item" aria-pressed={selected} onClick={() => onSelect(artifact)} disabled={busy}>
                  <span className="creation-artifact-media" aria-hidden="true">{artifact.media === "image" ? "IMG" : "VID"}</span>
                  <span className="creation-artifact-copy">
                    <strong>{artifact.label}</strong>
                    <small>{artifact.media === "image" ? "Image draft" : "Video draft"}</small>
                  </span>
                  <StatusBadge tone={statusTone(artifact.status)}>{statusLabel(artifact.status)}</StatusBadge>
                </button>
                {selected && (renamingId === artifact.id ? (
                  <form className="creation-artifact-rename" onSubmit={(event) => { event.preventDefault(); submitRename(artifact); }}>
                    <Field label="Draft name" htmlFor={`rename-${artifact.id}`}>
                      <Input id={`rename-${artifact.id}`} value={renameValue} maxLength={160} onChange={(event) => setRenameValue(event.target.value)} autoFocus />
                    </Field>
                    <div><Button type="submit" variant="primary" className="tiny">Save</Button><Button type="button" variant="quiet" className="tiny" onClick={() => setRenamingId(undefined)}>Cancel</Button></div>
                  </form>
                ) : <button type="button" className="creation-artifact-rename-trigger" onClick={() => beginRename(artifact)}>Rename</button>)}
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

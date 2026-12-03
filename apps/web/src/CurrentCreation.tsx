import type { ReactNode } from "react";
import { Button, Field, StatusBadge, Textarea } from "./StudioPrimitives";
import { AssetMediaPreview } from "./Gallery";
import type { ProtectedMediaLoader } from "./Gallery";
import type { CreationArtifact, CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { Job } from "./api/types";

/**
 * Readiness for the single Project-level Generate action.  Artifact status is
 * durable document state, while this projection is the live capability/input
 * gate owned by the media composer.
 */
export interface PrimaryGenerateState {
  ready: boolean;
  reason?: string;
  artifactId?: string;
  revisionId?: string;
  revisionChecksum?: string;
}

export interface CurrentCreationProps {
  artifact?: CreationArtifact;
  prompt?: string;
  promptReady?: boolean;
  saveBlockReason?: string;
  onPromptChange?: (value: string) => void;
  onGenerate?: () => void | Promise<void>;
  primaryGenerateState?: PrimaryGenerateState;
  generationJob?: Job;
  onOpenAdvanced?: () => void;
  onOpenAssistant?: () => void;
  onSave?: () => void | Promise<void>;
  onSaveError?: (reason: unknown) => void;
  /** Output/prompt actions stay scoped to the current creation.  The shell
   * owns the labels while App owns the navigation/effect. */
  onOutputAction?: (action: CurrentCreationOutputAction, output?: CreationArtifactOutput) => void;
  loadAssetMedia?: ProtectedMediaLoader;
  busy?: boolean;
  children?: ReactNode;
}

export type CurrentCreationOutputAction =
  | "edit"
  | "variation"
  | "use-as-reference"
  | "create-video"
  | "open-canvas"
  | "add-storyboard"
  | "view-history";

function outputStatusLabel(status: string): string {
  if (["succeeded", "validated", "applied", "edited"].includes(status)) return "Output ready";
  if (["queued", "running"].includes(status)) return "Output in progress";
  if (["failed", "quarantined"].includes(status)) return "Output needs attention";
  if (status === "cancelled") return "Output cancelled";
  return "Output recorded";
}

function statusTone(status: string, primaryGenerateState?: PrimaryGenerateState): "ready" | "active" | "warning" | "quiet" {
  if (["edited", "validated", "applied"].includes(status) && primaryGenerateState?.ready !== true) return "warning";
  if (["succeeded", "validated", "applied", "edited"].includes(status)) return "ready";
  if (["queued", "running"].includes(status)) return "active";
  if (["failed", "cancelled", "quarantined"].includes(status)) return "warning";
  return "quiet";
}

function humanStatus(status: string, primaryGenerateState?: PrimaryGenerateState): string {
  // "edited" means that a durable revision exists; it does not prove that
  // the currently selected model, references, consent, and adapter are ready.
  // Only the live composer projection may expose the positive Generate state.
  if (["edited", "validated", "applied"].includes(status) && primaryGenerateState?.ready !== true) return "Not ready";
  if (status === "edited" || status === "validated" || status === "applied") return "Ready to generate";
  if (status === "queued") return "Queued";
  if (status === "running") return "Generating";
  if (status === "succeeded") return "Output ready";
  if (status === "failed" || status === "quarantined") return "Needs attention";
  if (status === "cancelled") return "Cancelled";
  return "Draft";
}

/**
 * Shared current-creation frame for Image and Video.  Media-specific forms
 * stay in their existing workspaces; this component owns only the common
 * semantic preview/prompt/action hierarchy.
 */
export function CurrentCreation({ artifact, prompt, promptReady = Boolean(prompt?.trim()), saveBlockReason, onPromptChange, onGenerate, primaryGenerateState, generationJob, onOpenAdvanced, onOpenAssistant, onSave, onSaveError, onOutputAction, loadAssetMedia, busy = false, children }: CurrentCreationProps) {
  const mediaLabel = artifact?.media === "video" ? "Video" : "Image";
  const outputCount = artifact?.outputCount ?? artifact?.outputIds.length ?? 0;
  const latestOutput = outputCount ? `${outputCount} saved output${outputCount === 1 ? "" : "s"}` : "No output yet";
  const latest = artifact?.latestOutput;
  const latestSuccessful = latest && ["succeeded", "validated", "applied", "edited"].includes(latest.status) ? latest : undefined;
  const referenceCount = artifact?.references.length ?? 0;
  const visibleSettings = artifact ? Object.keys(artifact.settings).filter((key) => !/(?:provider|model|workflow|adapter|profile|checksum|id$)/i.test(key)) : [];
  const bindableOutput = latestSuccessful?.media === "image" && Boolean(latestSuccessful.outputVersionId && latestSuccessful.assetId && latestSuccessful.checksum);
  const outputAction = (action: CurrentCreationOutputAction) => onOutputAction?.(action, latestSuccessful);
  // A readiness projection belongs to one concrete artifact revision.  Do
  // not carry a previous artifact's positive state across the switch while
  // the composer is still hydrating the newly selected document.
  const imagePrimaryStateRequired = artifact?.media === "image";
  const readinessMatchesArtifact = !imagePrimaryStateRequired
    || Boolean(primaryGenerateState
      && primaryGenerateState.artifactId
      && primaryGenerateState.revisionId
      && primaryGenerateState.revisionChecksum
      && primaryGenerateState.artifactId === artifact?.id
      && primaryGenerateState.revisionId === artifact?.revisionId
      && primaryGenerateState.revisionChecksum === artifact?.revisionChecksum);
  const generateReady = imagePrimaryStateRequired
    ? readinessMatchesArtifact && primaryGenerateState?.ready === true
    : readinessMatchesArtifact && primaryGenerateState?.ready !== false;
  const effectivePrimaryState = imagePrimaryStateRequired
    ? { ...(primaryGenerateState ?? { ready: false }), ready: generateReady }
    : primaryGenerateState;
  const generateDisabled = !promptReady || !generateReady;
  const generateReason = !promptReady
    ? "Enter a prompt before generating."
    : !readinessMatchesArtifact
      ? "Checking generation readiness for this Project revision."
      : primaryGenerateState?.ready === false
      ? primaryGenerateState.reason ?? "Generation is not ready yet."
      : undefined;
  const handleSave = () => {
    if (!onSave) return;
    try {
      // Keep rejected async saves on the visible in-product notice path. A
      // button handler cannot rely on React to observe a returned Promise.
      void Promise.resolve(onSave()).catch((reason: unknown) => onSaveError?.(reason));
    } catch (reason: unknown) {
      onSaveError?.(reason);
    }
  };
  return (
    <section className="current-creation" aria-label="Current Creation">
      <header className="current-creation-heading">
        <div>
          <p className="eyebrow">CURRENT CREATION</p>
          <h2>{artifact?.label ?? `New ${mediaLabel} draft`}</h2>
          <p className="current-creation-media">{mediaLabel} · {latestOutput}</p>
        </div>
        <StatusBadge tone={statusTone(artifact?.status ?? "draft", effectivePrimaryState)}>{humanStatus(artifact?.status ?? "draft", effectivePrimaryState)}</StatusBadge>
      </header>
      <dl className="current-creation-summary">
        <div><dt>References</dt><dd>{referenceCount ? `${referenceCount} bound` : "None yet"}</dd></div>
        <div><dt>Model</dt><dd>Server-selected capability</dd></div>
        <div><dt>Settings</dt><dd>{visibleSettings.length ? `${visibleSettings.length} semantic controls` : "Advanced controls"}</dd></div>
        <div><dt>Latest output</dt><dd>{latestSuccessful ? `${outputCount} saved output${outputCount === 1 ? "" : "s"}` : latest ? outputStatusLabel(latest.status) : latestOutput}</dd></div>
      </dl>
      {generationJob && <section className="current-creation-generation-progress" aria-label="Current generation progress" aria-live="polite">
        <div className="current-creation-generation-progress-heading">
          <strong>{generationJob.status === "succeeded" ? "Generation complete" : generationJob.status === "failed" || generationJob.status === "quarantined" ? "Generation needs attention" : generationJob.status === "cancelled" ? "Generation cancelled" : generationJob.status === "queued" || generationJob.status === "claimed" ? "Waiting for worker" : generationJob.status === "output_pending" ? "Saving generated image" : "Generating image"}</strong>
          <span>{Math.max(0, Math.min(100, generationJob.progress))}%</span>
        </div>
        <div className="queue-progress" aria-label={`Current generation progress: ${Math.max(0, Math.min(100, generationJob.progress))}%`}><span style={{ width: `${Math.max(0, Math.min(100, generationJob.progress))}%` }} /></div>
        <p>{generationJob.status === "running" ? "Live Qwen inference progress" : generationJob.status === "output_pending" ? "Inference finished; committing the image to the project Library." : generationJob.status === "succeeded" ? "Output saved to project history." : generationJob.status === "queued" || generationJob.status === "claimed" ? "The worker has not started inference yet." : ""}</p>
      </section>}
      {latestSuccessful && <div className="current-creation-latest-output" aria-label="Latest output preview">
        <div className="current-creation-latest-output-heading"><span className="eyebrow">LAST SUCCESSFUL OUTPUT</span><StatusBadge tone="ready">{outputStatusLabel(latestSuccessful.status)}</StatusBadge></div>
        <AssetMediaPreview item={{ id: "current-creation-latest-output", title: latestSuccessful.label ?? `${mediaLabel} output`, label: latestSuccessful.label ?? `${mediaLabel} output`, mediaType: mediaLabel === "Video" ? "video" : "picture", mimeType: latestSuccessful.mimeType, contentUrl: latestSuccessful.assetRoute, posterUrl: latestSuccessful.posterRoute, outputVersionId: latestSuccessful.outputVersionId, assetId: latestSuccessful.assetId, createdAt: latestSuccessful.createdAt }} loadAssetMedia={loadAssetMedia} />
      </div>}
      {latest && !latestSuccessful && <p className="current-creation-output-warning" role="status">{outputStatusLabel(latest.status)}. The last successful output remains separate.</p>}
      {prompt !== undefined && onPromptChange && (
        <Field label="Current Creative Prompt" htmlFor="current-creative-prompt" hint="This final prompt is the source for Assistant updates and Generate.">
          <Textarea id="current-creative-prompt" value={prompt} onChange={(event) => onPromptChange(event.target.value)} rows={4} disabled={busy} />
        </Field>
      )}
      <div className="current-creation-actions">
        {onGenerate && <Button variant="primary" onClick={() => void onGenerate()} loading={busy} disabled={generateDisabled} data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" aria-describedby={generateReason ? "current-creation-generate-reason" : undefined}>Generate</Button>}
        {onSave && <Button variant="secondary" onClick={handleSave} loading={busy} disabled={!artifact || !promptReady || Boolean(saveBlockReason)} aria-describedby={saveBlockReason ? "current-creation-save-reason" : undefined}>Save draft</Button>}
        {onOpenAssistant && <Button variant="quiet" onClick={onOpenAssistant} disabled={busy}>Assistant</Button>}
        {onOpenAdvanced && <Button variant="quiet" onClick={onOpenAdvanced} disabled={busy}>Advanced</Button>}
      </div>
      {onSave && saveBlockReason && <p id="current-creation-save-reason" className="form-hint" role="status">{saveBlockReason}</p>}
      {generateReason && <p id="current-creation-generate-reason" className="current-creation-generate-reason form-hint" role="status">{generateReason}</p>}
      {artifact && <div className="current-creation-output-actions" aria-label="Current creation output actions">
        {([
          ["edit", "Edit"],
          ["variation", "Variation"],
          ["use-as-reference", "Use as reference"],
          ["create-video", "Create video"],
          ["open-canvas", "Open Canvas"],
          ["add-storyboard", "Add to Storyboard"],
          ["view-history", "View history"],
        ] as const).map(([action, label]) => (
          <Button key={action} variant="quiet" className="tiny" onClick={() => outputAction(action)} disabled={busy || ((action === "use-as-reference" || action === "create-video") && !bindableOutput)}>{label}</Button>
        ))}
      </div>}
      <div className="current-creation-content">{children}</div>
    </section>
  );
}

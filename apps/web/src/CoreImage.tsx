import { useEffect, useMemo, useState } from "react";
import type { EvaluationInput, EvaluationDecision, IdentityAssetInput, IdentityAssetRole, IdentityPack, PatternDefinition, RenderProfileOption } from "./api/coreTypes";
import type { Job } from "./api/types";
export type CoreImageMode = "library" | "compose";

export interface CoreJobMeta {
  patternId: string;
  patternName: string;
  seed?: number;
  batchIndex: number;
  batchId?: string;
  batchItemId?: string;
  patternVersionId?: string;
  coreTransport?: boolean;
  parentJobId?: string;
}

export type CoreRenderProfile = RenderProfileOption;

interface CoreImageProps {
  mode: CoreImageMode;
  identityPack?: IdentityPack;
  assets: IdentityAssetInput[];
  patterns: PatternDefinition[];
  jobs: Job[];
  jobMeta: Record<string, CoreJobMeta>;
  evaluations: Record<string, EvaluationInput>;
  batchJobIds: string[];
  renderProfiles: CoreRenderProfile[];
  selectedProfile: string;
  seeds: [string, string];
  patternEditor?: PatternDefinition;
  onModeChange: (mode: CoreImageMode) => void;
  onAssetsChange: (assets: IdentityAssetInput[]) => void;
  onPublishIdentityPack: (input: Omit<IdentityPack, "id" | "version" | "status" | "createdAt">) => Promise<void>;
  onUploadLibraryAsset?: (file: File) => Promise<void>;
  onProfileChange: (profile: string) => void;
  onSeedsChange: (seeds: [string, string]) => void;
  onGenerateBatch: (patternIds: string[], seeds: [number, number]) => Promise<void>;
  onOpenPatternEditor: (job?: Job) => void;
  onSavePattern: (pattern: PatternDefinition) => Promise<void>;
  onClosePatternEditor: () => void;
  onOpenGallery: () => void;
}

const roleOptions: Array<{ value: IdentityAssetRole; label: string }> = [
  { value: "front", label: "Front reference" },
  { value: "profile", label: "Profile reference" },
  { value: "detail", label: "Detail / texture" },
  { value: "expression", label: "Expression" },
  { value: "full_body", label: "Full body" },
];

const patternSeeds: Array<{ name: string; pose: string; composition: string; camera: string; framing: string; crop: string; gaze: string; background: string; take: string[]; doNotTake: string[] }> = [
  { name: "Quiet three-quarter", pose: "Relaxed three-quarter turn", composition: "Subject offset left with breathing room", camera: "Eye level, 50mm feel", framing: "Medium portrait", crop: "Shoulders and hands in frame", gaze: "Soft gaze toward window", background: "Warm neutral wall", take: ["calm gesture", "soft edge light"], doNotTake: ["hard shadows", "busy props"] },
  { name: "Window profile", pose: "Seated profile", composition: "Profile against a vertical light shape", camera: "Slightly above eye level", framing: "Waist-up", crop: "Leave headroom", gaze: "Look past camera", background: "Open curtain and light wall", take: ["clear silhouette", "natural posture"], doNotTake: ["dramatic tilt", "tight crop"] },
  { name: "Grounded close-up", pose: "Resting close-up", composition: "Centered face with simple negative space", camera: "Eye level, close lens", framing: "Close portrait", crop: "Face and collarbone", gaze: "Direct but gentle", background: "Soft dark gradient", take: ["honest texture", "quiet expression"], doNotTake: ["plastic skin", "exaggerated smile"] },
];

export function defaultPatterns(): PatternDefinition[] {
  return patternSeeds.map((seed, index) => ({ ...seed, id: `core-pattern-${index + 1}`, version: 1 }));
}

function statusLabel(job?: Job): string {
  if (!job) return "Ready to generate";
  if (job.status === "succeeded") return "Ready";
  if (job.status === "cancelled") return "Cancelled";
  if (job.status === "failed" || job.status === "quarantined") return "Needs attention";
  if (job.status === "running" || job.status === "output_pending") return `${job.progress}% rendering`;
  return "In queue";
}

export function CoreImageWorkspace(props: CoreImageProps) {
  return <div className="core-workspace">
    <div className="core-subnav" role="tablist" aria-label="Core image workspace">
      <button role="tab" aria-selected={props.mode === "library"} aria-keyshortcuts="Alt+Shift+1" className={props.mode === "library" ? "core-tab active" : "core-tab"} onClick={() => props.onModeChange("library")}>Library <span>01</span></button>
      <span className="core-tab-line" />
      <button role="tab" aria-selected={props.mode === "compose"} aria-keyshortcuts="Alt+Shift+2" className={props.mode === "compose" ? "core-tab active" : "core-tab"} onClick={() => props.onModeChange("compose")}>Core Image <span>02</span></button>
      <button className="core-gallery-link" onClick={props.onOpenGallery}>Open Gallery →</button>
    </div>
    {props.mode === "library" ? <LibraryView {...props} /> : <CoreComposeView {...props} />}
  </div>;
}

function LibraryView({ assets, identityPack, onAssetsChange, onPublishIdentityPack, onUploadLibraryAsset, onModeChange }: CoreImageProps) {
  const [packName, setPackName] = useState(identityPack?.name ?? "New identity pack");
  const [step, setStep] = useState(1);
  const [publishing, setPublishing] = useState(false);
  const [error, setError] = useState<string>();

  const addFiles = (files: FileList | null) => {
    if (!files?.length) return;
    const incoming: IdentityAssetInput[] = Array.from(files).map((file, index) => ({
      label: file.name.replace(/[\\/]/g, "").slice(0, 80) || `Reference ${assets.length + index + 1}`,
      role: index === 0 ? "front" : index === 1 ? "profile" : "detail",
      weight: 1,
      approved: true,
      traits: [],
      file,
    }));
    onAssetsChange([...assets, ...incoming]);
  };

  const updateAsset = (index: number, patch: Partial<IdentityAssetInput>) => onAssetsChange(assets.map((asset, assetIndex) => assetIndex === index ? { ...asset, ...patch } : asset));
  const publish = async () => {
    if (!assets.length || !packName.trim() || publishing) return;
    setPublishing(true);
    setError(undefined);
    try {
      await onPublishIdentityPack({ name: packName.trim(), assets });
      setStep(3);
    } catch {
      setError("The identity pack could not be published yet.");
    } finally {
      setPublishing(false);
    }
  };

  return <>
    <section className="page-heading core-heading"><div><p className="eyebrow">CORE IMAGE / LIBRARY</p><h1>Build a visual identity.</h1><p className="heading-copy">Bring together a few strong references. No prompt is needed to create an Identity Pack.</p></div><span className="core-proof-pill"><span className="connection-dot" /> Prompt-free workflow</span></section>
    <div className="wizard-steps" aria-label="Identity Pack steps"><span className={step >= 1 ? "wizard-step active" : "wizard-step"}><b>01</b> Add references</span><span className="wizard-divider" /><span className={step >= 2 ? "wizard-step active" : "wizard-step"}><b>02</b> Shape the pack</span><span className="wizard-divider" /><span className={step >= 3 ? "wizard-step active" : "wizard-step"}><b>03</b> Publish version</span></div>
    <section className="library-grid">
      <div className="library-main panel-card">
        <div className="library-card-heading"><div><p className="eyebrow">IDENTITY PACK</p><h2>{identityPack?.status === "published" ? `${identityPack.name} · v${identityPack.version}` : "Untitled identity pack"}</h2></div><span className={identityPack?.status === "published" ? "status-badge ready" : "status-badge quiet"}>{identityPack?.status === "published" ? "Published" : "Draft"}</span></div>
        <label className="upload-zone" htmlFor="identity-upload"><input id="identity-upload" type="file" accept="image/*" multiple onChange={(event) => addFiles(event.target.files)} /><span className="upload-icon">＋</span><strong>Add reference images</strong><span>Drop multiple images here, or browse from your device.</span><small>Images stay as immutable source assets.</small></label>
        {onUploadLibraryAsset && <label className="upload-zone library-media-upload" htmlFor="h3-library-upload"><input id="h3-library-upload" type="file" accept="image/*,video/*,audio/*" multiple onChange={(event) => { const files = Array.from(event.target.files ?? []); files.forEach((file) => { void onUploadLibraryAsset(file).catch(() => undefined); }); event.currentTarget.value = ""; }} /><span className="upload-icon">＋</span><strong>Add video / audio source</strong><span>Use scoped Library media in H3 Reference roles.</span><small>Only ready assets appear in the H3 picker.</small></label>}
        {assets.length === 0 ? <div className="library-empty"><span className="empty-icon">◎</span><div><h3>Start with 2–6 clear views.</h3><p>Front, profile, detail, or expression references work well together.</p></div></div> : <div className="identity-asset-grid">{assets.map((asset, index) => <article className="identity-asset-card" key={`${asset.label}-${index}`}><div className={`identity-asset-visual visual-${index % 4}`}><span>{asset.role.replace("_", " ")}</span></div><div className="identity-asset-fields"><label>Role<select aria-label={`Role for reference ${index + 1}`} value={asset.role} onChange={(event) => updateAsset(index, { role: event.target.value as IdentityAssetRole })}>{roleOptions.map((role) => <option key={role.value} value={role.value}>{role.label}</option>)}</select></label><label className="weight-field">Weight <span>{asset.weight.toFixed(1)}</span><input aria-label={`Weight for reference ${index + 1}`} type="range" min="0.2" max="2" step="0.1" value={asset.weight} onChange={(event) => updateAsset(index, { weight: Number(event.target.value) })} /></label><label>Traits<input aria-label={`Traits for reference ${index + 1}`} value={asset.traits.join(", ")} placeholder="texture, silhouette" onChange={(event) => updateAsset(index, { traits: event.target.value.split(",").map((value) => value.trim()).filter(Boolean) })} /></label><label className="approval-toggle"><input type="checkbox" checked={asset.approved} onChange={(event) => updateAsset(index, { approved: event.target.checked })} /> Approved reference</label></div></article>)}</div>}
      </div>
      <aside className="identity-inspector panel-card"><p className="eyebrow">PACK DETAILS</p><label className="field-label" htmlFor="identity-name">Pack name</label><input id="identity-name" className="core-text-input" value={packName} onChange={(event) => setPackName(event.target.value)} placeholder="e.g. Mira / studio identity" /><p className="inspector-hint">A version is published without changing any source Asset.</p><div className="trait-block"><div className="trait-heading"><span className="field-label">Traits</span><span className="field-hint">Optional</span></div><div className="trait-chips"><span>consistent silhouette</span><span>natural texture</span><button type="button" onClick={() => setError("Add traits from the asset inspector in the next iteration.")}>＋ Add trait</button></div></div><div className="identity-summary"><span>References <strong>{assets.length}</strong></span><span>Approved <strong>{assets.filter((asset) => asset.approved).length}</strong></span><span>Prompt <strong>Not needed</strong></span></div><div className="identity-actions"><button className="secondary-button" type="button" onClick={() => setStep(Math.min(2, step + 1))} disabled={assets.length < 3}>Review references <span>→</span></button><button className="primary-button" type="button" onClick={() => void publish()} disabled={assets.length < 3 || !packName.trim() || publishing}>{publishing ? "Publishing…" : "Publish version"} <span>→</span></button></div>{assets.length > 0 && assets.length < 3 && <p className="form-hint">Add at least three approved references to publish a version.</p>}{error && <p className="form-error" role="alert">{error}</p>}{identityPack?.status === "published" && <button className="text-button" type="button" onClick={() => onModeChange("compose")}>Use this Identity Pack in Compose →</button>}</aside>
    </section>
  </>;
}

function CoreComposeView({ identityPack, patterns, jobs, jobMeta, batchJobIds, renderProfiles, selectedProfile, seeds, patternEditor, onModeChange, onProfileChange, onSeedsChange, onGenerateBatch, onOpenPatternEditor, onSavePattern, onClosePatternEditor }: CoreImageProps) {
  const [selectedPatternIds, setSelectedPatternIds] = useState<string[]>(patterns.slice(0, 3).map((pattern) => pattern.id));
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string>();
  const selectedProfileRecord = renderProfiles.find((profile) => profile.value === selectedProfile);
  useEffect(() => {
    setSelectedPatternIds((current) => {
      const valid = current.filter((id) => patterns.some((pattern) => pattern.id === id));
      return valid.length === 3 ? valid : patterns.slice(0, 3).map((pattern) => pattern.id);
    });
  }, [patterns]);
  const matrix = useMemo(() => selectedPatternIds.slice(0, 3).flatMap((patternId, patternIndex) => [0, 1].map((seedIndex) => {
    const pattern = patterns.find((item) => item.id === patternId) ?? patterns[patternIndex];
    const seed = Number(seeds[seedIndex]) || 0;
    const jobId = batchJobIds.find((id) => jobMeta[id]?.patternId === pattern?.id && jobMeta[id]?.seed === seed);
    return { pattern, seed, job: jobs.find((job) => job.id === jobId), index: patternIndex * 2 + seedIndex };
  })), [batchJobIds, jobMeta, jobs, patterns, seeds, selectedPatternIds]);
  const generate = async () => {
    if (!identityPack || !selectedProfileRecord || selectedProfileRecord.verification !== "verified" || selectedProfileRecord.enabled !== true || selectedProfileRecord.available === false || selectedPatternIds.length !== 3 || generating) return;
    setGenerating(true);
    setError(undefined);
    try {
      await onGenerateBatch(selectedPatternIds, [Number(seeds[0]) || 101, Number(seeds[1]) || 202]);
    } catch {
      setError("The six-preview matrix could not be added to the queue.");
    } finally {
      setGenerating(false);
    }
  };
  const togglePattern = (patternId: string) => setSelectedPatternIds((current) => current.includes(patternId) ? current.filter((id) => id !== patternId) : current.length < 3 ? [...current, patternId] : current);

  return <>
    <section className="page-heading core-heading"><div><p className="eyebrow">CORE IMAGE / COMPOSE</p><h1>One identity. Three directions.</h1><p className="heading-copy">Preview a 1 × 3 × 2 matrix before you commit to a full generation.</p></div><span className="core-proof-pill">{identityPack?.status === "published" ? `Identity v${identityPack.version}` : "Identity pack required"}</span></section>
    {!identityPack ? <div className="core-callout panel-card"><span className="empty-icon">◎</span><div><h3>Publish an Identity Pack first.</h3><p>References are selected in Library. They keep your character consistent without adding prompt text.</p></div><button className="secondary-button" onClick={() => onModeChange("library")}>Open Library →</button></div> : <>
      <section className="core-selector-grid">
        <div className="core-selector-card panel-card"><div className="selector-heading"><span className="selector-number">01</span><div><p className="eyebrow">CHARACTER</p><h2>{identityPack.name}</h2></div><span className="status-badge ready">Published v{identityPack.version}</span></div><p className="selector-copy">{identityPack.assets.length} approved reference{identityPack.assets.length === 1 ? "" : "s"} · identity-neutral prompt</p><button className="text-button" onClick={() => onModeChange("library")}>Inspect pack →</button></div>
        <div className="core-selector-card panel-card"><div className="selector-heading"><span className="selector-number">02</span><div><p className="eyebrow">PATTERN SET</p><h2>Choose three directions</h2></div><span className="selector-count">{selectedPatternIds.length} / 3</span></div><div className="pattern-selector-list">{patterns.map((pattern, index) => <label className={selectedPatternIds.includes(pattern.id) ? "pattern-selector selected" : "pattern-selector"} key={pattern.id}><input type="checkbox" checked={selectedPatternIds.includes(pattern.id)} onChange={() => togglePattern(pattern.id)} /><span className={`pattern-mini-art mini-${index % 3}`} /><span><strong>{pattern.name}</strong><small>{pattern.framing} · {pattern.camera}</small></span></label>)}</div></div>
        <div className="core-selector-card panel-card"><div className="selector-heading"><span className="selector-number">03</span><div><p className="eyebrow">RENDER PROFILE</p><h2>Verified runtime</h2></div></div><select aria-label="Verified render profile" className="core-select" value={selectedProfile} onChange={(event) => onProfileChange(event.target.value)}>{renderProfiles.map((profile) => { const ready = profile.verification === "verified" && profile.enabled === true && profile.available !== false; return <option key={profile.value} value={profile.value} disabled={!ready}>{ready ? `${profile.label} · verified` : `${profile.label} · unavailable`}</option>; })}</select><p className="selector-copy">{selectedProfileRecord?.hint ?? "Choose a verified profile to continue."}</p></div>
        <div className="core-selector-card panel-card"><div className="selector-heading"><span className="selector-number">04</span><div><p className="eyebrow">WORKFLOW</p><h2>Verified execution path</h2></div><span className={selectedProfileRecord?.verification === "verified" && selectedProfileRecord.enabled === true && selectedProfileRecord.available !== false ? "status-badge ready" : "status-badge quiet"}>{selectedProfileRecord?.verification === "verified" && selectedProfileRecord.enabled === true && selectedProfileRecord.available !== false ? "Ready" : "Unavailable"}</span></div><select aria-label="Verified workflow" className="core-select" value={selectedProfile} onChange={(event) => onProfileChange(event.target.value)}><option value="" disabled>Select a verified workflow</option>{renderProfiles.filter((profile) => profile.verification === "verified" && profile.enabled === true && profile.available !== false).map((profile) => <option key={`workflow-${profile.value}`} value={profile.value}>Workflow · {profile.label} · verified</option>)}<option value="unavailable-workflow" disabled>Experimental workflow · unavailable</option></select><p className="selector-copy">The workflow is resolved by the selected runtime; node details stay behind the API boundary.</p></div>
      </section>
      <section className="seed-bar panel-card"><div><p className="eyebrow">SEEDS</p><h2>Two controlled variations</h2></div><label>Seed A<input aria-label="Seed A" inputMode="numeric" value={seeds[0]} onChange={(event) => onSeedsChange([event.target.value.replace(/\D/g, "").slice(0, 9), seeds[1]])} /></label><label>Seed B<input aria-label="Seed B" inputMode="numeric" value={seeds[1]} onChange={(event) => onSeedsChange([seeds[0], event.target.value.replace(/\D/g, "").slice(0, 9)])} /></label><button className="primary-button" data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" onClick={() => void generate()} disabled={!selectedProfileRecord || selectedProfileRecord.verification !== "verified" || selectedProfileRecord.enabled !== true || selectedProfileRecord.available === false || selectedPatternIds.length !== 3 || generating}>{generating ? "Adding 6 previews…" : "Generate 6 previews"} <span>→</span></button></section>
      {error && <p className="form-error" role="alert">{error}</p>}
      <section className="matrix-section"><div className="section-heading"><div><p className="eyebrow">MATRIX PREVIEW</p><h2>Pattern contact sheet</h2></div><span className="section-meta">3 patterns × 2 seeds · one queue action</span></div><div className="matrix-grid">{matrix.map((item) => <article className="matrix-card panel-card" key={`${item.pattern?.id ?? item.index}-${item.seed}`}><div className={`matrix-art matrix-art-${item.index % 3}`}><span>{item.pattern?.name ?? "Pattern"}</span></div><div className="matrix-card-copy"><div><p className="eyebrow">{item.pattern?.framing ?? "Variation"}</p><h3>Seed {item.seed || "Auto"}</h3></div><span className={item.job?.status === "succeeded" ? "status-badge ready" : "status-badge active"}>{statusLabel(item.job)}</span></div><div className="matrix-card-meta"><span>{item.job?.progress ? `${item.job.progress}%` : item.job ? "Queued" : "Preview slot"}</span><span>{item.pattern?.camera ?? "Verified profile"}</span></div></article>)}</div></section>
      {patternEditor && <PatternEditor pattern={patternEditor} onSave={onSavePattern} onClose={onClosePatternEditor} />}
      <div className="core-footer-actions"><button className="secondary-button" onClick={() => onOpenPatternEditor()}>＋ Draft a Pattern</button><p>Pattern edits are semantic and non-destructive.</p></div>
    </>}
  </>;
}

export function PatternEditor({ pattern, onSave, onClose }: { pattern: PatternDefinition; onSave: (pattern: PatternDefinition) => Promise<void>; onClose: () => void }) {
  const [draft, setDraft] = useState(pattern);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string>();
  const update = (key: keyof PatternDefinition, value: string) => setDraft((current) => ({ ...current, [key]: value }));
  const save = async () => { setSaving(true); setError(undefined); try { await onSave({ ...draft, version: draft.version + 1 }); } catch { setError("Pattern version could not be saved yet."); } finally { setSaving(false); } };
  return <section className="pattern-editor panel-card" aria-label="Pattern editor"><div className="pattern-editor-heading"><div><p className="eyebrow">PATTERN EDITOR</p><h2>Save a reusable direction.</h2><p>This creates a new semantic version; the source output stays untouched.</p></div><button className="icon-button" aria-label="Close pattern editor" onClick={onClose}>×</button></div><div className="pattern-editor-grid"><label>Pattern name<input className="core-text-input" value={draft.name} onChange={(event) => update("name", event.target.value)} /></label><label>Pose<input className="core-text-input" value={draft.pose} onChange={(event) => update("pose", event.target.value)} /></label><label>Composition<input className="core-text-input" value={draft.composition} onChange={(event) => update("composition", event.target.value)} /></label><label>Camera<input className="core-text-input" value={draft.camera} onChange={(event) => update("camera", event.target.value)} /></label><label>Framing<input className="core-text-input" value={draft.framing} onChange={(event) => update("framing", event.target.value)} /></label><label>Crop<input className="core-text-input" value={draft.crop} onChange={(event) => update("crop", event.target.value)} /></label><label>Gaze<input className="core-text-input" value={draft.gaze} onChange={(event) => update("gaze", event.target.value)} /></label><label>Background<input className="core-text-input" value={draft.background} onChange={(event) => update("background", event.target.value)} /></label><label className="span-two">Take cues<textarea className="core-text-area" value={draft.take.join(", ")} onChange={(event) => setDraft((current) => ({ ...current, take: event.target.value.split(",").map((value) => value.trim()).filter(Boolean) }))} /></label><label className="span-two">Do not take cues<textarea className="core-text-area" value={draft.doNotTake.join(", ")} onChange={(event) => setDraft((current) => ({ ...current, doNotTake: event.target.value.split(",").map((value) => value.trim()).filter(Boolean) }))} /></label></div><div className="pattern-editor-actions"><span className="form-hint">Source remains immutable · version {draft.version + 1} on save</span><button className="primary-button" onClick={() => void save()} disabled={!draft.name.trim() || saving}>{saving ? "Saving…" : "Save Pattern version"} →</button></div>{error && <p className="form-error" role="alert">{error}</p>}</section>;
}

export function EvaluationControls({ evaluation, onDecision, onFavorite, onWinner }: { evaluation?: EvaluationInput; onDecision: (decision: EvaluationDecision) => void; onFavorite: () => void; onWinner: () => void }) {
  const decision = evaluation?.decision;
  return <div className="evaluation-controls" aria-label="Evaluation controls"><div className="decision-buttons">{(["good", "maybe", "needs_revision", "reject"] as EvaluationDecision[]).map((value) => <button className={decision === value ? "decision-button selected" : "decision-button"} key={value} onClick={() => onDecision(value)}>{value === "needs_revision" ? "Needs Revision" : value[0].toUpperCase() + value.slice(1)}</button>)}</div><button className={evaluation?.favorite ? "small-action selected" : "small-action"} onClick={onFavorite}>★ Favorite</button><button className={evaluation?.winner ? "small-action selected" : "small-action"} onClick={onWinner}>Winner</button></div>;
}

export function evaluationSummary(evaluation?: EvaluationInput): string {
  if (!evaluation) return "Not evaluated";
  if (evaluation.winner) return "Winner";
  if (evaluation.favorite) return "Favorite";
  return evaluation.decision === "needs_revision" ? "Needs Revision" : evaluation.decision[0].toUpperCase() + evaluation.decision.slice(1);
}

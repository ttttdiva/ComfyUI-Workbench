import { useEffect, useMemo, useState } from "react";
import type { ImageControlSpec, ImageLoraOption, ImageModelSelection } from "./api/imageGenerationTypes";
import type { ImageGenerationSnapshot } from "./api/types";
import { initialRecommendationSwitches, loraRecommendation, modelRecommendation, resolveImageRecommendations, type ImageRecommendationSwitches, type RecommendationEditPatch, type RecommendationResource } from "./imageRecommendations";
import { InlineHelp } from "./components/ui";
import "./ImageRecommendationsPanel.css";

export interface ImageRecommendationsPanelProps {
  model?: ImageModelSelection;
  loras?: readonly ImageLoraOption[];
  draftPositivePrompt: string;
  draftNegativePrompt: string;
  draftSettings: Record<string, string | number | boolean>;
  serverSnapshot?: ImageGenerationSnapshot;
  persistedSwitches?: unknown;
  persistedEdits?: Record<string, RecommendationEditPatch>;
  savedRecommendationResourceKeys?: Readonly<Record<string, boolean>>;
  onSwitchesChange?: (switches: ImageRecommendationSwitches) => void;
  onRecommendationEdit?: (resource: RecommendationResource, patch: RecommendationEditPatch) => void;
  onSaveRecommendation?: (resource: RecommendationResource, patch: RecommendationEditPatch) => void | Promise<void>;
  disabled?: boolean;
}

const EMPTY_LORA_OPTIONS: readonly ImageLoraOption[] = [];

function sourceLink(sourceRef?: string) {
  return sourceRef ? <a href={sourceRef} target="_blank" rel="noreferrer">出典を見る</a> : <span className="form-hint">出典未登録</span>;
}

export function ImageRecommendationsPanel({ model, loras = EMPTY_LORA_OPTIONS, draftPositivePrompt, draftNegativePrompt, draftSettings, serverSnapshot, persistedSwitches, persistedEdits, savedRecommendationResourceKeys = {}, onSwitchesChange, onRecommendationEdit, onSaveRecommendation, disabled = false }: ImageRecommendationsPanelProps) {
  const modelResource = useMemo(() => modelRecommendation(model), [model]);
  const loraResources = useMemo(() => loras.map(loraRecommendation), [loras]);
  const [editedRecommendations, setEditedRecommendations] = useState<Record<string, RecommendationEditPatch>>(persistedEdits ?? {});
  const editedModelResource = useMemo(() => modelResource ? applyRecommendationEdit(modelResource, editedRecommendations[`${modelResource.kind}:${modelResource.id}`], savedRecommendationResourceKeys[`${modelResource.kind}:${modelResource.id}`] === true) : undefined, [editedRecommendations, modelResource, savedRecommendationResourceKeys]);
  const editedLoraResources = useMemo(() => loraResources.map((resource) => applyRecommendationEdit(resource, editedRecommendations[`${resource.kind}:${resource.id}`], savedRecommendationResourceKeys[`${resource.kind}:${resource.id}`] === true)), [editedRecommendations, loraResources, savedRecommendationResourceKeys]);
  const resources = useMemo(() => [editedModelResource, ...editedLoraResources].filter((item): item is RecommendationResource => Boolean(item)), [editedLoraResources, editedModelResource]);
  const [switches, setSwitches] = useState<ImageRecommendationSwitches>(() => initialRecommendationSwitches(modelResource, loraResources, persistedSwitches));
  useEffect(() => { setSwitches(initialRecommendationSwitches(modelResource, loraResources, persistedSwitches)); }, [loraResources, modelResource, persistedSwitches]);
  useEffect(() => { setEditedRecommendations(persistedEdits ?? {}); }, [persistedEdits]);
  const [editing, setEditing] = useState<string>();
  const effectiveSwitches = useMemo(() => initialRecommendationSwitches(editedModelResource, editedLoraResources, switches), [editedLoraResources, editedModelResource, switches]);
  const resolved = useMemo(() => resolveImageRecommendations({ positivePrompt: draftPositivePrompt, negativePrompt: draftNegativePrompt, settings: draftSettings }, editedModelResource, editedLoraResources, effectiveSwitches), [draftNegativePrompt, draftPositivePrompt, draftSettings, editedLoraResources, editedModelResource, effectiveSwitches]);
  const updateSwitch = (resource: RecommendationResource, key: "settingsEnabled" | "promptEnabled", value: boolean) => {
    const next: ImageRecommendationSwitches = resource.kind === "model"
      ? { ...effectiveSwitches, model: { ...effectiveSwitches.model, [key]: value } }
      : { ...effectiveSwitches, loras: { ...effectiveSwitches.loras, [resource.id]: { ...effectiveSwitches.loras[resource.id], [key]: value } } };
    setSwitches(next); onSwitchesChange?.(next);
  };
  const editRecommendation = (resource: RecommendationResource, patch: RecommendationEditPatch) => {
    setEditedRecommendations((current) => ({ ...current, [`${resource.kind}:${resource.id}`]: { ...current[`${resource.kind}:${resource.id}`], ...patch } }));
    onRecommendationEdit?.(resource, patch);
  };
  const recommendationCount = resources.filter((resource) => resource.recommendation.available).length;
  return <section className="image-recommendations-panel" aria-label="Image recommendations">
    <div className="image-recommendations-heading"><div><p className="eyebrow">CATALOG RECOMMENDATIONS</p><h3>Recommended settings and prompt <InlineHelp label="Recommendation behavior"><p>下書きの正負Promptは保持されます。スイッチを有効にした推薦だけがGenerate時にserver overlayとして解決されます。</p><p>ここに表示する値は、完了Runの履歴snapshotがある場合だけ実適用値として表示します。</p></InlineHelp></h3></div></div>
    {resources.length === 0 && <p className="form-hint" role="status">No model or LoRA recommendations are available.</p>}
    {resources.map((resource) => (
      <RecommendationCard
        key={`${resource.kind}:${resource.id}`}
        resource={resource}
        model={model}
        state={resource.kind === "model" ? effectiveSwitches.model : effectiveSwitches.loras[resource.id] ?? {}}
        disabled={disabled}
        updateSwitch={updateSwitch}
        isEditing={editing === `${resource.kind}:${resource.id}`}
        onToggleEditing={() => setEditing((current) => current === `${resource.kind}:${resource.id}` ? undefined : `${resource.kind}:${resource.id}`)}
        onSaveRecommendation={onSaveRecommendation}
        editedPatch={editedRecommendations[`${resource.kind}:${resource.id}`]}
        onRecommendationEdit={editRecommendation}
      />
    ))}
    {recommendationCount > 0 && <RecommendationResultPreview resources={resources} serverSnapshot={serverSnapshot} resolved={resolved} />}
  </section>;
}

function RecommendationCard({
  resource,
  model,
  state,
  disabled,
  updateSwitch,
  isEditing,
  onToggleEditing,
  onSaveRecommendation,
  editedPatch,
  onRecommendationEdit,
}: {
  resource: RecommendationResource;
  model?: ImageModelSelection;
  state: { settingsEnabled?: boolean; promptEnabled?: boolean };
  disabled: boolean;
  updateSwitch: (resource: RecommendationResource, key: "settingsEnabled" | "promptEnabled", value: boolean) => void;
  isEditing: boolean;
  onToggleEditing: () => void;
  onSaveRecommendation?: (resource: RecommendationResource, patch: RecommendationEditPatch) => void | Promise<void>;
  editedPatch?: RecommendationEditPatch;
  onRecommendationEdit: (resource: RecommendationResource, patch: RecommendationEditPatch) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (isEditing) {
      setExpanded(true);
    }
  }, [isEditing]);
  const isExpanded = expanded;
  const recommendation = resource.recommendation;
  const hasAppliedValues = Object.keys(recommendation.settings).length > 0 || Boolean(recommendation.positivePrompt.trim()) || Boolean(recommendation.negativePrompt.trim());
  const isSourceOnly = Boolean(recommendation.sourceRef) && !hasAppliedValues;
  const hasIssues = recommendation.issues && recommendation.issues.length > 0;
  const isUnregistered = !recommendation.available && !hasAppliedValues && !isSourceOnly && !hasIssues;
  const detailsId = `recommendation-details-${resource.kind}-${resource.id.replace(/[^a-zA-Z0-9_-]/g, "_")}`;

  return (
    <article className="image-recommendation-card" data-recommendation-resource={resource.id}>
      <div className="image-recommendation-compact-row">
        <div className="image-recommendation-resource-info">
          <strong>{resource.label}</strong>
          <span className="image-recommendation-kind">{resource.kind === "model" ? "Model" : "LoRA"}</span>
          {recommendation.available && <span className="status-badge ready">Available</span>}
        </div>
        {recommendation.available ? (
          <div className="image-recommendation-switches">
            <label className="checkbox-label">
              <input
                type="checkbox"
                aria-label={`${resource.label} 推奨設定有効化`}
                checked={state.settingsEnabled === true}
                disabled={disabled || !recommendation.available}
                onChange={(event) => updateSwitch(resource, "settingsEnabled", event.target.checked)}
              />
              {" "}設定
            </label>
            <label className="checkbox-label">
              <input
                type="checkbox"
                aria-label={`${resource.label} 推奨プロンプト有効化`}
                checked={state.promptEnabled === true}
                disabled={disabled || !recommendation.available}
                onChange={(event) => updateSwitch(resource, "promptEnabled", event.target.checked)}
              />
              {" "}Prompt
            </label>
            <button
              type="button"
              className="text-button tiny image-recommendation-toggle"
              aria-expanded={isExpanded}
              aria-controls={detailsId}
              onClick={() => setExpanded((prev) => !prev)}
            >
              {isExpanded ? "[閉じる]" : "[詳細]"}
            </button>
          </div>
        ) : isUnregistered ? (
          <div className="image-recommendation-compact-actions">
            <span className="image-recommendation-unregistered">推奨値:未登録</span>
            <button
              type="button"
              className="text-button tiny image-recommendation-toggle"
              aria-expanded={isExpanded}
              aria-controls={detailsId}
              onClick={() => setExpanded((prev) => !prev)}
            >
              {isExpanded ? "[閉じる]" : "[詳細]"}
            </button>
          </div>
        ) : isSourceOnly ? (
          <div className="image-recommendation-compact-actions">
            <span className="image-recommendation-source-only">推奨:出典のみ</span>
            <button
              type="button"
              className="text-button tiny image-recommendation-toggle"
              aria-expanded={isExpanded}
              aria-controls={detailsId}
              onClick={() => setExpanded((prev) => !prev)}
            >
              {isExpanded ? "[閉じる]" : "[詳細]"}
            </button>
          </div>
        ) : (
          <div className="image-recommendation-compact-actions">
            <button
              type="button"
              className="text-button tiny image-recommendation-toggle"
              aria-expanded={isExpanded}
              aria-controls={detailsId}
              onClick={() => setExpanded((prev) => !prev)}
            >
              {isExpanded ? "[閉じる]" : "[詳細]"}
            </button>
          </div>
        )}
      </div>
      {!recommendation.available && hasIssues && (
        <p className="form-hint" role="status">
          {recommendation.issues[0]}
        </p>
      )}
      {isEditing && !recommendation.available && (
        <p className="form-hint" role="status">
          Draft changes stay local until Save recommendation creates an immutable Preset definition.
        </p>
      )}
      <div
        id={detailsId}
        className="image-recommendation-details-body"
        hidden={!isExpanded}
      >
        <div className="image-recommendation-source">
          <span>{recommendation.revision ? `Revision ${recommendation.revision}` : "Catalog revision"}</span>
          {sourceLink(recommendation.sourceRef)}
          {recommendation.baseModelLabel && <span>{recommendation.baseModelLabel}</span>}
        </div>
        <div className="image-recommendation-actions">
          <button type="button" className="text-button tiny" onClick={onToggleEditing}>
            {isEditing ? "Done editing" : recommendation.available ? "Edit recommendation" : "Draft a recommendation"}
          </button>
          {isEditing && onSaveRecommendation && (
            <button
              type="button"
              className="secondary-button tiny"
              onClick={() => void onSaveRecommendation(resource, editedPatch ?? {})}
              disabled={disabled}
            >
              Save recommendation
            </button>
          )}
        </div>
        {isEditing && (
          <RecommendationEditor
            resource={resource}
            controls={model?.controls}
            onRecommendationEdit={onRecommendationEdit}
          />
        )}
      </div>
    </article>
  );
}

function applyRecommendationEdit(resource: RecommendationResource, patch: RecommendationEditPatch | undefined, savedDefinition = false): RecommendationResource {
  if (!patch) return resource;
  const hasAppliedValues = Object.keys(patch.settings ?? {}).length > 0 || Boolean(patch.positivePrompt?.trim()) || Boolean(patch.negativePrompt?.trim());
  return { ...resource, recommendation: { ...resource.recommendation, ...patch, ...(savedDefinition ? { sourceRef: patch.sourceRef } : {}), ...(savedDefinition && hasAppliedValues ? { available: true, issues: [] } : {}), ...(patch.settings ? { settings: { ...resource.recommendation.settings, ...patch.settings } } : {}) } };
}

const SETTING_LABELS: Record<string, string> = {
  cfg: "CFG",
  cfg_scale: "CFG",
  guidance: "Guidance",
  sampler: "Sampler",
  sampler_name: "Sampler",
  steps: "Steps",
  denoise: "Denoise",
  seed: "Seed",
};

function recommendationSettingLabel(key: string, control?: ImageControlSpec) {
  return control?.label || SETTING_LABELS[key] || key.replace(/[_-]+/g, " ").replace(/\b\w/g, (character) => character.toUpperCase());
}

function RecommendationEditor({ resource, controls = [], onRecommendationEdit }: { resource: RecommendationResource; controls?: readonly ImageControlSpec[]; onRecommendationEdit?: ImageRecommendationsPanelProps["onRecommendationEdit"] }) {
  const [positivePrompt, setPositivePrompt] = useState(resource.recommendation.positivePrompt);
  const [negativePrompt, setNegativePrompt] = useState(resource.recommendation.negativePrompt);
  const [sourceRef, setSourceRef] = useState(resource.recommendation.sourceRef ?? "");
  const [settings, setSettings] = useState<Record<string, string | number | boolean>>(Object.fromEntries(Object.entries(resource.recommendation.settings).filter(([, value]) => typeof value === "string" || typeof value === "number" || typeof value === "boolean")) as Record<string, string | number | boolean>);
  const [newSettingId, setNewSettingId] = useState("");
  const settingCandidates = controls.filter((control) => ["cfg", "cfg_scale", "guidance", "sampler", "sampler_name", "scheduler", "steps", "denoise"].includes(control.id) && settings[control.id] === undefined);
  const emit = (patch: RecommendationEditPatch) => onRecommendationEdit?.(resource, patch);
  return <div className="image-recommendation-editor"><label>Recommended positive<textarea value={positivePrompt} rows={2} onChange={(event) => { setPositivePrompt(event.target.value); emit({ positivePrompt: event.target.value }); }} /></label><label>Recommended negative<textarea value={negativePrompt} rows={2} onChange={(event) => { setNegativePrompt(event.target.value); emit({ negativePrompt: event.target.value }); }} /></label><label>Source reference<input type="url" value={sourceRef} placeholder="https://…" onChange={(event) => { setSourceRef(event.target.value); emit({ sourceRef: event.target.value }); }} /></label><fieldset className="image-recommendation-settings"><legend>Recommended settings</legend>{Object.entries(settings).map(([key, value]) => {
    const control = controls.find((item) => item.id === key);
    const label = recommendationSettingLabel(key, control);
    const nextValue = (raw: string | boolean) => {
      const parsed = control?.type === "boolean" || typeof value === "boolean"
        ? raw === true || raw === "true"
        : control?.type === "number" || control?.type === "range" || typeof value === "number"
          ? Number(raw)
          : raw;
      const next = { ...settings, [key]: parsed };
      setSettings(next); emit({ settings: next });
    };
    if (control?.type === "select" && control.options?.length) return <label key={key} htmlFor={`recommendation-setting-${resource.kind}-${key}`}><span>{label}</span><select id={`recommendation-setting-${resource.kind}-${key}`} value={String(value)} onChange={(event) => nextValue(event.target.value)}>{control.options.map((option) => <option key={option.value} value={option.value} disabled={option.enabled === false}>{option.label}</option>)}</select></label>;
    if (control?.type === "boolean" || typeof value === "boolean") return <label key={key} className="checkbox-label"><input type="checkbox" aria-label={`${resource.label} ${label}`} checked={value === true} onChange={(event) => nextValue(event.target.checked)} /> {label}</label>;
    return <label key={key} htmlFor={`recommendation-setting-${resource.kind}-${key}`}><span>{label}</span><input id={`recommendation-setting-${resource.kind}-${key}`} type={control?.type === "number" || control?.type === "range" || typeof value === "number" ? "number" : "text"} min={control?.min} max={control?.max} step={control?.step} value={String(value)} onChange={(event) => nextValue(event.target.value)} /></label>;
  })}{settingCandidates.length > 0 && <div className="image-recommendation-add-setting"><label htmlFor={`recommendation-setting-add-${resource.kind}-${resource.id}`}>Add recommended setting<select id={`recommendation-setting-add-${resource.kind}-${resource.id}`} value={newSettingId} onChange={(event) => setNewSettingId(event.target.value)}><option value="">Select setting</option>{settingCandidates.map((control) => <option key={control.id} value={control.id}>{recommendationSettingLabel(control.id, control)}</option>)}</select></label><button type="button" className="secondary-button tiny" disabled={!newSettingId} onClick={() => { const control = settingCandidates.find((item) => item.id === newSettingId); if (!control) return; const value = control.defaultValue ?? (control.type === "select" ? control.options?.[0]?.value ?? "" : control.type === "boolean" ? false : control.type === "number" || control.type === "range" ? control.min ?? 0 : ""); const next = { ...settings, [control.id]: value }; setSettings(next); setNewSettingId(""); emit({ settings: next }); }}>追加</button></div>}{Object.keys(settings).length === 0 && <p className="form-hint">No catalog settings are available; add prompt/source metadata and save this resource definition.</p>}<details className="image-recommendation-advanced"><summary>Advanced raw settings</summary><pre>{JSON.stringify(settings, null, 2)}</pre></details></fieldset></div>;
}

function RecommendationResultPreview({ resources, serverSnapshot, resolved }: { resources: RecommendationResource[]; serverSnapshot?: ImageGenerationSnapshot; resolved: ReturnType<typeof resolveImageRecommendations> }) {
  const labels = new Map(resources.map((resource) => [resource.id, resource.label]));
  const snapshotSettings = serverSnapshot?.settings ?? {};
  const visibleSnapshotSettings = Object.entries(snapshotSettings).filter(([key]) => !/^lora_[1-4]_(?:id|strength|enabled)$/.test(key) && key !== "controlnet_model_id");
  const serverTrace = serverSnapshot?.recommendationTrace ?? [];
  const loraSelections = serverSnapshot?.loraSelections ?? [];
  const friendlyLabel = (resourceId: string, resourceKind: string) => labels.get(resourceId) ?? (resourceKind === "lora" ? "Selected LoRA" : "Selected model");
  const hasServerResult = Boolean(serverSnapshot && (serverSnapshot.prompt !== undefined || serverSnapshot.negativePrompt !== undefined || visibleSnapshotSettings.length || serverTrace.length || loraSelections.length));
  const previewSettings = Object.entries(resolved.actualSettings).filter(([key]) => key !== "controlnet_model_id");

  const serverIgnoredTraces = serverTrace.filter((trace) => trace.ignoredReasons && trace.ignoredReasons.length > 0);
  const resolvedIgnoredTraces = resolved.trace.filter((trace) => trace.ignoredReasons && trace.ignoredReasons.length > 0);
  const hasConflicts = resolved.conflicts.length > 0;

  return <section className="image-recommendation-actual" aria-label={hasServerResult ? "Actual applied recommendation" : "適用プレビュー"}>
    {hasConflicts && <div className="image-recommendation-conflicts" role="status"><strong>Order conflicts</strong>{resolved.conflicts.map((conflict) => <p key={`${conflict.key}:${conflict.winner.resourceId}`}>{conflict.key}: {labels.get(conflict.previous.resourceId) ?? "Previous"} → {labels.get(conflict.winner.resourceId) ?? "Later"}</p>)}</div>}
    {hasServerResult && serverIgnoredTraces.length > 0 && <div className="image-recommendation-conflicts" role="status"><strong>Server trace</strong>{serverIgnoredTraces.map((trace) => <p key={`${trace.resourceKind}:${trace.resourceId}`}><span>{friendlyLabel(trace.resourceId, trace.resourceKind)}</span> · {trace.ignoredReasons?.join(", ")}</p>)}</div>}
    {!hasServerResult && resolvedIgnoredTraces.length > 0 && <div className="image-recommendation-conflicts" role="status"><strong>Ignored recommendations</strong>{resolvedIgnoredTraces.map((trace) => <p key={`${trace.kind}:${trace.resourceId}`}><span>{trace.label}</span> · {trace.ignoredReasons.join(", ")}</p>)}</div>}

    <details className="image-recommendation-preview-details">
      <summary className="image-recommendation-preview-summary">
        <strong>{hasServerResult ? "Actual applied values" : "適用プレビュー"}</strong>
        <span className="form-hint">{hasServerResult ? "完了Runのserver snapshot" : "Generate時にserverで解決されるoverlay"}</span>
      </summary>
      <div className="image-recommendation-preview-body">
        <p><b>Positive:</b> {hasServerResult ? serverSnapshot?.prompt || "(empty)" : resolved.actualPositivePrompt || "(empty)"}</p>
        <p><b>Negative:</b> {hasServerResult ? serverSnapshot?.negativePrompt || "(empty)" : resolved.actualNegativePrompt || "(empty)"}</p>
        {(hasServerResult ? visibleSnapshotSettings : previewSettings).length > 0 && <p><b>Settings:</b> {(hasServerResult ? visibleSnapshotSettings : previewSettings).map(([key, value]) => `${key}=${String(value)}`).join(" · ")}</p>}
        {loraSelections.length > 0 && <p><b>LoRA:</b> {loraSelections.map((selection) => `${friendlyLabel(selection.adapterId, "lora")} × ${selection.strength ?? "?"}${selection.enabled === false ? " · disabled" : ""}`).join(" · ")}</p>}
        {hasServerResult && serverTrace.length > 0 && <div className="image-recommendation-trace-list">{serverTrace.map((trace) => <p key={`${trace.resourceKind}:${trace.resourceId}`}><span>{friendlyLabel(trace.resourceId, trace.resourceKind)}</span>{trace.ignoredReasons?.length ? ` · ${trace.ignoredReasons.join(", ")}` : trace.effectiveSettingsEnabled || trace.effectivePromptEnabled ? " · applied" : " · disabled"}</p>)}</div>}
        {!hasServerResult && resolved.trace.map((trace) => <p className="image-recommendation-trace" key={`${trace.kind}:${trace.resourceId}`}><span>{trace.label}</span>{trace.ignoredReasons.length ? ` · ${trace.ignoredReasons.join(", ")}` : trace.settingsEnabled || trace.promptEnabled ? " · applied" : " · disabled"}</p>)}
      </div>
    </details>
  </section>;
}

export default ImageRecommendationsPanel;

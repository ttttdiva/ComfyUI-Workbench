import { useEffect, useRef, useState } from "react";
import type { PromptComponent, VariationProgramApiClient } from "./api/variationProgramTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { PresetRevision } from "./api/presetTypes";
import type { LibraryAsset } from "./api/coreTypes";
import type { StyleBinding } from "./api/styleComparisonTypes";
import { Button, Dialog, Field, Input, Notice, NumberInput, Select, Textarea } from "./StudioPrimitives";
import { operationKey } from "./styleComparisonState";
import { resolveStylePreset, resolveStyleReference, stylePresetKey } from "./styleRecipeState";

interface Props {
  api: VariationProgramApiClient;
  component?: PromptComponent;
  assets: readonly LibraryAsset[];
  presets: readonly PresetRevision[];
  models: readonly ImageModelSelection[];
  onSaved: (component: PromptComponent) => void;
  onClose: () => void;
}
export function StyleRecipeEditor({ api, component, assets, presets, models, onSaved, onClose }: Props) {
  const revision = component?.latestRevision;
  const existing = revision?.metadata.style_binding as StyleBinding | undefined;
  const [label, setLabel] = useState(revision?.label ?? "");
  const [positive, setPositive] = useState(revision?.templateSource ?? "");
  const [negative, setNegative] = useState(revision?.negativeTemplateSource ?? "");
  const [model, setModel] = useState(existing?.image_model_selection_id ?? "");
  const [presetKey, setPresetKey] = useState(existing?.preset ? stylePresetKey(existing.preset) : "");
  const [referenceId, setReferenceId] = useState(existing?.references[0]?.asset_id ?? "");
  const [role, setRole] = useState<"vibe" | "style">(existing?.references[0]?.role ?? "vibe");
  const [strength, setStrength] = useState(existing?.references[0]?.strength ?? 0.6);
  const [information, setInformation] = useState(existing?.references[0]?.information_extracted ?? 1);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [pending, setPending] = useState<{ signature: string; key: string }>();
  const live = useRef(0);
  useEffect(() => { live.current += 1; return () => { live.current += 1; }; }, [api]);
  // Complex source must not be silently flattened by this simple editor.
  const complex = (revision?.positiveSegments.length ?? 0) > 1 || (existing?.references.length ?? 0) > 1
    || Boolean(existing?.loras.length) || Boolean(revision && Object.keys(revision.exports).length)
    || Boolean(revision && !revision.templateSource && revision.positiveSegments.length)
    || Boolean(revision?.positiveSegments.some((s) => s.weight !== 1 || s.category !== "positive"));
  const save = async () => {
    if (busy || complex) return;
    const epoch = live.current;
    let binding: StyleBinding;
    try {
      binding = {
        version: "style-binding.v1",
        preset: resolveStylePreset(existing?.preset, presetKey, presets),
        image_model_selection_id: model || null,
        references: resolveStyleReference(existing?.references[0], referenceId, assets, { role, strength, information_extracted: information }),
        loras: [],
      };
    } catch (e) { setError(e instanceof Error ? e.message : "参照先を検証できませんでした。"); return; }
    const input = {
      label: label.trim(), templateSource: positive.trim(), defaultCategory: positive.trim() ? "positive" : undefined,
      negativeTemplateSource: negative.trim(), metadata: { kind: "generic", mode: revision?.metadata.mode ?? "literal", allow_duplicate: revision?.metadata.allowDuplicate ?? false, identity_version_id: revision?.metadata.identityVersion ?? null, style_binding: binding },
      compatibility: revision?.compatibility, parameters: revision?.parameters, baseWeight: revision?.baseWeight, qualityScore: revision?.qualityScore,
    };
    if (!input.label || !positive.trim() && !negative.trim() && !model && !binding.preset && !binding.references.length) {
      setError("名前と、画風Promptまたは実行設定を指定してください。"); return;
    }
    const signature = JSON.stringify(input);
    const key = pending?.signature === signature ? pending.key : operationKey();
    setPending({ signature, key }); setBusy(true); setError(undefined);
    try {
      const result = component
        ? await api.createComponentRevision(component.componentId, { ...input, expectedLatestRevisionId: component.latestRevisionId, idempotencyKey: key })
        : await api.createComponent({ ...input, componentKind: "selectable", roleId: "style", namespacePath: `styles/user/${key}`, idempotencyKey: key });
      if (epoch === live.current) { onSaved(result); onClose(); }
    } catch (e) { if (epoch === live.current) setError(e instanceof Error ? e.message : "Styleを保存できませんでした。"); }
    finally { if (epoch === live.current) setBusy(false); }
  };
  return <Dialog title={component ? "Edit Style" : "New Style"} onClose={busy ? undefined : onClose}>
    {complex && <Notice tone="warning">複数segment・複数Reference等を含むStyleは、この簡易editorでは変更しません。型付きComponent APIで編集してください。</Notice>}
    <Field label="Name" htmlFor="style-name"><Input id="style-name" value={label} onChange={(e) => setLabel(e.target.value)} maxLength={160} /></Field>
    <Field label="Style Prompt" htmlFor="style-positive" hint="Character・Pose・Situationは共通条件側へ残してください。"><Textarea id="style-positive" value={positive} onChange={(e) => setPositive(e.target.value)} /></Field>
    <Field label="Negative Prompt" htmlFor="style-negative"><Textarea id="style-negative" value={negative} onChange={(e) => setNegative(e.target.value)} /></Field>
    <details><summary>Render recipe</summary>
      <Field label="Model" htmlFor="style-model"><Select id="style-model" value={model} onChange={(e) => setModel(e.target.value)}><option value="">共通Modelを使用</option>{model && !models.some((m) => m.imageModelSelectionId === model) && <option value={model}>保存済みModel（現在の一覧にありません）</option>}{models.map((m) => <option key={m.imageModelSelectionId} value={m.imageModelSelectionId} disabled={!m.available}>{m.label}</option>)}</Select></Field>
      <Field label="Preset" htmlFor="style-preset" hint="画風Prompt、Character、Seed、解像度を含むPresetは比較時に拒否されます。"><Select id="style-preset" value={presetKey} onChange={(e) => setPresetKey(e.target.value)}><option value="">なし</option>{existing?.preset && !presets.some((p) => `${p.presetId}:${p.revision}` === stylePresetKey(existing.preset!)) && <option value={stylePresetKey(existing.preset)}>保存済みPreset · r{existing.preset.revision}</option>}{presets.map((p) => <option key={`${p.presetId}:${p.revision}`} value={`${p.presetId}:${p.revision}`}>{p.name} · r{p.revision}</option>)}</Select></Field>
      <Field label="Style Reference" htmlFor="style-reference"><Select id="style-reference" value={referenceId} onChange={(e) => setReferenceId(e.target.value)}><option value="">なし</option>{existing?.references[0] && !assets.some((a) => a.assetId === existing.references[0].asset_id && a.state === "ready" && a.mimeType.startsWith("image/")) && <option value={existing.references[0].asset_id}>保存済み参照画像（現在の一覧にありません）</option>}{assets.filter((a) => a.state === "ready" && a.mimeType.startsWith("image/")).map((a) => <option key={a.assetId} value={a.assetId}>{a.label}</option>)}</Select></Field>
      {referenceId && <><Field label="Reference role" htmlFor="style-ref-role"><Select id="style-ref-role" value={role} onChange={(e) => setRole(e.target.value as "vibe" | "style")}><option value="vibe">Vibe</option><option value="style">Style reference</option></Select></Field>
        <Field label="Strength" htmlFor="style-strength"><NumberInput id="style-strength" min={0.01} max={1} step={0.01} value={strength} onChange={(e) => setStrength(Number(e.target.value))} /></Field>
        <Field label="Information extracted" htmlFor="style-info"><NumberInput id="style-info" min={0.01} max={1} step={0.01} value={information} onChange={(e) => setInformation(Number(e.target.value))} /></Field></>}
      <Notice>Image LoRAは、このbaselineで実行capabilityが未公開です。H3のLoRAを画像用として流用しません。</Notice>
    </details>
    {error && <Notice tone="danger" role="alert">{error}</Notice>}
    <Button variant="primary" onClick={() => void save()} loading={busy} disabled={complex}>Save Style</Button>
  </Dialog>;
}

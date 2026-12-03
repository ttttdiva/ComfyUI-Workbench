import { isCharacterComponent } from "./characterComponent";
import { SharedCharacterReference } from "./SharedCharacters";
import type { SharedCharacterClient } from "./api/sharedCharacterClient";
import type { AssistantEditingApiClient } from "./api/assistantEditingClient";
import type { AssistantCapability } from "./api/llmTypes";
import { useEffect, useState } from "react";
import type { CanvasApiClient, CanvasImageContextTag } from "./api/canvasTypes";
import type { LibraryAsset } from "./api/coreTypes";
import type { MossCaptionApiClient } from "./api/mossCaptionTypes";
import type { MaterialAssetRole, MaterialCategory, MaterialReferenceAsset, PromptComponent, PromptComponentRevisionInput, VariationProgramApiClient } from "./api/variationProgramTypes";
import { MossCaptionPanel } from "./MossCaptionPanel";
import { Button, Dialog, Field, Input, Select, Textarea } from "./StudioPrimitives";

export interface MaterialEditorProps {
  sharedCharacterClient?: SharedCharacterClient;
  component?: PromptComponent;
  duplicate?: boolean;
  canvasApiClient?: Partial<Pick<CanvasApiClient, "analyzeAssetTags">>;
  category?: MaterialCategory | null;
  initialAsset?: LibraryAsset;
  assets: LibraryAsset[];
  apiClient: VariationProgramApiClient;
  uploadAsset?: (file: File) => Promise<LibraryAsset>;
  mossCaptionApiClient?: MossCaptionApiClient;
  assistantEditingApiClient?: AssistantEditingApiClient;
  onClose(): void;
  onSaved(component: PromptComponent): void;
}

export function materialRevisionPayload(component: PromptComponent | undefined, values: { label: string; tags: string; naturalText: string; negative: string; references: MaterialReferenceAsset[]; provenance: Record<string, unknown> }): PromptComponentRevisionInput {
  const prior = component?.latestRevision;
  return { label: values.label.trim(), templateSource: values.tags, defaultCategory: "positive", negativeTemplateSource: values.negative, naturalText: values.naturalText || null, referenceAssets: values.references, provenance: values.provenance, positiveSegments: prior?.positiveSegments ?? [], parameters: prior?.parameters ?? {}, exports: prior?.exports ?? {}, compatibility: prior?.compatibility, metadata: prior?.metadata ?? { kind: "generic" }, baseWeight: prior?.baseWeight, qualityScore: prior?.qualityScore, expectedLatestRevisionId: component?.latestRevisionId };
}

export function MaterialEditor({ sharedCharacterClient, component, duplicate, canvasApiClient, category, initialAsset, assets, apiClient, uploadAsset, mossCaptionApiClient, assistantEditingApiClient, onClose, onSaved }: MaterialEditorProps) {
  const prior = component?.latestRevision;
  const [materialCategory, setCategory] = useState<MaterialCategory | null>(component?.materialCategory ?? category ?? null);
  const [label, setLabel] = useState(prior?.label ?? (category === "outfit" ? initialAsset?.label?.replace(/\.[^.]+$/, "") : "") ?? "");
  const [handle, setHandle] = useState(component?.handle ?? (initialAsset && category === "outfit" ? `outfit_${crypto.randomUUID().slice(0, 8)}` : ""));
  const [aliases, setAliases] = useState(component?.aliases?.join(", ") ?? "");
  const [tags, setTags] = useState(prior?.templateSource ?? "");
  const [naturalText, setNaturalText] = useState(prior?.naturalText ?? "");
  const [negative, setNegative] = useState(prior?.negativeTemplateSource ?? "");
  const [references, setReferences] = useState<MaterialReferenceAsset[]>(prior?.referenceAssets ?? (initialAsset ? [{ assetId: initialAsset.assetId, checksum: initialAsset.checksum, role: "primary" }] : []));
  const [extraAssets, setExtraAssets] = useState<LibraryAsset[]>(initialAsset ? [initialAsset] : []);
  const [selected, setSelected] = useState(0);
  const [addId, setAddId] = useState("");
  const [provenance, setProvenance] = useState<Record<string, unknown>>(prior?.provenance ?? {});
  const [taggerModel, setTaggerModel] = useState<"cl-tagger-v2-v2_01a" | "wd-eva02-tagger-2026-canary">("cl-tagger-v2-v2_01a");
  const [license, setLicense] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const [tagCandidates, setTagCandidates] = useState<CanvasImageContextTag[]>([]);
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [captionOpen, setCaptionOpen] = useState(false);
  const [capabilities, setCapabilities] = useState<AssistantCapability[]>([]);
  const [selectedCapability, setSelectedCapability] = useState("");
  useEffect(() => {
    let active = true;
    void assistantEditingApiClient?.getCapabilities?.().then((rows) => { if (active) setCapabilities(rows.filter((row) => row.enabled && row.providerId && row.modelId)); }).catch(() => { if (active) setCapabilities([]); });
    return () => { active = false; };
  }, [assistantEditingApiClient]);
  const capability = capabilities.find((row) => row.key === selectedCapability);
  const showExternal = !capability || capability.requiresExternalEgress !== false;
  const showBudget = !capability || capability.supportsCostBudget !== false;
  const [titleApproved, setTitleApproved] = useState(false);
  const [titleExternal, setTitleExternal] = useState(false);
  const [titleBudget, setTitleBudget] = useState(0);
  const [titles, setTitles] = useState<{ title: string; handle: string }[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const allAssets = [...assets, ...extraAssets];
  const add = (asset: LibraryAsset) => { if (!asset.checksum) return; setReferences((old) => old.some((r) => r.assetId === asset.assetId) || old.length >= 16 ? old : [...old, { assetId: asset.assetId, checksum: asset.checksum, role: old.length ? "other" : "primary" }]); };
  const update = (index: number, patch: Partial<MaterialReferenceAsset>) => setReferences((old) => old.map((ref, i) => i === index ? { ...ref, ...patch } : patch.role === "primary" && ref.role === "primary" ? { ...ref, role: "other" } : ref));
  const upload = async (files: FileList | File[]) => { if (!uploadAsset) return; setBusy(true); try { for (const file of Array.from(files)) { const asset = await uploadAsset(file); setExtraAssets((old) => [...old, asset]); add(asset); } } catch (e) { setError(e instanceof Error ? e.message : "画像を追加できませんでした。"); } finally { setBusy(false); } };
  const save = async () => { const normalized = handle.normalize("NFKC"); if (materialCategory === "outfit" && !tags.trim() && !naturalText.trim()) { setError("衣装の特徴をタグまたは自然文で入力してください。"); return; } if (!label.trim() || !normalized || !/^[\p{L}\p{N}_-]{1,64}$/u.test(normalized)) { setError("名前と、文字・数字・_・- からなる64文字以内の handle を入力してください。"); return; } setBusy(true); setError(""); try { const input = materialRevisionPayload(duplicate ? undefined : component, { label, tags: materialCategory === "outfit" ? (tags.trim() || naturalText.trim()) : tags, naturalText, negative, references, provenance }); const identity = { materialCategory, handle: normalized, aliases: aliases.split(/[,，]/).map((x) => x.trim()).filter(Boolean) }; let saved: PromptComponent; if (component && !duplicate) { await apiClient.createComponentRevision(component.componentId, input); try { saved = await apiClient.patchComponent(component.componentId, identity); } catch (e) { throw new Error(`本文と画像は保存されましたが、カテゴリ・handle・別名の保存に失敗しました。再読み込みしてください。${e instanceof Error ? ` ${e.message}` : ""}`); } } else { saved = await apiClient.createComponent({ ...input, ...identity, componentKind: "selectable", roleId: materialCategory === "character" ? "character" : materialCategory ?? "situation", namespacePath: `materials/${crypto.randomUUID()}` }); } onSaved(saved); } catch (e) { setError(e instanceof Error ? e.message : "素材を保存できませんでした。"); } finally { setBusy(false); } };
  const extractTags = async () => {
    const ref = references[selected];
    if (!ref || !canvasApiClient?.analyzeAssetTags || !Number.isFinite(threshold) || threshold < 0 || threshold > 1) return;
    setBusy(true);
    setError("");
    setTagCandidates([]);
    setSelectedTags([]);
    try {
      const result = await canvasApiClient.analyzeAssetTags(ref.assetId, { checksum: ref.checksum, threshold, modelId: taggerModel, licenseAcknowledged: license });
      const priority = (group?: string) => group === "character" || group === "copyright" ? 0 : 1;
      const found = [...result.tags].sort((a, b) => priority(a.group) - priority(b.group));
      setTagCandidates(found);
      setSelectedTags(found.filter((tag) => tag.group === "general" || tag.group === "character" || (tag.group === "copyright" && tag.confidence >= 0.6)).map((tag) => tag.tag));
      setProvenance((old) => ({ ...old, tagger: { model_id: taggerModel, threshold } }));
    } catch (e) {
      setError(e instanceof Error ? e.message : "タグを抽出できませんでした。");
    } finally {
      setLicense(false);
      setBusy(false);
    }
  };
  const suggest = async () => { if (!materialCategory) { setError("タイトル候補にはカテゴリを選択してください。"); return; } setBusy(true); setError(""); try { const candidates = await apiClient.suggestMaterialTitle({ category: materialCategory, tags: tags.split(",").map((x) => x.trim()).filter(Boolean), caption: naturalText, approved: titleApproved, externalEgress: showExternal && titleExternal, maxCostMicros: showBudget ? titleBudget : undefined, providerId: capability?.providerId, modelId: capability?.modelId }); setTitles(candidates); setProvenance((old) => ({ ...old, title: { source: "suggest-title" } })); } catch (e) { setError(e instanceof Error ? e.message : "タイトル候補を取得できませんでした。"); } finally { setBusy(false); } };
  return <Dialog title={component ? "素材を編集" : "素材を作成"} onClose={onClose} className="material-editor"><div style={{ display: "grid", gap: "var(--space-3)", minWidth: 0 }} onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); void upload(e.dataTransfer.files); }}>
    {sharedCharacterClient && component && !duplicate && isCharacterComponent(component) && <SharedCharacterReference client={sharedCharacterClient} componentId={component.componentId} />}
    {error && <p className="form-error" role="alert">{error}</p>}
    <Field label="カテゴリ"><Select aria-label="カテゴリ" value={materialCategory ?? ""} onChange={(e) => setCategory((e.target.value || null) as MaterialCategory | null)}><option value="">テキスト</option><option value="character">キャラ</option><option value="outfit">衣装</option><option value="style">画風</option><option value="prop">小道具</option><option value="background">背景</option></Select></Field>
    <Field label="名前" required><Input aria-label="名前" value={label} onChange={(e) => setLabel(e.target.value)} /></Field><Field label="handle" required><Input aria-label="handle" value={handle} onChange={(e) => setHandle(e.target.value)} /></Field><Field label="別名（カンマ区切り）"><Input aria-label="別名（カンマ区切り）" value={aliases} onChange={(e) => setAliases(e.target.value)} /></Field>
    <Field label="タグ"><Textarea aria-label="タグ" value={tags} onChange={(e) => setTags(e.target.value)} /></Field><Field label="自然文"><Textarea aria-label="自然文" value={naturalText} onChange={(e) => setNaturalText(e.target.value)} /></Field><Field label="Negative"><Textarea aria-label="Negative" value={negative} onChange={(e) => setNegative(e.target.value)} /></Field>
    <h3>画像</h3>{references.map((ref, index) => { const asset = allAssets.find((a) => a.assetId === ref.assetId); return <div key={ref.assetId} className="library-collection-card panel-card" style={{ display: "grid", gap: 8, minWidth: 0 }}><label className="studio-checkbox-label"><input className="studio-checkbox" type="radio" name="material-image" checked={selected === index} disabled={busy} onChange={() => { setSelected(index); setTagCandidates([]); setSelectedTags([]); }} /> {asset?.label ?? ref.assetId}</label>{asset?.thumbnailUrl && <img src={asset.thumbnailUrl} alt="" style={{ width: 96, maxWidth: "100%" }} />}<Select aria-label="画像の役割" value={ref.role} onChange={(e) => update(index, { role: e.target.value as MaterialAssetRole })}>{["primary", "outfit", "face", "full_body", "style", "other"].map((role) => <option key={role}>{role}</option>)}</Select><Input aria-label="画像ラベル" placeholder="衣装名など" value={ref.label ?? ""} onChange={(e) => update(index, { label: e.target.value })} /><Input aria-label="画像メモ" placeholder="メモ" value={ref.note ?? ""} onChange={(e) => update(index, { note: e.target.value })} /><div style={{ display: "grid", gap: "var(--space-2)" }}><Button type="button" disabled={busy || index === 0} onClick={() => setReferences((old) => { const next = [...old]; [next[index - 1], next[index]] = [next[index], next[index - 1]]; setSelected(index - 1); return next; })}>上へ</Button><Button type="button" disabled={busy} onClick={() => { setReferences((old) => old.filter((_, i) => i !== index)); setSelected(0); setTagCandidates([]); setSelectedTags([]); }}>削除</Button></div></div>; })}
    <Field label="Asset を追加"><Select aria-label="Asset を追加" value={addId} onChange={(e) => setAddId(e.target.value)}><option value="">選択</option>{assets.filter((a) => a.mediaType === "picture" && a.state === "ready" && !references.some((r) => r.assetId === a.assetId)).map((a) => <option key={a.assetId} value={a.assetId}>{a.label}</option>)}</Select></Field><Button type="button" onClick={() => { const asset = assets.find((a) => a.assetId === addId); if (asset) add(asset); setAddId(""); }} disabled={!addId}>追加</Button>{uploadAsset && <label className="studio-field"><span className="studio-field-label">画像を追加（またはドロップ）</span><input className="studio-input" type="file" accept="image/*" multiple onChange={(e) => { if (e.target.files) void upload(e.target.files); }} /></label>}
    <details className="library-manager" style={{ minWidth: 0, overflowWrap: "anywhere" }}><summary className="eyebrow">タグ抽出</summary><Field label="Taggerモデル"><Select aria-label="Taggerモデル" disabled={busy} value={taggerModel} onChange={(e) => { setTaggerModel(e.target.value as typeof taggerModel); setLicense(false); setTagCandidates([]); setSelectedTags([]); }}><option value="cl-tagger-v2-v2_01a">CL Tagger v2</option><option value="wd-eva02-tagger-2026-canary">WD EVA02</option></Select></Field>{taggerModel === "cl-tagger-v2-v2_01a" && <label className="studio-checkbox-label"><input className="studio-checkbox" type="checkbox" checked={license} onChange={(e) => setLicense(e.target.checked)} /> <a href="https://huggingface.co/CityLight/CL_Tagger" target="_blank" rel="noreferrer">CL Tagger license</a> にこの依頼で同意</label>}<Field label="候補選択の閾値"><Input aria-label="候補選択の閾値" disabled={busy} type="number" min="0" max="1" step="0.05" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} /></Field><Button type="button" disabled={busy || !references[selected] || !canvasApiClient?.analyzeAssetTags || !Number.isFinite(threshold) || threshold < 0 || threshold > 1 || (taggerModel === "cl-tagger-v2-v2_01a" && !license)} onClick={() => void extractTags()}>タグ抽出</Button><div style={{ display: "grid", minWidth: 0 }}>{tagCandidates.map((tag) => <label key={`${tag.group}-${tag.tag}`} className="studio-checkbox-label"><input className="studio-checkbox" type="checkbox" checked={selectedTags.includes(tag.tag)} onChange={(e) => setSelectedTags((old) => e.target.checked ? [...old, tag.tag] : old.filter((x) => x !== tag.tag))} /> {tag.group ?? "その他"}: {tag.tag} ({Math.round(tag.confidence * 100)}%)</label>)}</div>{tagCandidates.length > 0 && <Button type="button" onClick={() => setTags((old) => [old, ...selectedTags].filter(Boolean).join(", "))}>選択したタグを追加</Button>}</details>
    <label className="studio-checkbox-label"><input className="studio-checkbox" type="checkbox" checked={titleApproved} onChange={(e) => setTitleApproved(e.target.checked)} /> タイトル生成を許可</label><Field label="タイトル生成の provider / model"><Select aria-label="タイトル生成の provider / model" value={selectedCapability} onChange={(e) => { setSelectedCapability(e.target.value); setTitleExternal(false); }}><option value="">サーバー既定</option>{capabilities.map((row) => <option key={row.key} value={row.key}>{row.label}</option>)}</Select></Field>{showExternal && <label className="studio-checkbox-label"><input className="studio-checkbox" type="checkbox" checked={titleExternal} onChange={(e) => setTitleExternal(e.target.checked)} /> 外部 provider へのテキスト送信を許可</label>}{showBudget && <Field label="タイトル生成の上限費用（micros）"><Input aria-label="タイトル生成の上限費用（micros）" type="number" min="0" required value={titleBudget} onChange={(e) => setTitleBudget(Math.max(0, Number(e.target.value)))} /></Field>}
    <div style={{ display: "grid", gap: "var(--space-2)" }}><Button type="button" disabled={!references[selected] || !mossCaptionApiClient} onClick={() => setCaptionOpen(true)}>説明を生成</Button><Button type="button" disabled={busy || !titleApproved || (Boolean(capability) && showExternal && !titleExternal)} onClick={() => void suggest()}>タイトル候補</Button></div>{titles.map((item) => <Button key={`${item.title}-${item.handle}`} type="button" onClick={() => { setLabel(item.title); setHandle(item.handle); }}>{item.title} @{item.handle}</Button>)}
    <div style={{ display: "grid", gap: "var(--space-2)" }}><Button variant="primary" type="button" disabled={busy} onClick={() => void save()}>保存</Button><Button type="button" onClick={onClose}>キャンセル</Button></div>
  </div>{captionOpen && references[selected] && mossCaptionApiClient && <MossCaptionPanel sources={[{ sourceType: "asset", sourceId: references[selected].assetId, checksum: references[selected].checksum, label: allAssets.find((a) => a.assetId === references[selected].assetId)?.label ?? "画像" }]} apiClient={mossCaptionApiClient} onClose={() => setCaptionOpen(false)} onUsePrompt={(text) => { setNaturalText(text); setProvenance((old) => ({ ...old, caption: { source: "moss_caption" } })); setCaptionOpen(false); }} />}</Dialog>;
}

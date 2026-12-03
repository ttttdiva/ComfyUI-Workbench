import { useMemo, useRef, useState, type ReactNode } from "react";
import type { LibraryAsset } from "./api/coreTypes";
import type {
  ImageCharacterPrompt,
  ImageGenerationSemantics,
  ImageStructuredCapabilities,
  ImageVibeReference,
  PreciseReferenceInput,
} from "./api/imageGenerationTypes";
import { PromptAssistTextarea } from "./PromptAssist";
import { InlineHelp } from "./components/ui";

/** Structured Prompt Library components bound to one character slot. The
 * component revisions stay canonical; the card only projects their labels. */
export interface CharacterSlotComponents {
  slotIndex: number;
  items: Array<{ role: string; roleLabel: string; label: string }>;
}

export interface NovelAIAdvancedControlsProps {
  capabilities: ImageStructuredCapabilities;
  providerFamily?: string;
  preciseReferenceAssetIds?: string[];
  showModeSelector?: boolean;
  showAlphaOutput?: boolean;
  assets: LibraryAsset[];
  value: ImageGenerationSemantics;
  onChange: (value: ImageGenerationSemantics) => void;
  uploadAsset?: (file: File) => Promise<string>;
  /** Direct Compose slots (Character / Outfit / Expression ...) per character. */
  characterSlots?: CharacterSlotComponents[];
  /** Open the existing Prompt Library picker for a slot role. */
  onEditCharacterSlot?: (role: string, slotIndex: number) => void;
}

/** Human-readable placement of a normalized center point (0..1). */
export function describeCharacterPosition(position: { x: number; y: number } | undefined): string {
  if (!position) return "AI placement";
  const column = position.x < 0.34 ? "left" : position.x > 0.66 ? "right" : "center";
  const row = position.y < 0.34 ? "top" : position.y > 0.66 ? "bottom" : "middle";
  return row === "middle" && column === "center" ? "center" : row === "middle" ? column : `${row} ${column}`;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

function featureEnabled(capabilities: ImageStructuredCapabilities): boolean {
  return capabilities.multiCharacter
    || Boolean(capabilities.characterActionTags)
    || capabilities.imageToImage
    || capabilities.inpaintMode !== "unsupported"
    || capabilities.vibeTransfer
    || capabilities.alphaOutput;
}

/** Validate only the action-tag prefix contract. The tag body stays raw and
 * is never generated, normalized, or completed by the UI. */
export function novelAiActionTagIssue(tag: string): string | undefined {
  if (!tag) return undefined;
  if (tag.includes("\r") || tag.includes("\n") || tag.includes("\t") || !/^(?:source|target|mutual)#\S.*$/.test(tag)) {
    return "Use source#, target#, or mutual# followed by your tag.";
  }
  return undefined;
}

function firstAssetId(assets: LibraryAsset[]): string {
  return assets[0]?.assetId ?? "";
}

function firstUnusedAssetId(assets: LibraryAsset[], usedIds: string[]): string {
  return assets.find((asset) => !usedIds.includes(asset.assetId))?.assetId ?? "";
}

function updateCharacter(
  value: ImageGenerationSemantics,
  index: number,
  patch: Partial<ImageCharacterPrompt>,
): ImageGenerationSemantics {
  return {
    ...value,
    characters: value.characters.map((item, itemIndex) =>
      itemIndex === index ? { ...item, ...patch } : item,
    ),
  };
}

function imageAssetOptions(assets: LibraryAsset[]): ReactNode {
  return <>
    <option value="">Select an image</option>
    {assets.map((asset) => <option key={asset.assetId} value={asset.assetId}>{asset.label}</option>)}
  </>;
}

export function changeImageGuidanceMode(value: ImageGenerationSemantics, nextMode: string, readyAssets: LibraryAsset[], onChange: (value: ImageGenerationSemantics) => void) {
    if (nextMode === "image-to-image") {
      onChange({
        ...value,
        imageToImage: value.imageToImage ?? { assetId: firstAssetId(readyAssets), strength: 0.7, noise: 0 },
        inpaint: undefined,
      });
      return;
    }
    if (nextMode === "inpaint") {
      const source = value.inpaint;
      const assetId = source?.assetId ?? firstAssetId(readyAssets);
      const maskAssetId = source?.maskAssetId ?? readyAssets.find((asset) => asset.assetId !== assetId)?.assetId ?? "";
      onChange({
        ...value,
        imageToImage: undefined,
        inpaint: { assetId, maskAssetId, addOriginalImage: source?.addOriginalImage ?? true },
      });
      return;
    }
    onChange({ ...value, imageToImage: undefined, inpaint: undefined });
  }

/** Semantic NovelAI controls. Provider payloads and ComfyUI node concepts do
 * not cross this component boundary. */
export function NovelAIAdvancedControls({ capabilities, providerFamily, preciseReferenceAssetIds, assets, value, onChange, uploadAsset, showModeSelector = true, showAlphaOutput = true, characterSlots = [], onEditCharacterSlot }: NovelAIAdvancedControlsProps) {
  const readyAssets = useMemo(
    () => assets.filter((asset) => asset.state === "ready" && asset.mediaType === "picture" && (!asset.mimeType || asset.mimeType.toLowerCase().startsWith("image/"))),
    [assets],
  );
  const mode = value.inpaint ? "inpaint" : value.imageToImage ? "image-to-image" : "none";
  const [emptyCustomPosition, setEmptyCustomPosition] = useState(false);
  const [positionEditorOpen, setPositionEditorOpen] = useState(false);
  const positionGridTriggerRef = useRef<HTMLButtonElement>(null);
  const [positionIndex, setPositionIndex] = useState(0);
  const customPosition = value.characters.length ? value.characters.some(character => Boolean(character.position)) : emptyCustomPosition;
  const activePositionIndex = Math.min(positionIndex, Math.max(0, value.characters.length - 1));
  const [uploading, setUploading] = useState<string>();
  const [uploadError, setUploadError] = useState<string>();
  const uploadRefs = useRef<Record<string, HTMLInputElement | null>>({});

  if (!featureEnabled(capabilities)) return null;

  const setMode = (nextMode: string) => changeImageGuidanceMode(value, nextMode, readyAssets, onChange);

  const handleUpload = async (slot: string, file: File | undefined, apply: (assetId: string) => void) => {
    if (!file || !uploadAsset) return;
    setUploading(slot);
    setUploadError(undefined);
    try {
      apply(await uploadAsset(file));
    } catch {
      // Keep failed uploads inside the controlled form state. An unhandled
      // rejection here otherwise surfaces as a browser console error and
      // leaves the selected semantic asset in an ambiguous state.
      setUploadError("The image could not be uploaded. Try again or choose a ready Library asset.");
    } finally {
      setUploading(undefined);
    }
  };

  const sourceUpload = (slot: string, apply: (assetId: string) => void) => <>
    <label className="text-button image-structured-upload">Upload image
      <input
        ref={(node) => { uploadRefs.current[slot] = node; }}
        className="sr-only"
        type="file"
        accept="image/*"
        aria-label={`Upload ${slot}`}
        onChange={(event) => {
          const file = event.target.files?.[0];
          void handleUpload(slot, file, apply);
          event.target.value = "";
        }}
      />
    </label>
    {uploading === slot && <span className="form-hint">Uploading…</span>}
  </>;

  const updateVibe = (index: number, patch: Partial<ImageVibeReference>) => onChange({
    ...value,
    vibes: value.vibes.map((item, itemIndex) => itemIndex === index ? { ...item, ...patch } : item),
  });

  return <div className="image-structured-controls">
    {uploadError && <p className="form-error" role="alert">{uploadError}</p>}
    {capabilities.multiCharacter && <details open className="image-structured-section" aria-label="Characters"><summary>キャラクタープロンプト<label className="character-order-toggle" title="キャラクターの順序を維持"><input type="checkbox" aria-label="Preserve character order" checked={value.preserveCharacterOrder} onChange={event => onChange({ ...value, preserveCharacterOrder: event.target.checked })} /></label><button type="button" className="secondary-button tiny character-add-button" aria-label="Add character" onClick={event => { event.preventDefault(); onChange({ ...value, characters: [...value.characters, { prompt: "", negativePrompt: "", ...(customPosition ? { position: { x: 0.5, y: 0.5 } } : {}) }] }); }} disabled={value.characters.length >= capabilities.maxCharacterPrompts}>＋ 追加</button></summary><section aria-label="Characters">
      {capabilities.characterPositioning && <div className="character-position-controls" role="group" aria-label="Character positioning" onKeyDown={event => { if (event.key === "Escape" && positionEditorOpen) { event.preventDefault(); event.stopPropagation(); setPositionEditorOpen(false); positionGridTriggerRef.current?.focus(); } }} onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) setPositionEditorOpen(false); }}>
        <span className="character-position-label">位置 <span aria-hidden="true">›</span></span><div className="character-position-segments"><button type="button" aria-pressed={!customPosition} onClick={() => { setEmptyCustomPosition(false); setPositionEditorOpen(false); onChange({ ...value, characters: value.characters.map(character => ({ ...character, position: undefined })) }); }}>AIにおまかせ</button><button type="button" aria-pressed={customPosition} onClick={() => { setEmptyCustomPosition(true); setPositionEditorOpen(true); onChange({ ...value, characters: value.characters.map(character => ({ ...character, position: character.position ?? { x: 0.5, y: 0.5 } })) }); }}>カスタム</button></div>
        <button ref={positionGridTriggerRef} type="button" className="character-position-grid-button" aria-label="Open character position grid" title="キャラクターの配置" aria-expanded={positionEditorOpen && value.characters.length > 0} disabled={value.characters.length === 0} onClick={() => { if (!customPosition) { setEmptyCustomPosition(true); onChange({ ...value, characters: value.characters.map(character => ({ ...character, position: character.position ?? { x: 0.5, y: 0.5 } })) }); } setPositionEditorOpen(open => !open); }}><svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="1.4" aria-hidden="true">{Array.from({ length: 9 }, (_, index) => <rect key={index} x={3 + index % 3 * 7} y={3 + Math.floor(index / 3) * 7} width="4" height="4" rx="0.6" />)}</svg></button>
        {customPosition && positionEditorOpen && value.characters.length > 0 && <div className="character-position-editor" role="group" aria-label="Character position grid">
          <label>Position editor<select aria-label="Position editor character" value={activePositionIndex} onChange={event => setPositionIndex(Number(event.target.value))}>{value.characters.map((_, index) => <option key={index} value={index}>Character {index + 1}</option>)}</select></label>
          <div className="image-character-position-pad" role="button" tabIndex={0} aria-label={`Character ${activePositionIndex + 1} position`} onClick={event => { const rect = event.currentTarget.getBoundingClientRect(); onChange(updateCharacter(value, activePositionIndex, { position: { x: clamp01((event.clientX - rect.left) / (rect.width || 1)), y: clamp01((event.clientY - rect.top) / (rect.height || 1)) } })); }} onKeyDown={event => { const position = value.characters[activePositionIndex].position ?? { x: 0.5, y: 0.5 }; const delta = 0.05; if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Enter", " "].includes(event.key)) return; event.preventDefault(); onChange(updateCharacter(value, activePositionIndex, { position: event.key === "Enter" || event.key === " " ? { x: 0.5, y: 0.5 } : { x: clamp01(position.x + (event.key === "ArrowRight" ? delta : event.key === "ArrowLeft" ? -delta : 0)), y: clamp01(position.y + (event.key === "ArrowDown" ? delta : event.key === "ArrowUp" ? -delta : 0)) } })); }}>
            {value.characters.map((character, index) => character.position && <span key={index} className="image-character-position-marker" style={{ left: `${character.position.x * 100}%`, top: `${character.position.y * 100}%` }}>{index + 1}</span>)}
          </div>
        </div>}
      </div>}
      {value.characters.map((character, index) => {
        const position = character.position;
        const name = character.label?.trim();
        return <article className="image-character-card" key={`character-${index}`} aria-label={name ? `Character ${index + 1}: ${name}` : `Character ${index + 1}`}>
          <div className="image-character-card-header"><strong>Character {index + 1}</strong><input className="studio-input character-name-input" aria-label={`Character ${index + 1} name`} placeholder="Name (optional)" maxLength={80} value={character.label ?? ""} onChange={(event) => onChange(updateCharacter(value, index, { label: event.target.value || undefined }))} /><div className="character-order"><button type="button" className="icon-button" aria-label={`Move Character ${index + 1} up`} disabled={index === 0} onClick={() => { const characters = [...value.characters]; [characters[index - 1], characters[index]] = [characters[index], characters[index - 1]]; onChange({ ...value, characters }); }}>↑</button><button type="button" className="icon-button" aria-label={`Move Character ${index + 1} down`} disabled={index === value.characters.length - 1} onClick={() => { const characters = [...value.characters]; [characters[index + 1], characters[index]] = [characters[index], characters[index + 1]]; onChange({ ...value, characters }); }}>↓</button></div><button type="button" className="icon-button" aria-label={`Remove Character ${index + 1}`} onClick={() => onChange({ ...value, characters: value.characters.filter((_, itemIndex) => itemIndex !== index) })}>×</button></div>
          <label htmlFor={`image-character-${index}-positive`}>Positive Prompt</label>
          <PromptAssistTextarea id={`image-character-${index}-positive`} aria-label={`Character ${index + 1} positive prompt`} label={`Character ${index + 1} positive prompt`} value={character.prompt} onValueChange={(next) => onChange(updateCharacter(value, index, { prompt: next }))} rows={3} />
          {capabilities.perCharacterNegativePrompt && <><label htmlFor={`image-character-${index}-negative`}>Undesired Content</label><PromptAssistTextarea id={`image-character-${index}-negative`} aria-label={`Character ${index + 1} undesired content`} label={`Character ${index + 1} undesired content`} value={character.negativePrompt ?? ""} onValueChange={(next) => onChange(updateCharacter(value, index, { negativePrompt: next }))} rows={2} tools={false} /></>}
          {capabilities.characterActionTags && <div className="character-action-tags" data-character-action-tags={index}>
            <div className="image-character-card-header"><div><span>Action tags</span> <InlineHelp label={`Character ${index + 1} action tags`}><strong>NovelAI action tags</strong><p>Enter raw source#, target#, or mutual# strings. Keep one tag per row; Workbench preserves your text and does not complete tag bodies.</p></InlineHelp></div><button type="button" className="secondary-button tiny" aria-label={`Add action tag for Character ${index + 1}`} onClick={() => onChange(updateCharacter(value, index, { actionTags: [...(character.actionTags ?? []), ""] }))}>Add action tag</button></div>
            {(character.actionTags ?? []).map((tag, tagIndex) => {
              const issue = novelAiActionTagIssue(tag);
              return <div className="character-action-tag-row" key={`action-tag-${tagIndex}`}>
                <input id={`image-character-${index}-action-tag-${tagIndex}`} className="studio-input" aria-label={`Character ${index + 1} action tag ${tagIndex + 1}`} value={tag} onChange={(event) => onChange(updateCharacter(value, index, { actionTags: (character.actionTags ?? []).map((item, itemIndex) => itemIndex === tagIndex ? event.target.value : item) }))} placeholder="source#smiling" />
                <button type="button" className="icon-button" aria-label={`Remove Character ${index + 1} action tag ${tagIndex + 1}`} onClick={() => onChange(updateCharacter(value, index, { actionTags: (character.actionTags ?? []).filter((_, itemIndex) => itemIndex !== tagIndex) }))}>×</button>
                {issue && <p className="form-error" role="alert">{issue}</p>}
              </div>;
            })}
            {(character.actionTags ?? []).length === 0 && <p className="form-hint">No action tags yet.</p>}
          </div>}
          {capabilities.characterPositioning && <div className="character-card-position">
            <span className="character-card-minimap" aria-hidden="true">{position && <span style={{ left: `${position.x * 100}%`, top: `${position.y * 100}%` }} />}</span>
            <span className="form-hint">{describeCharacterPosition(position)}</span>
            {position && <span className="form-hint">x: {position.x.toFixed(2)} · y: {position.y.toFixed(2)}</span>}
            {customPosition && <button type="button" className="text-button tiny" onClick={() => { setPositionIndex(index); setPositionEditorOpen(true); }}>Edit position</button>}
          </div>}
        </article>;
      })}
      {characterSlots.filter((slot) => slot.items.length > 0).map((slot) => <article className="image-character-card is-structured" key={`slot-${slot.slotIndex}`} aria-label={`Prompt Library character ${slot.slotIndex + 1}`}>
        <div className="image-character-card-header"><strong>Character {slot.slotIndex + 1}</strong><span className="status-badge quiet">Prompt Library</span></div>
        <div className="character-card-meta">{slot.items.map((item) => <button type="button" className="secondary-button tiny" key={`${item.role}-${item.label}`} disabled={!onEditCharacterSlot} aria-label={`Change ${item.roleLabel} for character ${slot.slotIndex + 1}: ${item.label}`} onClick={() => onEditCharacterSlot?.(item.role, slot.slotIndex)}>{item.roleLabel}: {item.label}</button>)}</div>
      </article>)}
      {value.characters.length === 0 && !characterSlots.some((slot) => slot.items.length > 0) && <p className="form-hint">No character prompts yet.</p>}
    </section></details>}

    {(capabilities.imageToImage || capabilities.inpaintMode !== "unsupported") && <details className="image-structured-section" data-image-section="guidance" open={mode !== "none"}><summary>参照画像 <span>{[capabilities.imageToImage ? "Image to Image" : "", capabilities.inpaintMode !== "unsupported" ? "Inpaint" : ""].filter(Boolean).join(" / ")}</span><InlineHelp label="参照画像"><strong>Image guidance</strong><p>Use an image asset for img2img or inpainting.</p></InlineHelp></summary><section aria-label="Image guidance">
      <div className="image-character-card-header"><h3>Image guidance</h3></div>
      {showModeSelector && <label htmlFor="image-guidance-mode">Mode<select id="image-guidance-mode" aria-label="Image guidance mode" value={mode} onChange={(event) => setMode(event.target.value)}><option value="none">None</option>{capabilities.imageToImage && <option value="image-to-image">Image to Image</option>}{capabilities.inpaintMode !== "unsupported" && <option value="inpaint">Inpaint</option>}</select></label>}
      {mode === "image-to-image" && value.imageToImage && <div className="image-structured-grid">
        <label htmlFor="image-to-image-source">Image to Image source<select id="image-to-image-source" aria-label="Image to Image source" value={value.imageToImage.assetId} onChange={(event) => onChange({ ...value, imageToImage: { ...value.imageToImage!, assetId: event.target.value } })}>{imageAssetOptions(readyAssets)}</select></label>
        {sourceUpload("Image to Image source", (assetId) => onChange({ ...value, imageToImage: { ...value.imageToImage!, assetId } }))}
        <label htmlFor="image-to-image-strength">Strength<input id="image-to-image-strength" aria-label="Image to Image strength" type="range" min={0.01} max={0.99} step={0.01} value={value.imageToImage.strength} onChange={(event) => onChange({ ...value, imageToImage: { ...value.imageToImage!, strength: Number(event.target.value) } })} /></label>
        <label htmlFor="image-to-image-noise">Noise<input id="image-to-image-noise" aria-label="Image to Image noise" type="range" min={0} max={0.99} step={0.01} value={value.imageToImage.noise} onChange={(event) => onChange({ ...value, imageToImage: { ...value.imageToImage!, noise: Number(event.target.value) } })} /></label>
      </div>}
      {mode === "inpaint" && value.inpaint && <div className="image-structured-grid">
        <label htmlFor="inpaint-source">Inpaint source<select id="inpaint-source" aria-label="Inpaint source" value={value.inpaint.assetId} onChange={(event) => onChange({ ...value, inpaint: { ...value.inpaint!, assetId: event.target.value } })}>{imageAssetOptions(readyAssets)}</select></label>
        {sourceUpload("Inpaint source", (assetId) => onChange({ ...value, inpaint: { ...value.inpaint!, assetId } }))}
        <label htmlFor="inpaint-mask">Inpaint mask<select id="inpaint-mask" aria-label="Inpaint mask" value={value.inpaint.maskAssetId} onChange={(event) => onChange({ ...value, inpaint: { ...value.inpaint!, maskAssetId: event.target.value } })}>{imageAssetOptions(readyAssets)}</select></label>
        {sourceUpload("Inpaint mask", (assetId) => onChange({ ...value, inpaint: { ...value.inpaint!, maskAssetId: assetId } }))}
        <label className="checkbox-label"><input type="checkbox" checked={value.inpaint.addOriginalImage} onChange={(event) => onChange({ ...value, inpaint: { ...value.inpaint!, addOriginalImage: event.target.checked } })} /> Add original image</label>
        {capabilities.inpaintMode === "fallback" && providerFamily === "novelai" && <InlineHelp label="Inpaint fallback"><p>V5 Curated inpainting currently uses the V4.5 Curated inpainting path.</p></InlineHelp>}
      </div>}
    </section></details>}

    {preciseReferenceAssetIds && <details className="image-structured-section" data-image-section="precise-reference"><summary>精密参照 <InlineHelp label="精密参照"><p>複数の参照画像は混合されます。</p></InlineHelp></summary><section aria-label="精密参照">
      {preciseReferenceAssetIds.map((assetId, index) => {
        const item: PreciseReferenceInput = value.preciseReferences?.find((ref) => ref.assetId === assetId) ?? { assetId, mode: "character_and_style", strength: 1, fidelity: 1 };
        const update = (patch: Partial<PreciseReferenceInput>) => onChange({ ...value, preciseReferences: preciseReferenceAssetIds.map((id) => id === assetId ? { ...item, ...patch } : value.preciseReferences?.find((ref) => ref.assetId === id) ?? { assetId: id, mode: "character_and_style", strength: 1, fidelity: 1 }) });
        return <article className="image-vibe-card" key={assetId}><strong>{assets.find((asset) => asset.assetId === assetId)?.label ?? `参照 ${index + 1}`}</strong>
          <label>Mode<select aria-label={`Precise reference ${index + 1} mode`} value={item.mode} onChange={(event) => update({ mode: event.target.value as PreciseReferenceInput["mode"] })}><option value="character">キャラクター</option><option value="style">スタイル</option><option value="character_and_style">キャラクター＋スタイル</option>{capabilities.preciseReferenceVersion === "v5" && <option value="costume">衣装</option>}</select></label>
          {capabilities.preciseReferenceVersion === "v5" && (item.mode === "character" || item.mode === "character_and_style") && <label><input type="checkbox" aria-label={`Precise reference ${index + 1} prefer same outfit`} checked={item.preferSameOutfit ?? (item.mode === "character_and_style")} onChange={(event) => update({ preferSameOutfit: event.target.checked })} />衣装も参照する</label>}
          <label>Strength <output>{item.strength.toFixed(2)}</output><input aria-label={`Precise reference ${index + 1} strength`} type="range" min={0} max={capabilities.preciseReferenceVersion === "v5" ? 5 : 1} step={0.01} value={item.strength} onChange={(event) => update({ strength: Number(event.target.value) })} /></label>
          {capabilities.preciseReferenceVersion !== "v5" && <label>Fidelity <output>{item.fidelity.toFixed(2)}</output><input aria-label={`Precise reference ${index + 1} fidelity`} type="range" min={0} max={1} step={0.01} value={item.fidelity} onChange={(event) => update({ fidelity: Number(event.target.value) })} /></label>}
        </article>;
      })}
      {preciseReferenceAssetIds.length === 0 && <p className="form-hint">参照画像を選択してください。</p>}
    </section></details>}
    {capabilities.vibeTransfer && <details className="image-structured-section" data-image-section="vibe"><summary>Vibe Transfer <span>スタイル参照</span><InlineHelp label="Vibe Transfer"><strong>Vibe Transfer</strong><p>For best results, total reference strength is usually kept around 1.0 or below.</p></InlineHelp></summary><section aria-label="Vibe Transfer">
      <div className="image-character-card-header"><div><h3>Vibe Transfer</h3></div><button type="button" className="secondary-button tiny" onClick={() => onChange({ ...value, vibes: [...value.vibes, { assetId: firstUnusedAssetId(readyAssets, value.vibes.map((vibe) => vibe.assetId)), informationExtracted: 1, strength: 0.6 }] })} disabled={value.vibes.length >= capabilities.maxVibes || !firstUnusedAssetId(readyAssets, value.vibes.map((vibe) => vibe.assetId))}>Add vibe</button></div>
      {value.vibes.map((vibe, index) => <article className="image-vibe-card" key={`vibe-${index}`}>
        <div className="image-vibe-card-header"><strong>Vibe {index + 1}</strong><button type="button" className="icon-button" aria-label={`Remove Vibe ${index + 1}`} onClick={() => onChange({ ...value, vibes: value.vibes.filter((_, itemIndex) => itemIndex !== index) })}>×</button></div>
        <label htmlFor={`image-vibe-${index}-asset`}>Vibe asset<select id={`image-vibe-${index}-asset`} aria-label={`Vibe ${index + 1} asset`} value={vibe.assetId} onChange={(event) => updateVibe(index, { assetId: event.target.value })}>{imageAssetOptions(readyAssets)}</select></label>
        {sourceUpload(`Vibe ${index + 1} asset`, (assetId) => updateVibe(index, { assetId }))}
        <label htmlFor={`image-vibe-${index}-information`}>Information extracted<input id={`image-vibe-${index}-information`} aria-label={`Vibe ${index + 1} information extracted`} type="range" min={0.01} max={1} step={0.01} value={vibe.informationExtracted} onChange={(event) => updateVibe(index, { informationExtracted: Number(event.target.value) })} /></label>
        <label htmlFor={`image-vibe-${index}-strength`}>Strength<input id={`image-vibe-${index}-strength`} aria-label={`Vibe ${index + 1} strength`} type="range" min={0.01} max={1} step={0.01} value={vibe.strength} onChange={(event) => updateVibe(index, { strength: Number(event.target.value) })} /></label>
      </article>)}
      {value.vibes.length === 0 && <p className="form-hint">No vibe references yet.</p>}
    </section></details>}

    {showAlphaOutput && capabilities.alphaOutput && <section className="image-structured-section" aria-label="Alpha output"><div className="image-character-card-header"><h3>Alpha output <InlineHelp label="Alpha output"><strong>Alpha output</strong><p>This V5 model can produce true alpha PNGs. Prompt with <strong>“transparent background”</strong>, <strong>“has alpha”</strong>, or <strong>“alpha transparency”</strong>.</p></InlineHelp></h3></div></section>}
  </div>;
}

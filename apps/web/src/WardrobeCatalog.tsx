import { useEffect, useRef, useState } from "react";
import type { DragEvent } from "react";
import type { PromptComponent } from "./api/variationProgramTypes";
import type { ProtectedMediaLoader } from "./Gallery";
import { useProtectedMedia } from "./Gallery";
import "./WardrobeCatalog.css";

export type WardrobeCategory = "character" | "outfit";
export function wardrobeReferenceAssets(component: PromptComponent) {
  const refs = component.latestRevision?.referenceAssets ?? [];
  return refs.filter(ref => ["primary", "full_body", "face"].includes(ref.role))
    .sort((a, b) => ["primary", "full_body", "face"].indexOf(a.role) - ["primary", "full_body", "face"].indexOf(b.role)).slice(0, 4);
}
export function wardrobeThumbnail(component: PromptComponent) {
  return component.latestRevision?.referenceAssets?.find(ref => ref.role === "primary") ?? component.latestRevision?.referenceAssets?.[0];
}
export function wardrobeItems(components: PromptComponent[], category: WardrobeCategory) {
  return components.filter(item => item.status === "active" && item.roleId === category && (item.materialCategory === category || (category === "outfit" && item.materialCategory == null)) && item.latestRevision && wardrobeThumbnail(item));
}
export function wardrobeFileLabel(file: File) {
  return file.name.replace(/\.[^.]+$/, "").normalize("NFKC").trim().slice(0, 120) || "新規素材";
}
// Local taggers output Danbooru-style tags. Reject identity, pose, background,
// expression and body tags rather than treating a full image caption as clothing.
const clothingNouns = /(?:^|[ _-])(?:dress|shirt|blouse|sweater|cardigan|jacket|coat|raincoat|hoodie|parka|skirt|pants|trousers|shorts|overalls|dungarees|suit|tracksuit|uniform|kimono|yukata|hakama|robe|cloak|cape|vest|corset|apron|pinafore|boots|shoes|sneakers|sandals|socks|stockings|tights|gloves|mittens|scarf|hat|beret|bonnet|belt|necklace|neckwear|necktie|bowtie|tie|sleeves?|collar|cuffs?|buttons?|zipper|ribbon|frills?|lace|denim|plaid|striped|polka dot|checkered|pleated)(?:$|[ _-])/i;
export function extractWardrobeTags(tags: readonly {tag: string; group?: string; confidence: number}[]) {
  const unique = new Set<string>();
  for (const tag of tags) {
    if (tag.group !== "general" || tag.confidence < 0.35) continue;
    const normalized = tag.tag.replace(/_/g, " ").trim();
    if (!clothingNouns.test(normalized) || /(?:hair|eyes?|face|body|skin|background|holding|undressing|nude|underwear|panties|bra|lingerie)/i.test(normalized)) continue;
    unique.add(normalized);
  }
  return [...unique].slice(0, 24).join(", ");
}

function Thumbnail({component, loadAssetMedia}: {component: PromptComponent; loadAssetMedia?: ProtectedMediaLoader}) {
  const ref = wardrobeThumbnail(component);
  const [failed, setFailed] = useState(false);
  const route = ref ? `/api/v1/assets/${encodeURIComponent(ref.assetId)}/${failed ? "content" : "thumbnail"}` : undefined;
  const media = useProtectedMedia(route, loadAssetMedia);
  useEffect(() => { if (media.error && !failed) setFailed(true); }, [media.error, failed]);
  useEffect(() => { setFailed(false); }, [ref?.assetId]);
  return <span className="wardrobe-thumb">{media.url && !media.error ? <img src={media.url} alt="" loading="lazy" onError={() => setFailed(true)} /> : <span aria-hidden="true">◇</span>}</span>;
}

interface Props {
  components: PromptComponent[];
  selectedCharacter?: string;
  selectedOutfit?: string;
  loadAssetMedia?: ProtectedMediaLoader;
  onSelect: (component: PromptComponent, category: WardrobeCategory) => void | Promise<void>;
  onClear: (category: WardrobeCategory) => void;
  onRegister: (file: File, category: WardrobeCategory) => Promise<void>;
  onEdit: (component: PromptComponent) => void;
  onOpenCharacters?: () => void;
  disabledReason?: string;
}

export function WardrobeCatalog({components, selectedCharacter, selectedOutfit, loadAssetMedia, onSelect, onClear, onRegister, onEdit, onOpenCharacters, disabledReason}: Props) {
  const [queries, setQueries] = useState({character:"", outfit:""});
  const [busy, setBusy] = useState<WardrobeCategory>();
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const active = useRef(false);
  const register = async (files: FileList | File[], category: WardrobeCategory) => {
    if (active.current || disabledReason) return;
    const images = Array.from(files).filter(file => file.type.startsWith("image/"));
    if (!images.length) {setError("画像ファイルを選択してください。"); return;}
    active.current = true; setBusy(category); setNotice(""); setError("");
    let completed = 0;
    try {
      for (const file of images) {await onRegister(file, category); completed += 1;}
      setNotice(`${completed} 件の素材を登録しました。`);
    } catch (e) {setError(`${completed ? `${completed} 件登録済み。 ` : ""}${e instanceof Error ? e.message : "素材を登録できませんでした。"}`);}
    finally {active.current = false; setBusy(undefined);}
  };
  const drop = (event: DragEvent, category: WardrobeCategory) => {event.preventDefault(); event.stopPropagation(); void register(event.dataTransfer.files, category);};
  return <section className="wardrobe-catalog" aria-label="着せ替えカタログ">
    <header className="wardrobe-header"><strong>着せ替え</strong><small>キャラクター × 衣装</small></header>
    <p className="form-hint">キャラクター画像はSnapRefへ、衣装は登録済みの説明・タグをプロンプトへ渡します。</p>
    {disabledReason && <p className="form-hint">{disabledReason}</p>}
    {(["character","outfit"] as const).map(category => {
      const label = category === "character" ? "キャラクター" : "衣装";
      const selected = category === "character" ? selectedCharacter : selectedOutfit;
      const rows = wardrobeItems(components, category);
      const query = queries[category].trim().toLocaleLowerCase();
      const shown = rows.filter(item => [item.latestRevision?.label, item.handle, ...(item.aliases ?? [])].join(" ").toLocaleLowerCase().includes(query));
      return <div key={category} className="wardrobe-section" onDragOver={e => {e.preventDefault(); e.stopPropagation();}} onDrop={e => drop(e,category)}>
        <div className="wardrobe-section-head"><strong>{label} <small>{rows.length} 件</small></strong>{selected && <button type="button" className="text-button" disabled={Boolean(disabledReason)} onClick={() => onClear(category)}>選択解除</button>}{category === "character" && onOpenCharacters && <button type="button" className="text-button" onClick={onOpenCharacters}>作品から選ぶ</button>}</div>
        <input className="studio-input wardrobe-search" aria-label={`${label}を検索`} placeholder={`${label}を検索`} value={queries[category]} onChange={e => setQueries(prev => ({...prev,[category]:e.target.value}))}/>
        <div className="wardrobe-grid">
          {shown.map(component => <article key={component.componentId} className={`wardrobe-card${selected === component.componentId ? " selected" : ""}`}>
            <button type="button" className="wardrobe-select" aria-pressed={selected === component.componentId} aria-label={`${label}: ${component.latestRevision?.label}`} disabled={Boolean(disabledReason) || Boolean(busy)} onClick={() => void onSelect(component, category)}>
              <Thumbnail component={component} loadAssetMedia={loadAssetMedia}/><span className="wardrobe-label">{component.latestRevision?.label}</span>
            </button>
            <button type="button" className="wardrobe-edit text-button" disabled={Boolean(busy)} aria-label={`${component.latestRevision?.label}を編集`} onClick={() => onEdit(component)}>編集</button>
          </article>)}
          <label className={`wardrobe-add${busy === category ? " busy" : ""}`}><span aria-hidden="true">＋</span><strong>{busy === category ? "登録中…" : "画像を追加"}</strong><small>D&D / ファイル選択</small><input type="file" accept="image/*" multiple disabled={Boolean(busy) || Boolean(disabledReason)} aria-label={`${label}画像を追加`} onChange={event => {if(event.target.files) void register(event.target.files,category); event.target.value = "";}}/></label>
        </div>
        {!rows.length && <p className="form-hint">画像をドロップするとこの一覧に登録できます。</p>}
      </div>;
    })}
    {notice && <p role="status" className="form-hint">{notice}</p>}{error && <p role="alert" className="form-error">{error}</p>}
  </section>;
}

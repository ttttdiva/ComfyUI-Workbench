import { usePresentationBack } from "./usePresentationBack";
import { useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { ImageGenerationApiClient, ImageLoraOption } from "./api/imageGenerationTypes";
import { Dialog } from "./StudioPrimitives";
import { StudioIcon } from "./StudioIcon";

/** Display only an explicit sidecar/catalog label; never infer it from a path. */
function explicitBaseModelLabel(option: ImageLoraOption): string | undefined {
  const source = option as ImageLoraOption & { baseModelLabel?: unknown; base_model_label?: unknown };
  const value = source.baseModelLabel ?? source.base_model_label;
  if (typeof value !== "string") return undefined;
  const normalized = value.trim().replace(/\s+/g, " ");
  return normalized && normalized.length <= 48 ? normalized : undefined;
}

function LoraPreview({ option, load }: { option: ImageLoraOption; load?: (adapterId: string) => Promise<Blob> }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [visible, setVisible] = useState(typeof IntersectionObserver === "undefined");
  const [url, setUrl] = useState<string>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (visible || !ref.current || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { setVisible(true); observer.disconnect(); } }, { rootMargin: "120px" });
    observer.observe(ref.current); return () => observer.disconnect();
  }, [visible]);
  useEffect(() => {
    let active = true; let objectUrl: string | undefined;
    setUrl(undefined); setFailed(false);
    if (visible && option.previewUrl && load) void load(option.adapterId).then(blob => { if (active) { objectUrl = URL.createObjectURL(blob); setUrl(objectUrl); } }).catch(() => { if (active) setFailed(true); });
    return () => { active = false; if (objectUrl) URL.revokeObjectURL(objectUrl); };
  }, [load, option.adapterId, option.previewUrl, visible]);
  const baseModelLabel = explicitBaseModelLabel(option);
  return <span ref={ref} className="lora-browser-preview">{url && !failed ? <img src={url} alt={`${option.displayName ?? option.label} preview`} loading="lazy" onError={() => setFailed(true)} /> : <><StudioIcon name="create" /><small>{option.previewUrl ? failed ? "Preview unavailable" : "Loading…" : "No preview"}</small></>} {baseModelLabel && <span className="lora-browser-base-model-label" aria-label={`Base model ${baseModelLabel}`}>{baseModelLabel}</span>}</span>;
}

export function LoraBrowser({ open, onClose, options, selected, limit, onAdd, apiClient }: { open: boolean; onClose: () => void; options: ImageLoraOption[]; selected: ReadonlySet<string>; limit: number; onAdd: (id: string) => void; apiClient?: Pick<ImageGenerationApiClient, "listLoras" | "loadLoraPreview"> }) {
  usePresentationBack(open, onClose);
  const [query, setQuery] = useState("");
  const [recent, setRecent] = useState<string[]>([]);
  const [recentOnly, setRecentOnly] = useState(false);
  const [category, setCategory] = useState("");
  const [library, setLibrary] = useState<ImageLoraOption[]>([]);
  const [error, setError] = useState(false);
  const [loading, setLoading] = useState(false);
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (!open || !apiClient?.listLoras) return;
    let active = true;
    setLoading(true); setError(false);
    void apiClient.listLoras().then(items => { if (active) setLibrary(items); }).catch(() => { if (active) setError(true); }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [apiClient, open, attempt]);
  const inventory = useMemo(() => options.length ? options.map(option => { const details = library.find(item => item.adapterId === option.adapterId); return { ...details, ...option, previewUrl: option.previewUrl ?? details?.previewUrl, displayName: option.displayName ?? details?.displayName, category: option.category ?? details?.category }; }) : library, [options, library]);
  const categories = [...new Set(inventory.flatMap(option => option.category ? [option.category] : []))].sort();
  const filtered = inventory.filter(option => (!recentOnly || recent.includes(option.adapterId)) && (!category || !categories.includes(category) || option.category === category) && `${option.label} ${option.displayName ?? ""}`.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase()));
  const browsableOnly = !options.length || limit <= 0;
  return createPortal(<Dialog open={open} title="LoRA" onClose={onClose} className="lora-browser">
    <div className="lora-browser-tools"><input className="studio-input" type="search" aria-label="Search LoRA" placeholder="Search LoRA…" value={query} onChange={e => setQuery(e.target.value)} /><button type="button" className="secondary-button" aria-pressed={recentOnly} onClick={() => setRecentOnly(!recentOnly)}>最近追加</button></div>
    <div className="lora-browser-filters">{categories.length > 0 && <label>Category<select className="studio-select" aria-label="LoRA category" value={categories.includes(category) ? category : ""} onChange={e => setCategory(e.target.value)}><option value="">すべて</option>{categories.map(value => <option key={value}>{value}</option>)}</select></label>}<p className="form-hint">{browsableOnly ? "閲覧のみ · 選択中のモデルではLoRAを追加できません。" : `${selected.size} / ${limit} selected · このモデルのLoRA`}</p></div>
    {error && <p role="alert">LoRA一覧を読み込めませんでした。<button type="button" className="text-button" onClick={() => setAttempt(value => value + 1)}>再試行</button></p>}
    {loading && <p role="status">LoRAを読み込み中…</p>}
    <div className="lora-browser-grid">{filtered.map(option => <button type="button" key={option.adapterId} className="lora-browser-tile" aria-label={`Add ${option.label}`} aria-pressed={selected.has(option.adapterId)} disabled={browsableOnly || selected.has(option.adapterId) || selected.size >= limit} onClick={() => { onAdd(option.adapterId); setRecent(current => [option.adapterId, ...current.filter(id => id !== option.adapterId)].slice(0, 24)); }}>
      <LoraPreview option={option} load={apiClient?.loadLoraPreview} /><strong>{option.displayName ?? option.label}</strong><span>{selected.has(option.adapterId) ? "✓ Selected" : browsableOnly ? option.category ?? "LoRA" : "+ Add"}</span>
    </button>)}</div>
    {!filtered.length && !loading && !error && <p role="status">{inventory.length ? "一致するLoRAはありません。" : "設定済みフォルダにLoRAがありません。"}</p>}
  </Dialog>, document.body);
}

import { usePresentationBack } from "./usePresentationBack";
import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { scopedMediaRoute, useProtectedMedia, GalleryMediaCard, type GalleryMediaItem, type ProtectedMediaLoader } from "./Gallery";
import { Dialog } from "./StudioPrimitives";
import { StudioIcon } from "./StudioIcon";

/** 表示上の時間区分。canonical timestamp不在時には日時を推定しない。 */
export function groupGenerated(items: GalleryMediaItem[]) {
  const groups = new Map<string, { label: string; items: GalleryMediaItem[] }>();
  const sorted = [...items].sort((a, b) => (Date.parse(b.createdAt ?? "") || 0) - (Date.parse(a.createdAt ?? "") || 0));
  for (const item of sorted) {
    const date = new Date(item.createdAt ?? "");
    const valid = Number.isFinite(date.getTime());
    const key = valid ? `${date.getFullYear()}-${date.getMonth()}-${date.getDate()}` : "unknown";
    const group = groups.get(key) ?? { label: valid ? date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "日時未登録", items: [] };
    group.items.push(item); groups.set(key, group);
  }
  return [...groups.entries()];
}

export function GeneratedMediaTile({ item, loadAssetMedia, selected, onSelect }: { item: GalleryMediaItem; loadAssetMedia?: ProtectedMediaLoader; selected?: boolean; onSelect?: () => void }) {
  const [open, setOpen] = useState(false);
  usePresentationBack(open, () => setOpen(false));
  const ref = useRef<HTMLElement>(null);
  const [visible, setVisible] = useState(typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (visible || !ref.current || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { setVisible(true); observer.disconnect(); } }, { rootMargin: "240px" });
    observer.observe(ref.current); return () => observer.disconnect();
  }, [visible]);
  const video = item.mediaType === "video" || item.mimeType?.startsWith("video/");
  const audio = item.mediaType === "audio" || item.mimeType?.startsWith("audio/");
  const route = scopedMediaRoute(item.thumbnailUrl ?? item.posterUrl ?? (!video && !audio ? item.contentUrl : undefined));
  const preview = useProtectedMedia(visible ? route : undefined, loadAssetMedia);
  return <article ref={ref} className={`generated-media-tile${selected ? " is-selected" : ""}`} aria-label={item.label ?? item.title}>
    <button type="button" className="generated-media-image" aria-label={`Preview ${item.label ?? item.title}`} onClick={() => onSelect ? onSelect() : setOpen(true)}>{preview.url ? <img src={preview.url} alt={item.label ?? item.title} loading="lazy" /> : <span className="generated-media-placeholder"><StudioIcon name={video ? "video" : "create"} /><small>{preview.loading ? "Loading…" : preview.error ? "Preview unavailable" : video ? "Video" : audio ? "Audio" : "No preview"}</small></span>}</button>
    {onSelect && <label className="generated-tile-select"><input type="checkbox" checked={Boolean(selected)} onChange={onSelect} aria-label={`Select ${item.label ?? item.title}`} /></label>}
    <button type="button" className="generated-tile-info" aria-label={`Details: ${item.label ?? item.title}`} onClick={() => setOpen(true)}>ⓘ</button>
    <span className="generated-tile-caption">{item.label ?? item.title}</span>
    {open && createPortal(<Dialog open={open} onClose={() => setOpen(false)} title={item.label ?? item.title} className="generated-detail"><GalleryMediaCard item={{ ...item, thumbnailUrl: undefined }} loadAssetMedia={loadAssetMedia} />{item.createdAt && <p>{item.createdAt}</p>}{item.prompt && <p className="generated-detail-prompt">{item.prompt}</p>}</Dialog>, document.body)}
  </article>;
}

export function GeneratedGallery({ items, loadAssetMedia, selectedIds, onSelect, children }: { items: GalleryMediaItem[]; loadAssetMedia?: ProtectedMediaLoader; selectedIds?: ReadonlySet<string>; onSelect?: (item: GalleryMediaItem) => void; children?: ReactNode }) {
  const [limit, setLimit] = useState(80);
  const groups = useMemo(() => groupGenerated(items).map(([id, group]) => ({ id, ...group })), [items]);
  let count = 0;
  return <div className="generated-gallery">
    {groups.map(group => { const visible = group.items.slice(0, Math.max(0, limit - count)); count += group.items.length; return visible.length > 0 && <section key={group.id} className="generated-gallery-group" aria-label={group.label}><h3>{group.label}<span>{group.items.length} outputs</span></h3><div className="generated-gallery-grid">{visible.map(item => <GeneratedMediaTile key={item.id} item={item} loadAssetMedia={loadAssetMedia} selected={selectedIds?.has(item.id)} onSelect={onSelect ? () => onSelect(item) : undefined} />)}</div></section>; })}
    {items.length > limit && <button type="button" className="secondary-button" onClick={() => setLimit(value => value + 80)}>さらに表示 ({items.length - limit})</button>}
    {children}
  </div>;
}

import { useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent } from "react";
import { Button, Input, Select, Tabs } from "../components/ui";
import { scopedMediaRoute, useProtectedMedia } from "../Gallery";
import type { ProtectedMediaLoader } from "../Gallery";
import { sortCanvasMaterialsNewestFirst, type CanvasMaterial, type CanvasMaterialOrigin } from "./canvasMaterials";

export type ProjectMaterialsTrayTab = "materials" | "history";

export interface ProjectMaterialsTrayProps {
  materials?: readonly CanvasMaterial[];
  open?: boolean;
  activeTab?: ProjectMaterialsTrayTab;
  onTabChange?: (tab: ProjectMaterialsTrayTab) => void;
  onClose?: () => void;
  onPlace: (material: CanvasMaterial) => void | Promise<void>;
  loadAssetMedia?: ProtectedMediaLoader;
  /** Authenticated Project scope gate.  False keeps read-only rows visible but disables placement. */
  scopeReady?: boolean;
  className?: string;
  title?: string;
}

const originLabels: Record<CanvasMaterialOrigin, string> = {
  asset: "Asset",
  generated: "Generated",
  history: "History",
  storyboard: "Storyboard",
  preset: "Preset",
  template: "Template",
};

const materialOrigins: readonly CanvasMaterialOrigin[] = ["asset", "generated", "storyboard", "preset", "template"];
const mediaOptions = ["all", "picture", "video", "audio"] as const;
type MediaFilter = (typeof mediaOptions)[number];

const MATERIAL_PAGE_SIZE = 80;

function materialMatchesTab(material: CanvasMaterial, tab: ProjectMaterialsTrayTab): boolean {
  return tab === "history" ? material.origin === "history" : material.origin !== "history";
}

function mediaLabel(material: CanvasMaterial): string {
  if (material.mediaType === "video") return "Video";
  if (material.mediaType === "audio") return "Audio";
  if (material.mediaType === "picture") return "Image";
  return "Material";
}

function MaterialThumbnail({ material, loadAssetMedia }: { material: CanvasMaterial; loadAssetMedia?: ProtectedMediaLoader }) {
  // Never eager-load full video/audio content in a tray.  Pictures may use a
  // protected content route only when no server thumbnail exists.
  const route = scopedMediaRoute(material.thumbnailUrl) ?? (material.mediaType === "picture" ? scopedMediaRoute(material.previewUrl) : undefined);
  const ref = useRef<HTMLSpanElement>(null);
  const [visible, setVisible] = useState(typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (visible || !ref.current || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { setVisible(true); observer.disconnect(); } }, { rootMargin: "120px" });
    observer.observe(ref.current); return () => observer.disconnect();
  }, [visible]);
  const media = useProtectedMedia(visible ? route : undefined, loadAssetMedia);
  return <span ref={ref} className="canvas-material-thumbnail-content">{media.url ? <img src={media.url} alt="" loading="lazy" decoding="async" /> : media.loading ? <span className="canvas-material-thumbnail-status" role="status">Loading thumbnail…</span> : media.error ? <span className="canvas-material-thumbnail-status" role="img" aria-label="Preview unavailable">Preview unavailable</span> : <span className="canvas-material-thumbnail-status" aria-hidden="true">{material.mediaType === "video" ? "▶" : material.mediaType === "audio" ? "◖" : "✦"}</span>}</span>;

}

function originForTab(tab: ProjectMaterialsTrayTab): readonly CanvasMaterialOrigin[] {
  return tab === "history" ? ["history"] : materialOrigins;
}

/**
 * Read-only projection of existing project Assets/Outputs/History.  Placement
 * is delegated to CanvasWorkspace so this component cannot upload bytes or
 * bypass the semantic Canvas action/CAS boundaries.
 */
export function ProjectMaterialsTray({ materials = [], open = true, activeTab, onTabChange, onClose, onPlace, loadAssetMedia, scopeReady = true, className = "", title = "Project Materials" }: ProjectMaterialsTrayProps) {
  const [internalTab, setInternalTab] = useState<ProjectMaterialsTrayTab>(activeTab ?? "materials");
  const [query, setQuery] = useState("");
  const [originFilter, setOriginFilter] = useState<CanvasMaterialOrigin | "all">("all");
  const [mediaFilter, setMediaFilter] = useState<MediaFilter>("all");
  const [displayLimit, setDisplayLimit] = useState(MATERIAL_PAGE_SIZE);
  const [placingKey, setPlacingKey] = useState<string>();
  const tab = activeTab ?? internalTab;
  const setTab = (next: ProjectMaterialsTrayTab) => { setInternalTab(next); setOriginFilter("all"); onTabChange?.(next); };
  const origins = originForTab(tab);
  const materialSignature = useMemo(() => materials.map((material) => `${material.origin}:${material.key}:${material.createdAt ?? ""}`).join("\u001f"), [materials]);
  useEffect(() => {
    setDisplayLimit(MATERIAL_PAGE_SIZE);
  }, [mediaFilter, materialSignature, originFilter, query, tab]);
  const filtered = useMemo(() => {
    const normalized = query.trim().toLowerCase();
    return sortCanvasMaterialsNewestFirst(materials
      .filter((material) => materialMatchesTab(material, tab))
      .filter((material) => originFilter === "all" || material.origin === originFilter)
      .filter((material) => mediaFilter === "all" || material.mediaType === mediaFilter)
      .filter((material) => !normalized || `${material.title} ${material.origin} ${material.mediaType ?? ""}`.toLowerCase().includes(normalized)));
  }, [materials, mediaFilter, originFilter, query, tab]);
  const visible = filtered.slice(0, displayLimit);

  if (!open) return null;

  const place = async (material: CanvasMaterial) => {
    if (!material.placeable || placingKey) return;
    setPlacingKey(material.key);
    try { await onPlace(material); }
    finally { setPlacingKey(undefined); }
  };
  const handleDragStart = (event: DragEvent<HTMLElement>, material: CanvasMaterial) => {
    if (!material.placeable || placingKey) { event.preventDefault(); return; }
    // Only a transient in-memory key crosses D&D.  It cannot be used as a
    // media URL and carries no bytes, storage path, or credential.
    event.dataTransfer.effectAllowed = "copy";
    event.dataTransfer.setData("application/x-canvas-material", material.key);
    event.dataTransfer.setData("text/plain", material.key);
  };

  const scopeMessage = "Current Project scope is unavailable; reconnect the authenticated session before placing materials.";
  return <aside className={`canvas-materials-tray studio-panel ${className}`.trim()} data-canvas-materials-tray data-open="true" aria-label={title}>
    <header className="canvas-materials-tray-heading">
      <strong>Assets</strong>
      {onClose && <button type="button" className="icon-button" aria-label="Close Project Materials" onClick={onClose}>×</button>}
    </header>
    {!scopeReady && <p className="canvas-materials-scope-warning" role="status">{scopeMessage}</p>}
    <Tabs className="canvas-materials-tabs" label="Canvas materials and history" value={tab} onChange={setTab} items={[{ value: "materials" as const, label: "Materials", count: materials.filter((item) => item.origin !== "history").length }, { value: "history" as const, label: "History", count: materials.filter((item) => item.origin === "history").length }]} />
    <details className="canvas-materials-filters"><summary>Search / Filter</summary>
      <Input aria-label="Search Project Materials" placeholder="Search materials" value={query} onChange={(event) => setQuery(event.target.value)} />
      <Select aria-label="Filter material origin" value={originFilter} onChange={(event) => setOriginFilter(event.target.value as CanvasMaterialOrigin | "all")}>
        <option value="all">All origins</option>{origins.map((origin) => <option key={origin} value={origin}>{originLabels[origin]}</option>)}
      </Select>
      <Select aria-label="Filter material type" value={mediaFilter} onChange={(event) => setMediaFilter(event.target.value as MediaFilter)}>
        <option value="all">All media</option>{mediaOptions.slice(1).map((kind) => <option key={kind} value={kind}>{kind === "picture" ? "Image" : kind[0].toUpperCase() + kind.slice(1)}</option>)}
      </Select>
    </details>
    <div id={tab === "history" ? "canvas-history-materials-panel" : "canvas-materials-panel"} role="tabpanel" aria-label={tab === "history" ? "Canvas history materials" : "Canvas project materials"} className="canvas-materials-list" data-rendered-count={visible.length} data-total-count={filtered.length}>
      {visible.length === 0 ? <div className="canvas-materials-empty"><strong>{tab === "history" ? "No project history" : "No placeable materials"}</strong><span>Try another filter or refresh the Project sources.</span></div> : visible.map((material) => {
        const reasonId = `canvas-material-${material.key.replace(/[^A-Za-z0-9_-]/g, "-")}-reason`;
        const busy = placingKey === material.key;
        const placeable = scopeReady && material.placeable;
        const disabledReason = scopeReady ? material.disabledReason : scopeMessage;
        return <article key={`${material.origin}:${material.key}`} className={`canvas-material-item ${placeable ? "" : "is-disabled"}`.trim()} data-source-type={material.sourceType} data-source-id={material.sourceId} data-asset-id={material.assetId} data-output-version-id={material.outputVersionId} draggable={placeable && !placingKey} onDragStart={(event) => handleDragStart(event, { ...material, placeable })} aria-describedby={!placeable ? reasonId : undefined}>
          <div className="canvas-material-thumb" aria-hidden="true"><MaterialThumbnail material={material} loadAssetMedia={loadAssetMedia} /></div>
          <div className="canvas-material-copy"><strong>{material.title}</strong><span>{originLabels[material.origin]} · {mediaLabel(material)}</span>{!placeable && <p id={reasonId} className="canvas-material-disabled-reason">{disabledReason ?? "This source cannot be placed."}</p>}</div>
          <Button variant="quiet" className="canvas-material-place" disabled={!placeable || Boolean(placingKey)} loading={busy} aria-describedby={!placeable ? reasonId : undefined} aria-label={`Add ${material.title} to Canvas`} onClick={() => void place(material)}>Add</Button>
        </article>;
      })}
    </div>
    {visible.length < filtered.length && <Button variant="secondary" className="tiny canvas-materials-load-more" onClick={() => setDisplayLimit((current) => current + MATERIAL_PAGE_SIZE)}>Load more {tab === "history" ? "history" : "materials"}</Button>}
    <p className="canvas-materials-tray-hint">Drag an item onto the Canvas or use Add. Keyboard placement uses the same typed binding path.</p>
  </aside>;
}

export default ProjectMaterialsTray;

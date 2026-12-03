import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ReactNode, CSSProperties, MouseEvent } from "react";
import type { ImageGenerationSnapshot } from "./api/types";

export type GalleryMediaType = "picture" | "video" | "audio";

/** A render-only DTO; opaque ids are used for React keys/data attributes only. */
export interface GalleryMediaItem {
  parentOutputVersionId?: string;
  id: string;
  /** Canonical lineage identities used by derived-output actions. */
  outputVersionId?: string;
  assetId?: string;
  /** Owning collection, used by GalleryView when joining core and video jobs. */
  sourceType?: "core" | "history" | "video";
  title: string;
  eyebrow?: string;
  status?: string;
  stage?: string;
  meta?: string[];
  label?: string;
  mediaType?: GalleryMediaType;
  mimeType?: string;
  thumbnailUrl?: string;
  posterUrl?: string;
  contentUrl?: string;
  width?: number;
  height?: number;
  durationMs?: number;
  /** Immutable source checksum used by derived/reference actions. */
  checksum?: string;
  /** CAS checksum for OutputVersion-backed assets; differs from semantic version checksums. */
  backingAssetChecksum?: string;
  /** Optional provenance fields used for safe, deterministic downloads. */
  seed?: number | string;
  createdAt?: string;
  /** Producing Run (for Evaluation-backed Favorite and settings restore). */
  runId?: string;
  /** Evaluation decision "Favorite" (server-owned). */
  favorite?: boolean;
  /** Final prompt text when known, used only for Library search. */
  prompt?: string;
  children?: ReactNode;
}

/**
 * Compact, server-projected History detail shared by Queue/History and
 * Gallery-facing callers. FLUX3 prompt receipts keep the source prompt and
 * worker-expanded prompt separate so reuse can choose the source text.
 */
export function imageHistoryDetail(snapshot?: ImageGenerationSnapshot): string | undefined {
  if (!snapshot) return undefined;
  const parts: string[] = [];
  const labels = [snapshot.engineLabel, snapshot.familyLabel, snapshot.modelLabel, snapshot.modelVariant]
    .map((value) => typeof value === "string" ? value.trim() : "")
    .filter(Boolean)
    .filter((value, index, values) => values.indexOf(value) === index);
  if (labels.length) parts.push(labels.join(" · "));
  const settings = snapshot.settings ?? {};
  const steps = settings.steps;
  const cfg = settings.cfg ?? settings.cfg_scale ?? settings.guidance ?? settings.scale;
  const seed = settings.seed;
  const width = settings.width;
  const height = settings.height;
  if (typeof steps === "number" && Number.isFinite(steps)) parts.push(`Steps ${steps}`);
  if (typeof cfg === "number" && Number.isFinite(cfg)) parts.push(`CFG ${cfg}`);
  if ((typeof seed === "number" && Number.isFinite(seed)) || (typeof seed === "string" && /^\d+$/.test(seed))) parts.push(`Seed ${seed}`);
  if (typeof width === "number" && Number.isFinite(width) && typeof height === "number" && Number.isFinite(height)) parts.push(`${width} × ${height}`);
  const promptUpsamplingEnabled = snapshot.promptUpsamplingEnabled ?? (typeof settings.prompt_upsampling_enabled === "boolean" ? settings.prompt_upsampling_enabled : undefined);
  const faceRefineEnabled = typeof settings.face_refine_enabled === "boolean" ? settings.face_refine_enabled : undefined;
  const handRefineEnabled = typeof settings.hand_refine_enabled === "boolean" ? settings.hand_refine_enabled : undefined;
  if (snapshot.originalPrompt !== undefined) parts.push(`Prompt ${snapshot.originalPrompt}`);
  if (snapshot.expandedPrompt !== undefined) parts.push(`Expanded prompt ${snapshot.expandedPrompt}`);
  if (promptUpsamplingEnabled !== undefined) parts.push(`Prompt upsampling ${promptUpsamplingEnabled ? "ON" : "OFF"}`);
  if (snapshot.promptUpsamplerModel) parts.push(`Upsampler ${snapshot.promptUpsamplerModel}`);
  if (faceRefineEnabled !== undefined) parts.push(`Face refine ${faceRefineEnabled ? "ON" : "OFF"}`);
  if (handRefineEnabled !== undefined) parts.push(`Hand refine ${handRefineEnabled ? "ON" : "OFF"}`);
  if (snapshot.workflowVersionId) parts.push(`Workflow ${snapshot.workflowVersionId}`);
  const strengths = snapshot.loraSelections?.map((item) => item.strength).filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  if (strengths?.length) parts.push(`LoRA weights ${strengths.join(", ")}`);
  const disabledLoras = snapshot.loraSelections?.filter((item) => item.enabled === false).length ?? 0;
  if (disabledLoras > 0) parts.push(`LoRA disabled ${disabledLoras}`);
  return parts.length ? parts.join(" · ") : undefined;
}

/**
 * Protected media is fetched through the authenticated API transport.  The
 * browser must not mount a bare `/assets/*` URL because native image/video
 * elements cannot attach the bearer credential held by the in-memory session.
 */
export type ProtectedMediaLoader = (contentUrl: string) => Promise<Blob>;

/**
 * Viewed hints deliberately live in sessionStorage rather than the server
 * domain.  The key is cleared by the auth/sign-out flow and therefore never
 * becomes a cross-session read receipt or a durable user profile field.
 */
export const GALLERY_VIEWED_STORAGE_KEY = "generation-studio:gallery:viewed";
const GALLERY_VIEWED_EVENT = "generation-studio:gallery:viewed-change";

function readViewedIds(): Set<string> {
  if (typeof window === "undefined") return new Set();
  try {
    const raw = window.sessionStorage.getItem(GALLERY_VIEWED_STORAGE_KEY);
    if (!raw) return new Set();
    // Accept the current array shape and the two simple shapes used by early
    // development builds.  This keeps a tab's transient hints harmless when
    // an older bundle wrote a single id or an id -> boolean map.
    let parsed: unknown;
    try { parsed = JSON.parse(raw); } catch { parsed = raw; }
    if (typeof parsed === "string") return parsed ? new Set([parsed]) : new Set();
    if (Array.isArray(parsed)) return new Set(parsed.filter((value): value is string => typeof value === "string" && value.length > 0));
    if (parsed && typeof parsed === "object") {
      const value = parsed as { ids?: unknown; viewed?: unknown } & Record<string, unknown>;
      if (Array.isArray(value.ids)) return new Set(value.ids.filter((entry): entry is string => typeof entry === "string" && entry.length > 0));
      if (Array.isArray(value.viewed)) return new Set(value.viewed.filter((entry): entry is string => typeof entry === "string" && entry.length > 0));
      return new Set(Object.entries(value).filter(([, flag]) => flag === true).map(([id]) => id));
    }
  } catch {
    // sessionStorage is an optional browser convenience (and can be blocked
    // by privacy settings).  A failed read simply means "not viewed".
  }
  return new Set();
}

/** Return whether this tab has opened the supplied output. */
export function isGalleryItemViewed(id: string): boolean {
  return Boolean(id) && readViewedIds().has(id);
}

/** Mark an output as viewed in the current auth-scoped browser session. */
export function markGalleryItemViewed(id: string): void {
  if (!id || typeof window === "undefined") return;
  const viewed = readViewedIds();
  viewed.add(id);
  try { window.sessionStorage.setItem(GALLERY_VIEWED_STORAGE_KEY, JSON.stringify(Array.from(viewed))); } catch { /* optional storage */ }
  try { window.dispatchEvent(new CustomEvent(GALLERY_VIEWED_EVENT, { detail: { id } })); } catch { /* optional event */ }
}

/** Clear transient viewed hints, normally called as part of sign-out. */
export function clearGalleryViewedState(): void {
  if (typeof window === "undefined") return;
  try { window.sessionStorage.removeItem(GALLERY_VIEWED_STORAGE_KEY); } catch { /* optional storage */ }
  try { window.dispatchEvent(new CustomEvent(GALLERY_VIEWED_EVENT, { detail: { cleared: true } })); } catch { /* optional event */ }
}

/** Stable aliases for host/auth wiring that used the shorter terminology. */
export const markGalleryViewed = markGalleryItemViewed;
export const clearGalleryViewed = clearGalleryViewedState;

function useGalleryViewed(id: string): [boolean, () => void] {
  const [viewed, setViewed] = useState(() => isGalleryItemViewed(id));
  useEffect(() => {
    setViewed(isGalleryItemViewed(id));
    if (typeof window === "undefined") return undefined;
    const onViewedChange = (event: Event) => {
      const detail = (event as CustomEvent<{ id?: string; cleared?: boolean }>).detail;
      if (!detail?.id || detail.id === id || detail.cleared) setViewed(isGalleryItemViewed(id));
    };
    window.addEventListener(GALLERY_VIEWED_EVENT, onViewedChange);
    return () => window.removeEventListener(GALLERY_VIEWED_EVENT, onViewedChange);
  }, [id]);
  return [viewed, () => { markGalleryItemViewed(id); setViewed(true); }];
}

function safeFilenameSegment(value: string): string {
  return value
    .normalize("NFKC")
    .replace(/[^A-Za-z0-9_-]+/g, "-")
    .replace(/-{2,}/g, "-")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 64);
}

function padDatePart(value: number): string {
  return String(value).padStart(2, "0");
}

function compactTimestamp(createdAt?: string, fallback = new Date()): string {
  const parsed = createdAt ? new Date(createdAt) : fallback;
  const date = Number.isNaN(parsed.getTime()) ? fallback : parsed;
  return [
    date.getUTCFullYear(),
    padDatePart(date.getUTCMonth() + 1),
    padDatePart(date.getUTCDate()),
    padDatePart(date.getUTCHours()),
    padDatePart(date.getUTCMinutes()),
    padDatePart(date.getUTCSeconds()),
  ].join("");
}

const MIME_EXTENSIONS: Record<string, string> = {
  "image/png": "png",
  "image/jpeg": "jpg",
  "image/jpg": "jpg",
  "image/webp": "webp",
  "image/gif": "gif",
  "image/avif": "avif",
  "video/mp4": "mp4",
  "video/webm": "webm",
  "video/quicktime": "mov",
  "audio/mpeg": "mp3",
  "audio/mp3": "mp3",
  "audio/wav": "wav",
  "audio/x-wav": "wav",
  "audio/ogg": "ogg",
  "audio/webm": "webm",
  "audio/mp4": "m4a",
  "audio/aac": "aac",
  "audio/flac": "flac",
};

function extensionForMedia(item: GalleryMediaItem, fallbackMimeType?: string): string {
  const mime = (item.mimeType ?? fallbackMimeType)?.toLowerCase().split(";", 1)[0];
  if (mime && MIME_EXTENSIONS[mime]) return MIME_EXTENSIONS[mime];
  if (item.mediaType === "video") return "mp4";
  if (item.mediaType === "audio") return "mp3";
  return "png";
}

/**
 * Build a download name without using title/id (which may contain prompts,
 * opaque scope identifiers, or path/control characters).
 */
export function buildGalleryDownloadFilename(item: GalleryMediaItem, now = new Date(), fallbackMimeType?: string): string {
  const timestamp = compactTimestamp(item.createdAt, now);
  const rawSeed = item.seed;
  const seed = rawSeed !== undefined && rawSeed !== null
    ? safeFilenameSegment(String(rawSeed).replace(/[^0-9-]/g, ""))
    : "";
  // A label is only a last-resort human hint; title and opaque id are never
  // consulted.  "output" keeps the fallback safe when label is absent.
  const fallback = safeFilenameSegment(item.label ?? "output") || "output";
  const suffix = seed || fallback;
  return `${timestamp}-${suffix}.${extensionForMedia(item, fallbackMimeType)}`;
}

/** Compatibility alias for callers that call this a safe filename builder. */
export const safeGalleryFilename = buildGalleryDownloadFilename;

function scheduleObjectUrlRevoke(objectUrl: string): void {
  const revoke = () => {
    try { URL.revokeObjectURL(objectUrl); } catch { /* URL API is optional in tests/private mode */ }
  };
  if (typeof window !== "undefined" && typeof window.setTimeout === "function") window.setTimeout(revoke, 0);
  else revoke();
}

/**
 * Download protected media without ever putting an authenticated route in a
 * link.  The loader owns bearer/session credentials; only its short-lived
 * Blob URL is handed to the browser download mechanism.
 */
export async function downloadGalleryMedia(item: GalleryMediaItem, loadAssetMedia?: ProtectedMediaLoader): Promise<boolean> {
  const route = scopedMediaRoute(item.contentUrl);
  if (!route || !loadAssetMedia || typeof document === "undefined" || typeof URL.createObjectURL !== "function") return false;
  let objectUrl: string | undefined;
  try {
    const blob = await loadAssetMedia(route);
    objectUrl = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = buildGalleryDownloadFilename(item, new Date(), blob.type);
    anchor.rel = "noopener";
    anchor.click();
    scheduleObjectUrlRevoke(objectUrl);
    return true;
  } catch {
    if (objectUrl) scheduleObjectUrlRevoke(objectUrl);
    return false;
  }
}

const MEDIA_ROUTE = /^\/api\/v1\/assets\/ast_[A-Za-z0-9_-]+\/(?:content|thumbnail|poster)$/;

function scopedMediaRoute(value: string | undefined): string | undefined {
  if (!value) return undefined;
  try {
    const parsed = new URL(value, "http://studio.local");
    if (parsed.origin !== "http://studio.local" || parsed.search || parsed.hash || !MEDIA_ROUTE.test(parsed.pathname)) return undefined;
    return parsed.pathname;
  } catch {
    return undefined;
  }
}

export function useProtectedMedia(route: string | undefined, loader: ProtectedMediaLoader | undefined) {
  const [state, setState] = useState<{ url?: string; loading: boolean; error: boolean }>({ loading: Boolean(route && loader), error: false });
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    let objectUrl: string | undefined;
    if (!route || !loader) {
      setState({ url: undefined, loading: false, error: false });
      return () => { active = false; };
    }
    setState({ url: undefined, loading: true, error: false });
    loader(route).then((blob) => {
      if (!active) return;
      objectUrl = URL.createObjectURL(blob);
      setState({ url: objectUrl, loading: false, error: false });
    }).catch(() => {
      if (active) setState({ url: undefined, loading: false, error: true });
    });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [route, loader, attempt]);
  return { ...state, retry: () => setAttempt((value) => value + 1) };
}

/**
 * Media is intentionally native and lazy: thumbnails/posters are the only
 * routes mounted during scrolling and full content uses preload=none.  A
 * protected loader can still be supplied by a detail view, but Gallery never
 * eagerly calls it for every asset.
 */
export type GalleryDownloadHandler = (item: GalleryMediaItem) => Promise<boolean | void> | boolean | void;

export function AssetMediaPreview({ item, className = "", onOpen, onDownload, loadAssetMedia }: { item: GalleryMediaItem; className?: string; onOpen?: (item: GalleryMediaItem) => void; onDownload?: GalleryDownloadHandler; loadAssetMedia?: ProtectedMediaLoader }) {
  const thumbnail = scopedMediaRoute(item.thumbnailUrl);
  const poster = scopedMediaRoute(item.posterUrl) ?? thumbnail;
  const content = scopedMediaRoute(item.contentUrl);
  const mediaType = item.mediaType ?? (item.mimeType?.startsWith("video/") ? "video" : item.mimeType?.startsWith("audio/") ? "audio" : "picture");
  // A picture normally prefers its thumbnail; video/audio content is the
  // canonical protected source.  The authenticated loader accepts all three
  // canonical suffixes and returns a short-lived object URL.
  const protectedRoute = loadAssetMedia
    ? mediaType === "picture" ? (thumbnail ?? content) : content
    : undefined;
  const protectedMedia = useProtectedMedia(protectedRoute, loadAssetMedia);
  const protectedSource = loadAssetMedia && protectedRoute ? protectedMedia.url : undefined;
  const protectedError = loadAssetMedia && protectedRoute && protectedMedia.error;
  const retry = protectedMedia.retry;
  const [viewed, markViewed] = useGalleryViewed(item.id);
  const [downloadState, setDownloadState] = useState<"idle" | "loading" | "done" | "error">("idle");
  const open = () => {
    markViewed();
    onOpen?.(item);
  };
  const handleOpenClick = (event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    open();
  };
  const handleDownload = async (event: MouseEvent<HTMLButtonElement>) => {
    event.stopPropagation();
    if (downloadState === "loading") return;
    setDownloadState("loading");
    let downloaded = false;
    try {
      if (onDownload) downloaded = (await onDownload(item)) !== false;
      else downloaded = await downloadGalleryMedia(item, loadAssetMedia);
    } catch {
      downloaded = false;
    }
    setDownloadState(downloaded ? "done" : "error");
  };
  const mediaClass = `gallery-media ${className} ${viewed ? "is-viewed" : ""}`.trim();
  const viewedLabel = viewed ? "Viewed output" : "Not viewed output";
  const downloadAvailable = Boolean(content && (loadAssetMedia || onDownload));
  const downloadButton = downloadAvailable && <button type="button" className="gallery-media-download" onClick={(event) => void handleDownload(event)} disabled={downloadState === "loading"} aria-label="Download" title={downloadState === "error" ? "Download failed" : "Download"}>{downloadState === "done" ? "Downloaded" : downloadState === "error" ? "Retry download" : downloadState === "loading" ? "Preparing…" : "Download"}</button>;
  const viewedButton = !viewed
    ? <button type="button" className="gallery-media-viewed" onClick={(event) => { event.stopPropagation(); markViewed(); }} aria-label={`Mark ${item.label ?? item.title} as viewed`}>Mark viewed</button>
    : <span className="gallery-media-viewed is-viewed" aria-label="Viewed">Viewed</span>;
  if (mediaType === "video") {
    return <div className={mediaClass} data-media-kind="video" data-content-url={content} data-gallery-viewed={viewed ? "true" : "false"} role="group" aria-label={viewedLabel} onDoubleClick={open}>
      {protectedError ? <MediaFallback label={item.label ?? "Video output"} onRetry={retry} /> : protectedMedia.loading ? <MediaFallback label="Loading protected media…" /> : content || poster ? <video controls preload="none" poster={loadAssetMedia ? undefined : poster} src={protectedSource ?? content} aria-label={item.label ?? "Generated video"} /> : <MediaFallback label={item.label ?? "Video output"} />}
      {content && onOpen && <button type="button" className="gallery-media-open" onClick={handleOpenClick}>Open full preview</button>}
      {viewedButton}{downloadButton}
    </div>;
  }
  if (mediaType === "audio") {
    return <div className={mediaClass} data-media-kind="audio" data-content-url={content} data-gallery-viewed={viewed ? "true" : "false"} role="group" aria-label={viewedLabel}>
      {protectedError ? <MediaFallback label={item.label ?? "Audio output"} onRetry={retry} /> : protectedMedia.loading ? <MediaFallback label="Loading protected media…" /> : content ? <audio controls preload="none" src={protectedSource ?? content} aria-label={item.label ?? "Generated audio"} /> : <MediaFallback label={item.label ?? "Audio output"} />}
      {!loadAssetMedia && poster && <img className="gallery-audio-poster" src={poster} loading="lazy" decoding="async" alt="" />}
      {viewedButton}{downloadButton}
    </div>;
  }
  return <div className={mediaClass} data-media-kind="picture" data-content-url={content} data-gallery-viewed={viewed ? "true" : "false"} role="group" aria-label={viewedLabel} onDoubleClick={open}>
    {protectedError ? <MediaFallback label={item.label ?? "Saved output"} onRetry={retry} /> : protectedMedia.loading ? <MediaFallback label="Loading protected media…" /> : protectedSource || thumbnail || content ? <img src={protectedSource ?? thumbnail ?? content} loading="lazy" decoding="async" alt={item.label ?? item.title} /> : <MediaFallback label={item.label ?? "Saved output"} />}
    {content && onOpen && <button type="button" className="gallery-media-open" onClick={handleOpenClick}>Open full preview</button>}
    {viewedButton}{downloadButton}
  </div>;
}

function MediaFallback({ label, onRetry }: { label: string; onRetry?: () => void }) {
  return <div className="gallery-media-fallback" role="img" aria-label={label}><span>{label}</span>{onRetry && <button type="button" className="secondary-button tiny" onClick={onRetry}>Retry media</button>}</div>;
}

interface VirtualizedGalleryGridProps {
  items: GalleryMediaItem[];
  renderItem: (item: GalleryMediaItem, index: number) => ReactNode;
  /** Fixed card geometry keeps virtualization deterministic across browsers. */
  columns?: number;
  rowHeight?: number;
  viewportHeight?: number;
  overscanRows?: number;
  className?: string;
  onEndReached?: () => void;
}

/**
 * Small dependency-free virtualized grid.  At the default geometry only 15
 * cards (plus spacers/sentinel) are mounted, so a 1,000-asset page stays well
 * below the DOM gate while preserving normal scroll height.
 */
export function VirtualizedGalleryGrid({ items, renderItem, columns = 3, rowHeight = 340, viewportHeight = 620, overscanRows = 1, className = "", onEndReached }: VirtualizedGalleryGridProps) {
  const hostRef = useRef<HTMLDivElement>(null);
  const gridRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  // Responsive CSS (auto-fit columns) and tall cards (evaluation, transform
  // and repair controls) make the declared geometry wrong on real layouts.
  // Window math must use the rendered track count and row height, otherwise
  // scrolling the host maps to the wrong slice and leaves a blank viewport.
  const [measured, setMeasured] = useState<{ columns: number; rowHeight: number; gap: number }>();
  const safeColumns = Math.max(1, Math.floor(measured?.columns ?? columns));
  const effectiveRowHeight = Math.max(1, measured?.rowHeight ?? rowHeight);
  const totalRows = Math.ceil(items.length / safeColumns);
  const visibleRows = Math.max(1, Math.ceil(viewportHeight / effectiveRowHeight));
  const startRow = Math.max(0, Math.floor(scrollTop / effectiveRowHeight) - overscanRows);
  const endRow = Math.min(totalRows, startRow + visibleRows + (overscanRows * 2));
  const startIndex = startRow * safeColumns;
  const endIndex = Math.min(items.length, endRow * safeColumns);
  const visibleItems = items.slice(startIndex, endIndex);
  const beforeHeight = startRow * effectiveRowHeight;
  const afterHeight = Math.max(0, (totalRows - endRow) * effectiveRowHeight);

  useLayoutEffect(() => {
    const grid = gridRef.current;
    if (!grid) return;
    const measure = () => {
      const style = window.getComputedStyle(grid);
      // Resolved track lists are px values ("312px 312px").  Unresolved
      // templates (e.g. jsdom's "repeat(...)") keep the declared geometry.
      const tracks = style.gridTemplateColumns.trim().split(/\s+/).filter((track) => /^[\d.]+px$/.test(track)).length;
      const height = grid.getBoundingClientRect().height;
      const cards = grid.children.length;
      if (!tracks || !cards || height <= 0) return;
      const gap = Number.parseFloat(style.rowGap) || 0;
      const rows = Math.ceil(cards / tracks);
      const rowHeightNow = Math.round((height + gap) / rows);
      setMeasured((current) => {
        // Keep the largest row seen for a track count.  Every row is then
        // pinned to at least that height (grid-auto-rows below), so the
        // spacer math matches the real layout even with mixed card heights.
        if (current && current.columns === tracks && rowHeightNow <= current.rowHeight + 2) return current;
        return { columns: tracks, gap, rowHeight: current && current.columns === tracks ? Math.max(current.rowHeight, rowHeightNow) : rowHeightNow };
      });
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(measure);
    observer.observe(grid);
    return () => observer.disconnect();
  }, [startIndex, endIndex]);
  const style = useMemo<CSSProperties>(() => ({ height: viewportHeight, overflowY: "auto", contain: "strict" }), [viewportHeight]);

  useEffect(() => {
    if (!onEndReached || !items.length || endIndex < items.length) return;
    onEndReached();
  }, [endIndex, items.length, onEndReached]);

  return <div ref={hostRef} className={`gallery-virtual-host ${className}`.trim()} style={style} onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)} data-rendered-count={visibleItems.length} data-total-count={items.length}>
    <div style={{ height: beforeHeight }} aria-hidden="true" />
    <div ref={gridRef} className="gallery-grid gallery-virtual-grid" style={{ gridTemplateColumns: `repeat(${safeColumns}, minmax(0, 1fr))`, gridAutoRows: measured ? `minmax(${Math.max(1, measured.rowHeight - measured.gap)}px, auto)` : undefined, minHeight: visibleItems.length ? undefined : 1 }}>
      {visibleItems.map((item, offset) => renderItem(item, startIndex + offset))}
    </div>
    <div style={{ height: afterHeight }} aria-hidden="true" />
    {onEndReached && <div className="gallery-page-sentinel" aria-hidden="true" />}
  </div>;
}

export function GalleryMediaCard({ item, onOpen, onDownload, loadAssetMedia }: { item: GalleryMediaItem; onOpen?: (item: GalleryMediaItem) => void; onDownload?: GalleryDownloadHandler; loadAssetMedia?: ProtectedMediaLoader }) {
  const [viewed] = useGalleryViewed(item.id);
  return <article className={`gallery-card panel-card ${viewed ? "is-viewed" : ""}`.trim()} data-gallery-card={item.id} data-gallery-viewed={viewed ? "true" : "false"} aria-label={`${viewed ? "Viewed" : "Not viewed"} gallery output`}>
    <AssetMediaPreview item={item} className="gallery-art" onOpen={onOpen} onDownload={onDownload} loadAssetMedia={loadAssetMedia} />
    <div className="gallery-card-copy"><div><p className="eyebrow">{item.eyebrow ?? "Gallery history"}</p><h3>{onOpen ? <button type="button" className="gallery-card-open-title" aria-label={`Open ${item.title}`} onClick={() => onOpen(item)}>{item.title}</button> : item.title}</h3></div>{item.status && <span className="status-badge quiet">{item.status}</span>}</div>
    {item.meta && <div className="gallery-card-meta">{item.meta.map((value) => <span key={value}>{value}</span>)}</div>}
    {item.children}
  </article>;
}

export { scopedMediaRoute };

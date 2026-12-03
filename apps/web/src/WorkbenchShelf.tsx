import { useLocale } from "./i18n";
import { createPortal } from "react-dom";
import { useEffect, useRef, useState, type MouseEvent, type KeyboardEvent } from "react";
import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";
import type { CreationArtifact, CreationArtifactOutput } from "./api/creationArtifactsClient";
import { StudioIcon } from "./StudioIcon";
import type { LibraryAsset } from "./api/coreTypes";

function Thumbnail({ output, load, retryEpoch = 0 }: { output: CreationArtifactOutput; load?: ProtectedMediaLoader; retryEpoch?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [visible, setVisible] = useState(typeof IntersectionObserver === "undefined");
  useEffect(() => {
    if (visible || !ref.current || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(entries => { if (entries.some(entry => entry.isIntersecting)) { setVisible(true); observer.disconnect(); } }, { rootMargin: "120px" });
    observer.observe(ref.current); return () => observer.disconnect();
  }, [visible]);
  const [failedUrl, setFailedUrl] = useState<string>();
  const poster = useProtectedMedia(visible ? output.posterRoute : undefined, load);
  const original = useProtectedMedia(visible && output.media === "image" && (!output.posterRoute || poster.error || (poster.url && failedUrl === poster.url)) ? output.assetRoute : undefined, load);
  const media = original.url ? original : poster;
  const lastRetry = useRef(retryEpoch);
  const failed = original.error || (original.url ? failedUrl === original.url : poster.error && (!output.assetRoute || output.media !== "image")) || (poster.url && failedUrl === poster.url && !output.assetRoute);
  useEffect(() => {
    if (retryEpoch === 0) return;
    if (lastRetry.current === retryEpoch) return;
    lastRetry.current = retryEpoch;
    if (original.error || (original.url && failedUrl === original.url)) { setFailedUrl(undefined); original.retry(); }
    else if (poster.error || (poster.url && failedUrl === poster.url)) { setFailedUrl(undefined); poster.retry(); }
  }, [retryEpoch, original, poster, failedUrl]);
  return <span ref={ref} className="workbench-thumbnail-content">{media.url && failedUrl !== media.url ? <img src={media.url} alt="" loading="lazy" onError={() => setFailedUrl(media.url)} /> : failed ? <span>プレビュー取得失敗・選択で再試行</span> : <StudioIcon name={output.media === "video" ? "video" : "create"} />}</span>;
}

function outputIdentity(output: CreationArtifactOutput): string {
  return [output.outputVersionId ?? "", output.runId ?? "", output.assetId ?? "", output.checksum ?? ""].join(":");
}

function known(value: string | undefined): value is string {
  return Boolean(value);
}

/**
 * Join a Project latestOutput with its raw immutable history row only when
 * both rows assert the same output.  A shared Asset alone is not enough:
 * multiple immutable outputs may intentionally point at one CAS Asset.
 */
function matchesImmutableOutput(left: CreationArtifactOutput, right: CreationArtifactOutput): boolean {
  if (left.media !== right.media) return false;
  if (known(left.outputVersionId) && known(right.outputVersionId) && left.outputVersionId !== right.outputVersionId) return false;
  if (known(left.runId) && known(right.runId) && left.runId !== right.runId) return false;
  if (known(left.assetId) && known(right.assetId) && left.assetId !== right.assetId) return false;
  if (known(left.checksum) && known(right.checksum) && left.checksum !== right.checksum) return false;
  if (known(left.videoPlanId) && known(right.videoPlanId) && left.videoPlanId !== right.videoPlanId) return false;

  const exactOutputVersion = known(left.outputVersionId) && known(right.outputVersionId) && left.outputVersionId === right.outputVersionId;
  const completeLegacyIdentity = ["runId", "assetId", "checksum"].every(field => {
    const key = field as "runId" | "assetId" | "checksum";
    return known(left[key]) && known(right[key]) && left[key] === right[key];
  });
  return exactOutputVersion || completeLegacyIdentity;
}

function matchesArtifactHistoryOutput(left: CreationArtifactOutput, right: CreationArtifactOutput): boolean {
  if (left.media === "image" && right.media === "image") {
    for (const field of ["outputVersionId", "runId", "assetId", "checksum"] as const) {
      if (known(left[field]) && known(right[field]) && left[field] !== right[field]) return false;
    }
    if (left.outputVersionId || right.outputVersionId) return Boolean(left.outputVersionId && right.outputVersionId);
    if (left.runId || right.runId) return Boolean(left.runId && right.runId && left.assetId && right.assetId);
    return Boolean(left.assetId && right.assetId);
  }
  return matchesImmutableOutput(left, right);
}

function mergeDefinedOutputFields(base: CreationArtifactOutput, overlay: CreationArtifactOutput): CreationArtifactOutput {
  const definedOverlay = Object.fromEntries(Object.entries(overlay).filter(([, value]) => value !== undefined)) as Partial<CreationArtifactOutput>;
  return { ...base, ...definedOverlay };
}

/** Projectのcanonical Creationを選択する。設定の復元と参照への利用は別操作。 */
export interface CreationArtifactSelectOptions {
  /** Context-menu Settings Load asks the App to resolve immutable Run settings. */
  restoreOutputSettings?: boolean;
}

export function WorkbenchShelf({ artifacts, activeId, loadAssetMedia, onSelect, onReference, onHistory, onLoadOutputSettings, assets = [], onAssetSelect, outputs = [], onPreview, referenceActions = [] }: {
  artifacts: CreationArtifact[]; activeId?: string; loadAssetMedia?: ProtectedMediaLoader;
  onSelect?: (artifact: CreationArtifact, options?: CreationArtifactSelectOptions) => void;
  onReference?: (output: CreationArtifactOutput) => void;
  onHistory?: () => void;
  onLoadOutputSettings?: (output: CreationArtifactOutput) => void;
  assets?: LibraryAsset[];
  onAssetSelect?: (assetId: string) => void;
  outputs?: CreationArtifactOutput[];
  onPreview?: (output: CreationArtifactOutput) => void;
  referenceActions?: Array<{ label: string; apply: (output: CreationArtifactOutput) => void; available?: (output: CreationArtifactOutput) => boolean }>;
}) {
  const { t } = useLocale();
  const [collapsed, setCollapsed] = useState(() => { try { return localStorage.getItem("generation-studio:history-collapsed") === "true"; } catch { return false; } });
  useEffect(() => { try { localStorage.setItem("generation-studio:history-collapsed", String(collapsed)); } catch { /* 配置の保存は任意 */ } }, [collapsed]);
  const [tab, setTab] = useState("history");
  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [mediaFilter, setMediaFilter] = useState("all");
  const matches = (label: string, media: string) => (!query.trim() || label.toLocaleLowerCase().includes(query.trim().toLocaleLowerCase())) && (mediaFilter === "all" || media === mediaFilter || (media === "picture" && mediaFilter === "image"));
  const [selectedId, setSelectedId] = useState<string>();
  const [selectedOutput, setSelectedOutput] = useState<CreationArtifactOutput>();
  const [thumbnailRetry, setThumbnailRetry] = useState({ key: "", epoch: 0 });
  const retryThumbnail = (key: string) => setThumbnailRetry(previous => ({ key, epoch: previous.epoch + 1 }));
  const [menu, setMenu] = useState<{ x: number; y: number; output: CreationArtifactOutput; artifact?: CreationArtifact; trigger: HTMLButtonElement }>();
  const [referenceMenu, setReferenceMenu] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const closeMenu = (restore = true) => { if (restore) menu?.trigger.focus(); setMenu(undefined); setReferenceMenu(false); };
  useEffect(() => {
    if (!menu) return;
    menuRef.current?.querySelector<HTMLButtonElement>('[role="menuitem"]')?.focus();
    const outside = (event: PointerEvent) => { if (!menuRef.current?.contains(event.target as Node)) { setMenu(undefined); setReferenceMenu(false); } };
    document.addEventListener("pointerdown", outside);
    return () => document.removeEventListener("pointerdown", outside);
  }, [menu]);
  const openMenu = (event: MouseEvent<HTMLButtonElement> | KeyboardEvent<HTMLButtonElement>, output: CreationArtifactOutput, artifact?: CreationArtifact) => {
    event.preventDefault();
    const rect = event.currentTarget.getBoundingClientRect();
    const x = "clientX" in event && event.clientX ? event.clientX : rect.left;
    const y = "clientY" in event && event.clientY ? event.clientY : rect.bottom;
    setReferenceMenu(false); setMenu({ x: Math.max(8, Math.min(x, window.innerWidth - 250)), y: Math.max(8, Math.min(y, window.innerHeight - 260)), output, artifact, trigger: event.currentTarget });
  };
  const menuKeys = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Escape" || event.key === "Tab") { if (event.key === "Escape") event.preventDefault(); closeMenu(); return; }
    if (["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
      event.preventDefault();
      const items = Array.from(menuRef.current?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not(:disabled)') ?? []);
      const current = items.indexOf(document.activeElement as HTMLButtonElement);
      const next = event.key === "Home" ? 0 : event.key === "End" ? items.length - 1 : (current + (event.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      items[next]?.focus();
    }
  };
  const availableReferenceActions = menu ? referenceActions.filter(action => !action.available || action.available(menu.output)) : [];
  const matchedRawOutputs = new Set<CreationArtifactOutput>();
  const artifactEntries = artifacts.filter(item => item.latestOutput?.status === "succeeded").map(artifact => {
    const latest = artifact.latestOutput!;
    const matchingRawOutputs = outputs.filter(output => matchesArtifactHistoryOutput(latest, output));
    matchingRawOutputs.forEach(output => matchedRawOutputs.add(output));
    // A raw video row carries the immutable plan association used by the
    // actual-plan restore callback. Overlay only fields the server supplied;
    // sparse raw rows must retain the artifact's preview/reference metadata.
    const knownRawVideoOutputs = artifact.media === "video" ? matchingRawOutputs.filter(output => known(output.videoPlanId)) : [];
    const knownVideoPlans = new Set(knownRawVideoOutputs.map(output => output.videoPlanId));
    // Do not infer a plan when an immutable output has contradictory known
    // plans. Duplicate rows for one plan remain safe, but two distinct plans
    // must fall back to the Project latestOutput.
    const rawVideoOutput = knownVideoPlans.size === 1 ? knownRawVideoOutputs[0] : undefined;
    const output = rawVideoOutput ? mergeDefinedOutputFields(latest, rawVideoOutput) : latest;
    return { artifact, output, sortCreatedAt: latest.createdAt };
  });
  const historyEntries: Array<{ artifact?: CreationArtifact; output: CreationArtifactOutput; sortCreatedAt?: string }> = [
    ...artifactEntries,
    ...outputs.filter(output => !matchedRawOutputs.has(output)).map(output => ({ output })),
  ];
  const visibleHistory = historyEntries.filter(entry => matches(entry.artifact?.label ?? entry.output.label ?? "Output", entry.output.media))
    .sort((a, b) => (Date.parse(b.sortCreatedAt ?? b.output.createdAt) || 0) - (Date.parse(a.sortCreatedAt ?? a.output.createdAt) || 0));


  return <aside className={`workbench-shelf${collapsed ? " is-collapsed" : ""}`} aria-label="History and Assets">
    <button className="icon-button workbench-shelf-toggle" aria-label={collapsed ? "Expand History" : "Collapse History"} aria-expanded={!collapsed} onClick={() => setCollapsed(!collapsed)}><StudioIcon name="history" /></button>
    {!collapsed && <>
      <div className="workbench-shelf-tabs" role="group" aria-label="History sources"><button aria-pressed={tab === "history"} onClick={() => { setTab("history"); setMediaFilter("all"); }}>{t("ui.history", "History")}</button>{onAssetSelect && <button aria-pressed={tab === "assets"} onClick={() => { setTab("assets"); setMediaFilter("all"); }}>{t("ui.assets", "Assets")}</button>}</div>
      <div className="workbench-shelf-filter"><button type="button" className="icon-button" aria-label="Search history and assets" aria-expanded={searchOpen} onClick={() => setSearchOpen(!searchOpen)}><StudioIcon name="search" /></button>{searchOpen && <input autoFocus type="search" aria-label="Search history and assets" placeholder="検索" value={query} onChange={event => setQuery(event.target.value)} />}<select aria-label="Filter history media" value={mediaFilter} onChange={event => setMediaFilter(event.target.value)}><option value="all">すべて</option><option value="image">Image</option><option value="video">Video</option>{tab === "assets" && <option value="audio">Audio</option>}</select></div>
      {tab === "assets" ? <div className="workbench-thumbnails">{assets.filter(asset => asset.state === "ready" && matches(asset.label, asset.mediaType)).map(asset => <button key={asset.assetId} className="workbench-thumbnail" aria-label={`参照を選択 ${asset.label}`} title={asset.label} onClick={() => { retryThumbnail(`asset:${asset.assetId}`); onAssetSelect?.(asset.assetId); }}><Thumbnail key={asset.assetId} retryEpoch={thumbnailRetry.key === `asset:${asset.assetId}` ? thumbnailRetry.epoch : 0} output={{ media: asset.mediaType === "video" ? "video" : "image", status: "succeeded", createdAt: "", updatedAt: "", assetRoute: asset.mediaType === "picture" ? asset.contentUrl : undefined, posterRoute: asset.thumbnailUrl }} load={loadAssetMedia} /></button>)}{assets.length === 0 && <p className="form-hint">素材はまだありません。</p>}</div> : <>
        <div className="workbench-thumbnails">
          {visibleHistory.map(({ artifact, output }, index) => <button key={`${artifact?.id ?? outputIdentity(output)}:${index}`} data-asset-id={output.assetId} data-output-version-id={output.outputVersionId} className="workbench-thumbnail" title={artifact?.label ?? output.label ?? `Output ${index + 1}`} aria-label={artifact ? `Select ${artifact.label}` : `Preview output ${index + 1}`} aria-pressed={artifact ? (selectedId ?? activeId) === artifact.id : Boolean(selectedOutput && outputIdentity(selectedOutput) === outputIdentity(output))} onClick={() => { retryThumbnail(outputIdentity(output)); setSelectedId(artifact?.id); setSelectedOutput(artifact ? undefined : output); onPreview?.(output); }} onContextMenu={event => openMenu(event, output, artifact)} onKeyDown={event => { if (event.key === "ContextMenu" || (event.shiftKey && event.key === "F10")) openMenu(event, output, artifact); }}><Thumbnail key={`${outputIdentity(output)}:${output.assetRoute ?? ""}:${output.posterRoute ?? ""}`} output={output} load={loadAssetMedia} retryEpoch={thumbnailRetry.key === outputIdentity(output) ? thumbnailRetry.epoch : 0} /></button>)}
          {!outputs.length && !artifacts.some(item => item.latestOutput?.status === "succeeded") && <p className="form-hint">生成結果はまだありません。</p>}
        </div>
      </>}
    </>}
    {menu && createPortal(<div ref={menuRef} className="workbench-context-menu" role="menu" aria-label="History actions" style={{ left: menu.x, top: menu.y }} onKeyDown={menuKeys}>
      {menu.artifact && menu.output.media === "video" && menu.output.videoPlanId && onLoadOutputSettings ? <button type="button" role="menuitem" onClick={() => { onLoadOutputSettings(menu.output); closeMenu(); }}>設定を読み込む</button> : menu.artifact && onSelect ? <button type="button" role="menuitem" onClick={() => { onSelect(menu.artifact!, { restoreOutputSettings: true }); closeMenu(); }}>設定を読み込む</button> : null}
      {!menu.artifact && (menu.output.videoPlanId || (menu.output.media === "image" && menu.output.runId)) && onLoadOutputSettings && <button type="button" role="menuitem" onClick={() => { onLoadOutputSettings(menu.output); closeMenu(); }}>設定を読み込む</button>}
      {menu.output.assetId && menu.output.checksum && (availableReferenceActions.length ? <><button type="button" role="menuitem" aria-haspopup="menu" aria-expanded={referenceMenu} onClick={() => setReferenceMenu(!referenceMenu)} onKeyDown={event => { if (event.key === "ArrowRight") { event.preventDefault(); setReferenceMenu(true); } }}>参照として追加 <span>›</span></button>{referenceMenu && <div role="menu" aria-label="Reference purposes" className="workbench-reference-menu">{availableReferenceActions.map(action => <button type="button" role="menuitem" key={action.label} onClick={() => { action.apply(menu.output); closeMenu(); }}>{action.label}</button>)}</div>}</> : onReference && <button type="button" role="menuitem" onClick={() => { onReference(menu.output); closeMenu(); }}>参照として追加</button>)}
      {onHistory && <button type="button" role="menuitem" onClick={() => { onHistory(); closeMenu(); }}>詳細</button>}
      {!menu.artifact && !onHistory && !onReference && availableReferenceActions.length === 0 && <span>利用できる操作はありません。</span>}
    </div>, document.body)}
  </aside>;
}

import { useEffect, useMemo, useRef, useState } from "react";
import type { ImageReferencePatchIdentity } from "./api/types";
import type { ReactNode } from "react";
import { useLocale } from "./i18n";

export type QueueHistoryStatus = "queued" | "running" | "cancelling" | "succeeded" | "failed" | "cancelled" | "waiting" | "attention";

export interface QueueHistoryItem {
  /** Opaque id is used only for React keys and callbacks, never rendered. */
  id: string;
  title: string;
  status: QueueHistoryStatus;
  progress?: number;
  detail?: string;
  timestamp?: string;
  kind?: string;
  thumbnail?: ReactNode;
  referencePatchIdentity?: ImageReferencePatchIdentity;
  loadReferencePatchIdentity?: () => Promise<ImageReferencePatchIdentity | undefined>;
  onOpen?: () => void;
  onCancel?: () => void;
  onRetry?: () => void;
}

export type QueueHistoryTab = "queue" | "history";

export interface QueueHistoryPanelProps {
  queue?: QueueHistoryItem[];
  history?: QueueHistoryItem[];
  activeTab?: QueueHistoryTab;
  onTabChange?: (tab: QueueHistoryTab) => void;
  onRefresh?: () => void | Promise<void>;
  onClose?: () => void;
  title?: string;
  className?: string;
}

interface QueueHistoryLabels {
  queue: string; history: string; refresh: string; close: string; active: string; emptyQueue: string; emptyQueueCopy: string; emptyHistory: string; emptyHistoryCopy: string; cancel: string; cancelling: string; retry: string; open: string; progress: string; unknownProgress: string; completed: string; attention: string;
}

const labels: Record<"ja" | "en", QueueHistoryLabels> = {
  ja: { queue: "Queue", history: "History", refresh: "更新", close: "閉じる", active: "実行中", emptyQueue: "キューは空です。", emptyQueueCopy: "Createで生成を開始すると、進捗がここに表示されます。", emptyHistory: "履歴はまだありません。", emptyHistoryCopy: "完了した生成結果はLibraryのGeneratedにも残ります。", cancel: "キャンセル", cancelling: "キャンセル処理中", retry: "再試行", open: "開く", progress: "進捗", unknownProgress: "進捗不明", completed: "完了", attention: "要確認" },
  en: { queue: "Queue", history: "History", refresh: "Refresh", close: "Close", active: "Active", emptyQueue: "Queue is clear.", emptyQueueCopy: "Start a generation from Create to see live progress here.", emptyHistory: "No history yet.", emptyHistoryCopy: "Completed outputs remain available in Library / Generated.", cancel: "Cancel", cancelling: "Cancelling", retry: "Retry", open: "Open", progress: "Progress", unknownProgress: "Progress unknown", completed: "Completed", attention: "Needs attention" },
} as const;

function statusLabel(status: QueueHistoryStatus, copy: QueueHistoryLabels): string {
  if (status === "queued" || status === "waiting") return "Queued";
  if (status === "running") return copy.active;
  if (status === "cancelling") return copy.cancelling;
  if (status === "succeeded") return copy.completed;
  if (status === "attention" || status === "failed") return copy.attention;
  return status[0].toUpperCase() + status.slice(1);
}

function itemTone(status: QueueHistoryStatus): "active" | "ready" | "warning" | "quiet" {
  if (status === "running" || status === "queued" || status === "waiting" || status === "cancelling") return "active";
  if (status === "succeeded") return "ready";
  if (status === "failed" || status === "attention") return "warning";
  return "quiet";
}

function ReferencePatchProvenance({ item }: { item: QueueHistoryItem }) {
  const [loadedIdentity, setLoadedIdentity] = useState<ImageReferencePatchIdentity>();
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const requested = useRef(false);
  const active = useRef(true);
  useEffect(() => { active.current = true; return () => { active.current = false; }; }, []);
  const identity = item.referencePatchIdentity ?? loadedIdentity;
  const load = async () => {
    if (identity || requested.current || !item.loadReferencePatchIdentity) return;
    requested.current = true;
    setLoading(true);
    setFailed(false);
    try {
      const result = await item.loadReferencePatchIdentity();
      if (!active.current) return;
      setLoadedIdentity(result);
      setLoaded(true);
    } catch {
      if (!active.current) return;
      requested.current = false;
      setFailed(true);
    } finally {
      if (active.current) setLoading(false);
    }
  };
  return <details className="queue-history-provenance" onToggle={(event) => { if (event.currentTarget.open) void load(); }}>
    <summary>Reference adapter provenance</summary>
    {loading && <p role="status">Loading recorded reference adapter identity…</p>}
    {failed && <div role="status">Could not load reference adapter provenance. <button type="button" className="text-button" onClick={() => void load()}>Retry provenance</button></div>}
    {identity ? <dl aria-label="Recorded reference adapter identity">
      <dt>Adapter ID</dt><dd>{identity.patchId}</dd>
      <dt>SHA-256</dt><dd>{identity.sha256}</dd>
      <dt>Revision</dt><dd>{identity.revision}</dd>
      <dt>File</dt><dd>{identity.filename}</dd>
      <dt>Bytes</dt><dd>{identity.byteSize}</dd>
      <dt>Condition channels</dt><dd>{identity.condInChannels}</dd>
      <dt>Masked input</dt><dd>{String(identity.inpaintMaskedInput)}</dd>
    </dl> : loaded && <p>No reference adapter identity was recorded for this Run.</p>}
  </details>;
}

function QueueHistoryRow({ item, copy, history }: { item: QueueHistoryItem; copy: QueueHistoryLabels; history: boolean }) {
  const progress = typeof item.progress === "number" && Number.isFinite(item.progress)
    ? Math.max(0, Math.min(100, item.progress))
    : undefined;
  return <article className="queue-history-row" data-queue-item={item.id}>
    <div className="queue-history-thumb" aria-hidden="true">{item.thumbnail ?? <span>✦</span>}</div>
    <div className="queue-history-row-main">
      <div className="queue-history-row-heading"><strong>{item.title}</strong><span className={`status-badge ${itemTone(item.status)}`}>{statusLabel(item.status, copy)}</span></div>
      {item.detail && <p>{item.detail}</p>}
      {history && (item.referencePatchIdentity || item.loadReferencePatchIdentity) && <ReferencePatchProvenance key={item.id} item={item} />}
      {item.status !== "succeeded" && !history && <div className="queue-history-progress" role="progressbar"
        aria-label={`${item.title}: ${copy.progress}${progress === undefined ? "" : `: ${Math.floor(progress)}%`}`} aria-valuemin={0} aria-valuemax={100}
        aria-valuenow={progress} aria-valuetext={progress === undefined ? copy.unknownProgress : undefined}
        data-indeterminate={progress === undefined && item.status === "running" || undefined}>
        <span style={progress === undefined ? undefined : { transform: `scaleX(${progress / 100})` }} />
      </div>}
      <div className="queue-history-meta"><span>{item.kind ?? (history ? copy.history : copy.queue)}</span>{item.timestamp && <time dateTime={item.timestamp}>{item.timestamp}</time>}{!history && item.status !== "succeeded" && <span>{progress === undefined ? copy.unknownProgress : `${Math.floor(progress)}%`}</span>}</div>
    </div>
    <div className="queue-history-actions">
      {item.onOpen && <button type="button" className="text-button" onClick={item.onOpen}>{copy.open}</button>}
      {!history && item.onCancel && (item.status === "queued" || item.status === "running" || item.status === "waiting") && <button type="button" className="queue-action-button" onClick={item.onCancel}>{copy.cancel}</button>}
      {history && item.onRetry && (item.status === "failed" || item.status === "attention" || item.status === "cancelled") && <button type="button" className="queue-action-button" onClick={item.onRetry}>{copy.retry}</button>}
    </div>
  </article>;
}

/** App-level Queue + History sheet. Queue and history share one projection. */
export function QueueHistoryPanel({ queue = [], history = [], activeTab, onTabChange, onRefresh, onClose, title, className = "" }: QueueHistoryPanelProps) {
  const { locale } = useLocale();
  const copy = labels[locale];
  const [internalTab, setInternalTab] = useState<QueueHistoryTab>(activeTab ?? "queue");
  const currentTab = activeTab ?? internalTab;
  const items = useMemo(() => currentTab === "queue" ? queue : history, [currentTab, history, queue]);
  const setTab = (tab: QueueHistoryTab) => { setInternalTab(tab); onTabChange?.(tab); };
  return <section className={`queue-history-panel ${className}`.trim()} data-global-panel="queue-history" aria-label={`${title ?? "Queue"} and History`}>
    <header className="queue-history-heading"><div><p className="eyebrow">GLOBAL PANEL</p><h2>{title ?? "Queue & History"}</h2></div><div className="queue-history-heading-actions">{onRefresh && <button type="button" className="text-button" onClick={() => void onRefresh()}>{copy.refresh}</button>}{onClose && <button type="button" className="icon-button" aria-label={copy.close} onClick={onClose}>×</button>}</div></header>
    <div className="queue-history-tabs studio-tabs" role="tablist" aria-label="Queue and History"><button type="button" role="tab" aria-selected={currentTab === "queue"} aria-controls="queue-history-queue" className={currentTab === "queue" ? "active" : ""} onClick={() => setTab("queue")}>{copy.queue}<span>{queue.length}</span></button><button type="button" role="tab" aria-selected={currentTab === "history"} aria-controls="queue-history-history" className={currentTab === "history" ? "active" : ""} onClick={() => setTab("history")}>{copy.history}<span>{history.length}</span></button></div>
    <div id={`queue-history-${currentTab}`} role="tabpanel" className="queue-history-list" aria-label={currentTab === "queue" ? copy.queue : copy.history}>
      {items.length ? items.map((item) => <QueueHistoryRow key={item.id} item={item} copy={copy} history={currentTab === "history"} />) : <div className="queue-history-empty"><div className="empty-icon" aria-hidden="true">✓</div><h3>{currentTab === "queue" ? copy.emptyQueue : copy.emptyHistory}</h3><p>{currentTab === "queue" ? copy.emptyQueueCopy : copy.emptyHistoryCopy}</p></div>}
    </div>
  </section>;
}

export default QueueHistoryPanel;

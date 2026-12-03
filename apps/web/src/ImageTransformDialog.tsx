import { useEffect, useRef, useState } from "react";

import type { CoreStudioApiClient } from "./api/coreTypes";
import type { ImageTransformApiClient, ImageTransformOutputFormat, ImageTransformSpec } from "./api/imageTransformTypes";
import { DEFAULT_IMAGE_TRANSFORM_SPEC } from "./api/imageTransformTypes";
import type { JobStatus } from "./api/types";
import { useLocale } from "./i18n";
import "./ImageTransformDialog.css";

export interface ImageTransformSource {
  assetId: string;
  label: string;
  mimeType: "image/png" | "image/jpeg" | "image/webp";
  width?: number;
  height?: number;
}

type BatchPhase = "idle" | "submitting" | JobStatus | "submit_failed";
interface BatchRow {
  source: ImageTransformSource;
  runId?: string;
  phase: BatchPhase;
  progress: number;
}

const TERMINAL = new Set<BatchPhase>(["succeeded", "failed", "cancelled", "quarantined", "submit_failed"]);
const SUPPORTED_MIME = new Set<ImageTransformSource["mimeType"]>(["image/png", "image/jpeg", "image/webp"]);

export function imageTransformSource(value: {
  assetId?: string;
  label?: string;
  title?: string;
  mimeType?: string;
  width?: number;
  height?: number;
}): ImageTransformSource | undefined {
  if (!value.assetId || !value.mimeType || !SUPPORTED_MIME.has(value.mimeType as ImageTransformSource["mimeType"])) return undefined;
  return {
    assetId: value.assetId,
    label: value.label?.trim() || value.title?.trim() || "Image",
    mimeType: value.mimeType as ImageTransformSource["mimeType"],
    width: value.width,
    height: value.height,
  };
}

function batchKey(): string {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") return "transform-" + crypto.randomUUID();
  } catch { /* deterministic fallback below */ }
  return "transform-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 12);
}

function phaseLabel(phase: BatchPhase, locale: "ja" | "en"): string {
  const ja: Record<BatchPhase, string> = {
    idle: "待機",
    submitting: "送信中",
    draft: "下書き",
    queued: "待機中",
    claimed: "準備中",
    running: "変換中",
    output_pending: "保存中",
    succeeded: "完了",
    failed: "失敗",
    cancelled: "キャンセル",
    quarantined: "要確認",
    submit_failed: "送信失敗",
  };
  const en: Record<BatchPhase, string> = {
    idle: "Ready",
    submitting: "Submitting",
    draft: "Draft",
    queued: "Queued",
    claimed: "Preparing",
    running: "Transforming",
    output_pending: "Saving",
    succeeded: "Done",
    failed: "Failed",
    cancelled: "Cancelled",
    quarantined: "Needs review",
    submit_failed: "Submit failed",
  };
  return (locale === "ja" ? ja : en)[phase];
}

const delay = (milliseconds: number) => new Promise<void>((resolve) => window.setTimeout(resolve, milliseconds));

export function ImageTransformDialog({
  sources,
  apiClient,
  jobClient,
  onClose,
  onCompleted,
}: {
  sources: ImageTransformSource[];
  apiClient: ImageTransformApiClient;
  jobClient: Pick<CoreStudioApiClient, "getJob">;
  onClose: () => void;
  onCompleted?: () => void | Promise<void>;
}) {
  const { locale } = useLocale();
  const [spec, setSpec] = useState<ImageTransformSpec>({ ...DEFAULT_IMAGE_TRANSFORM_SPEC });
  const [rows, setRows] = useState<BatchRow[]>(() => sources.map((source) => ({ source, phase: "idle", progress: 0 })));
  const [started, setStarted] = useState(false);
  const [globalError, setGlobalError] = useState<string>();
  const alive = useRef(true);
  const keyRef = useRef(batchKey());
  const completedCallbackSent = useRef(false);

  useEffect(() => () => { alive.current = false; }, []);
  useEffect(() => {
    if (started) return;
    setRows(sources.map((source) => ({ source, phase: "idle", progress: 0 })));
  }, [sources, started]);

  const sameFormatAllWebp = sources.every((source) => source.mimeType === "image/webp");
  const losslessAllowed = spec.outputFormat === "webp" || (spec.outputFormat === "same" && sameFormatAllWebp);
  useEffect(() => {
    if (!losslessAllowed && spec.webpLossless) setSpec((current) => ({ ...current, webpLossless: false }));
  }, [losslessAllowed, spec.webpLossless]);

  const terminalCount = rows.filter((row) => TERMINAL.has(row.phase)).length;
  const succeededCount = rows.filter((row) => row.phase === "succeeded").length;
  const failedCount = rows.filter((row) => ["failed", "quarantined", "submit_failed"].includes(row.phase)).length;
  const active = started && terminalCount < rows.length;
  const averageProgress = rows.length ? Math.round(rows.reduce((sum, row) => sum + row.progress, 0) / rows.length) : 0;

  const updateRows = (next: BatchRow[]) => {
    if (alive.current) setRows([...next]);
  };

  const poll = async (initial: BatchRow[]) => {
    let current = initial;
    for (let attempt = 0; attempt < 1800 && alive.current; attempt += 1) {
      const activeRows = current.filter((row) => row.runId && !TERMINAL.has(row.phase));
      if (!activeRows.length) break;
      await delay(900);
      const updates = await Promise.all(activeRows.map(async (row) => {
        try {
          const job = await jobClient.getJob(row.runId!);
          return { ...row, phase: job.status, progress: Math.max(0, Math.min(100, job.progress)) } satisfies BatchRow;
        } catch {
          return row;
        }
      }));
      const byAsset = new Map(updates.map((row) => [row.source.assetId, row]));
      current = current.map((row) => byAsset.get(row.source.assetId) ?? row);
      updateRows(current);
    }
    if (!alive.current) return;
    if (!completedCallbackSent.current && current.some((row) => row.phase === "succeeded")) {
      completedCallbackSent.current = true;
      try { await onCompleted?.(); } catch { /* completion refresh is best effort */ }
    }
  };

  const submit = async () => {
    if (started || !sources.length) return;
    setStarted(true);
    setGlobalError(undefined);
    const initial = sources.map((source) => ({ source, phase: "submitting" as const, progress: 2 }));
    setRows(initial);
    const submitted = await Promise.all(initial.map(async (row, index): Promise<BatchRow> => {
      try {
        const receipt = await apiClient.submit(
          row.source.assetId,
          spec,
          keyRef.current + ":" + String(index).padStart(3, "0"),
        );
        return { ...row, runId: receipt.runId, phase: receipt.status, progress: receipt.status === "succeeded" ? 100 : 5 };
      } catch {
        return { ...row, phase: "submit_failed", progress: 0 };
      }
    }));
    updateRows(submitted);
    if (submitted.every((row) => row.phase === "submit_failed")) {
      setGlobalError(locale === "ja" ? "変換を開始できませんでした。" : "No transforms could be submitted.");
      return;
    }
    await poll(submitted);
  };

  const copy = locale === "ja" ? {
    eyebrow: "IMAGE TRANSFORM",
    title: sources.length === 1 ? "画像を変換" : String(sources.length) + "枚を一括変換",
    format: "出力形式",
    same: "入力と同じ",
    resize: "リサイズ",
    quality: "品質",
    lossless: "WebP可逆圧縮",
    optimize: "ファイルサイズを最適化",
    metadata: "AI生成メタデータを保持",
    background: "JPEG背景色",
    start: sources.length === 1 ? "変換を開始" : String(sources.length) + "件を変換",
    close: active ? "変換中…" : "閉じる",
    summary: String(succeededCount) + " 完了 / " + String(failedCount) + " 失敗 / " + String(rows.length) + " 件",
    note: "元Assetは変更せず、変換結果を新しい派生Assetとして保存します。",
  } : {
    eyebrow: "IMAGE TRANSFORM",
    title: sources.length === 1 ? "Transform image" : "Transform " + String(sources.length) + " images",
    format: "Output format",
    same: "Same as input",
    resize: "Resize",
    quality: "Quality",
    lossless: "Lossless WebP",
    optimize: "Optimize file size",
    metadata: "Preserve AI metadata",
    background: "JPEG background",
    start: sources.length === 1 ? "Start transform" : "Transform " + String(sources.length) + " images",
    close: active ? "Transforming…" : "Close",
    summary: String(succeededCount) + " done / " + String(failedCount) + " failed / " + String(rows.length) + " total",
    note: "Original Assets are never overwritten. Results are stored as derived Assets.",
  };

  return <div className="image-transform-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget && !active) onClose(); }}>
    <section className="image-transform-dialog panel-card" role="dialog" aria-modal="true" aria-labelledby="image-transform-title">
      <header className="image-transform-heading">
        <div><p className="eyebrow">{copy.eyebrow}</p><h2 id="image-transform-title">{copy.title}</h2><p>{copy.note}</p></div>
        <button type="button" className="icon-button" aria-label="Close image transform" disabled={active} onClick={onClose}>×</button>
      </header>

      <div className="image-transform-settings">
        <label>{copy.format}<select className="studio-input" value={spec.outputFormat} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, outputFormat: event.target.value as ImageTransformOutputFormat }))}>
          <option value="same">{copy.same}</option><option value="png">PNG</option><option value="webp">WebP</option><option value="jpeg">JPEG</option>
        </select></label>
        <label>{copy.resize}<div className="image-transform-inline"><input type="range" min="10" max="100" value={spec.resizePercent} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, resizePercent: Number(event.target.value) }))} /><output>{spec.resizePercent}%</output></div></label>
        <label>{copy.quality}<div className="image-transform-inline"><input type="range" min="0" max="100" value={spec.quality} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, quality: Number(event.target.value) }))} /><output>{spec.quality}</output></div></label>
        <label className="image-transform-check"><input type="checkbox" checked={spec.webpLossless} disabled={started || !losslessAllowed} onChange={(event) => setSpec((current) => ({ ...current, webpLossless: event.target.checked }))} />{copy.lossless}</label>
        <label className="image-transform-check"><input type="checkbox" checked={spec.optimizeFileSize} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, optimizeFileSize: event.target.checked }))} />{copy.optimize}</label>
        <label className="image-transform-check"><input type="checkbox" checked={spec.metadataPolicy === "preserve"} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, metadataPolicy: event.target.checked ? "preserve" : "drop" }))} />{copy.metadata}</label>
        {(spec.outputFormat === "jpeg" || spec.outputFormat === "same") && <label>{copy.background}<input type="color" value={spec.jpegBackground} disabled={started} onChange={(event) => setSpec((current) => ({ ...current, jpegBackground: event.target.value }))} /></label>}
      </div>

      {started && <div className="image-transform-progress" aria-live="polite">
        <div className="image-transform-progress-summary"><strong>{copy.summary}</strong><span>{averageProgress}%</span></div>
        <div className="image-transform-progress-track"><span style={{ width: String(averageProgress) + "%" }} /></div>
        <div className="image-transform-run-list">
          {rows.map((row) => <div key={row.source.assetId} className={"image-transform-run-row phase-" + row.phase}>
            <div><strong>{row.source.label}</strong><small>{row.source.mimeType.replace("image/", "").toUpperCase()}{row.source.width && row.source.height ? " · " + String(row.source.width) + "×" + String(row.source.height) : ""}</small></div>
            <div><span>{phaseLabel(row.phase, locale)}</span><small>{Math.round(row.progress)}%</small></div>
          </div>)}
        </div>
      </div>}
      {globalError && <p className="form-error" role="alert">{globalError}</p>}
      <footer className="image-transform-actions">
        <button type="button" className="secondary-button" disabled={active} onClick={onClose}>{copy.close}</button>
        {!started && <button type="button" className="primary-button" disabled={!sources.length} onClick={() => void submit()}>{copy.start}</button>}
      </footer>
    </section>
  </div>;
}

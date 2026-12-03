import { useCallback, useEffect, useRef, useState } from "react";
import { Button, Notice } from "./StudioPrimitives";
import type { StyleAtlasImport, StyleTuningApiClient, StyleTuningCatalog } from "./api/styleTuningTypes";

const terminal = new Set(["completed", "succeeded", "failed", "cancelled", "interrupted"]);
// 同じ認証・Project client内で閉じても進捗を復元する。別scopeへ持ち越さない。
const recentImports = new WeakMap<StyleTuningApiClient, StyleAtlasImport>();
const complete = (status: string) => status === "completed" || status === "succeeded";
const megabytes = (bytes: number) => `${(Math.max(0, bytes) / 1024 / 1024).toFixed(1)} MB`;

/** カタログ取込専用。画像生成APIとは接続しない。 */
export function StyleCatalogImport({ apiClient, onCatalog, onBusyChange, ja, disabled }: { apiClient: StyleTuningApiClient; onCatalog: (catalog: StyleTuningCatalog, source: string, atlasImportId?: string) => void; onBusyChange?: (busy: boolean) => void; ja: boolean; disabled: boolean }) {
  const [job, setJob] = useState<StyleAtlasImport | undefined>(() => recentImports.get(apiClient));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [readFailed, setReadFailed] = useState(false);
  const [catalogLoaded, setCatalogLoaded] = useState<string>();
  const startKey = useRef<string>();
  const lock = useRef(false);
  const mounted = useRef(true);
  const adopted = useRef<string>();
  const onCatalogRef = useRef(onCatalog);
  onCatalogRef.current = onCatalog;
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const text = (jp: string, en: string) => ja ? jp : en;
  const acceptJob = useCallback((next: StyleAtlasImport) => { recentImports.set(apiClient, next); if (mounted.current) { setJob(next); setReadFailed(false); } }, [apiClient]);

  useEffect(() => {
    if (!job || terminal.has(job.status) || readFailed || busy) return;
    let active = true;
    const timer = window.setTimeout(() => {
      void apiClient.getAtlasImport(job.import_id).then(next => { if (active) acceptJob(next); }).catch(reason => { if (active) { setReadFailed(true); setError(reason instanceof Error ? reason.message : "Import status unavailable."); } });
    }, 1000);
    return () => { active = false; window.clearTimeout(timer); };
  }, [acceptJob, apiClient, busy, job, readFailed]);
  useEffect(() => {
    if (!job || !complete(job.status) || adopted.current === job.import_id || readFailed) return;
    let active = true;
    void apiClient.getAtlasCatalog(job.import_id).then(result => {
      if (!active) return;
      adopted.current = job.import_id;
      onCatalogRef.current(result.catalog, "Booru Atlas", job.import_id);
      recentImports.delete(apiClient);
      setCatalogLoaded(job.import_id);
    }).catch(reason => { if (active) { setReadFailed(true); setError(reason instanceof Error ? reason.message : "Catalog unavailable."); } });
    return () => { active = false; };
  }, [apiClient, job, readFailed]);
  const execute = async (action: () => Promise<void>) => {
    if (lock.current) return;
    lock.current = true; setBusy(true); setError(undefined); setNotice(undefined);
    try { await action(); }
    catch (reason) { if (mounted.current) setError(reason instanceof Error ? reason.message : "Catalog import failed."); }
    finally { lock.current = false; if (mounted.current) setBusy(false); }
  };
  const start = () => void execute(async () => { if (!startKey.current || (job && terminal.has(job.status))) startKey.current = `atlas-${crypto.randomUUID()}`; acceptJob(await apiClient.startAtlasImport({ idempotency_key: startKey.current })); });
  const running = Boolean(job && !terminal.has(job.status));
  const retryBlocked = Boolean(job?.status === "failed" && job.error && typeof job.error === "object" && job.error.retryable === false);
  const jobError = typeof job?.error === "string" ? job.error : job?.error?.message;
  const exclusions = job?.summary?.excluded_reasons;
  const unsafeExcluded = exclusions && typeof exclusions === "object" && "unsafe_artist_tag" in exclusions && typeof exclusions.unsafe_artist_tag === "number" ? exclusions.unsafe_artist_tag : 0;
  const catalogPending = Boolean(job && complete(job.status) && catalogLoaded !== job.import_id && !readFailed);
  useEffect(() => { onBusyChange?.(busy || running || catalogPending); return () => onBusyChange?.(false); }, [busy, catalogPending, onBusyChange, running]);
  return <section className="style-catalog-import" aria-label={text("絵師候補の取得", "Get artist candidates")}>
    <div className="style-tuning-actions"><Button disabled={disabled || busy || running} onClick={() => void execute(async () => {
      const result = await apiClient.getWorkspaceCatalog();
      if (!mounted.current) return;
      if (result.catalog) { onCatalogRef.current(result.catalog, text("既存の作家タグ", "Workspace artist tags")); setNotice(result.limitations.join(" ")); }
      else setNotice(text("既存の作家タグが見つかりません。公開データの取得か手入力を使ってください。", "No workspace artist tags found. Import public data or enter tags manually."));
    })}>{text("既存作家タグを使用", "Use workspace artist tags")}</Button><Button disabled={disabled || busy || running || retryBlocked} onClick={start}>{job?.status === "failed" || job?.status === "cancelled" || job?.status === "interrupted" || error ? text("公開データ取得を再試行", "Retry public data import") : text("Booru Atlas公開データを取得", "Import public Booru Atlas data")}</Button></div>
    <small>{text("公開データ約50MBをこのWorkbenchへ取得します。由来は取込結果に記録します。ライセンスは未確認です。データをリポジトリへ同梱しません。", "Downloads about 50 MB of public data into this Workbench. Provenance is recorded. Its license is unverified; data is not bundled in the repository.")}</small>
    {job && <div className="style-catalog-progress" role="status"><strong>{job.status}{job.current_file ? ` · ${job.current_file}` : ""}</strong><progress aria-label={text("カタログ取得進捗", "Catalog download progress")} max={job.total_bytes || undefined} value={job.total_bytes ? job.received_bytes : undefined} /><span>{megabytes(job.received_bytes)}{job.total_bytes ? ` / ${megabytes(job.total_bytes)}` : ""}</span>{catalogLoaded === job.import_id && <span>{text("取得完了。カタログを読み込みました。", "Download complete. Catalog loaded.")}</span>}{typeof job.summary?.artist_count === "number" && <span>{typeof job.summary.source_artist_count === "number" ? `${job.summary.source_artist_count.toLocaleString()} → ` : ""}{job.summary.artist_count.toLocaleString()} {text("作家", "artists")} · {String(job.summary.region_count ?? "")} {text("領域", "regions")}</span>}{unsafeExcluded > 0 && <small>{text(`安全なタグ構文に合わない${unsafeExcluded.toLocaleString()}件を除外しました。`, `${unsafeExcluded.toLocaleString()} entries excluded for unsafe tag syntax.`)}</small>}{Array.isArray(job.summary?.source_region_count_mismatches) && job.summary.source_region_count_mismatches.length > 0 && <small>{text("領域の人数は実際の割当から再集計しています。", "Region counts are recomputed from the actual assignments.")}</small>}{jobError && <span>{jobError}</span>}<div className="style-tuning-actions">{running && <Button disabled={busy || job.cancel_requested || job.status === "cancelling"} onClick={() => void execute(async () => acceptJob(await apiClient.cancelAtlasImport(job.import_id)))}>{job.cancel_requested ? text("キャンセル処理中", "Cancelling…") : text("取得をキャンセル", "Cancel import")}</Button>}{readFailed && <Button disabled={busy} onClick={() => void execute(async () => acceptJob(await apiClient.getAtlasImport(job.import_id)))}>{text("取得状態を再読込", "Refresh import status")}</Button>}</div></div>}
    {job && job.files.length > 0 && <details className="style-tuning-details"><summary>{text("取得元・検証情報", "Sources and verification")}</summary><ul>{job.files.map(file => <li key={file.name}>{/^https:\/\//.test(file.url) ? <a href={file.url} target="_blank" rel="noreferrer">{file.name}</a> : file.name} · {file.status}{file.sha256 && <small className="style-catalog-hash">SHA-256: {file.sha256}</small>}</li>)}</ul></details>}
    {error && <Notice tone="warning" role="alert">{error}</Notice>}{notice && <Notice tone="info" role="status">{notice}</Notice>}
  </section>;
}

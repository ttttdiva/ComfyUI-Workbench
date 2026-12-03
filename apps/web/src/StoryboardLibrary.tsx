import { useEffect, useState } from "react";
import { GalleryMediaCard, type GalleryMediaItem, type ProtectedMediaLoader } from "./Gallery";
import type { SequenceApiClient, SequenceSnapshot } from "./api/sequenceTypes";

const object = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
const array = (value: unknown): unknown[] => Array.isArray(value) ? value : [];

interface Props {
  client: SequenceApiClient;
  outputs: GalleryMediaItem[];
  galleryStatus?: "ready" | "loading" | "error";
  hiddenOutputVersionIds?: ReadonlySet<string>;
  loadAssetMedia?: ProtectedMediaLoader;
  onOpenStoryboard?: (id: string) => void;
}

/** Sequenceと既存Gallery projectionをOutputVersion IDで結ぶ。画像の複製はしない。 */
const clientIds = new WeakMap<SequenceApiClient, number>();
let nextClientId = 0;
export function StoryboardLibrary(props: Props) {
  if (!clientIds.has(props.client)) clientIds.set(props.client, ++nextClientId);
  return <ScopedStoryboardLibrary key={clientIds.get(props.client)} {...props} />;
}
function ScopedStoryboardLibrary({ client, outputs, galleryStatus = "ready", hiddenOutputVersionIds, loadAssetMedia, onOpenStoryboard }: Props) {
  const [open, setOpen] = useState(false);
  const [rows, setRows] = useState<SequenceSnapshot[]>([]);
  const [selected, setSelected] = useState<SequenceSnapshot>();
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedId, setSelectedId] = useState("");
  useEffect(() => {
    let active = true;
    setRows([]); setSelected(undefined); setSelectedId(""); setError("");
    if (open) {
      setLoading(true);
      void client.listSequences().then((value) => { if (active) setRows(value); }).catch((e: unknown) => { if (active) setError(e instanceof Error ? e.message : "物語一覧を取得できませんでした。"); }).finally(() => { if (active) setLoading(false); });
    }
    return () => { active = false; };
  }, [client, open]);
  useEffect(() => {
    let active = true;
    setSelected(undefined);
    if (open && selectedId) {
      setLoading(true); setError("");
      void client.getSequence(selectedId).then((value) => { if (active && value.id === selectedId) setSelected(value); }).catch((e: unknown) => { if (active) setError(e instanceof Error ? e.message : "物語を取得できませんでした。"); }).finally(() => { if (active) setLoading(false); });
    }
    return () => { active = false; };
  }, [client, open, selectedId]);
  const automation = object(selected?.provenance?.storyboard_automation);
  const planner = object(selected?.provenance?.storyboard_planner);
  const storyText = typeof planner.story_text === "string" ? planner.story_text : "";
  const scenes = array(automation.scenes).map(object);
  // SequenceのRun出力とautomation receiptは選択中の作品に属する参照。
  // Galleryの先頭ページにない場合も、同じ認証付きAsset経路を使う。
  const media = (id: unknown, assetId?: unknown): GalleryMediaItem | undefined => {
    if (typeof id !== "string" || hiddenOutputVersionIds?.has(id)) return undefined;
    const existing = outputs.find((item) => item.outputVersionId === id);
    if (existing) return existing;
    if (typeof assetId !== "string" || !/^ast_[A-Za-z0-9_-]+$/.test(assetId)) return undefined;
    return { id, outputVersionId: id, assetId, title: "画像", mediaType: "picture", contentUrl: `/api/v1/assets/${assetId}/content` };
  };
  return <details className="storyboard-library" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary>ストーリー</summary>
    {error && <p role="alert">{error}</p>}
    {loading && <p role="status">物語を読み込み中…</p>}
    {open && <label className="storyboard-library-picker">物語を選択 <select className="studio-select" aria-label="ライブラリの物語" value={selectedId} onChange={(event) => { setSelected(undefined); setSelectedId(event.target.value); }}><option value="">選択してください</option>{rows.map((row) => <option key={row.id} value={row.id}>{row.title || row.id}</option>)}</select></label>}
    {selected && <article className="storyboard-library-story" aria-label="ストーリー">
      <h3>{selected.title}</h3>{automation.stage === "failed" && <p role="alert">処理に失敗しました。</p>}<h4>概要</h4><p>{selected.summary || "概要はまだ保存されていません。"}</p><h4>物語本文</h4><p>{storyText || "物語本文はまだ保存されていません。"}</p>
      {onOpenStoryboard && <button type="button" className="secondary-button" onClick={() => onOpenStoryboard(selected.id)}>Storyboardを開く</button>}
      {selected.items.map((item) => {
        const row = scenes.find((value) => value.item_id === item.itemId);
        const attempts = array(row?.attempts).map(object);
        const latest = item.runs[item.runs.length - 1];
        // 採用IDは正規化済み item.adoptedOutputVersionId を優先し、旧 overrides.adopted_output_version_id も読む。
        const adoptedId = typeof item.adoptedOutputVersionId === "string" && item.adoptedOutputVersionId
          ? item.adoptedOutputVersionId
          : typeof item.overrides.adopted_output_version_id === "string" ? item.overrides.adopted_output_version_id : undefined;
        const adoptedRun = adoptedId ? item.runs.find((run) => run.outputs?.some((output) => output.outputVersionId === adoptedId)) : undefined;
        const adoptedMissing = Boolean(adoptedId && !adoptedRun);
        const latestStatus = latest?.status.toLowerCase() ?? "";
        const latestPending = Boolean(latest) && ["queued", "running", "recovering", "submitted", "output_pending"].includes(latestStatus);
        const latestFailed = Boolean(latest) && ["failed", "error", "cancelled", "quarantined"].includes(latestStatus);
        // 採用版がある場合は新Runの状態に関わらず採用Runを表示する。採用IDがない場合のみ最新Runを表示する。
        const selectedRun = adoptedId ? adoptedRun : latest;
        // 採用版とは別の新Runが処理中・失敗の場合は、その状態を別注記として併記する。
        const newRun = adoptedId && latest && (adoptedRun ? latest.runId !== adoptedRun.runId : true) && (latestPending || latestFailed) ? latest : undefined;
        const missingMessage = galleryStatus === "loading" ? "画像一覧を取得中です。" : galleryStatus === "error" ? "画像一覧を取得できませんでした。" : "画像は一覧にまだありません。";
        return <section key={item.itemId} aria-label={`Scene ${item.ordinal}`}><h4>Scene {item.ordinal}: {item.title}</h4><p>{item.description}</p>{item.dialogue && <p>{item.dialogue}</p>}
          {!selectedRun && !adoptedMissing && <p>画像はまだ生成されていません。</p>}
          {adoptedMissing && <p>採用した版が見つかりません。</p>}
          {adoptedRun && <p>採用版を表示しています。</p>}
          {newRun && latestPending && <p>新しい生成は処理中です（Run {newRun.runId}: {newRun.status}）。</p>}
          {newRun && latestFailed && <p>新しい生成に失敗しました（Run {newRun.runId}: {newRun.status}）。</p>}
          {selectedRun && !(selectedRun.outputs?.length) && <p>最新Run: {selectedRun.status} · {(["failed", "error", "cancelled", "quarantined"].includes(selectedRun.status.toLowerCase()) ? "生成に失敗しました。" : "画像を処理中です。")}</p>}
          {selectedRun && (selectedRun.outputs ?? []).filter((output) => !adoptedId || output.outputVersionId === adoptedId).map((output) => {
            const run = selectedRun;
            const original = media(output.outputVersionId, output.assetId);
            const attempt = attempts.find((value) => value.run_id === run.runId);
            const receipt = object(object(attempt?.postprocess).receipt);
            const finalId = object(receipt.final).output_version_id;
            const derived = finalId !== output.outputVersionId ? media(finalId, object(receipt.final).asset_id) : undefined;
            const related = outputs.filter((candidate) => candidate.parentOutputVersionId === output.outputVersionId
              && candidate.outputVersionId !== finalId && (!candidate.outputVersionId || !hiddenOutputVersionIds?.has(candidate.outputVersionId)));
            return <div key={output.outputVersionId}><p>原画 · Run {run.runId}</p>{original ? <GalleryMediaCard item={original} loadAssetMedia={loadAssetMedia} /> : <p>原画: {missingMessage}</p>}
              {typeof finalId === "string" && finalId !== output.outputVersionId && <><p>加工版 · 原画 {output.outputVersionId} に関連付け</p>{derived ? <GalleryMediaCard item={derived} loadAssetMedia={loadAssetMedia} /> : <p>加工版: {missingMessage}</p>}</>}
              {related.map((candidate) => <div key={candidate.id}><p>加工版 · 原画 {output.outputVersionId} に関連付け</p><GalleryMediaCard item={candidate} loadAssetMedia={loadAssetMedia} /></div>)}
              <details><summary>生成の詳細</summary><p>元のScene意図: {item.description}</p><p>送信prompt: {run.canonicalPrompt ?? (typeof attempt?.canonical_prompt === "string" ? attempt.canonical_prompt : typeof attempt?.prompt === "string" ? attempt.prompt : typeof run.request?.prompt === "string" ? run.request.prompt : "未記録")}</p><p>実seed: {typeof attempt?.actual_seed === "number" ? attempt.actual_seed : typeof run.request?.seed === "number" ? run.request.seed : "未記録"}</p>{Boolean(run.canonicalGenerationSettings ?? attempt?.generation_settings) && <p>実効設定: {JSON.stringify(run.canonicalGenerationSettings ?? attempt?.generation_settings)}</p>}{Boolean(attempt?.prompt_component_bindings) && <p>素材binding: {JSON.stringify(attempt?.prompt_component_bindings)}</p>}</details>
            </div>;
          })}
        </section>;
      })}
    </article>}
  </details>;
}

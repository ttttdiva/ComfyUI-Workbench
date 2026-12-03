import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CreationArtifact, CreationArtifactsApiClient } from "./api/creationArtifactsClient";
import { buildPrevisH3ProductionHandoff, type PrevisH3ProductionHandoff } from "./api/previsH3ProductionHandoff";
import type { GenerationReferencePin } from "./api/assistantEditingTypes";
import type { LibraryAsset } from "./api/coreTypes";
import type { VideoApiClient } from "./api/videoTypes";
import { PrevisVideoApiError } from "./api/previsVideoClient";
import type { PrevisAgent, PrevisAgentTimingCue, PrevisAgentWorkOrder, PrevisAssetPin, PrevisCapabilities, PrevisCostQuote, PrevisDraft, PrevisSession, PrevisStage, PrevisStageKind, PrevisVideoApiClient } from "./api/previsVideoTypes";
import { CreateDock, useMobileCreate } from "./CreateDock";
import { useProtectedMedia, type ProtectedMediaLoader } from "./Gallery";
import { ProtectedVideo } from "./VideoWorkspace";
import { Badge, Button, Checkbox, Dialog, Field, Input, Notice, NumberInput, SegmentedControl, SelectMenu, Textarea } from "./StudioPrimitives";
import "./PrevisVideoWorkspace.css";

export interface PrevisVideoWorkspaceProps {
  apiClient: PrevisVideoApiClient;
  videoApiClient?: Pick<VideoApiClient, "uploadAsset" | "uploadMedia">;
  creationArtifactsApiClient?: Pick<CreationArtifactsApiClient, "create">;
  assets?: LibraryAsset[];
  loadAssetMedia?: ProtectedMediaLoader;
  onAssetChange?: (asset: LibraryAsset) => void;
  onRunStarted?: (runId: string) => void;
  onOpenLibrary?: () => void;
  onOpenGallery?: () => void;
  onCreationArtifactCreated?: (artifact: CreationArtifact) => void;
  onH3ProductionHandoff?: (handoff: PrevisH3ProductionHandoff) => void;
  /** 選択のURL復元は親shellが所有し、browser storageを正本にしない。 */
  sessionId?: string;
  onSessionChange?: (sessionId: string) => void;
}

const EMPTY_ASSETS: LibraryAsset[] = [];
const activeStatuses = new Set(["waiting_depth", "queued", "claimed", "running", "output_pending"]);
const stageLabels = { previs: "プレビズ", depth: "Depth", final: "完成候補" };
const statusLabels: Record<PrevisStage["status"], string> = { waiting_depth: "Depthを準備中", awaiting_approval: "送信・費用の確認待ち", queued: "待機中", claimed: "準備中", running: "処理中", output_pending: "結果を保存中", succeeded: "完了", failed: "失敗", cancelled: "取消済み", quarantined: "要確認" };

export function initialPrevisDraft(): PrevisDraft {
  return { title: "プレビズからアニメ化", direction_prompt: "", finish_prompt: "", source: null, character: null, previs_settings: { duration: 5, resolution: "480P", aspect_ratio: "16:9", seed: null, prompt_expansion_mode: "disabled", faceless_preset: false }, depth_settings: {}, final_settings: { duration: 5, resolution: "720p", aspect_ratio: "16:9", seed: null, audio_policy: "mute" } };
}

function draftOf(session: PrevisSession): PrevisDraft {
  return { title: session.title, direction_prompt: session.direction_prompt, finish_prompt: session.finish_prompt, source: session.source, character: session.character, previs_settings: session.previs_settings, depth_settings: session.depth_settings, final_settings: session.final_settings };
}

function keyFor(action: string) {
  return `previs-${action}-${globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(36).slice(2)}`}`;
}

export function buildPrevisMotionReferenceArtifactInput(current: PrevisSession, stage: PrevisStage) {
  const output = stage.output;
  const metadata = stage.result_metadata;
  const provenance = metadata?.agent_provenance;
  if (
    current.selected_previs_stage_id !== stage.stage_id
    || stage.status !== "succeeded"
    || stage.origin !== "agent_import"
    || !output?.asset_id
    || !/^[a-f0-9]{64}$/i.test(output.checksum ?? "")
    || !provenance
    || current.source?.source_id !== output.source_id
    || current.source?.checksum !== output.checksum
    || !Number.isSafeInteger(provenance.source_revision)
    || provenance.source_revision <= 0
    || !Number.isSafeInteger(provenance.candidate_revision)
    || provenance.candidate_revision <= 0
    || !/^[a-f0-9]{64}$/i.test(provenance.work_order_digest)
    || !Number.isSafeInteger(metadata.duration_ms)
    || (metadata.duration_ms ?? 0) <= 0
    || !Number.isFinite(metadata.fps)
    || (metadata.fps ?? 0) <= 0
    || !metadata.camera_timing?.length
    || !metadata.action_timing?.length
  ) throw new PrevisVideoApiError(409, "candidate_not_ready");

  const camera = metadata.camera_timing.map((cue) => `${cue.start_ms}–${cue.end_ms} ms: ${cue.description}`).join("\n");
  const action = metadata.action_timing.map((cue) => `${cue.start_ms}–${cue.end_ms} ms: ${cue.description}`).join("\n");
  const direction = typeof stage.request_snapshot.direction_prompt === "string"
    ? stage.request_snapshot.direction_prompt.trim()
    : "";
  const prompt = [
    direction,
    "Use the pinned reference video to guide the generated motion and camera movement.",
    `Camera timing guidance:\n${camera}`,
    `Action timing guidance:\n${action}`,
  ].filter(Boolean).join("\n\n");
  const reference: GenerationReferencePin = {
    source_type: "asset",
    reference_id: output.asset_id,
    checksum: output.checksum,
    role: "reference_video",
  };
  return {
    media: "video" as const,
    label: `${current.title} · motion reference`,
    prompt,
    references: [reference],
    settings: {
      previs_motion_handoff: {
        version: 1,
        source_session_id: current.session_id,
        source_stage_id: stage.stage_id,
        source_video_asset_id: output.asset_id,
        source_video_checksum: output.checksum,
        source_revision: provenance.source_revision,
        candidate_revision: provenance.candidate_revision,
        agent_provenance: provenance,
        duration_ms: metadata.duration_ms,
        duration_basis: metadata.duration_basis,
        fps: metadata.fps,
        fps_basis: metadata.fps_basis,
        camera_timing: metadata.camera_timing,
        action_timing: metadata.action_timing,
        timing_consumption: "informational_until_profile_contract",
      },
    },
    idempotencyKey: `previs-motion-reference:${stage.stage_id}:${output.checksum}`,
  };
}

export function canonicalPrevisRoute(pin: PrevisAssetPin | null | undefined): string | undefined {
  const id = pin?.asset_id ?? (pin?.source_type === "asset" ? pin.source_id : undefined);
  return id && /^ast_[A-Za-z0-9_-]+$/.test(id) && /^[a-f0-9]{64}$/i.test(pin?.checksum ?? "") ? `/api/v1/assets/${id}/content` : undefined;
}

function assetPin(asset: LibraryAsset): PrevisAssetPin {
  return { source_type: "asset", source_id: asset.assetId, asset_id: asset.assetId, checksum: asset.checksum, mime_type: asset.mimeType, width: asset.width, height: asset.height, duration_ms: asset.durationMs };
}

const agentOptions = [
  { value: "codex", label: "Codex" },
  { value: "claude_code", label: "Claude Code" },
  { value: "grok_bot", label: "Grok Bot" },
] as const;

export function parseAgentTiming(value: string, durationMs: number): PrevisAgentTimingCue[] {
  const lines = value.split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  return lines.map(line => {
    const match = /^(\d+(?:\.\d+)?)\s*(?:-|–|—)\s*(\d+(?:\.\d+)?)\s*[:：]\s*(.+)$/.exec(line);
    if (!match) throw new PrevisVideoApiError(422, "agent_timing_invalid");
    const start_ms = Math.round(Number(match[1]) * 1000);
    const end_ms = Math.round(Number(match[2]) * 1000);
    const description = match[3].trim();
    if (!Number.isSafeInteger(start_ms) || !Number.isSafeInteger(end_ms) || start_ms < 0 || end_ms <= start_ms || end_ms > durationMs || !description || description.length > 2000) throw new PrevisVideoApiError(422, "agent_timing_invalid");
    return { start_ms, end_ms, description };
  });
}

function waitForMedia(video: HTMLVideoElement, event: "loadedmetadata" | "loadeddata" | "seeked", trigger: () => void): Promise<void> {
  return new Promise((resolve, reject) => {
    const cleanup = () => { window.clearTimeout(timer); video.removeEventListener(event, ready); video.removeEventListener("error", failed); };
    const ready = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new PrevisVideoApiError(422, "unsupported_input")); };
    const timer = window.setTimeout(() => { cleanup(); reject(new PrevisVideoApiError(422, "unsupported_input")); }, 30_000);
    video.addEventListener(event, ready, { once: true }); video.addEventListener("error", failed, { once: true }); trigger();
  });
}

async function videoDurationMs(file: Blob): Promise<number> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.preload = "metadata";
  try {
    await waitForMedia(video, "loadedmetadata", () => { video.src = url; video.load(); });
    const duration = Math.round(video.duration * 1000);
    if (!Number.isSafeInteger(duration) || duration < 1 || duration > 120_000) throw new PrevisVideoApiError(422, "unsupported_input");
    return duration;
  } finally {
    video.removeAttribute("src"); video.load(); URL.revokeObjectURL(url);
  }
}

async function captureFirstFrame(blob: Blob, isCurrent: () => boolean) {
  const url = URL.createObjectURL(blob);
  const video = document.createElement("video");
  video.preload = "auto"; video.muted = true; video.playsInline = true;
  try {
    await waitForMedia(video, "loadeddata", () => { video.src = url; video.load(); });
    if (!isCurrent()) throw new PrevisVideoApiError(409, "revision_conflict");
    if (video.currentTime !== 0) {
      await waitForMedia(video, "seeked", () => { video.currentTime = 0; });
    }
    if (!isCurrent() || video.readyState < 2 || video.seeking || !Number.isInteger(video.videoWidth) || !Number.isInteger(video.videoHeight) || video.videoWidth < 1 || video.videoHeight < 1 || video.videoWidth > 16384 || video.videoHeight > 16384) throw new PrevisVideoApiError(422, "unsupported_input");
    video.pause();
    const width = video.videoWidth; const height = video.videoHeight;
    const canvas = document.createElement("canvas"); canvas.width = width; canvas.height = height;
    const context = canvas.getContext("2d");
    if (!context) throw new PrevisVideoApiError(422, "unsupported_input");
    context.drawImage(video, 0, 0, width, height);
    const frame = await new Promise<Blob>((resolve, reject) => canvas.toBlob(value => value ? resolve(value) : reject(new PrevisVideoApiError(422, "unsupported_input")), "image/png"));
    if (!isCurrent()) throw new PrevisVideoApiError(409, "revision_conflict");
    return { timestampMs: 0, width, height, file: new File([frame], "previs-first-frame.png", { type: "image/png" }) };
  } finally {
    video.removeAttribute("src"); video.load(); URL.revokeObjectURL(url);
  }
}

export function isUncertainPrevisSubmission(stage: PrevisStage): boolean {
  return stage.provider_generation_state === "submit_uncertain" || stage.provider_generation_state === "unknown_submission";
}

export function depthMatchesDraft(stage: PrevisStage, draft: PrevisDraft): boolean {
  const source = stage.request_snapshot.source;
  const settings = stage.request_snapshot.depth_settings ?? {};
  return stage.stage === "depth" && stage.status === "succeeded" && Boolean(draft.source)
    && source?.source_type === draft.source?.source_type && source?.source_id === draft.source?.source_id && source?.checksum === draft.source?.checksum
    && Number(settings.input_size ?? 518) === Number(draft.depth_settings.input_size ?? 518)
    && (settings.invert === true) === (draft.depth_settings.invert === true)
    && (settings.fp32 === true) === (draft.depth_settings.fp32 === true)
    && (settings.reference_fit ?? "seedance_reference") === (draft.depth_settings.reference_fit ?? "seedance_reference");
}

export function canApprovePrevisStage(stage: PrevisStage, maxCostMicros: number, now = Date.now()): boolean {
  const quote = stage.quote;
  return stage.status === "awaiting_approval" && !stage.needs_egress_approval && !isUncertainPrevisSubmission(stage)
    && /^[a-f0-9]{64}$/i.test(stage.request_digest) && Boolean(quote?.quote_id && quote.currency)
    && typeof quote?.estimated_cost_micros === "number" && Number.isSafeInteger(quote.estimated_cost_micros) && quote.estimated_cost_micros >= 0
    && typeof quote.maximum_cost_micros === "number" && Number.isSafeInteger(quote.maximum_cost_micros) && quote.maximum_cost_micros >= quote.estimated_cost_micros
    && Number.isSafeInteger(maxCostMicros) && maxCostMicros > 0 && maxCostMicros >= quote.maximum_cost_micros
    && Number.isFinite(Date.parse(quote.expires_at)) && Date.parse(quote.expires_at) > now;
}

function costText(amount: number | null | undefined, currency: string | undefined): string {
  if (amount === null || amount === undefined || !Number.isFinite(amount)) return "取得できません";
  try { return new Intl.NumberFormat("ja-JP", { style: "currency", currency: currency || "USD", maximumFractionDigits: 6 }).format(amount / 1_000_000); }
  catch { return `${amount / 1_000_000} ${currency ?? ""}`; }
}

function reasonText(code?: string | null): string {
  const messages: Record<string, string> = {
    unauthorized: "認証が切れています。再度サインインしてください。", forbidden: "この操作を行う権限がありません。", conflict: "保存済みの状態が変わりました。再読込して内容を確認してください。", revision_conflict: "保存済みの状態が変わりました。再読込して内容を確認してください。",
    source_short: "元動画の尺が短すぎます。対応する元動画を選んでください。", reference_too_long: "参照動画の尺が上限を超えています。対応する区間を選んでください。", vfr_unsupported: "可変フレームレートの変換が必要です。元動画を変更せず対応する派生素材を用意してください。",
    credentials_missing: "Providerの認証情報が未設定です。ルート.envを設定して再起動してください。", credential_missing: "Providerの認証情報が未設定です。ルート.envを設定して再起動してください。", provider_unavailable: "Providerを利用できません。設定と利用権限を確認してください。",
    depth_unavailable: "ローカルDepth処理を利用できません。runnerとSmallモデルの配置を確認してください。", weights_missing: "Video Depth Anything Smallの重みが未配置です。", runner_missing: "Depth runnerが未配置です。",
    budget_exceeded: "費用の上限が見積額を下回っています。", quote_expired: "見積りの有効期限が切れました。内容を確認して新しい候補を準備してください。", approval_required: "この工程の外部送信と費用の承認が必要です。", unsupported_input: "この入力は選択した経路で利用できません。", submit_uncertain: "外部で受付済みの可能性があります。確認できるまで新しい生成を再送しません。",
    credential_unavailable: "Providerの認証情報が未設定です。ルート.envを設定して再起動してください。", runtime_unconfigured: "この工程の実行環境が未設定です。", service_unavailable: "制作APIを利用できません。APIの起動状態を確認してください。", budget_insufficient: "今回の予算が見積上限を下回っています。", cost_unknown: "費用を取得できませんでした。料金不明のまま生成を開始しません。", estimate_unavailable: "見積りを取得できませんでした。同じ候補から再取得できます。", approval_stale: "確認対象の素材・設定が変わりました。最新の候補で送信内容を確認してください。", quote_changed: "見積りが更新されました。新しい金額を確認してください。", request_invalid: "入力値が対応範囲に収まっていません。秒数、解像度、seed、Depth設定を確認してください。",
    source_required: "元動画を選択してください。", character_required: "キャラクター参照画像を選択してください。", finish_prompt_required: "仕上げ指示を入力してください。", direction_required: "演出指示を入力してください。", source_checksum_changed: "素材のchecksumが一致しません。保存済み素材を選び直してください。", source_not_found: "保存済み素材が見つかりません。", source_not_ready: "素材の準備が終わっていません。", source_media_invalid: "この素材は必要な画像・動画の形式と一致しません。", depth_dependency_failed: "Depth作成に失敗しました。原因を確認してDepthから再開してください。",
    agent_timing_invalid: "タイミングは「開始秒-終了秒: 内容」を1行ずつ入力してください。", agent_timing_out_of_range: "タイミングが動画の実測尺を超えています。", agent_timing_unsafe: "タイミングに保存できないpathまたは値が含まれています。", agent_work_order_stale: "作業指示を書き出した後に制作内容が変わりました。新しい作業指示を書き出してください。", agent_work_order_unsafe: "作業指示に書き出せないpathまたは値が含まれています。", agent_source_revision_stale: "作業指示のsource revisionが古くなりました。", agent_duration_mismatch: "アップロード動画の実測尺が申告値と一致しません。", agent_duration_unverified: "アップロード動画の実測尺metadataが不正です。", agent_uploaded_asset_required: "agent候補には実際にアップロードした動画Assetが必要です。", agent_revision_parent_invalid: "修正元のagent候補が変わったか利用できません。", candidate_not_ready: "成功済みの候補だけを採用できます。",
    result_download_failed: "外部生成は完了しましたが、動画の取得に失敗しました。結果取得から再開できます。", result_ingest_failed: "動画の保存に失敗しました。結果取得から再開できます。", output_download_failed: "外部生成結果を取得できませんでした。工程詳細を確認してください。",
    dependencies_missing: "Depth runnerの依存環境が不足しています。", python_missing: "Depth runner用Pythonが未配置です。", python_unavailable: "Depth runner用Pythonを利用できません。", source_missing: "Video Depth Anythingの実装が未配置です。", cuda_unavailable: "Depth処理用GPUを利用できません。", gpu_busy: "GPUを別の処理が使用中です。他の処理を停止せず、空くのを待ってください。", resource_busy: "必要な計算資源が使用中です。", vfr_requires_conversion: "可変フレームレートの入力には変換済みの派生動画が必要です。", conversion_required: "入力の時間情報・ピクセル形式に対応する派生動画が必要です。", invalid_settings: "Depth設定が対応範囲に収まっていません。", reference_fit_unavailable: "この寸法を本生成用の参照サイズに変換できません。",
  };
  return messages[code ?? ""] ?? messages[(code ?? "").replace(/^previs_/, "")] ?? "操作を完了できません。保存状態と工程の詳細を確認してください。";
}

function errorText(error: unknown): string {
  if (error instanceof PrevisVideoApiError) return error.code === "request_error" && error.status === 409 ? reasonText("conflict") : reasonText(error.code);
  return "通信を確認できませんでした。保存状態を再読込してください。受付済みの可能性があるため自動再送しません。";
}

function CharacterPreview({ pin, loader }: { pin: PrevisAssetPin | null; loader?: ProtectedMediaLoader }) {
  const media = useProtectedMedia(canonicalPrevisRoute(pin), loader);
  if (!pin) return null;
  return <div className="previs-character-preview">{media.url ? <img src={media.url} alt="キャラクター参照画像" /> : <span>{media.loading ? "画像を読込中…" : "画像プレビューを取得できません"}</span>}{media.error && <Button onClick={media.retry}>画像を再読込</Button>}</div>;
}

function StageFacts({ stage }: { stage: PrevisStage }) {
  const quote = stage.quote;
  const agent = stage.result_metadata?.agent_provenance;
  return <details className="previs-details"><summary>工程の詳細</summary><dl>
    <dt>Run</dt><dd>{stage.run_id ?? "未投入"}</dd>
    <dt>入力の固定値</dt><dd>{stage.request_digest || "Depth完成後に確定"}</dd>
    <dt>依存するDepth</dt><dd>{stage.depth_stage_id ?? "なし"}</dd>
    <dt>外部request</dt><dd>{stage.provider_generation_id ?? "未取得"}</dd>
    <dt>外部状態</dt><dd>{stage.provider_generation_state ?? "未送信"}</dd>
    {agent && <><dt>作成agent</dt><dd>{agent.agent_label} · revision {agent.candidate_revision}</dd><dt>取込方法</dt><dd>ユーザーが動画Assetをアップロード（Workbenchからagent接続・実行なし）</dd><dt>source revision</dt><dd>{agent.source_revision}</dd><dt>動画facts</dt><dd>{stage.result_metadata?.duration_ms} ms（{stage.result_metadata?.duration_basis === "asset_metadata" ? "Asset metadata" : "browser media metadata"}） · {stage.result_metadata?.fps} fps（agent申告）</dd></>}
    {stage.error_code && <><dt>理由</dt><dd>{stage.error_code}</dd></>}
    {quote && <><dt>見積り</dt><dd>{costText(quote.estimated_cost_micros, quote.currency)}</dd><dt>確定額</dt><dd>{costText(stage.result_metadata?.actual_cost_micros ?? quote.actual_cost_micros, stage.result_metadata?.currency ?? quote.currency)}</dd><dt>料金の根拠</dt><dd>{quote.source}</dd></>}
  </dl><p className="previs-exact-prompt">{stage.request_snapshot.actual_prompt ?? stage.request_snapshot.direction_prompt ?? stage.request_snapshot.finish_prompt}</p>{stage.result_metadata?.expanded_prompt && <><strong>Providerが拡張した指示</strong><p className="previs-exact-prompt">{stage.result_metadata.expanded_prompt}</p></>}{agent && <><strong>カメラタイミング</strong><pre>{JSON.stringify(stage.result_metadata?.camera_timing ?? [], null, 2)}</pre><strong>アクションタイミング</strong><pre>{JSON.stringify(stage.result_metadata?.action_timing ?? [], null, 2)}</pre></>}<pre>{JSON.stringify(stage.stage === "depth" ? stage.request_snapshot.depth_settings : stage.stage === "previs" ? stage.request_snapshot.previs_settings : stage.request_snapshot.final_settings, null, 2)}</pre></details>;
}

function ApprovalDialog({ stage, capabilities, busy, onClose, onApprove, onEgress, labelForPin }: { stage?: PrevisStage; capabilities?: PrevisCapabilities; busy: boolean; onClose: () => void; onApprove: (stage: PrevisStage, budgetMicros: number) => void; onEgress: (stage: PrevisStage) => void; labelForPin: (pin: PrevisAssetPin) => string }) {
  const [egress, setEgress] = useState(false);
  const [billing, setBilling] = useState(false);
  const [budget, setBudget] = useState("");
  const [now, setNow] = useState(Date.now());
  const stageId = stage?.stage_id;
  useEffect(() => {
    setEgress(false); setBilling(false);
    setBudget(stage?.quote?.maximum_cost_micros === null || stage?.quote?.maximum_cost_micros === undefined ? "" : String(stage.quote.maximum_cost_micros / 1_000_000));
    setNow(Date.now());
  }, [stage?.stage_id, stage?.request_digest, stage?.quote?.quote_id, stage?.quote?.maximum_cost_micros]);
  useEffect(() => { if (!stageId) return; const timer = window.setInterval(() => setNow(Date.now()), 1000); return () => window.clearInterval(timer); }, [stageId]);
  const micros = budget.trim() ? Math.round(Number(budget) * 1_000_000) : Number.NaN;
  const quote: PrevisCostQuote | null | undefined = stage?.quote;
  const snapshot = stage?.request_snapshot;
  const needsEstimate = stage?.stage === "final" && (stage.needs_egress_approval || !quote || !Number.isFinite(Date.parse(quote.expires_at)) || Date.parse(quote.expires_at) <= now);
  return <Dialog open={Boolean(stage)} title={stage?.stage === "previs" ? "プレビズの送信・費用を確認" : "本生成の送信・費用を確認"} onClose={busy ? undefined : onClose} className="previs-approval">
    {stage && <>
      <p>{quote?.provider_id ?? capabilities?.[stage.stage].provider_id ?? (stage.stage === "previs" ? "fal" : "Comfy Router")} / {quote?.model_id ?? capabilities?.[stage.stage].model_id ?? (stage.stage === "previs" ? "minimax/h3-max-turbo/text-to-video" : "Seedance 2.0")}</p>
      <p>{stage.stage === "previs" ? "演出指示と生成設定をfalへ送信します。" : "Depth動画、キャラクター参照画像、仕上げ指示と生成設定をComfy（Comfy Router）へ送信します。"} 素材の一般公開への承認は含みません。</p>
      <dl className="previs-costs"><dt>今回の推定額</dt><dd>{costText(quote?.estimated_cost_micros, quote?.currency)}</dd><dt>今回の見積上限</dt><dd>{costText(quote?.maximum_cost_micros, quote?.currency)}</dd><dt>確定額</dt><dd>{costText(quote?.actual_cost_micros, quote?.currency)}</dd></dl>
      {stage.stage === "final" && <p className="form-hint">見積りには参照動画の料金を含みます。falのプレビズ料金とは別です。</p>}
      {!needsEstimate && <Field label={`今回の費用上限 (${quote?.currency ?? "通貨未確定"})`} htmlFor="previs-cost-limit"><NumberInput id="previs-cost-limit" min="0" step="0.000001" value={budget} disabled={busy} onChange={event => setBudget(event.target.value)} /></Field>}
      {needsEstimate ? <Notice>{stage.estimate_error_code ? "見積りを取得できませんでした。" : "見積り取得に参照素材の送信が必要です。"} まず外部送信だけを承認し、料金を確認してから本生成を承認してください。</Notice> : !canApprovePrevisStage(stage, micros, now) && <Notice tone="warning">有効な見積上限と、それ以上の予算が必要です。金額不明を0として扱いません。</Notice>}
      <div className="previs-approval-pins"><strong>この承認で固定する素材</strong>{([['元動画', snapshot?.source], ['Depth動画', snapshot?.depth], ['キャラクター参照', snapshot?.character]] as const).filter(([, pin]) => pin).map(([label, pin]) => <div key={label}><span>{label}: {labelForPin(pin!)}</span><small>SHA-256: {pin!.checksum}</small></div>)}{stage.stage === "previs" && <span>入力動画なし（テキストから生成）</span>}</div>
      <details className="previs-details"><summary>送信する指示・設定を確認</summary><p className="previs-exact-prompt">{snapshot?.actual_prompt ?? snapshot?.direction_prompt ?? snapshot?.finish_prompt}</p><pre>{JSON.stringify(stage.stage === "previs" ? snapshot?.previs_settings : snapshot?.final_settings, null, 2)}</pre><p>入力checksum: {stage.request_digest}</p><p>見積りの有効期限: {quote?.expires_at ? new Date(quote.expires_at).toLocaleString() : "未取得"}</p></details>
      <Checkbox label="この工程の素材・指示の外部送信を承認する" checked={egress} disabled={busy} onChange={event => setEgress(event.target.checked)} />
      {!needsEstimate && <Checkbox label="表示した予算内で、この候補を1回生成する費用を承認する" checked={billing} disabled={busy} onChange={event => setBilling(event.target.checked)} />}
      <div className="previs-actions"><Button onClick={onClose} disabled={busy}>閉じる</Button>{needsEstimate ? <Button variant="primary" loading={busy} disabled={!egress || !/^[a-f0-9]{64}$/i.test(stage.request_digest)} onClick={() => onEgress(stage)}>{stage.needs_egress_approval ? "素材送信に同意して見積り取得" : "同じ素材の見積りを再取得"}</Button> : <Button variant="primary" loading={busy} disabled={!egress || !billing || !canApprovePrevisStage(stage, micros, now)} onClick={() => onApprove(stage, micros)}>承認して生成</Button>}</div>
    </>}
  </Dialog>;
}

export function PrevisVideoWorkspace({ apiClient, videoApiClient, creationArtifactsApiClient, assets = EMPTY_ASSETS, loadAssetMedia, onAssetChange, onRunStarted, onOpenLibrary, onOpenGallery, onCreationArtifactCreated, onH3ProductionHandoff, sessionId, onSessionChange }: PrevisVideoWorkspaceProps) {
  const [capabilities, setCapabilities] = useState<PrevisCapabilities>();
  const [sessions, setSessions] = useState<PrevisSession[]>([]);
  const [session, setSession] = useState<PrevisSession>();
  const [draft, setDraft] = useState<PrevisDraft>(initialPrevisDraft);
  const [dirty, setDirty] = useState(false);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [saveBlocked, setSaveBlocked] = useState(false);
  const validationFailed = useRef(false);
  const [pollPaused, setPollPaused] = useState(false);
  const [pollEpoch, setPollEpoch] = useState(0);
  const [approvalStageId, setApprovalStageId] = useState<string>();
  const [pendingFinalId, setPendingFinalId] = useState<string>();
  const [previewTab, setPreviewTab] = useState<"source" | "depth" | "final">("source");
  const [previewStageId, setPreviewStageId] = useState<string>();
  const [mobileView, setMobileView] = useState<"create" | "preview" | "history">("create");
  const [uploaded, setUploaded] = useState<LibraryAsset[]>([]);
  const [agent, setAgent] = useState<PrevisAgent>("codex");
  const [agentParentStageId, setAgentParentStageId] = useState<string>();
  const [agentWorkOrder, setAgentWorkOrder] = useState<PrevisAgentWorkOrder>();
  const [agentFps, setAgentFps] = useState(24);
  const [cameraTiming, setCameraTiming] = useState("0.00-5.00: 固定または緩やかな追従");
  const [actionTiming, setActionTiming] = useState("0.00-5.00: 指示したアクションを行う");
  const [agentNotice, setAgentNotice] = useState("");
  const mobile = useMobileCreate();
  const sessionRef = useRef(session);
  const draftRef = useRef(draft);
  const dirtyRef = useRef(false);
  const draftVersion = useRef(0);
  const mutationLock = useRef(false);
  const mutationVersion = useRef(0);
  const scopeEpoch = useRef(0);
  const requestedSessionId = useRef(sessionId);
  requestedSessionId.current = sessionId;
  const notifiedRuns = useRef(new Set<string>());
  const callbacks = useRef({ onSessionChange, onRunStarted, onAssetChange, onCreationArtifactCreated });
  callbacks.current = { onSessionChange, onRunStarted, onAssetChange, onCreationArtifactCreated };
  const invalidateScope = useCallback(() => { ++scopeEpoch.current; }, []);

  const installSession = useCallback((next: PrevisSession, hydrate = false) => {
    if (!hydrate && sessionRef.current?.session_id === next.session_id && sessionRef.current.revision > next.revision) return;
    sessionRef.current = next;
    setSession(next);
    setSessions(items => [next, ...items.filter(item => item.session_id !== next.session_id)]);
    if (hydrate) {
      const value = draftOf(next); draftRef.current = value; setDraft(value);
      dirtyRef.current = false; setDirty(false); setSaveBlocked(false);
    }
  }, []);

  useEffect(() => {
    const epoch = ++scopeEpoch.current;
    const controller = new AbortController();
    setLoading(true); setError(""); setCapabilities(undefined); setSession(undefined); sessionRef.current = undefined;
    setSessions([]); setUploaded([]); setApprovalStageId(undefined); setPendingFinalId(undefined); setPreviewStageId(undefined); setAgentWorkOrder(undefined); setAgentParentStageId(undefined); setAgentNotice("");
    dirtyRef.current = false; setDirty(false); setSaveBlocked(false); mutationLock.current = false; setBusy(false);
    const initial = initialPrevisDraft(); draftRef.current = initial; setDraft(initial);
    void Promise.all([apiClient.getCapabilities(controller.signal), apiClient.listSessions(controller.signal)]).then(async ([caps, items]) => {
      if (epoch !== scopeEpoch.current) return;
      setCapabilities(caps); setSessions(items);
      const id = requestedSessionId.current || items[0]?.session_id;
      if (id) {
        const restored = await apiClient.getSession(id, controller.signal);
        if (epoch !== scopeEpoch.current) return;
        installSession(restored, true);
        callbacks.current.onSessionChange?.(restored.session_id);
      }
    }).catch(reason => { if (epoch === scopeEpoch.current && !controller.signal.aborted) setError(errorText(reason)); }).finally(() => { if (epoch === scopeEpoch.current) setLoading(false); });
    return () => { invalidateScope(); controller.abort(); };
    // 選択URLの更新は再初期化せず、下の専用effectで扱う。
  }, [apiClient, installSession, invalidateScope]);

  const selectSession = useCallback(async (id: string) => {
    if (mutationLock.current || dirtyRef.current) return;
    const epoch = ++scopeEpoch.current;
    setLoading(true); setError(""); setApprovalStageId(undefined); setPendingFinalId(undefined); setPreviewStageId(undefined); setPollPaused(false); setAgentParentStageId(undefined); setAgentWorkOrder(undefined); setAgentNotice("");
    try {
      const next = await apiClient.getSession(id);
      if (epoch !== scopeEpoch.current) return;
      installSession(next, true); setPreviewTab("source"); callbacks.current.onSessionChange?.(next.session_id);
    } catch (reason) { if (epoch === scopeEpoch.current) setError(errorText(reason)); }
    finally { if (epoch === scopeEpoch.current) setLoading(false); }
  }, [apiClient, installSession]);

  useEffect(() => { if (sessionId && !loading && !busy && !dirty && sessionRef.current?.session_id !== sessionId) void selectSession(sessionId); }, [sessionId, loading, busy, dirty, selectSession]);

  useEffect(() => {
    if (!agentWorkOrder) return;
    if (agentWorkOrder.session_id !== session?.session_id || agentWorkOrder.source_revision !== session?.revision || agentWorkOrder.agent !== agent || (agentWorkOrder.parent_stage_id ?? undefined) !== agentParentStageId) {
      setAgentWorkOrder(undefined); setAgentNotice("");
    }
  }, [agent, agentParentStageId, agentWorkOrder, session?.revision, session?.session_id]);

  const changeDraft = (patch: Partial<PrevisDraft>) => {
    const value = { ...draftRef.current, ...patch }; draftRef.current = value; setDraft(value);
    ++draftVersion.current; dirtyRef.current = true; setDirty(true); setApprovalStageId(undefined); setPendingFinalId(undefined); setAgentWorkOrder(undefined); setAgentNotice("");
    if (validationFailed.current) { validationFailed.current = false; setSaveBlocked(false); setError(""); }
  };

  const saveDraft = useCallback(async (): Promise<PrevisSession> => {
    let current = sessionRef.current;
    const epoch = scopeEpoch.current;
    const version = draftVersion.current;
    const savedDraft = draftRef.current;
    if (!current) {
      current = await apiClient.createSession({ title: savedDraft.title, idempotency_key: keyFor("session") });
      if (epoch !== scopeEpoch.current) throw new Error("selection_changed");
      installSession(current); callbacks.current.onSessionChange?.(current.session_id);
    }
    if (dirtyRef.current) {
      current = await apiClient.updateSession(current.session_id, { expected_revision: current.revision, ...savedDraft });
      if (epoch !== scopeEpoch.current) throw new Error("selection_changed");
      installSession(current);
      if (version === draftVersion.current) { dirtyRef.current = false; setDirty(false); const value = draftOf(current); draftRef.current = value; setDraft(value); }
    }
    setSaveBlocked(false);
    return current;
  }, [apiClient, installSession]);

  const perform = useCallback(async (operation: (isCurrent: () => boolean) => Promise<void>) => {
    if (mutationLock.current) return;
    mutationLock.current = true; ++mutationVersion.current; setBusy(true); setError("");
    const epoch = scopeEpoch.current;
    try { await operation(() => epoch === scopeEpoch.current); }
    catch (reason) { if (epoch === scopeEpoch.current) { setError(errorText(reason)); setSaveBlocked(true); validationFailed.current = reason instanceof PrevisVideoApiError && reason.status === 422; } }
    finally { if (epoch === scopeEpoch.current) { mutationLock.current = false; setBusy(false); } }
  }, []);

  useEffect(() => {
    if (!dirty || busy || loading || saveBlocked) return;
    const timer = window.setTimeout(() => { void perform(async () => { await saveDraft(); }); }, 800);
    return () => window.clearTimeout(timer);
  }, [draft, dirty, busy, loading, saveBlocked, perform, saveDraft]);

  const absorbStage = (stage: PrevisStage, notify = false) => {
    const current = sessionRef.current;
    if (!current || current.session_id !== stage.session_id) return;
    installSession({ ...current, stages: [...current.stages.filter(item => item.stage_id !== stage.stage_id), stage] });
    if (notify && activeStatuses.has(stage.status) && stage.run_id && !notifiedRuns.current.has(stage.run_id)) {
      notifiedRuns.current.add(stage.run_id); callbacks.current.onRunStarted?.(stage.run_id);
    }
  };

  const refresh = useCallback(async (hydrate = false) => {
    const current = sessionRef.current;
    if (!current) return;
    const epoch = scopeEpoch.current;
    const next = await apiClient.getSession(current.session_id);
    if (epoch === scopeEpoch.current && next.session_id === sessionRef.current?.session_id) installSession(next, hydrate);
  }, [apiClient, installSession]);

  const hasActive = Boolean(session?.stages.some(stage => activeStatuses.has(stage.status) && !isUncertainPrevisSubmission(stage)));
  useEffect(() => {
    if (!session?.session_id || !hasActive || loading || pollPaused) return;
    const id = session.session_id;
    const epoch = scopeEpoch.current;
    const controller = new AbortController();
    let timer: number | undefined;
    let failures = 0;
    const deadline = Date.now() + 15 * 60_000;
    const poll = async () => {
      if (controller.signal.aborted || epoch !== scopeEpoch.current) return;
      if (Date.now() >= deadline) { setPollPaused(true); return; }
      if (mutationLock.current) { timer = window.setTimeout(poll, 2000); return; }
      try {
        const version = mutationVersion.current;
        const next = await apiClient.getSession(id, controller.signal);
        if (controller.signal.aborted || epoch !== scopeEpoch.current || id !== sessionRef.current?.session_id) return;
        if (version === mutationVersion.current && !mutationLock.current) installSession(next);
        failures = 0;
      } catch {
        if (controller.signal.aborted || epoch !== scopeEpoch.current) return;
        if (++failures >= 3) { setPollPaused(true); return; }
      }
      timer = window.setTimeout(poll, failures ? 5000 * failures : 3000);
    };
    timer = window.setTimeout(poll, 2000);
    return () => { controller.abort(); if (timer !== undefined) window.clearTimeout(timer); };
  }, [apiClient, session?.session_id, hasActive, loading, pollPaused, pollEpoch, installSession]);

  useEffect(() => {
    if (!pendingFinalId || dirty || busy) return;
    const stage = session?.stages.find(item => item.stage_id === pendingFinalId);
    if (stage?.status === "awaiting_approval") { setApprovalStageId(stage.stage_id); setPendingFinalId(undefined); }
    else if (stage && ["failed", "cancelled", "quarantined"].includes(stage.status)) setPendingFinalId(undefined);
  }, [session, pendingFinalId, dirty, busy]);

  const prepare = (kind: PrevisStageKind) => void perform(async isCurrent => {
    const current = await saveDraft();
    const input = { expected_revision: current.revision, idempotency_key: keyFor(kind) };
    const stage = await (kind === "previs" ? apiClient.preparePrevis(current.session_id, input) : kind === "depth" ? apiClient.prepareDepth(current.session_id, input) : apiClient.prepareFinal(current.session_id, input));
    if (!isCurrent()) return;
    absorbStage(stage, kind === "depth");
    if (kind === "final" && stage.status === "waiting_depth") setPendingFinalId(stage.stage_id);
    if (stage.status === "awaiting_approval") setApprovalStageId(stage.stage_id);
    if (kind !== "previs") setPreviewTab(kind === "depth" ? "depth" : "source");
    setPollPaused(false); setPollEpoch(value => value + 1); setMobileView("preview");
    await refresh();
    if (kind === "final" && stage.depth_stage_id) {
      const dependency = sessionRef.current?.stages.find(item => item.stage_id === stage.depth_stage_id);
      const depthRun = dependency && activeStatuses.has(dependency.status) ? dependency.run_id : undefined;
      if (depthRun && !notifiedRuns.current.has(depthRun)) { notifiedRuns.current.add(depthRun); callbacks.current.onRunStarted?.(depthRun); }
    }
  });

  const approve = (stage: PrevisStage, maxCostMicros: number) => void perform(async isCurrent => {
    if (dirtyRef.current || sessionRef.current?.session_id !== stage.session_id || !canApprovePrevisStage(stage, maxCostMicros)) return;
    const current = sessionRef.current.stages.find(item => item.stage_id === stage.stage_id);
    if (!current || current.request_digest !== stage.request_digest || current.quote?.quote_id !== stage.quote?.quote_id || !canApprovePrevisStage(current, maxCostMicros)) return;
    const result = await apiClient.approveStage(stage.session_id, stage.stage_id, { idempotency_key: keyFor("approve"), expected_request_digest: stage.request_digest, quote_id: stage.quote!.quote_id, currency: stage.quote!.currency, max_cost_micros: maxCostMicros, external_egress_approved: true, billing_approved: true });
    if (!isCurrent()) return;
    absorbStage(result, true); setApprovalStageId(undefined); setPollPaused(false); setPollEpoch(value => value + 1);
    await refresh();
  });

  const approveEgress = (stage: PrevisStage) => void perform(async isCurrent => {
    if (dirtyRef.current || sessionRef.current?.session_id !== stage.session_id || stage.stage !== "final" || stage.status !== "awaiting_approval") return;
    const current = sessionRef.current.stages.find(item => item.stage_id === stage.stage_id);
    if (!current || current.request_digest !== stage.request_digest || current.status !== "awaiting_approval") return;
    const result = await apiClient.approveEgress(stage.session_id, stage.stage_id, { idempotency_key: keyFor("egress"), expected_request_digest: stage.request_digest, external_egress_approved: true });
    if (!isCurrent()) return;
    absorbStage(result); await refresh();
  });

  const adopt = (stage: PrevisStage) => void perform(async isCurrent => {
    const current = await saveDraft();
    const next = await apiClient.adoptStage(current.session_id, { expected_revision: current.revision, stage_id: stage.stage_id, idempotency_key: keyFor("adopt") });
    if (!isCurrent()) return;
    installSession(next, true); setApprovalStageId(undefined); setPendingFinalId(undefined); setPreviewStageId(undefined); setPreviewTab(stage.stage === "previs" ? "source" : "final");
  });

  const stageAction = (stage: PrevisStage, action: "cancel" | "resume") => void perform(async isCurrent => {
    if (stage.session_id !== sessionRef.current?.session_id) return;
    const input = { idempotency_key: keyFor(action) };
    const result = await (action === "cancel" ? apiClient.cancelStage(stage.session_id, stage.stage_id, input) : apiClient.resumeResult(stage.session_id, stage.stage_id, input));
    if (!isCurrent()) return;
    absorbStage(result, action === "resume");
    if (pendingFinalId === stage.stage_id) setPendingFinalId(undefined);
    if (approvalStageId === stage.stage_id) setApprovalStageId(undefined);
    setPollPaused(false); setPollEpoch(value => value + 1); await refresh();
  });

  const allAssets = useMemo(() => [...new Map([...assets, ...uploaded].map(item => [item.assetId, item])).values()].filter(item => item.state === "ready" && /^[a-f0-9]{64}$/i.test(item.checksum)), [assets, uploaded]);
  const videoAssets = allAssets.filter(item => item.mediaType === "video" && item.mimeType.startsWith("video/"));
  const imageAssets = allAssets.filter(item => item.mediaType === "picture" && item.mimeType.startsWith("image/"));
  const labelForPin = (pin: PrevisAssetPin) => allAssets.find(item => item.assetId === (pin.asset_id ?? pin.source_id))?.label ?? (pin.mime_type?.startsWith("image/") ? "保存済み参照画像" : "保存済み動画");
  const optionsFor = (items: LibraryAsset[], pin: PrevisAssetPin | null) => {
    const options = items.map(item => ({ value: item.assetId, label: item.label }));
    const id = pin?.asset_id ?? pin?.source_id;
    if (id && !items.some(item => item.assetId === id)) options.unshift({ value: id, label: "保存済み素材" });
    return options;
  };

  const upload = (file: File | undefined, kind: "source" | "character") => {
    if (!file) return;
    const uploadAsset = videoApiClient?.uploadAsset ?? videoApiClient?.uploadMedia;
    if (!uploadAsset) return;
    if (!file.type.startsWith(kind === "source" ? "video/" : "image/")) { setError("選択した用途に合う動画・画像ファイルを選んでください。"); return; }
    void perform(async isCurrent => {
      const result = await uploadAsset(file);
      if (!isCurrent()) return;
      if (typeof result === "string" || !result.assetId || !result.checksum || !result.mimeType || !/^[a-f0-9]{64}$/i.test(result.checksum) || result.state !== "ready" || !result.mimeType.startsWith(kind === "source" ? "video/" : "image/")) throw new PrevisVideoApiError(422, "unsupported_input");
      const asset: LibraryAsset = { assetId: result.assetId, checksum: result.checksum, label: result.label ?? file.name, mimeType: result.mimeType, mediaType: kind === "source" ? "video" : "picture", state: "ready", contentUrl: `/api/v1/assets/${result.assetId}/content`, width: result.width, height: result.height, durationMs: result.durationMs };
      setUploaded(items => [...items.filter(item => item.assetId !== asset.assetId), asset]); callbacks.current.onAssetChange?.(asset);
      changeDraft({ [kind]: assetPin(asset) }); if (kind === "source") { setPreviewTab("source"); setPreviewStageId(undefined); }
      await saveDraft();
    });
  };

  const exportAgentWorkOrder = () => void perform(async isCurrent => {
    const current = await saveDraft();
    const order = await apiClient.exportAgentWorkOrder(current.session_id, { expected_revision: current.revision, agent, parent_stage_id: agentParentStageId ?? null });
    if (!isCurrent()) return;
    setAgentWorkOrder(order);
    let copied = false;
    try { await navigator.clipboard.writeText(order.instruction); copied = true; } catch { /* 画面上のdata-only JSONを利用できる */ }
    if (isCurrent()) setAgentNotice(copied ? "作業指示をコピーしました。Workbenchはagentへ接続・実行していません。" : "作業指示を表示しました。Workbenchはagentへ接続・実行していません。");
  });

  const importAgentCandidate = (file: File | undefined) => {
    if (!file) return;
    if (dirtyRef.current || !agentWorkOrder) { if (dirtyRef.current) setError(reasonText("agent_work_order_stale")); return; }
    const uploadAsset = videoApiClient?.uploadAsset ?? videoApiClient?.uploadMedia;
    if (!uploadAsset || !file.type.startsWith("video/")) { setError(reasonText("agent_uploaded_asset_required")); return; }
    const order = agentWorkOrder;
    void perform(async isCurrent => {
      const current = sessionRef.current;
      if (dirtyRef.current || !current || current.session_id !== order.session_id || current.revision !== order.source_revision || order.agent !== agent || (order.parent_stage_id ?? undefined) !== agentParentStageId) throw new PrevisVideoApiError(409, "agent_work_order_stale");
      if (!Number.isFinite(agentFps) || agentFps <= 0 || agentFps > 240) throw new PrevisVideoApiError(422, "agent_timing_invalid");
      const durationMs = await videoDurationMs(file);
      const camera = parseAgentTiming(cameraTiming, durationMs);
      const action = parseAgentTiming(actionTiming, durationMs);
      if (!camera.length || !action.length) throw new PrevisVideoApiError(422, "agent_timing_invalid");
      const result = await uploadAsset(file);
      if (!isCurrent()) return;
      if (typeof result === "string" || !result.assetId || !result.checksum || !result.mimeType || !/^[a-f0-9]{64}$/i.test(result.checksum) || result.state !== "ready" || !result.mimeType.startsWith("video/")) throw new PrevisVideoApiError(422, "agent_uploaded_asset_required");
      const asset: LibraryAsset = { assetId: result.assetId, checksum: result.checksum, label: result.label ?? file.name, mimeType: result.mimeType, mediaType: "video", state: "ready", contentUrl: `/api/v1/assets/${result.assetId}/content`, width: result.width, height: result.height, durationMs: result.durationMs };
      setUploaded(items => [...items.filter(item => item.assetId !== asset.assetId), asset]); callbacks.current.onAssetChange?.(asset);
      const next = await apiClient.importAgentCandidate(current.session_id, { expected_revision: current.revision, idempotency_key: `previs-agent-import:${order.work_order_digest}:${asset.checksum}`, agent, source_revision: order.source_revision, work_order_digest: order.work_order_digest, parent_stage_id: order.parent_stage_id, output: assetPin(asset), duration_ms: durationMs, duration_basis: "browser_media_metadata", fps: agentFps, camera_timing: camera as [PrevisAgentTimingCue, ...PrevisAgentTimingCue[]], action_timing: action as [PrevisAgentTimingCue, ...PrevisAgentTimingCue[]] });
      if (!isCurrent()) return;
      const imported = [...next.stages].reverse().find(item => item.origin === "agent_import" && item.request_snapshot.agent_work_order?.work_order_digest === order.work_order_digest);
      installSession(next, true); setAgentWorkOrder(undefined); setAgentNotice("動画Assetを候補履歴へ取り込みました。プレビュー後に明示的に採用してください。");
      if (imported) { setPreviewStageId(imported.stage_id); setPreviewTab("source"); setMobileView("preview"); }
    });
  };

  const createFirstFrameArtifact = (stage: PrevisStage) => void perform(async isCurrent => {
    const current = sessionRef.current;
    const uploadAsset = videoApiClient?.uploadAsset ?? videoApiClient?.uploadMedia;
    const output = stage.output;
    const provenance = stage.result_metadata?.agent_provenance;
    if (!current || current.selected_previs_stage_id !== stage.stage_id || stage.status !== "succeeded" || stage.origin !== "agent_import" || !output?.asset_id || !provenance || current.source?.source_id !== output.source_id || current.source?.checksum !== output.checksum) throw new PrevisVideoApiError(409, "candidate_not_ready");
    if (!loadAssetMedia || !uploadAsset || !creationArtifactsApiClient) throw new PrevisVideoApiError(503, "service_unavailable");
    const route = canonicalPrevisRoute(output);
    if (!route) throw new PrevisVideoApiError(409, "source_not_found");
    const stillCurrent = () => isCurrent() && (() => {
      const latest = sessionRef.current;
      const candidate = latest?.stages.find(item => item.stage_id === stage.stage_id);
      return `${latest?.session_id}:${latest?.revision}:${latest?.selected_previs_stage_id}:${candidate?.output?.checksum}` === `${current.session_id}:${current.revision}:${stage.stage_id}:${output.checksum}`;
    })();
    const blob = await loadAssetMedia(route);
    const captured = await captureFirstFrame(blob, stillCurrent);
    const uploadedFrame = await uploadAsset(captured.file);
    if (!stillCurrent()) throw new PrevisVideoApiError(409, "revision_conflict");
    if (typeof uploadedFrame === "string" || !uploadedFrame.assetId || !uploadedFrame.checksum || !/^[a-f0-9]{64}$/i.test(uploadedFrame.checksum) || uploadedFrame.state !== "ready" || uploadedFrame.mimeType !== "image/png") throw new PrevisVideoApiError(422, "unsupported_input");
    const frameAsset: LibraryAsset = { assetId: uploadedFrame.assetId, checksum: uploadedFrame.checksum, label: uploadedFrame.label ?? captured.file.name, mimeType: "image/png", mediaType: "picture", state: "ready", contentUrl: `/api/v1/assets/${uploadedFrame.assetId}/content`, width: captured.width, height: captured.height };
    setUploaded(items => [...items.filter(item => item.assetId !== frameAsset.assetId), frameAsset]); callbacks.current.onAssetChange?.(frameAsset);
    const artifact = await creationArtifactsApiClient.create({
      media: "video",
      label: `${current.title} · I2VA`,
      prompt: current.finish_prompt.trim() || current.direction_prompt.trim() || "Animate the accepted first frame.",
      references: [{ source_type: "asset", reference_id: frameAsset.assetId, checksum: frameAsset.checksum, role: "first_frame" }],
      settings: { previs_i2va_handoff: { version: 1, capture_method: "browser_decoded_first_frame", source_session_id: current.session_id, source_stage_id: stage.stage_id, source_video_asset_id: output.asset_id, source_video_checksum: output.checksum, source_revision: provenance.source_revision, candidate_revision: provenance.candidate_revision, frame_asset_id: frameAsset.assetId, frame_checksum: frameAsset.checksum, timestamp_ms: captured.timestampMs, motion_constraint: "first_frame_only_no_motion_retention" } },
      idempotencyKey: `previs-i2va:${stage.stage_id}:${output.checksum}`,
    });
    if (!stillCurrent()) throw new PrevisVideoApiError(409, "revision_conflict");
    callbacks.current.onCreationArtifactCreated?.(artifact); setAgentNotice("先頭フレーム画像を保存し、Video Creationへ接続しました。動きの拘束は引き継がれません。");
  });

  const createMotionReferenceArtifact = (stage: PrevisStage) => void perform(async isCurrent => {
    const current = sessionRef.current;
    const output = stage.output;
    if (!current || !output || !canonicalPrevisRoute(output) || !creationArtifactsApiClient) throw new PrevisVideoApiError(503, "service_unavailable");
    const stillCurrent = () => isCurrent() && (() => {
      const latest = sessionRef.current;
      const candidate = latest?.stages.find(item => item.stage_id === stage.stage_id);
      return `${latest?.session_id}:${latest?.revision}:${latest?.selected_previs_stage_id}:${candidate?.output?.checksum}` === `${current.session_id}:${current.revision}:${stage.stage_id}:${output.checksum}`;
    })();
    const input = buildPrevisMotionReferenceArtifactInput(current, stage);
    const artifact = await creationArtifactsApiClient.create(input);
    if (!stillCurrent()) throw new PrevisVideoApiError(409, "revision_conflict");
    callbacks.current.onCreationArtifactCreated?.(artifact);
    setAgentNotice("採用済みの実動画をreference_videoとしてVideoへ固定しました。プロファイルが対応しない限り生成は止まり、camera/action timingはinformationalとして保持されます。");
  });

  const history = [...(session?.stages ?? [])].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const selectedHistory = history.find(item => item.stage_id === previewStageId);
  const depth = history.find(item => depthMatchesDraft(item, draft));
  const final = history.find(item => item.stage_id === session?.adopted_final_stage_id && item.stage === "final" && item.status === "succeeded");
  const previewPin = selectedHistory?.output ?? (previewTab === "source" ? draft.source : previewTab === "depth" ? depth?.output : final?.output);
  const previewRoute = canonicalPrevisRoute(previewPin);
  const approvalStage = session?.stages.find(item => item.stage_id === approvalStageId && item.status === "awaiting_approval");
  const blocked = loading || busy || saveBlocked;
  const uncertain = history.some(isUncertainPrevisSubmission);
  const canUpload = Boolean(videoApiClient?.uploadAsset ?? videoApiClient?.uploadMedia);
  const pendingStages = history.filter(item => item.status !== "succeeded" && item.status !== "cancelled");

  const stageCard = (stage: PrevisStage, index: number) => {
    const provenance = stage.result_metadata?.agent_provenance;
    const adoptedAgent = stage.origin === "agent_import" && session?.selected_previs_stage_id === stage.stage_id && session.source?.source_id === stage.output?.source_id && session.source?.checksum === stage.output?.checksum;
    return <article className="previs-candidate" key={stage.stage_id} data-selected={stage.stage_id === previewStageId}>
    <div className="previs-candidate-heading"><strong>{stageLabels[stage.stage]} {history.length - index}{provenance ? ` · ${provenance.agent_label} r${provenance.candidate_revision}` : ""}</strong><Badge tone={stage.status === "succeeded" ? "ready" : stage.status === "failed" || stage.status === "quarantined" ? "warning" : "quiet"}>{isUncertainPrevisSubmission(stage) ? "受付未確認" : statusLabels[stage.status]}</Badge></div>
    <small>{new Date(stage.created_at).toLocaleString()}</small>
    {stage.error_code && <p role="status">{reasonText(stage.error_code)}</p>}
    {isUncertainPrevisSubmission(stage) && <Notice tone="warning">外部で生成中・課金済みの可能性があります。新規生成は自動再送しません。</Notice>}
    {stage.cancellation.studio_cancelled && <Notice tone="warning">Studio側は取消済みです。{stage.cancellation.external_stop_confirmed ? "外部の停止を確認しました。" : "外部の停止は未確認です。"}{stage.cancellation.charges_may_apply && " 料金が発生する可能性があります。"}</Notice>}
    <div className="previs-actions">
      {stage.output && <Button onClick={() => { setPreviewStageId(stage.stage_id); setPreviewTab(stage.stage === "previs" ? "source" : stage.stage); setMobileView("preview"); }}>プレビュー</Button>}
      {stage.status === "succeeded" && stage.stage !== "depth" && <Button disabled={blocked} onClick={() => adopt(stage)}>{(stage.stage === "previs" ? session?.selected_previs_stage_id : session?.adopted_final_stage_id) === stage.stage_id ? "採用中" : stage.stage === "previs" ? "この元動画を採用" : "完成候補を採用"}</Button>}
      {provenance && <Button disabled={blocked} onClick={() => { setAgent(provenance.agent); setAgentParentStageId(stage.stage_id); setAgentWorkOrder(undefined); setAgentNotice("この候補を親にした新しい修正指示を書き出せます。"); setMobileView("create"); }}>この候補の修正指示</Button>}
      {adoptedAgent && <>
        {onH3ProductionHandoff && <Button disabled={blocked} onClick={() => {
          try {
            const current = sessionRef.current;
            if (!current) throw new Error("プレビズsessionを読み込んでください。");
            onH3ProductionHandoff(buildPrevisH3ProductionHandoff(current, stage, labelForPin(stage.output!)));
          } catch (reason) {
            setError(reason instanceof Error ? reason.message : "採用済み動画handoffを準備できません。");
          }
        }}>H3 Productionへvideo Referenceを準備</Button>}
        <Button disabled={blocked || !creationArtifactsApiClient} onClick={() => createMotionReferenceArtifact(stage)}>実動画をreference_videoとしてVideoへ</Button>
        <Button disabled={blocked || !loadAssetMedia || !creationArtifactsApiClient || !(videoApiClient?.uploadAsset ?? videoApiClient?.uploadMedia)} onClick={() => createFirstFrameArtifact(stage)}>先頭フレームのみのfallback</Button>
      </>}
      {stage.status === "awaiting_approval" && <Button disabled={blocked || dirty} onClick={() => setApprovalStageId(stage.stage_id)}>送信・費用を確認</Button>}
      {stage.can_resume_result && !isUncertainPrevisSubmission(stage) && <Button disabled={blocked} onClick={() => stageAction(stage, "resume")}>結果取得から再開</Button>}
      {(activeStatuses.has(stage.status) || stage.status === "awaiting_approval") && <Button disabled={busy || loading} onClick={() => stageAction(stage, "cancel")}>取消</Button>}
    </div>
    <StageFacts stage={stage} />
  </article>;
  };

  return <div className="previs-workspace" data-mobile-view={mobileView} aria-label="プレビズからアニメ化">
    {error && <Notice tone="warning" role="alert">{error}<Button disabled={busy} onClick={() => void perform(async () => { if (sessionRef.current) await refresh(true); else { const caps = await apiClient.getCapabilities(); setCapabilities(caps); const items = await apiClient.listSessions(); setSessions(items); if (items[0]) installSession(await apiClient.getSession(items[0].session_id), true); } setSaveBlocked(false); setError(""); setPollPaused(false); setPollEpoch(value => value + 1); })}>保存状態を再読込</Button>{dirty && <span>再読込すると未保存の編集を保存済み状態へ戻します。</span>}</Notice>}
    {pollPaused && <Notice tone="warning">状態の自動更新を停止しました。処理はQueueで継続している場合があります。<Button onClick={() => void perform(async () => { await refresh(); setPollPaused(false); setPollEpoch(value => value + 1); })}>状態確認を再開</Button></Notice>}
    {mobile && <SegmentedControl label="プレビズ画面" value={mobileView} onChange={setMobileView} options={[{ value: "create", label: "入力" }, { value: "preview", label: "プレビュー", disabled: !draft.source && !history.length }, { value: "history", label: "候補履歴" }]} />}
    <CreateDock media="video" hasResult={Boolean(previewRoute || hasActive)}>
      <div className="previs-chrome">
        <SelectMenu ariaLabel="保存済みの制作" value={session?.session_id ?? ""} placeholder="新しい制作" options={sessions.map(item => ({ value: item.session_id, label: item.title }))} disabled={loading || busy || dirty} onValueChange={id => void selectSession(id)} />
        <Button disabled={blocked || dirty} onClick={() => void perform(async isCurrent => { const next = await apiClient.createSession({ idempotency_key: keyFor("new"), title: "プレビズからアニメ化" }); if (!isCurrent()) return; installSession(next, true); setPreviewStageId(undefined); setPreviewTab("source"); setApprovalStageId(undefined); setPendingFinalId(undefined); setAgentParentStageId(undefined); setAgentWorkOrder(undefined); setAgentNotice(""); callbacks.current.onSessionChange?.(next.session_id); })}>新しい制作</Button>
        <span role="status">{loading ? "保存状態を読込中…" : busy ? "処理中…" : dirty ? "未保存の変更" : session ? "保存済み" : "動画を選ぶか、演出指示を入力"}</span>
      </div>
      <section className="media-create-host previs-controls" hidden={mobile && mobileView !== "create"} aria-label="プレビズの入力">
        <Field label="演出指示" htmlFor="previs-direction" hint="人物の動き、カメラ、構図、背景を指定します。キャラクターの外見と画風は下の仕上げ指示へ。"><Textarea id="previs-direction" data-studio-shortcut-target="prompt" rows={5} value={draft.direction_prompt} disabled={loading || busy} onChange={event => changeDraft({ direction_prompt: event.target.value })} /></Field>
        <Checkbox label="実写の身体・背景＋単純な球体の顔を使う" checked={draft.previs_settings.faceless_preset} disabled={loading || busy} onChange={event => changeDraft({ previs_settings: { ...draft.previs_settings, faceless_preset: event.target.checked } })} />
        <div className="previs-field-row"><Field label="プレビズの秒数" htmlFor="previs-duration"><NumberInput id="previs-duration" min={0.92} max={15} step={0.01} value={draft.previs_settings.duration} disabled={loading || busy} onChange={event => changeDraft({ previs_settings: { ...draft.previs_settings, duration: Number(event.target.value) } })} /></Field><Field label="解像度" htmlFor="previs-resolution"><SelectMenu id="previs-resolution" value={draft.previs_settings.resolution} disabled={loading || busy} options={["480P", "768P", "1080P"].map(value => ({ value, label: value }))} onValueChange={resolution => changeDraft({ previs_settings: { ...draft.previs_settings, resolution: resolution as PrevisDraft["previs_settings"]["resolution"] } })} /></Field></div>
        {capabilities && !capabilities.previs.available && <Notice tone="warning">プレビズ生成: {reasonText(capabilities.previs.reason)} 既存動画からの開始は利用できます。</Notice>}
        <div className="previs-section previs-agent" aria-label="agent作成プレビズ">
          <h3>Agentでプレビズを作る</h3>
          <Notice>Workbenchはagentへ接続・実行しません。固定された作業指示だけを書き出し、完成動画はユーザーがAssetとしてアップロードします。参照素材も自動送信せず、必要な場合はユーザーが手動で添付します。</Notice>
          <Field label="作業指示の宛先" htmlFor="previs-agent"><SelectMenu id="previs-agent" value={agent} disabled={loading || busy} options={agentOptions.map(item => ({ ...item }))} onValueChange={value => { setAgent(value as PrevisAgent); setAgentWorkOrder(undefined); setAgentNotice(""); }} /></Field>
          {agentParentStageId && <div className="previs-actions"><span className="form-hint">修正元: 候補履歴の選択済みagent revision</span><Button disabled={busy} onClick={() => { setAgentParentStageId(undefined); setAgentWorkOrder(undefined); setAgentNotice(""); }}>新規指示に戻す</Button></div>}
          <Button disabled={blocked || !draft.direction_prompt.trim()} onClick={exportAgentWorkOrder}>{agentParentStageId ? "修正作業指示をコピー" : "作業指示をコピー"}</Button>
          {agentNotice && <p role="status" className="form-hint">{agentNotice}</p>}
          {agentWorkOrder && <details className="previs-details previs-agent-order" open><summary>書き出したdata-only作業指示</summary><p>source revision {agentWorkOrder.source_revision} · candidate revision {agentWorkOrder.candidate_revision}</p><pre>{agentWorkOrder.instruction}</pre></details>}
          <div className="previs-field-row"><Field label="動画fps（agent申告）" htmlFor="previs-agent-fps" hint="Asset metadataに尺があればserverで照合し、無ければbrowser media metadataの尺として記録します。fpsはagent申告です。"><NumberInput id="previs-agent-fps" min={1} max={240} step={0.001} value={agentFps} disabled={loading || busy} onChange={event => setAgentFps(Number(event.target.value))} /></Field></div>
          <Field label="カメラタイミング" htmlFor="previs-agent-camera" hint="1行ごとに「開始秒-終了秒: 内容」"><Textarea id="previs-agent-camera" rows={3} value={cameraTiming} disabled={loading || busy} onChange={event => setCameraTiming(event.target.value)} /></Field>
          <Field label="アクションタイミング" htmlFor="previs-agent-action" hint="1行ごとに「開始秒-終了秒: 内容」"><Textarea id="previs-agent-action" rows={3} value={actionTiming} disabled={loading || busy} onChange={event => setActionTiming(event.target.value)} /></Field>
          <label className="previs-file-label">agent完成動画を候補へ取り込む<Input type="file" accept="video/*" aria-label="agent完成動画を候補へ取り込む" disabled={!agentWorkOrder || dirty || !canUpload || loading || busy} onChange={event => { importAgentCandidate(event.target.files?.[0]); event.target.value = ""; }} /></label>
          <small>取込後は候補履歴でプレビューし、「この元動画を採用」を押すまで制作の元動画は変わりません。修正は以前の候補を残した新revisionになります。</small>
      <Notice tone="warning">「実動画をreference_videoとしてVideoへ」は採用済みAsset/checksumとsource/candidate revision、duration/fps、agent provenance、camera/action timingをCreationArtifactへ固定します。選択profileがreference_videoと必要roleをreadyに受け付けない場合は生成を止め、動画pinを保持します。camera/action timingはprofile contractが消費を明示するまでinformationalです。「先頭フレームのみのfallback」は動きの拘束を失います。</Notice>
        </div>
        <div className="previs-section">
          <Field label="元動画 / 既存Asset" htmlFor="previs-source"><SelectMenu id="previs-source" ariaLabel="元動画 / 既存Asset" value={draft.source?.asset_id ?? draft.source?.source_id ?? ""} placeholder="動画を選択" options={optionsFor(videoAssets, draft.source)} disabled={loading || busy} onValueChange={id => { const asset = videoAssets.find(item => item.assetId === id); if (asset) { changeDraft({ source: assetPin(asset) }); setPreviewStageId(undefined); setPreviewTab("source"); } }} /></Field>
          <div className="previs-actions"><label className="previs-file-label">動画をアップロード<Input type="file" accept="video/*" aria-label="動画をアップロード" disabled={!canUpload || loading || busy} onChange={event => { upload(event.target.files?.[0], "source"); event.target.value = ""; }} /></label>{onOpenLibrary && <Button onClick={onOpenLibrary}>Assetsを開く</Button>}</div>
          <Button disabled={blocked || !draft.source || !capabilities?.depth.available} onClick={() => prepare("depth")}>Depthだけを作成・再利用</Button>
          {capabilities && !capabilities.depth.available && <Notice tone="warning">Depth: {reasonText(capabilities.depth.reason_code ?? capabilities.depth.reason)}</Notice>}
        </div>
        <div className="previs-section">
          <Field label="キャラクター参照画像" htmlFor="previs-character"><SelectMenu id="previs-character" ariaLabel="キャラクター参照画像" value={draft.character?.asset_id ?? draft.character?.source_id ?? ""} placeholder="画像を選択" options={optionsFor(imageAssets, draft.character)} disabled={loading || busy} onValueChange={id => { const asset = imageAssets.find(item => item.assetId === id); if (asset) changeDraft({ character: assetPin(asset) }); }} /></Field>
          <label className="previs-file-label">画像をアップロード<Input type="file" accept="image/*" aria-label="画像をアップロード" disabled={!canUpload || loading || busy} onChange={event => { upload(event.target.files?.[0], "character"); event.target.value = ""; }} /></label>
          <CharacterPreview pin={draft.character} loader={loadAssetMedia} />
          <Field label="本生成の仕上げ指示" htmlFor="previs-finish" hint="アニメの画風、背景の色や質感、仕上げを指定します。変更時も元動画とDepthは再利用できます。"><Textarea id="previs-finish" rows={4} value={draft.finish_prompt} disabled={loading || busy} onChange={event => changeDraft({ finish_prompt: event.target.value })} /></Field>
          <div className="previs-field-row"><Field label="本生成の秒数" htmlFor="previs-final-duration"><NumberInput id="previs-final-duration" min={4} max={15} step={1} value={draft.final_settings.duration} disabled={loading || busy} onChange={event => changeDraft({ final_settings: { ...draft.final_settings, duration: Number(event.target.value) } })} /></Field><Field label="本生成の解像度" htmlFor="previs-final-resolution"><SelectMenu id="previs-final-resolution" value={draft.final_settings.resolution} disabled={loading || busy} options={["480p", "720p"].map(value => ({ value, label: value }))} onValueChange={resolution => changeDraft({ final_settings: { ...draft.final_settings, resolution: resolution as "480p" | "720p" } })} /></Field></div>
          <Field label="完成動画の音声" htmlFor="previs-audio"><SelectMenu id="previs-audio" value={draft.final_settings.audio_policy} disabled={loading || busy} options={[{ value: "mute", label: "無音" }, { value: "generated", label: "生成音声を採用" }, { value: "source", label: "元動画の音声を維持" }]} onValueChange={audio_policy => changeDraft({ final_settings: { ...draft.final_settings, audio_policy: audio_policy as PrevisDraft["final_settings"]["audio_policy"] } })} /></Field>
          {capabilities && !capabilities.final.available && <Notice tone="warning">本生成: {reasonText(capabilities.final.reason)}</Notice>}
        </div>
        <details className="previs-details"><summary>詳細設定 / Advanced</summary>
          <Field label="制作名" htmlFor="previs-title"><Input id="previs-title" value={draft.title} disabled={loading || busy} onChange={event => changeDraft({ title: event.target.value })} /></Field>
          <Field label="プレビズのアスペクト比" htmlFor="previs-aspect"><SelectMenu id="previs-aspect" value={draft.previs_settings.aspect_ratio} disabled={loading || busy} options={["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"].map(value => ({ value, label: value }))} onValueChange={aspect_ratio => changeDraft({ previs_settings: { ...draft.previs_settings, aspect_ratio: aspect_ratio as PrevisDraft["previs_settings"]["aspect_ratio"] } })} /></Field>
          <Field label="本生成のアスペクト比" htmlFor="previs-final-aspect"><SelectMenu id="previs-final-aspect" value={draft.final_settings.aspect_ratio} disabled={loading || busy} options={[...["16:9", "4:3", "1:1", "3:4", "9:16", "21:9"].map(value => ({ value, label: value })), { value: "adaptive", label: "参照動画に合わせる" }]} onValueChange={aspect_ratio => changeDraft({ final_settings: { ...draft.final_settings, aspect_ratio } })} /></Field>
          <Field label="プレビズの指示自動拡張" htmlFor="previs-expansion"><SelectMenu id="previs-expansion" value={draft.previs_settings.prompt_expansion_mode} disabled={loading || busy} options={[{ value: "disabled", label: "使用しない" }, { value: "balanced", label: "Balanced" }, { value: "quality", label: "Quality" }]} onValueChange={prompt_expansion_mode => changeDraft({ previs_settings: { ...draft.previs_settings, prompt_expansion_mode: prompt_expansion_mode as PrevisDraft["previs_settings"]["prompt_expansion_mode"] } })} /></Field>
          <Field label="プレビズseed（空欄はランダム）" htmlFor="previs-seed"><NumberInput id="previs-seed" step={1} value={draft.previs_settings.seed ?? ""} disabled={loading || busy} onChange={event => changeDraft({ previs_settings: { ...draft.previs_settings, seed: event.target.value === "" ? null : Number(event.target.value) } })} /></Field>
          <Field label="本生成seed（空欄はランダム）" htmlFor="previs-final-seed"><NumberInput id="previs-final-seed" step={1} value={draft.final_settings.seed ?? ""} disabled={loading || busy} onChange={event => changeDraft({ final_settings: { ...draft.final_settings, seed: event.target.value === "" ? null : Number(event.target.value) } })} /></Field>
          <p>プレビズ: {capabilities?.previs.model_id ?? "未取得"}<br />Depth: Video Depth Anything Small<br />本生成: {capabilities?.final.model_id ?? "未取得"}</p>
          <p>Depthは音声を含まないグレースケールの参照動画です。モーションの厳密な固定や、背景・外見の完全一致は保証しません。</p>
          <Field label="Depth推定の入力サイズ" htmlFor="previs-depth-size" hint="196〜1036、14の倍数。元動画の速度を維持します。"><NumberInput id="previs-depth-size" min={196} max={1036} step={14} value={Number(draft.depth_settings.input_size ?? 518)} disabled={loading || busy} onChange={event => changeDraft({ depth_settings: { ...draft.depth_settings, input_size: Number(event.target.value) } })} /></Field>
          <Field label="Depth参照動画のサイズ" htmlFor="previs-depth-fit"><SelectMenu id="previs-depth-fit" value={String(draft.depth_settings.reference_fit ?? "seedance_reference")} disabled={loading || busy} options={[{ value: "seedance_reference", label: "本生成の参照サイズへ合わせる（縦横比維持）" }, { value: "native", label: "元の表示サイズを維持" }]} onValueChange={reference_fit => changeDraft({ depth_settings: { ...draft.depth_settings, reference_fit } })} /></Field>
          <p>参照サイズへの調整は必要な場合だけ派生動画に適用します。元動画は変更せず、fps・尺・フレーム数を維持します。</p>
          <Checkbox label="Depthの近遠を反転（通常は近いほど白）" checked={draft.depth_settings.invert === true} disabled={loading || busy} onChange={event => changeDraft({ depth_settings: { ...draft.depth_settings, invert: event.target.checked } })} />
          <Checkbox label="DepthをFP32で推定" checked={draft.depth_settings.fp32 === true} disabled={loading || busy} onChange={event => changeDraft({ depth_settings: { ...draft.depth_settings, fp32: event.target.checked } })} />
          <p>対象区間は元動画全体です。全クリップ共通の正規化を使用します。可変fpsや非正方形ピクセルの入力は対応する派生素材が必要です。</p>
          <pre>{JSON.stringify(draft.depth_settings, null, 2)}</pre>
          {capabilities && <dl>{(["previs", "depth", "final"] as const).map(kind => <div key={kind}><dt>{stageLabels[kind]}の理由</dt><dd>{capabilities[kind].reason ?? "利用可能"}</dd></div>)}</dl>}
        </details>
      </section>
      <section className="media-create-stage-wrap previs-stage" hidden={mobile && mobileView !== "preview"} aria-label="動画比較">
        <SegmentedControl label="比較する動画" value={previewTab} onChange={value => { setPreviewTab(value); setPreviewStageId(undefined); }} options={[{ value: "source", label: "元動画", disabled: !draft.source }, { value: "depth", label: "Depth", disabled: !depth?.output }, { value: "final", label: "完成候補", disabled: !final?.output }]} />
        {selectedHistory && <p className="form-hint">履歴の{stageLabels[selectedHistory.stage]}をプレビュー中。採用する元動画は変わりません。</p>}
        {previewRoute ? <ProtectedVideo key={`${previewRoute}:${previewPin?.checksum}`} assetRoute={previewRoute} label={`${selectedHistory ? stageLabels[selectedHistory.stage] : previewTab === "source" ? "元動画" : previewTab === "depth" ? "Depth" : "完成候補"}のプレビュー`} loadAssetMedia={loadAssetMedia} /> : <div className="previs-empty"><p>{loading ? "保存状態を読込中…" : previewTab === "depth" ? "Depthが完成するとここで確認できます。" : previewTab === "final" ? "承認した本生成の完成候補をここで確認できます。" : "元動画を選ぶか、プレビズを生成してください。"}</p></div>}
        <div className="previs-stage-status" aria-live="polite">{pendingStages.slice(0, 3).map(stage => <div key={stage.stage_id}><span>{stageLabels[stage.stage]}: {isUncertainPrevisSubmission(stage) ? "受付未確認" : statusLabels[stage.status]}</span>{(activeStatuses.has(stage.status) || stage.status === "awaiting_approval") && <Button disabled={busy} onClick={() => stageAction(stage, "cancel")}>取消</Button>}{stage.can_resume_result && !isUncertainPrevisSubmission(stage) && <Button disabled={busy} onClick={() => stageAction(stage, "resume")}>結果取得から再開</Button>}</div>)}</div>
        {onOpenGallery && final?.output && <Button onClick={onOpenGallery}>Galleryを開く</Button>}
      </section>
      <aside className="workbench-shelf previs-history" hidden={mobile && mobileView !== "history"} aria-label="プレビズ候補履歴"><h3>候補履歴</h3>{history.length ? history.map(stageCard) : <p className="form-hint">作り直しても以前の候補を残します。</p>}</aside>
      <div className="media-create-generate previs-generate" hidden={mobile && mobileView !== "create"}>
        <Button variant="primary" data-studio-shortcut-action="generate" aria-keyshortcuts="Control+Enter Meta+Enter" disabled={blocked || !capabilities?.previs.available || !draft.direction_prompt.trim() || uncertain} onClick={() => prepare("previs")}>プレビズを生成</Button>
        <Button variant="primary" disabled={blocked || !capabilities?.final.available || (!depth && !capabilities?.depth.available) || !draft.source || !draft.character || !draft.finish_prompt.trim() || uncertain} onClick={() => prepare("final")}>このプレビズで本生成</Button>
        <small>必要なDepthを作成後、この候補の素材と費用を確認します。</small>
      </div>
    </CreateDock>
    <ApprovalDialog stage={approvalStage} capabilities={capabilities} busy={busy} onClose={() => setApprovalStageId(undefined)} onApprove={approve} onEgress={approveEgress} labelForPin={labelForPin} />
  </div>;
}

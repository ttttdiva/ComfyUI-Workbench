import { useEffect, useRef, useState } from "react";
import { Button, Field, Input, Notice, NumberInput, Select, Textarea } from "./StudioPrimitives";
import type { AssistantEditingApiClient } from "./api/assistantEditingClient";
import type { AssistantCapability } from "./api/llmTypes";
import type { ImageModelSelection } from "./api/imageGenerationTypes";
import type { SequenceSnapshot } from "./api/sequenceTypes";
import type { AutomationState, NovelGraphPreview, StoryboardAutomationClient } from "./api/storyboardAutomationClient";

// シナリオ先行の新stageと依存待ちを日本語で補う（生のstage名も残す）。
const STAGE_LABELS: Record<string, string> = { scenario_planning: "シナリオ作成中", scene_selecting: "場面選定中" };
const DEPENDENCY_LABELS: Record<string, string> = { storyboard_scenario: "シナリオ/場面選定のLLM応答", storyboard_scenario_writer: "シナリオ作成の接続" };

interface Props {
  storyboard?: SequenceSnapshot;
  client?: StoryboardAutomationClient;
  assistantCapabilitiesClient?: Pick<AssistantEditingApiClient, "getCapabilities">;
  modelSelections?: ImageModelSelection[];
  onOpenQueue?: () => void;
  saveDraft: () => Promise<SequenceSnapshot | undefined>;
  ensureStoryboard?: (input: { title: string; imageModelSelectionId: string }) => Promise<SequenceSnapshot | undefined>;
  onReady?: (snapshot: SequenceSnapshot) => void;
  onError?: (message: string) => void;
  onImageModelChange?: (imageModelSelectionId: string) => void;
  refresh: () => Promise<void>;
  canStart: boolean;
}

const key = () => `storyboard-auto-${crypto.randomUUID()}`;
const record = (value: unknown): Record<string, unknown> => value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
const receiptOutputs = (receipt: Record<string, unknown>) => {
  const final = record(receipt.final);
  const stages = Array.isArray(receipt.stages) ? receipt.stages.map(record) : [];
  return { final: typeof final.output_version_id === "string" ? final.output_version_id : undefined, stages };
};

const usableLlm = (row: AssistantCapability): boolean => Boolean(row.providerId && row.modelId && row.enabled && row.available !== false && row.configured !== false && row.verification !== "blocked");

/** Catalog-owned local Comfy image model. Metered and non-local transports are never auto-selected. */
export function selectLocalComfyImageModel(selections: ImageModelSelection[]): ImageModelSelection | undefined {
  return selections.find((row) => row.executorKind === "comfy" && row.requiresMeteredConfirmation !== true && row.transport === "local");
}

/** local_openai without external egress. Remote/egress planners are never auto-selected. */
export function selectLocalPlanner(capabilities: AssistantCapability[]): AssistantCapability | undefined {
  return capabilities.find((row) => row.providerKind === "local_openai" && row.requiresExternalEgress !== true && usableLlm(row));
}

const storyTitle = (direction: string): string => direction.trim().slice(0, 40) || "ストーリー";

const clientIds = new WeakMap<StoryboardAutomationClient, number>();
let nextClientId = 0;
export function StoryboardAutomationPanel(props: Props) {
  if (props.client && !clientIds.has(props.client)) clientIds.set(props.client, ++nextClientId);
  return <AutomationPanel key={`${props.storyboard?.id ?? "new"}:${props.client ? clientIds.get(props.client) : "none"}`} {...props} />;
}

function AutomationPanel({ storyboard, client, assistantCapabilitiesClient, modelSelections = [], onOpenQueue, saveDraft, ensureStoryboard, onReady, onError, onImageModelChange, refresh, canStart }: Props) {
  const [state, setState] = useState<AutomationState | null>(null);
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [llmReady, setLlmReady] = useState(!assistantCapabilitiesClient?.getCapabilities);
  const lock = useRef(false);
  const epoch = useRef(0);
  const startKey = useRef<{ signature: string; key: string }>();
  const importKey = useRef<{ signature: string; key: string }>();
  const imageTouched = useRef(false);
  const plannerTouched = useRef(false);
  const [planStory, setPlanStory] = useState(true);
  const [direction, setDirection] = useState("");
  const [count, setCount] = useState(6);
  const [capabilities, setCapabilities] = useState<AssistantCapability[]>([]);
  const [plannerChoice, setPlannerChoice] = useState("");
  const [imageModelChoice, setImageModelChoice] = useState(storyboard?.imageModelSelectionId ?? "");
  const [review, setReview] = useState(false);
  const [reviewChoice, setReviewChoice] = useState("");
  const [retries, setRetries] = useState(0);
  const [postprocess, setPostprocess] = useState(false);
  const [work86, setWork86] = useState("");
  const [episodes86, setEpisodes86] = useState("");
  const [preview86, setPreview86] = useState<NovelGraphPreview>();
  const [notice86, setNotice86] = useState("");
  const [schedule, setSchedule] = useState(false);
  const [interval, setInterval] = useState(3600);
  useEffect(() => {
    const current = ++epoch.current;
    setState(null); setError(""); setSchedule(false); setInterval(3600); lock.current = false; setPending(false);
    if (client && storyboard?.id) void client.get(storyboard.id).then((value) => { if (epoch.current === current) { setState(value); setSchedule(value?.schedule?.enabled === true); setInterval(value?.schedule?.interval_seconds ?? 3600); } }).catch((e: unknown) => { if (epoch.current === current) setError(e instanceof Error ? e.message : "状態の取得に失敗しました。"); });
    return () => { epoch.current++; };
  }, [client, storyboard?.id]);
  useEffect(() => {
    let active = true;
    setCapabilities([]);
    if (!plannerTouched.current) setPlannerChoice("");
    setReviewChoice("");
    if (!assistantCapabilitiesClient?.getCapabilities) { setLlmReady(true); return () => { active = false; }; }
    setLlmReady(false);
    void assistantCapabilitiesClient.getCapabilities().then((rows) => { if (active) {
      setCapabilities(rows);
      const local = selectLocalPlanner(rows);
      if (!plannerTouched.current) setPlannerChoice(local?.key ?? "");
    } }).catch(() => { if (active) setError("LLMのモデル一覧を取得できませんでした。"); }).finally(() => { if (active) setLlmReady(true); });
    return () => { active = false; };
  }, [assistantCapabilitiesClient]);
  useEffect(() => {
    if (imageTouched.current) return;
    if (storyboard?.imageModelSelectionId) { setImageModelChoice(storyboard.imageModelSelectionId); return; }
    setImageModelChoice(selectLocalComfyImageModel(modelSelections)?.imageModelSelectionId ?? "");
  }, [modelSelections, storyboard?.imageModelSelectionId]);
  const llmOptions = capabilities.filter(usableLlm);
  const planner = llmOptions.find((row) => row.key === plannerChoice);
  const reviewer = llmOptions.find((row) => row.key === reviewChoice);
  // 既存Sequence更新経路のprovenanceを使い、独自pollを追加しない。
  useEffect(() => {
    const value = storyboard?.provenance?.storyboard_automation;
    if (value && typeof value === "object" && !Array.isArray(value) && (value as Record<string, unknown>).sequence_id === storyboard?.id) setState(value as unknown as AutomationState);
  }, [storyboard]);
  const reportError = (message: string) => { setError(message); onError?.(message); };
  const perform = async (action: () => Promise<AutomationState>) => {
    if (lock.current) return;
    const current = ++epoch.current;
    lock.current = true; setPending(true); setError("");
    try { const result = await action(); if (epoch.current === current) { setState(result); await refresh(); } }
    catch (e) { if (epoch.current === current) reportError(e instanceof Error ? e.message : "自動実行に失敗しました。"); }
    finally { lock.current = false; if (epoch.current === current) setPending(false); }
  };
  const valid = (!review || Boolean(reviewer)) && Number.isInteger(count) && count >= 1 && count <= 128 && Number.isInteger(retries) && retries >= 0 && retries <= 4;
  const resolveImageModel = (): ImageModelSelection | { imageModelSelectionId: string } | undefined => {
    const chosen = imageModelChoice || storyboard?.imageModelSelectionId;
    if (chosen) {
      const listed = modelSelections.find((row) => row.imageModelSelectionId === chosen);
      return listed ?? { imageModelSelectionId: chosen };
    }
    return selectLocalComfyImageModel(modelSelections);
  };
  const resolvePlanner = (): AssistantCapability | undefined => planner ?? selectLocalPlanner(llmOptions);
  return <section className="storyboard-references" aria-label="自動実行">
    <h2>自動実行</h2>
    <p>短い指示と生成枚数で既存Storyboardの企画と生成を開始します。未作成ならローカル Comfy とローカル LLM を自動選択して Sequence を作ります。課金モデルと外部egress LLMは自動選択しません。</p>
    {!client ? <Notice tone="warning">自動実行APIの認証付き接続が未設定です。</Notice> : <>
      <div className="storyboard-fields">
        <Field label="指示"><Textarea aria-label="指示" value={direction} onChange={(e) => setDirection(e.target.value)} /></Field>
        <Field label="生成枚数"><NumberInput aria-label="生成枚数" min={1} max={128} value={count} onChange={(e) => setCount(Number(e.target.value))} style={{ width: 90 }} /></Field>
      </div>
      {!valid && <p role="alert">評価に使用するLLMと数値の範囲を確認してください。</p>}
      <Button disabled={pending || !canStart || !valid || !llmReady} onClick={() => void perform(async () => {
        const imageModel = resolveImageModel();
        if (!imageModel?.imageModelSelectionId) throw new Error("ローカル Comfy の画像モデルが見つかりません。詳細設定で画像モデルを選んでください。");
        if ("requiresMeteredConfirmation" in imageModel && imageModel.requiresMeteredConfirmation === true) throw new Error("課金が必要な画像モデルは確認なしでは開始しません。詳細設定の選択を確認してください。");
        const plannerCap = planStory ? resolvePlanner() : undefined;
        if (planStory && !plannerCap) throw new Error("ローカル LLM が見つかりません。詳細設定で企画LLMを選んでください。");
        if (planStory && plannerCap && !plannerTouched.current && (plannerCap.providerKind !== "local_openai" || plannerCap.requiresExternalEgress === true)) throw new Error("外部へ出るLLMは自動選択しません。詳細設定で企画LLMを選んでください。");
        let saved: SequenceSnapshot | undefined;
        const createdNew = !storyboard;
        if (storyboard) {
          if (imageModel.imageModelSelectionId !== storyboard.imageModelSelectionId) onImageModelChange?.(imageModel.imageModelSelectionId);
          saved = await saveDraft();
        } else {
          if (!ensureStoryboard) throw new Error("Storyboardを作成できません。");
          saved = await ensureStoryboard({ title: storyTitle(direction), imageModelSelectionId: imageModel.imageModelSelectionId });
        }
        if (!saved?.imageModelSelectionId || saved.revision === undefined) throw new Error("画像モデルとStoryboardの保存を確認してください。");
        const signature = JSON.stringify([saved.id, saved.imageModelSelectionId, saved.variables, planStory, direction, count, plannerCap?.key, review, reviewChoice, retries, postprocess]);
        if (startKey.current?.signature !== signature) startKey.current = { signature, key: key() };
        try {
          const result = await client.start(saved.id, { operation_idempotency_key: startKey.current.key, revision: saved.revision, image_model_selection_id: saved.imageModelSelectionId, variables: (saved.variables ?? {}) as Record<string, unknown>, ...(planStory ? { planner_direction: direction.trim(), planner_scene_count: count, planner_external_egress_approved: plannerCap?.requiresExternalEgress === true, ...(plannerCap ? { planner_provider_id: plannerCap.providerId, planner_model_id: plannerCap.modelId } : {}) } : {}), review_enabled: review, ...(review && reviewer ? { review_provider_id: reviewer.providerId, review_model_id: reviewer.modelId } : {}), max_retries: review ? retries : 0, postprocess_enabled: postprocess, ...(postprocess ? { postprocess_stages: [{ operation: "upscale" as const, parameters: {} }] } : {}) });
          startKey.current = undefined;
          onReady?.(saved);
          return result;
        } catch (reason) {
          if (createdNew) onReady?.(saved);
          throw reason;
        }
      })}>生成を開始</Button>
      <details>
        <summary>詳細設定</summary>
        <div className="storyboard-fields">
          {modelSelections.length > 0 && <Field label="画像モデル"><Select aria-label="画像モデル" value={imageModelChoice} onChange={(e) => { imageTouched.current = true; setImageModelChoice(e.target.value); if (e.target.value) onImageModelChange?.(e.target.value); }}><option value="">自動（ローカル Comfy）</option>{modelSelections.map((row) => <option key={row.imageModelSelectionId} value={row.imageModelSelectionId} disabled={!row.available}>{row.label}{row.available ? "" : " · unavailable"}{row.requiresMeteredConfirmation === true ? " · metered" : ""}</option>)}</Select></Field>}
          <label><input type="checkbox" checked={planStory} onChange={(e) => setPlanStory(e.target.checked)} />未指定の素材を抽選</label>
          {planStory && <Field label="企画LLM"><Select aria-label="企画LLM" value={plannerChoice} onChange={(e) => { plannerTouched.current = true; setPlannerChoice(e.target.value); }}><option value="">自動（ローカル LLM）</option>{llmOptions.map((row) => <option key={row.key} value={row.key}>{row.label}</option>)}</Select></Field>}
          <label><input type="checkbox" checked={review} onChange={(e) => setReview(e.target.checked)} />画像評価を使用</label>
          {review && <><Field label="評価LLM"><Select aria-label="評価LLM" value={reviewChoice} onChange={(e) => setReviewChoice(e.target.value)}><option value="">既存のLLM設定から選択</option>{llmOptions.map((row) => <option key={row.key} value={row.key}>{row.label}</option>)}</Select></Field><Field label="最大再試行"><NumberInput aria-label="最大再試行" min={0} max={4} value={retries} onChange={(e) => setRetries(Number(e.target.value))} /></Field></>}
          <label><input type="checkbox" checked={postprocess} onChange={(e) => setPostprocess(e.target.checked)} />ローカル拡大（既存の既定設定）</label>
        </div>
        <details><summary>86から取込（任意）</summary>
          <p>接続先はサーバー設定を使用します。選択した連続章を別のStoryboardとして取込みます。</p>
          <Field label="86作品ID"><Input aria-label="86作品ID" disabled={pending} value={work86} onChange={(e) => { setWork86(e.target.value); setPreview86(undefined); setNotice86(""); }} /></Field>
          <Field label="86章ID（順にカンマ区切り）"><Input aria-label="86章ID" disabled={pending} value={episodes86} onChange={(e) => { setEpisodes86(e.target.value); setPreview86(undefined); setNotice86(""); }} /></Field>
          <Button disabled={pending || !client.preview86 || !work86.trim() || !episodes86.trim()} onClick={() => void (async () => { if (lock.current || !client.preview86) return; const current = epoch.current; lock.current = true; setPending(true); setError(""); setPreview86(undefined); try { const result = await client.preview86(work86.trim(), episodes86.split(",").map((v) => v.trim()).filter(Boolean)); if (epoch.current === current) setPreview86(result); } catch (e) { if (epoch.current === current) setError(e instanceof Error ? e.message : "86プレビューに失敗しました。"); } finally { lock.current = false; if (epoch.current === current) setPending(false); } })()}>86をプレビュー</Button>
          {preview86 && <><p>章数: {preview86.sequence_items?.length ?? 0} / 概要省略: {preview86.planner_material_metadata.synopsis_omitted_chars ?? 0}文字</p>{preview86.planner_material_metadata.episodes?.map((episode, index) => <p key={index}>{episode.episode_id}: 使用 {episode.included_chars ?? 0}文字 / 省略 {episode.omitted_chars ?? 0}文字</p>)}<Button disabled={pending || !client.import86 || !storyboard?.imageModelSelectionId} onClick={() => void (async () => { if (lock.current || !client.import86 || !storyboard?.imageModelSelectionId) return; const current = epoch.current; lock.current = true; setPending(true); setError(""); try { const signature = `${preview86.provenance.novel_graph.sha256}:${storyboard.imageModelSelectionId}`; if (importKey.current?.signature !== signature) importKey.current = { signature, key: key() }; await client.import86(work86.trim(), episodes86.split(",").map((v) => v.trim()).filter(Boolean), preview86.provenance.novel_graph.sha256, storyboard.imageModelSelectionId, importKey.current.key); importKey.current = undefined; if (epoch.current === current) { setNotice86("取込みました。Storyboard一覧を開いて確認してください。"); setPreview86(undefined); } } catch (e) { if (epoch.current === current) setError(e instanceof Error ? e.message : "86取込に失敗しました。"); } finally { lock.current = false; if (epoch.current === current) setPending(false); } })()}>86からStoryboardを取込</Button></>}
          {notice86 && <p role="status">{notice86}</p>}
        </details>
        {onOpenQueue && <Button onClick={onOpenQueue}>既存のQueue／Run詳細を開く</Button>}
        <Button disabled={pending || !storyboard || !state || state.stage === "completed" || state.stage === "scheduled"} onClick={() => void perform(() => client.resume(storyboard!.id))}>途中から再開</Button>
        <fieldset disabled={pending || !storyboard}><legend>定期設定</legend><label><input type="checkbox" checked={schedule} onChange={(e) => setSchedule(e.target.checked)} />有効</label><Field label="間隔（秒）"><NumberInput aria-label="定期間隔（秒）" min={60} max={31536000} value={interval} onChange={(e) => setInterval(Number(e.target.value))} /></Field><Button disabled={!storyboard || (schedule && (!Number.isInteger(interval) || interval < 60 || interval > 31536000))} onClick={() => void perform(() => client.schedule(storyboard!.id, { operation_idempotency_key: key(), enabled: schedule, ...(schedule ? { interval_seconds: interval } : {}) }))}>定期設定を保存</Button></fieldset>
      </details>
      <p>原画と加工版は既存の出力履歴から確認できます。82は同じ保存先の画像を閲覧します。</p>
      <p>定期設定は明示保存時のみ記録します。実際の実行状況は保存後の状態を確認してください。</p>
      {error && <p role="alert">{error}</p>}
      {state && planStory && !state.materials?.provenance?.materials && <p role="status">5素材の抽選結果はまだ記録されていません。</p>}
      {state?.materials?.provenance?.materials && <section aria-label="抽選された5素材"><h3>物語の共通素材</h3>{([ ["background", "場所"], ["character", "登場人物"], ["outfit", "衣装"], ["expression", "感情"], ["pose", "ポーズ"] ] as const).map(([role, label]) => { const value = state.materials?.provenance?.materials?.[role]; return <p key={role}>{label}: {value?.label ?? "未記録"}{value && <small>（{value.component_id} / {value.component_revision_id} / rev {value.revision}）</small>}</p>; })}</section>}
      {state && <div aria-label="自動実行の状態"><p>状態: {state.stage}{STAGE_LABELS[state.stage] ? `（${STAGE_LABELS[state.stage]}）` : ""}{state.dependency ? ` / 待機: ${state.dependency}${DEPENDENCY_LABELS[state.dependency] ? `（${DEPENDENCY_LABELS[state.dependency]}）` : ""}` : ""}{state.last_error?.code ? ` / エラー: ${state.last_error.code}` : ""}</p><p>定期設定: {state.schedule?.status ?? "未設定"}</p>{state.scene_selection && state.scene_selection.length > 0 && <details aria-label="場面割当て"><summary>場面割当て（{state.scene_selection.length}場面）</summary>{state.scene_selection.map((row, index) => <p key={`${row.ordinal ?? index}`}>場面 {row.ordinal ?? index + 1}: 体位 {row.pose ?? "おまかせ"}{row.pose_slug ? ` (${row.pose_slug})` : ""} / 衣装状態 {row.outfit_state?.state ?? "未指定"} / {row.party_size ?? "?"}人 / pose template: {row.pose_template_applied ? "適用" : "未適用"}</p>)}</details>}{state.scenes?.map((scene) => <div key={scene.item_id}><strong>Scene {scene.ordinal ?? ""} {scene.title || scene.item_id}: {scene.status}</strong>{scene.attempts?.map((attempt, index) => <div key={`${attempt.run_id}-${index}`}><p>Run: {attempt.run_id ?? "未発行"} / 原画 OutputVersion: {attempt.output_version_ids?.join(", ") || "なし"}</p><details><summary>送信promptとseed</summary><p>{attempt.prompt}</p><p>Negative: {attempt.negative_prompt}</p>{attempt.generation_settings && <p>実効設定: {JSON.stringify(attempt.generation_settings)}</p>}{Boolean(attempt.prompt_component_bindings) && <p>素材binding: {JSON.stringify(attempt.prompt_component_bindings)}</p>}<p>要求seed: {attempt.requested_seed ?? "抽選"} / 実seed: {attempt.actual_seed ?? "未確定"}</p></details><p>評価: {attempt.review?.status ?? "未実行"}{attempt.review?.reason ? ` / ${attempt.review.reason}` : ""}{attempt.review?.score != null ? ` / ${attempt.review.score}` : ""}</p><p>後処理: {attempt.postprocess?.status ?? "未実行"} / 入力: {attempt.postprocess?.input_output_version_ids?.join(", ") || "なし"}</p>{attempt.postprocess?.receipt && <div><p>加工版 OutputVersion: {receiptOutputs(attempt.postprocess.receipt).final ?? "未確定"}</p>{receiptOutputs(attempt.postprocess.receipt).stages.map((stage, index) => <p key={index}>加工 {index + 1}: Run {typeof stage.run_id === "string" ? stage.run_id : "未発行"} / OutputVersion {typeof stage.output_version_id === "string" ? stage.output_version_id : "未確定"}</p>)}</div>}</div>)}</div>)}</div>}
    </>}
  </section>;
}

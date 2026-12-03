/**
 * 作画計画 (drawing_plan.v1) の製品 UI。既存 Storyboard の追加セクション
 * として動作し、既存の短文→6画像経路には触れない。
 *
 * 導線: 原稿 (manuscript_source.v1) の取り込み → 対象範囲と形式の指定 →
 * Provider 選択 → 計画生成 (候補) → 確認/編集 → 検証 → 保存/再読込 →
 * 対象ページ選択とモデル能力確認 (prepare) → 初回計画確認 → 実行。
 *
 * 契約上の注意:
 * - 未登録 API はプローブ結果で明示し、固定サンプルで成功を装わない。
 *   登録状態が未確定 (unknown) の場合は「未確定」と表示し、操作ボタンは
 *   有効のままにして明示操作の正式な応答で確定させる。未登録と誤判定しない。
 * - 計画候補と保存済み計画、生成候補と採用済み成果物は区別して表示する。
 * - 承認 (初回計画確認) は plan SHA・計画 revision・Sequence revision に
 *   加え、対象 page 集合・画像 model・方式にも結び付け、fingerprint の
 *   一致で検査する。編集や対象・モデルの変化で失効する。
 * - 実行の操作キーは初回要求の fingerprint と一緒に、送信前に耐久記録
 *   へ保存する。再表示/再認証後の結果不明の再実行も同じキーで照会する
 *   (再送しない)。記録は既存認証 scope と結び付け、scope が違う記録は
 *   再利用しない。保存できなければ送信しない。実行結果は状態別に表示する。
 * - localStorage は計画の下書き保存には使わない。未保存の下書きは未保存と
 *   表示する。操作キーだけは結果不明時の再送防止のため耐久記録する
 *   (計画本文は含まない)。
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge, Button, Checkbox, Field, Input, Notice, NumberInput, Panel, Select, Textarea } from "./StudioPrimitives";
import {
  normalizeManuscriptSourceDocument,
  type DrawingPlan,
  type DrawingPlanAdaptationDecision,
  type DrawingPlanAppearance,
  type DrawingPlanCandidate,
  type DrawingPlanDialogue,
  type DrawingPlanEndpointAvailability,
  type DrawingPlanExecuteResult,
  type DrawingPlanMode,
  type DrawingPlanPage,
  type DrawingPlanPanel,
  type DrawingPlanPrepareResult,
  type DrawingPlanRenderMethod,
  type DrawingPlanDialoguePolicy,
  type DrawingPlanValidationResult,
  type ManuscriptSourceDocument,
  type ManuscriptSourceRange,
  type SavedDrawingPlan,
} from "./api/drawingPlanTypes";
import { DrawingPlanApiError, createDrawingPlanOperationKey, type DrawingPlanApiClient } from "./api/drawingPlanClient";
import {
  buildManuscriptSourceDocument,
  codePointLength,
  createDrawingPlanApproval,
  createEmptyDrawingPlan,
  executeRequestFingerprint,
  executeResultNotice,
  hasUnsavedPlanChanges,
  isApprovalStale,
  manuscriptCoverage,
  preparePinsMatch,
  sliceSourceRange,
  summarizePlan,
  validateAdaptationDecisions,
  validateSourceRanges,
  adoptionSummary,
  findDurableExecutionEntry,
  loadDurableExecutionEntries,
  removeDurableExecutionEntry,
  saveDurableExecutionEntries,
  upsertDurableExecutionEntry,
  type AdoptionSequenceItemLike,
  type DrawingPlanApproval,
  type DurableExecutionEntry,
  type DrawingPlanExecutionScope,
  type DrawingPlanPageItemRef,
  type DrawingPlanPageItemsEnsureResult,
} from "./drawingPlanLogic";
import type { AssistantCapability, LLMApiClient } from "./api/llmTypes";
import type { CatalogCharacter, CharacterCatalogApiClient } from "./api/characterCatalogClient";
import type { ImageGenerationApiClient, ImageModelSelection } from "./api/imageGenerationTypes";
import "./DrawingPlanWorkspace.css";

export interface DrawingPlanWorkspaceProps {
  client: DrawingPlanApiClient;
  sequenceId: string;
  /** Storyboard (Sequence) の現在 revision。保存済み計画がある場合はそちらを優先する。 */
  sequenceRevision: number;
  llmClient?: Pick<LLMApiClient, "getAssistantCapabilities">;
  characterCatalogClient?: Pick<CharacterCatalogApiClient, "listCharacters">;
  imageGenerationApiClient?: Pick<ImageGenerationApiClient, "getImageGenerationCatalog">;
  /** 採用済みと候補の区別表示用。既存 Sequence の項目 (読み取りのみ)。 */
  adoptionItems?: AdoptionSequenceItemLike[];
  /**
   * 実行要求の認証 scope (App の projectSession 由来)。耐久記録はこの
   * scope と結び付け、scope が違う記録は再利用しない。未指定の場合は
   * 未指定同士でのみ一致する。
   */
  executionScope?: DrawingPlanExecutionScope;
  /**
   * 保存する計画の各ページへ対応する正式 Sequence 項目 `sqi_<page_id>` を
   * 用意する境界 (親の StoryboardWorkspace が持つ正式 Sequence CAS 更新)。
   * 保存前に呼び、進んだ Sequence revision を保存に使う。未指定の場合は
   * 対応付けを行わない。
   */
  onEnsurePlanPageItems?: (pages: DrawingPlanPageItemRef[]) => Promise<DrawingPlanPageItemsEnsureResult>;
}

const shortSha = (value?: string): string => (value ? `${value.slice(0, 12)}…` : "—");

/**
 * 実行要求の耐久記録だけが使う記録領域。localStorage が無い・例外を投げる
 * 環境では undefined を返し、呼び出し元は送信しない。
 */
const executionRecordStorage = (): Pick<Storage, "getItem" | "setItem" | "removeItem"> | undefined => {
  try {
    return typeof localStorage !== "undefined" ? localStorage : undefined;
  } catch {
    return undefined;
  }
};

export function DrawingPlanWorkspace({
  client,
  sequenceId,
  sequenceRevision,
  llmClient,
  characterCatalogClient,
  imageGenerationApiClient,
  adoptionItems,
  executionScope,
  onEnsurePlanPageItems,
}: DrawingPlanWorkspaceProps) {
  const [availability, setAvailability] = useState<DrawingPlanEndpointAvailability>();
  const [saved, setSaved] = useState<SavedDrawingPlan | null | undefined>(undefined);
  const [baseSequenceRevision, setBaseSequenceRevision] = useState(sequenceRevision);
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [authStopped, setAuthStopped] = useState<string>();

  // 原稿入力 (73単独の貼り付け / 保存済み source_document の取り込み)
  const [workId, setWorkId] = useState("work-73");
  const [episodeId, setEpisodeId] = useState("episode-1");
  const [episodeTitle, setEpisodeTitle] = useState("");
  const [manuscriptText, setManuscriptText] = useState("");
  const [importText, setImportText] = useState("");
  const [document, setDocument] = useState<ManuscriptSourceDocument>();
  const [ranges, setRanges] = useState<ManuscriptSourceRange[]>([]);

  // 計画設定と Provider
  const [planTitle, setPlanTitle] = useState("");
  const [mode, setMode] = useState<DrawingPlanMode>("manga");
  const [renderMethod, setRenderMethod] = useState<DrawingPlanRenderMethod>("page_direct");
  const [dialoguePolicy, setDialoguePolicy] = useState<DrawingPlanDialoguePolicy>("faithful");
  const [direction, setDirection] = useState("");
  const [capabilities, setCapabilities] = useState<AssistantCapability[]>([]);
  const [capabilityKey, setCapabilityKey] = useState("");
  const [egressApproved, setEgressApproved] = useState(false);

  // 下書き・候補・検証
  const [draft, setDraft] = useState<DrawingPlan>(() => createEmptyDrawingPlan());
  const [candidateNote, setCandidateNote] = useState<string>();
  const [validation, setValidation] = useState<DrawingPlanValidationResult>();
  const [pendingJobId, setPendingJobId] = useState<string>();
  const [jobStatus, setJobStatus] = useState<string>();
  const [planKey, setPlanKey] = useState<string>();

  // 人物カタログ
  const [catalogQuery, setCatalogQuery] = useState("");
  const [catalogResults, setCatalogResults] = useState<CatalogCharacter[]>([]);

  // 承認と実行
  const [approval, setApproval] = useState<DrawingPlanApproval>();
  const [selectedPageIds, setSelectedPageIds] = useState<string[]>([]);
  const [imageSelections, setImageSelections] = useState<ImageModelSelection[]>([]);
  const [catalogMetered, setCatalogMetered] = useState(false);
  const [imageModelSelectionId, setImageModelSelectionId] = useState("");
  const [acceptMetered, setAcceptMetered] = useState(false);
  const [confirmNeeds, setConfirmNeeds] = useState(false);
  const [prepareResult, setPrepareResult] = useState<DrawingPlanPrepareResult>();
  const [executeResult, setExecuteResult] = useState<DrawingPlanExecuteResult>();
  // 実行要求の耐久記録 (scope + fingerprint 別の操作キーと結果不明の有無)。
  // useState だけでは画面の unmount で消えるため、送信前に localStorage へ
  // 保存し、再表示/再認証後に復元する。計画本文は含まない。
  const [durableEntries, setDurableEntries] = useState<DurableExecutionEntry[]>([]);
  // 計画生成 (201) / 処理中 (202) が返した正式な保存ハンドル。次工程
  // (保存・同一ジョブの復旧) で使う。入力が変われば破棄する。
  // 常に最新 revision へ読み替えるのではなく、元要求のハンドルだけを保持する。
  const [planSaveHandle, setPlanSaveHandle] = useState<{ sequenceRevision: number }>();
  const idCounter = useRef(0);
  const nextId = useCallback((prefix: string) => {
    idCounter.current += 1;
    return `${prefix}_${Date.now().toString(36)}_${idCounter.current}`;
  }, []);

  const reportError = useCallback((operation: string, caught: unknown) => {
    if (caught instanceof DrawingPlanApiError && (caught.code === "unauthorized" || caught.code === "forbidden")) {
      setAuthStopped(operation);
      setError(`認可エラーのため停止しました。対象: ${operation}。未実行です (${caught.message})`);
      return;
    }
    setError(caught instanceof Error ? caught.message : `${operation}に失敗しました。`);
  }, []);

  // 明示操作の正式な応答で登録状態を確定させる。成功・業務応答 (409/422/
  // 503/202 pending) は登録の証拠、drawing_plan_endpoint_unregistered
  // だけが未登録の証拠。404 not_found は Sequence 欠落とルート欠落を
  // 区別できない (実環境では両方とも同じ 404 envelope になる) ため確定
  // しない。401/403 は認可エラーとして別扱いのため触らず、ネットワーク断
  // など Error でない失敗も状態を変えない (未確定のまま)。
  const settleEndpoint = useCallback((key: "planning" | "prepare" | "execute", registered: boolean) => {
    setAvailability((prev) => {
      if (!prev) return prev;
      const next: DrawingPlanEndpointAvailability = { ...prev, [key]: registered ? "registered" : "unregistered" };
      if (key === "planning") next.jobs = next.planning;
      return next;
    });
  }, []);
  const settleEndpointFromError = useCallback(
    (key: "planning" | "prepare" | "execute", caught: unknown) => {
      if (!(caught instanceof DrawingPlanApiError)) return;
      if (caught.code === "drawing_plan_endpoint_unregistered") {
        settleEndpoint(key, false);
        return;
      }
      if (
        caught.code === "conflict" ||
        caught.code === "invalid_request" ||
        caught.code === "unavailable" ||
        caught.code === "drawing_plan_planning_pending"
      ) {
        settleEndpoint(key, true);
      }
    },
    [settleEndpoint],
  );

  const applySaved = useCallback((value: SavedDrawingPlan | null) => {
    setSaved(value);
    if (value) {
      setBaseSequenceRevision(value.sequence_revision);
      // 保存済みになったので候補のハンドルは消費済み。次工程は保存済みを起点にする。
      setPlanSaveHandle(undefined);
      setDraft(value.plan);
      setCandidateNote(undefined);
      setValidation(undefined);
      setApproval(undefined);
      setPrepareResult(undefined);
      setExecuteResult(undefined);
      // 耐久記録は applySaved では消さない。再読込後も同じ要求として照会する。
      setSelectedPageIds((value.plan.pages ?? []).map((page) => page.id));
      if (value.plan.source_document) {
        setDocument(value.plan.source_document);
        setRanges(value.plan.source_ranges ?? []);
      }
      setPlanTitle(value.plan.title ?? "");
      setMode(value.plan.mode);
      setRenderMethod(value.plan.render_method);
      setDialoguePolicy(value.plan.dialogue_policy);
    }
  }, []);

  const loadAll = useCallback(async () => {
    setBusy("load");
    setError(undefined);
    try {
      const [probe, savedPlan] = await Promise.all([
        client.probeAvailability(sequenceId).catch(() => undefined),
        client.getDrawingPlan(sequenceId),
      ]);
      if (probe) setAvailability(probe);
      applySaved(savedPlan);
    } catch (caught) {
      reportError("作画計画の読込", caught);
      setSaved(null);
    } finally {
      setBusy(undefined);
    }
  }, [client, sequenceId, applySaved, reportError]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [probe, savedPlan] = await Promise.all([
          client.probeAvailability(sequenceId).catch(() => undefined),
          client.getDrawingPlan(sequenceId),
        ]);
        if (cancelled) return;
        if (probe) setAvailability(probe);
        applySaved(savedPlan);
      } catch (caught) {
        if (!cancelled) {
          reportError("作画計画の読込", caught);
          setSaved(null);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [client, sequenceId, applySaved, reportError]);

  // 実行要求の耐久記録を復元する。scope が違う記録 (別 account / project)
  // は復元しない。計画の下書き保存には localStorage を使わない点は変わらない。
  const executionScopeRef = useRef(executionScope);
  executionScopeRef.current = executionScope;
  const executionScopeKey = JSON.stringify(executionScope ?? {});
  useEffect(() => {
    setDurableEntries(loadDurableExecutionEntries(executionRecordStorage(), sequenceId, executionScopeRef.current));
  }, [sequenceId, executionScopeKey]);

  useEffect(() => {
    if (!llmClient) return;
    let cancelled = false;
    llmClient
      .getAssistantCapabilities()
      .then((items) => {
        if (cancelled) return;
        setCapabilities(items);
        const preferred = items.find((item) => item.enabled && item.default) ?? items.find((item) => item.enabled);
        if (preferred) setCapabilityKey(preferred.key);
      })
      .catch(() => {
        if (!cancelled) setCapabilities([]);
      });
    return () => {
      cancelled = true;
    };
  }, [llmClient]);

  useEffect(() => {
    const catalogFn = imageGenerationApiClient?.getImageGenerationCatalog;
    if (!catalogFn) return;
    let cancelled = false;
    catalogFn
      .call(imageGenerationApiClient)
      .then((catalog) => {
        if (cancelled) return;
        setImageSelections(catalog.selections);
        setCatalogMetered(Boolean(catalog.requiresMeteredConfirmation));
        const preferred = catalog.selections.find((item) => item.available && item.defaultForProvider) ?? catalog.selections.find((item) => item.available);
        if (preferred) setImageModelSelectionId(preferred.imageModelSelectionId);
      })
      .catch(() => {
        if (!cancelled) setImageSelections([]);
      });
    return () => {
      cancelled = true;
    };
  }, [imageGenerationApiClient]);

  // 保存に送る実効下書き。タイトル・形式などの設定 state を下書きへ重ねたもので、
  // 未保存判定もこの形で行う (設定だけ変えた場合も未保存として扱う)。
  const effectiveDraft = useMemo<DrawingPlan>(
    () => ({
      ...draft,
      title: planTitle.trim() ? planTitle.trim() : draft.title,
      mode,
      render_method: renderMethod,
      dialogue_policy: dialoguePolicy,
      source_document: document ?? draft.source_document,
      source_ranges: ranges.length ? ranges : draft.source_ranges,
    }),
    [draft, planTitle, mode, renderMethod, dialoguePolicy, document, ranges],
  );

  const unsaved = useMemo(() => hasUnsavedPlanChanges(saved?.plan, effectiveDraft), [saved, effectiveDraft]);

  useEffect(() => {
    if (!unsaved) return;
    const handler = (event: BeforeUnloadEvent) => {
      event.preventDefault();
    };
    window.addEventListener("beforeunload", handler);
    return () => window.removeEventListener("beforeunload", handler);
  }, [unsaved]);

  // 計画入力が変わったら操作キーと保留ジョブを破棄する (古い入力の再送防止)。
  useEffect(() => {
    setPlanKey(undefined);
    setPendingJobId(undefined);
    setJobStatus(undefined);
    setPlanSaveHandle(undefined);
  }, [document, ranges, mode, renderMethod, dialoguePolicy, capabilityKey, egressApproved]);

  const selectedCapability = capabilities.find((item) => item.key === capabilityKey);
  const rangeCheck = useMemo(
    () => (document ? validateSourceRanges(document, ranges) : { valid: false, issues: [] }),
    [document, ranges],
  );
  const coverage = useMemo(() => (document ? manuscriptCoverage(document, ranges) : []), [document, ranges]);
  const summary = useMemo(() => summarizePlan(draft), [draft]);
  const decisionIssues = useMemo(() => validateAdaptationDecisions(draft), [draft]);
  const approvalStale = useMemo(
    () =>
      saved
        ? isApprovalStale(approval, saved.plan, saved.sequence_revision, {
            pageIds: selectedPageIds,
            imageModelSelectionId,
          })
        : true,
    [approval, saved, selectedPageIds, imageModelSelectionId],
  );
  const adoption = useMemo(() => (adoptionItems ? adoptionSummary(adoptionItems) : undefined), [adoptionItems]);

  // 現在の実行条件の fingerprint と、それに束ねた耐久記録。保存済み計画が
  // 無い間は未定義。fingerprint が変われば別の要求として区別する。
  const currentExecuteFingerprint = useMemo(
    () =>
      saved
        ? executeRequestFingerprint({
            sequenceId,
            sequenceRevision: saved.sequence_revision,
            planSha256: saved.plan_sha256,
            pageIds: selectedPageIds,
            imageModelSelectionId,
            renderMethod: saved.plan.render_method,
            confirm: !approvalStale || confirmNeeds,
            acceptMeteredGeneration: acceptMetered,
          })
        : undefined,
    [saved, sequenceId, selectedPageIds, imageModelSelectionId, approvalStale, confirmNeeds, acceptMetered],
  );
  const currentAttempt = useMemo(
    () =>
      currentExecuteFingerprint
        ? findDurableExecutionEntry(durableEntries, currentExecuteFingerprint)
        : undefined,
    [durableEntries, currentExecuteFingerprint],
  );

  const planningReady = availability?.planning === "registered";
  const prepareReady = availability?.prepare === "registered";
  const executeReady = availability?.execute === "registered";
  const planningUnknown = availability?.planning === "unknown";
  const prepareUnknown = availability?.prepare === "unknown";
  const executeUnknown = availability?.execute === "unknown";
  const endpointLabel = (state: DrawingPlanEndpointAvailability["planning"]): string =>
    state === "registered" ? "利用可" : state === "auth_error" ? "認可エラー" : state === "unknown" ? "未確定" : "未対応";

  const buildFromPaste = async () => {
    setError(undefined);
    try {
      const built = await buildManuscriptSourceDocument({
        workId,
        episodeId,
        title: episodeTitle || undefined,
        text: manuscriptText,
      });
      adoptDocument(built);
      setNotice("原稿を取り込みました。本文は改変していません。");
    } catch (caught) {
      reportError("原稿の取り込み", caught);
    }
  };

  const importDocument = () => {
    setError(undefined);
    try {
      const parsed: unknown = JSON.parse(importText);
      const recordValue = parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : {};
      if (recordValue.schema !== "manuscript_source.v1") {
        setError("取り込めるのは保存済みの manuscript_source.v1 全文だけです。preview の抜粋は使えません。");
        return;
      }
      adoptDocument(normalizeManuscriptSourceDocument(parsed));
      setNotice("保存済み原稿を取り込みました。");
    } catch {
      setError("原稿 JSON を読めませんでした。");
    }
  };

  const adoptDocument = (value: ManuscriptSourceDocument) => {
    setDocument(value);
    const fullRanges = value.passages
      .filter((passage) => passage.body_available && codePointLength(passage.text) > 0)
      .map((passage) => ({
        episode_id: passage.episode_id,
        start: 0,
        end: codePointLength(passage.text),
        text_sha256: passage.text_sha256,
      }));
    setRanges(fullRanges);
    setDraft((current) => ({
      ...createEmptyDrawingPlan({ sourceDocument: value, sourceRanges: fullRanges }),
      characters: current.characters,
      title: planTitle || current.title,
      mode,
      render_method: renderMethod,
      dialogue_policy: dialoguePolicy,
    }));
    setCandidateNote(undefined);
  };

  const runPlan = async (recoveryJobId?: string) => {
    if (!document || busy || authStopped) return;
    if (!rangeCheck.valid) {
      setError(rangeCheck.issues.map((issue) => issue.message).join(" "));
      return;
    }
    if (selectedCapability?.requiresExternalEgress && !egressApproved) {
      setError("選択した Provider は外部送信を伴います。外部送信の承認をチェックしてから生成してください。");
      return;
    }
    const key = planKey ?? createDrawingPlanOperationKey();
    setPlanKey(key);
    setBusy("plan");
    setError(undefined);
    try {
      const candidate: DrawingPlanCandidate = await client.planDrawingPlan(sequenceId, {
        // 復旧時は 201/202 が返した正式ハンドルを使う。新規生成時は保存済み起点。
        sequence_revision: recoveryJobId ? (planSaveHandle?.sequenceRevision ?? baseSequenceRevision) : baseSequenceRevision,
        source_document: document,
        source_ranges: ranges,
        characters: draft.characters,
        mode,
        render_method: renderMethod,
        dialogue_policy: dialoguePolicy,
        direction,
        ...(selectedCapability?.providerId ? { provider_id: selectedCapability.providerId } : {}),
        ...(selectedCapability?.modelId ? { model_id: selectedCapability.modelId } : {}),
        external_egress_approved: egressApproved,
        operation_idempotency_key: key,
        ...(planTitle.trim() ? { title: planTitle.trim() } : {}),
        ...(recoveryJobId ? { recovery_job_id: recoveryJobId } : {}),
      });
      setDraft(candidate.plan);
      setPlanSaveHandle({ sequenceRevision: candidate.sequence_revision });
      settleEndpoint("planning", true);
      setCandidateNote(
        `計画候補 (未保存) です。生成元: ${candidate.source?.provider_id ?? "サーバー既定"} / ${candidate.source?.model_id ?? "—"}。保存するまで採用済みの計画にはなりません。`,
      );
      setValidation(candidate.validation);
      setPendingJobId(undefined);
      setJobStatus(undefined);
      setNotice("計画候補を生成しました。内容を確認し、検証してから保存してください。");
    } catch (caught) {
      if (caught instanceof DrawingPlanApiError && caught.code === "drawing_plan_planning_pending") {
        setPendingJobId(caught.jobId);
        setJobStatus("処理中");
        const detailRevision =
          caught.detail && typeof caught.detail.sequence_revision === "number" ? caught.detail.sequence_revision : undefined;
        if (detailRevision !== undefined) setPlanSaveHandle({ sequenceRevision: detailRevision });
        settleEndpoint("planning", true);
        setNotice("計画生成は処理中です。ジョブの状態を確認してから復旧できます。盲目的な再送はしません。");
      } else {
        settleEndpointFromError("planning", caught);
        reportError("計画生成", caught);
      }
    } finally {
      setBusy(undefined);
    }
  };

  const checkJob = async () => {
    if (!pendingJobId || busy) return;
    setBusy("job");
    setError(undefined);
    try {
      const job = await client.getDrawingPlanJob(sequenceId, pendingJobId);
      setJobStatus(job.status);
      if (job.status === "succeeded") {
        setBusy(undefined);
        await runPlan(pendingJobId);
        return;
      }
      if (job.status === "failed" || job.status === "cancelled") {
        setNotice(`計画ジョブは ${job.status} でした。入力を変えて新しい操作キーで再生成できます。`);
        setPendingJobId(undefined);
        setPlanKey(undefined);
      }
    } catch (caught) {
      reportError("計画ジョブの確認", caught);
    } finally {
      setBusy(undefined);
    }
  };

  const runValidate = async () => {
    if (busy || authStopped) return;
    setBusy("validate");
    setError(undefined);
    try {
      const result = await client.validateDrawingPlan(sequenceId, draft);
      setValidation(result);
      setNotice(result.valid ? "検証で枠組みエラーはありませんでした。" : "検証で枠組みエラーが見つかりました。");
    } catch (caught) {
      reportError("計画の検証", caught);
    } finally {
      setBusy(undefined);
    }
  };

  const runSave = async () => {
    if (busy || authStopped) return;
    if (decisionIssues.length) {
      setError(decisionIssues.map((issue) => issue.message).join(" "));
      return;
    }
    setBusy("save");
    setError(undefined);
    try {
      const planToSave: DrawingPlan = effectiveDraft;
      // 保存前に、保存する計画の各ページへ対応する正式 Sequence 項目
      // `sqi_<page_id>` を用意する (新 B ゲートは対応項目のないページを
      // queue0 で拒否する)。項目追加は親の正式 Sequence CAS 更新で行い、
      // 親の canonical revision へ反映する。保存自体が Sequence revision
      // の CAS を要求するため、対応付けで進んだ revision を保存に使う。
      // 対応付けに失敗しても保存は止めない (再保存で再試行できる) が、
      // 残件として明示する。旧 6 画像の生成は経由しない。
      // 201/202 が返した正式ハンドルがあればそれを保存起点にする。なければ保存済み起点。
      let saveRevision = planSaveHandle?.sequenceRevision ?? baseSequenceRevision;
      let ensured: DrawingPlanPageItemsEnsureResult | undefined;
      if (onEnsurePlanPageItems) {
        try {
          ensured = await onEnsurePlanPageItems(
            (planToSave.pages ?? []).map((page) => ({ id: page.id, ordinal: page.ordinal })),
          );
          saveRevision = ensured.sequenceRevision;
        } catch (caught) {
          setError(
            `計画は保存しますが、ページ項目の対応付けに失敗しました (${caught instanceof Error ? caught.message : "対応付けに失敗しました"})。再保存で再試行できます。`,
          );
        }
      }
      const result = await client.saveDrawingPlan(sequenceId, {
        sequence_revision: saveRevision,
        plan: planToSave,
      });
      applySaved(result);
      setNotice(
        `計画を保存しました (計画 revision ${result.plan_revision})。` +
          (ensured && ensured.addedItemIds.length > 0
            ? ` ページ項目 ${ensured.addedItemIds.join("、")} を Sequence へ対応付けました (Sequence rev ${ensured.sequenceRevision})。`
            : ""),
      );
    } catch (caught) {
      if (caught instanceof DrawingPlanApiError && caught.code === "conflict") {
        setError("Sequence が変更されています (409)。再読込してから保存し直してください。入力中の計画は保持しています。");
      } else {
        reportError("計画の保存", caught);
      }
    } finally {
      setBusy(undefined);
    }
  };

  const runPrepare = async () => {
    if (busy || authStopped || !saved) return;
    setBusy("prepare");
    setError(undefined);
    setConfirmNeeds(false);
    try {
      const result = await client.prepareDrawingPlanExecution(sequenceId, {
        sequence_revision: saved.sequence_revision,
        page_ids: selectedPageIds,
        ...(imageModelSelectionId ? { image_model_selection_id: imageModelSelectionId } : {}),
        confirm: false,
        accept_metered_generation: acceptMetered,
      });
      setPrepareResult(result);
      settleEndpoint("prepare", true);
      setExecuteResult(undefined);
      setNotice("生成準備を確認しました。unsupported のページは実行できません。");
    } catch (caught) {
      settleEndpointFromError("prepare", caught);
      reportError("生成準備", caught);
    } finally {
      setBusy(undefined);
    }
  };

  const runExecute = async () => {
    if (busy || authStopped || !saved || !prepareResult) return;
    // 実行直前に prepare の pins と現在の条件の一致を検査する。
    // prepare の後に対象・画像モデルが変わっていたら古い prepare は使わない。
    const pins = {
      planSha256: saved.plan_sha256,
      planRevision: saved.plan_revision,
      sequenceRevision: saved.sequence_revision,
      pageIds: selectedPageIds,
      imageModelSelectionId,
    };
    if (!preparePinsMatch(prepareResult, pins)) {
      setError("生成準備 (prepare) の後に計画・対象ページ・画像モデルが変わっています。古い prepare は使いません。prepare をやり直してください。");
      return;
    }
    // 初回計画確認 (承認) を実行の confirm へ反映する。承認が有効なら
    // confirm=true で送り、警告 0 件でも needs_confirmation へ戻らない。
    const confirm = !approvalStale || confirmNeeds;
    const fingerprint =
      currentExecuteFingerprint ??
      executeRequestFingerprint({
        sequenceId,
        sequenceRevision: saved.sequence_revision,
        planSha256: saved.plan_sha256,
        pageIds: selectedPageIds,
        imageModelSelectionId,
        renderMethod: saved.plan.render_method,
        confirm,
        acceptMeteredGeneration: acceptMetered,
      });
    // 操作キーは耐久記録が唯一の根拠。送信前に scope + fingerprint へ
    // 束ねて保存し、保存できなければ送信しない。再表示/再認証後も同じ
    // fingerprint なら同じキーで照会する。scope が違えば再利用しない。
    const storage = executionRecordStorage();
    if (!storage) {
      setError("実行要求の記録を保存できません (この環境では記録領域が使えません)。結果不明時の再送防止ができないため、生成を実行しません。");
      return;
    }
    const storedEntries = loadDurableExecutionEntries(storage, sequenceId, executionScope);
    const stored = findDurableExecutionEntry(storedEntries, fingerprint);
    let operationKey: string;
    let nextEntries = storedEntries;
    if (stored) {
      operationKey = stored.operationKey;
      if (stored.unknown) {
        setNotice("前回の実行結果が不明なため、同じ操作キーで受領を照会します。新しい生成は再送しません。");
      }
    } else {
      if (storedEntries.some((entry) => entry.unknown)) {
        setNotice("前回の実行は結果不明のままです。条件が変わったため、これは別の要求として新しい操作キーで実行します。前回の結果は不明のまま残ります。");
      }
      operationKey = createDrawingPlanOperationKey();
      nextEntries = upsertDurableExecutionEntry(storedEntries, {
        fingerprint,
        operationKey,
        unknown: true,
        updatedAt: new Date().toISOString(),
      });
      if (!saveDurableExecutionEntries(storage, sequenceId, executionScope, nextEntries)) {
        setError("実行要求の記録を保存できませんでした。結果不明時の再送防止ができないため、生成を実行しません。");
        return;
      }
      setDurableEntries(nextEntries);
    }
    setBusy("execute");
    setError(undefined);
    try {
      const result = await client.executeDrawingPlan(sequenceId, {
        sequence_revision: saved.sequence_revision,
        page_ids: selectedPageIds,
        ...(imageModelSelectionId ? { image_model_selection_id: imageModelSelectionId } : {}),
        confirm,
        accept_metered_generation: acceptMetered,
        operation_idempotency_key: operationKey,
      });
      const resolvedEntries = upsertDurableExecutionEntry(nextEntries, {
        fingerprint,
        operationKey,
        unknown: result.status === "unknown",
        updatedAt: new Date().toISOString(),
      });
      // 結果の反映は best effort。送信前の記録が unknown で残っていても、
      // 次の実行は同じキーで照会するため安全側に倒れる。
      saveDurableExecutionEntries(storage, sequenceId, executionScope, resolvedEntries);
      setDurableEntries(resolvedEntries);
      setExecuteResult(result);
      settleEndpoint("execute", true);
      setNotice(executeResultNotice(result));
    } catch (caught) {
      settleEndpointFromError("execute", caught);
      if (caught instanceof DrawingPlanApiError && caught.code === "conflict") {
        const prunedEntries = removeDurableExecutionEntry(nextEntries, fingerprint);
        saveDurableExecutionEntries(storage, sequenceId, executionScope, prunedEntries);
        setDurableEntries(prunedEntries);
        setError("計画または Sequence が変更されています (409)。再読込し、承認と準備をやり直してください。結果不明の再送はしません。");
      } else if (caught instanceof DrawingPlanApiError && (caught.code === "unauthorized" || caught.code === "forbidden")) {
        reportError("生成実行", caught);
      } else {
        // 応答が得られなかった場合は結果不明として、同じ fingerprint と
        // 操作キーを保持する (次の実行は照会になる)。
        const markedEntries = upsertDurableExecutionEntry(nextEntries, {
          fingerprint,
          operationKey,
          unknown: true,
          updatedAt: new Date().toISOString(),
        });
        saveDurableExecutionEntries(storage, sequenceId, executionScope, markedEntries);
        setDurableEntries(markedEntries);
        setError("生成実行の結果が不明です。再送はしていません。同じ条件のまま実行すると、同じ操作キーで受領を照会します。");
      }
    } finally {
      setBusy(undefined);
    }
  };

  const updateDraft = (updater: (plan: DrawingPlan) => DrawingPlan) => {
    setDraft((current) => updater(current));
    setValidation(undefined);
  };

  const updatePage = (pageId: string, patch: Partial<DrawingPlanPage>) =>
    updateDraft((plan) => ({ ...plan, pages: (plan.pages ?? []).map((page) => (page.id === pageId ? { ...page, ...patch } : page)) }));

  const updatePanel = (pageId: string, panelId: string, patch: Partial<DrawingPlanPanel>) =>
    updateDraft((plan) => ({
      ...plan,
      pages: (plan.pages ?? []).map((page) =>
        page.id === pageId
          ? { ...page, panels: (page.panels ?? []).map((panel) => (panel.id === panelId ? { ...panel, ...patch } : panel)) }
          : page,
      ),
    }));

  const searchCatalog = async () => {
    if (!characterCatalogClient || busy) return;
    setBusy("catalog");
    try {
      const result = await characterCatalogClient.listCharacters({ query: catalogQuery, limit: 20 });
      setCatalogResults(result.items);
    } catch (caught) {
      reportError("人物カタログの検索", caught);
    } finally {
      setBusy(undefined);
    }
  };

  const addCatalogCharacter = (character: CatalogCharacter) => {
    updateDraft((plan) => {
      if ((plan.characters ?? []).some((item) => item.id === character.characterId)) return plan;
      return {
        ...plan,
        characters: [...(plan.characters ?? []), { id: character.characterId, name: character.name }],
      };
    });
  };

  const executeBlockReason = (): string | undefined => {
    if (!executeReady && !executeUnknown) return "実行 API は未登録です。";
    if (!saved) return "保存済み計画がありません。";
    if (unsaved) return "未保存の変更があります。保存してから実行してください。";
    if (approvalStale) return "初回計画確認が古くなっています。現在の計画で再確認してください。";
    if (!selectedPageIds.length) return "対象ページを選んでください。";
    if (!prepareResult) return "先に生成準備 (prepare) を確認してください。";
    if (
      !preparePinsMatch(prepareResult, {
        planSha256: saved.plan_sha256,
        planRevision: saved.plan_revision,
        sequenceRevision: saved.sequence_revision,
        pageIds: selectedPageIds,
        imageModelSelectionId,
      })
    )
      return "生成準備 (prepare) が現在の計画・対象ページ・画像モデルと一致しません。prepare をやり直してください。";
    if ((prepareResult.needs_confirmation?.length ?? 0) > 0 && !confirmNeeds) return "要確認事項への確認が必要です。";
    if (catalogMetered && !acceptMetered) return "従量生成への同意が必要です。";
    return undefined;
  };
  const executeBlocked = executeBlockReason();

  return (
    <Panel className="drawing-plan-workspace" aria-label="作画計画">
      <div className="drawing-plan-heading">
        <div>
          <h3>作画計画</h3>
          <p>原稿から漫画/挿絵の計画を作り、この Storyboard へ保存します。既存の短文生成経路とは別の追加導線です。</p>
        </div>
        <div className="drawing-plan-badges">
          {saved === undefined ? (
            <Badge tone="quiet">読込中</Badge>
          ) : saved ? (
            <Badge tone="ready">保存済み rev {saved.plan_revision}</Badge>
          ) : (
            <Badge tone="warning">未保存</Badge>
          )}
          {unsaved && saved ? <Badge tone="warning">未保存の変更あり</Badge> : null}
          {availability ? (
            <>
              <Badge tone={planningReady ? "ready" : "quiet"}>計画生成: {endpointLabel(availability.planning)}</Badge>
              <Badge tone={prepareReady ? "ready" : "quiet"}>生成準備: {endpointLabel(availability.prepare)}</Badge>
              <Badge tone={executeReady ? "ready" : "quiet"}>生成実行: {endpointLabel(availability.execute)}</Badge>
            </>
          ) : null}
        </div>
      </div>

      {authStopped && <Notice tone="danger" role="alert">認可エラーのため停止中です。対象: {authStopped}。権限を確認してから再読込してください。</Notice>}
      {error && <Notice tone="danger" role="alert">{error}</Notice>}
      {notice && <Notice>{notice}</Notice>}
      {candidateNote && <Notice tone="warning">{candidateNote}</Notice>}

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-manuscript-title">
        <h4 id="drawing-plan-manuscript-title">原稿</h4>
        <div className="drawing-plan-grid">
          <Field label="作品 ID (ローカル入力用)">
            <Input aria-label="作品 ID" value={workId} onChange={(event) => setWorkId(event.target.value)} />
          </Field>
          <Field label="章 ID">
            <Input aria-label="章 ID" value={episodeId} onChange={(event) => setEpisodeId(event.target.value)} />
          </Field>
          <Field label="章タイトル (任意)">
            <Input aria-label="章タイトル" value={episodeTitle} onChange={(event) => setEpisodeTitle(event.target.value)} />
          </Field>
        </div>
        <Field label="原稿の全文 (貼り付け。本文は改変しません)">
          <Textarea aria-label="原稿の全文" rows={8} value={manuscriptText} onChange={(event) => setManuscriptText(event.target.value)} />
        </Field>
        <div className="drawing-plan-actions">
          <Button variant="primary" disabled={!manuscriptText || busy !== undefined} onClick={() => void buildFromPaste()}>
            原稿を取り込む
          </Button>
          <span className="drawing-plan-hint">版は本文の SHA-256 で確定します。範囲はコードポイント単位です。</span>
        </div>
        <Field label="保存済み manuscript_source.v1 の取り込み (任意。86 の保存済み全文だけ。抜粋は不可)">
          <Textarea aria-label="保存済み原稿 JSON" rows={3} value={importText} onChange={(event) => setImportText(event.target.value)} />
        </Field>
        <div className="drawing-plan-actions">
          <Button disabled={!importText.trim() || busy !== undefined} onClick={importDocument}>
            保存済み原稿を取り込む
          </Button>
        </div>
        {document && (
          <div className="drawing-plan-document">
            <p>
              work: {document.work_id} / snapshot: {shortSha(document.snapshot_sha256)}
            </p>
            <ul>
              {document.passages.map((passage) => (
                <li key={passage.episode_id}>
                  {passage.episode_id}「{passage.title ?? ""}」 rev {passage.current_rev_no ?? "—"}: {codePointLength(passage.text)} 文字
                  {passage.body_available ? "" : " (本文なし)"}
                  <Button
                    className="drawing-plan-inline-button"
                    disabled={busy !== undefined}
                    onClick={() =>
                      setRanges((current) => [
                        ...current,
                        {
                          episode_id: passage.episode_id,
                          start: 0,
                          end: codePointLength(passage.text),
                          text_sha256: passage.text_sha256,
                        },
                      ])
                    }
                  >
                    全文を範囲に追加
                  </Button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {document && (
          <div className="drawing-plan-ranges">
            <h5>対象範囲</h5>
            {ranges.length === 0 && <p className="drawing-plan-hint">範囲がありません。「全文を範囲に追加」か下の追加ボタンで指定します。</p>}
            {ranges.map((range, index) => (
              <div className="drawing-plan-range-row" key={`${range.episode_id}-${index}`}>
                <Select
                  aria-label={`範囲 ${index + 1} の章`}
                  value={range.episode_id}
                  onChange={(event) => {
                    const passage = document.passages.find((item) => item.episode_id === event.target.value);
                    if (!passage) return;
                    setRanges((current) =>
                      current.map((item, itemIndex) =>
                        itemIndex === index ? { episode_id: passage.episode_id, start: 0, end: codePointLength(passage.text), text_sha256: passage.text_sha256 } : item,
                      ),
                    );
                  }}
                >
                  {document.passages.map((passage) => (
                    <option key={passage.episode_id} value={passage.episode_id}>
                      {passage.episode_id}
                    </option>
                  ))}
                </Select>
                <NumberInput
                  aria-label={`範囲 ${index + 1} の開始`}
                  value={range.start}
                  onChange={(event) => {
                    const value = Number.parseInt(event.target.value, 10);
                    setRanges((current) => current.map((item, itemIndex) => (itemIndex === index ? { ...item, start: Number.isNaN(value) ? 0 : value } : item)));
                  }}
                />
                <NumberInput
                  aria-label={`範囲 ${index + 1} の終了`}
                  value={range.end}
                  onChange={(event) => {
                    const value = Number.parseInt(event.target.value, 10);
                    setRanges((current) => current.map((item, itemIndex) => (itemIndex === index ? { ...item, end: Number.isNaN(value) ? 0 : value } : item)));
                  }}
                />
                <span className="drawing-plan-excerpt">{sliceSourceRange(document, range).slice(0, 40)}</span>
                <Button disabled={busy !== undefined} onClick={() => setRanges((current) => current.filter((_, itemIndex) => itemIndex !== index))}>
                  削除
                </Button>
              </div>
            ))}
            {!rangeCheck.valid &&
              rangeCheck.issues.map((issue) => (
                <p key={`${issue.index}-${issue.code}`} className="drawing-plan-issue">
                  {issue.message}
                </p>
              ))}
            <ul className="drawing-plan-coverage">
              {coverage.map((item) => (
                <li key={item.episode_id}>
                  {item.episode_id}: 選択 {item.selected_chars} / 全 {item.total_chars} 文字 (未処理 {item.unprocessed_chars}
                  {item.overlap_chars ? `、重複 ${item.overlap_chars}` : ""})
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-settings-title">
        <h4 id="drawing-plan-settings-title">計画の設定と生成</h4>
        <div className="drawing-plan-grid">
          <Field label="計画タイトル">
            <Input aria-label="計画タイトル" value={planTitle} onChange={(event) => setPlanTitle(event.target.value)} />
          </Field>
          <Field label="形式">
            <Select aria-label="形式" value={mode} onChange={(event) => setMode(event.target.value as DrawingPlanMode)}>
              <option value="manga">漫画</option>
              <option value="illustration">挿絵</option>
            </Select>
          </Field>
          <Field label="描画方式">
            <Select aria-label="描画方式" value={renderMethod} onChange={(event) => setRenderMethod(event.target.value as DrawingPlanRenderMethod)}>
              <option value="page_direct">ページ直接</option>
              <option value="individual_panels">コマ個別</option>
            </Select>
          </Field>
          <Field label="台詞の方針">
            <Select aria-label="台詞の方針" value={dialoguePolicy} onChange={(event) => setDialoguePolicy(event.target.value as DrawingPlanDialoguePolicy)}>
              <option value="faithful">faithful (既定)</option>
              <option value="preserve_all">preserve_all (全量保持)</option>
            </Select>
          </Field>
          <Field label="追加の方向性 (任意)">
            <Input aria-label="追加の方向性" value={direction} onChange={(event) => setDirection(event.target.value)} />
          </Field>
        </div>
        {llmClient ? (
          <Field label="文章 Provider / モデル (既存 LLM capabilities から選択)">
            <Select aria-label="文章 Provider" value={capabilityKey} onChange={(event) => setCapabilityKey(event.target.value)}>
              <option value="">サーバー既定</option>
              {capabilities
                .filter((item) => item.enabled)
                .map((item) => (
                  <option key={item.key} value={item.key}>
                    {item.label} ({item.providerId ?? "—"} / {item.modelId ?? "—"})
                  </option>
                ))}
            </Select>
          </Field>
        ) : (
          <p className="drawing-plan-hint">文章 Provider の一覧は未接続です。計画生成はサーバー既定の Provider で行います。</p>
        )}
        {selectedCapability?.requiresExternalEgress && (
          <Checkbox
            label="この Provider は外部送信を伴います。原稿の対象範囲だけを送信することを承認します。"
            checked={egressApproved}
            onChange={(event) => setEgressApproved(event.target.checked)}
          />
        )}
        <div className="drawing-plan-actions">
          <Button
            variant="primary"
            loading={busy === "plan"}
            disabled={!(planningReady || planningUnknown) || !document || !rangeCheck.valid || busy !== undefined || Boolean(authStopped)}
            onClick={() => void runPlan()}
          >
            計画を生成
          </Button>
          {!planningReady && planningUnknown && <span className="drawing-plan-hint">計画生成 API の登録状態は未確定です。操作を実行すると、その正式な応答で登録状態が確定します。保存・検証は利用できます。</span>}
          {!planningReady && !planningUnknown && <span className="drawing-plan-hint">計画生成 API は未対応 (未登録) のため無効です。保存・検証は利用できます。</span>}
          {pendingJobId && (
            <>
              <span>処理中のジョブ: {pendingJobId} ({jobStatus ?? "不明"})</span>
              <Button loading={busy === "job"} disabled={busy !== undefined} onClick={() => void checkJob()}>
                ジョブの状態を確認
              </Button>
            </>
          )}
        </div>
      </section>

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-characters-title">
        <h4 id="drawing-plan-characters-title">人物</h4>
        {(draft.characters ?? []).map((character, index) => (
          <div className="drawing-plan-character-row" key={`${character.id}-${index}`}>
            <Input
              aria-label={`人物 ${index + 1} の ID`}
              value={character.id}
              onChange={(event) =>
                updateDraft((plan) => ({
                  ...plan,
                  characters: (plan.characters ?? []).map((item, itemIndex) => (itemIndex === index ? { ...item, id: event.target.value } : item)),
                }))
              }
            />
            <Input
              aria-label={`人物 ${index + 1} の名前`}
              value={character.name ?? ""}
              onChange={(event) =>
                updateDraft((plan) => ({
                  ...plan,
                  characters: (plan.characters ?? []).map((item, itemIndex) => (itemIndex === index ? { ...item, name: event.target.value } : item)),
                }))
              }
            />
            <Input
              aria-label={`人物 ${index + 1} の外見`}
              value={character.appearance ?? ""}
              onChange={(event) =>
                updateDraft((plan) => ({
                  ...plan,
                  characters: (plan.characters ?? []).map((item, itemIndex) => (itemIndex === index ? { ...item, appearance: event.target.value } : item)),
                }))
              }
            />
            <Button
              disabled={busy !== undefined}
              onClick={() => updateDraft((plan) => ({ ...plan, characters: (plan.characters ?? []).filter((_, itemIndex) => itemIndex !== index) }))}
            >
              削除
            </Button>
          </div>
        ))}
        <div className="drawing-plan-actions">
          <Button
            disabled={busy !== undefined}
            onClick={() =>
              updateDraft((plan) => ({ ...plan, characters: [...(plan.characters ?? []), { id: nextId("ch"), name: "", appearance: "" }] }))
            }
          >
            人物を追加
          </Button>
          <span className="drawing-plan-hint">作中の人物 ID はここで定義します。各コマの登場 ID とは別です。素材のない新しい人物も作れます。</span>
        </div>
        {characterCatalogClient && (
          <div className="drawing-plan-catalog">
            <div className="drawing-plan-actions">
              <Input aria-label="人物カタログ検索" value={catalogQuery} onChange={(event) => setCatalogQuery(event.target.value)} placeholder="登録人物を検索" />
              <Button loading={busy === "catalog"} disabled={busy !== undefined} onClick={() => void searchCatalog()}>
                検索
              </Button>
            </div>
            {catalogResults.length > 0 && (
              <ul>
                {catalogResults.map((item) => (
                  <li key={item.characterId}>
                    {item.name} ({item.characterId})
                    <Button className="drawing-plan-inline-button" disabled={busy !== undefined} onClick={() => addCatalogCharacter(item)}>
                      人物に追加
                    </Button>
                  </li>
                ))}
              </ul>
            )}
            <p className="drawing-plan-hint">カタログからは ID と名前だけを取り込みます。登録プロンプト本文は表示しません。</p>
          </div>
        )}
      </section>

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-editor-title">
        <h4 id="drawing-plan-editor-title">計画の確認と編集</h4>
        <p className="drawing-plan-hint">
          ページ {summary.pages} / コマ {summary.panels} / 台詞 {summary.dialogues} / 人物 {summary.characters} / 発話 {summary.utterances}
          {summary.unconfirmedUtterances ? ` / 未確認の発話 ${summary.unconfirmedUtterances}` : ""}
        </p>
        {(draft.pages ?? []).map((page, pageIndex) => (
          <div className="drawing-plan-page" key={page.id}>
            <div className="drawing-plan-page-heading">
              <strong>ページ {page.ordinal}</strong>
              <Select
                aria-label={`ページ ${page.ordinal} の読み方向`}
                value={page.reading_direction ?? "rtl"}
                onChange={(event) => updatePage(page.id, { reading_direction: event.target.value as DrawingPlanPage["reading_direction"] })}
              >
                <option value="rtl">右から左</option>
                <option value="ltr">左から右</option>
              </Select>
              <Input
                aria-label={`ページ ${page.ordinal} のレイアウト`}
                value={page.layout ?? ""}
                onChange={(event) => updatePage(page.id, { layout: event.target.value })}
                placeholder="レイアウト"
              />
              <Button
                disabled={busy !== undefined}
                onClick={() => updateDraft((plan) => ({ ...plan, pages: (plan.pages ?? []).filter((item) => item.id !== page.id) }))}
              >
                ページを削除
              </Button>
            </div>
            {(page.panels ?? []).map((panel, panelIndex) => (
              <div className="drawing-plan-panel" key={panel.id}>
                <div className="drawing-plan-panel-heading">
                  <span>
                    コマ {panel.reading_order} ({panel.id})
                  </span>
                  <Button
                    disabled={busy !== undefined}
                    onClick={() =>
                      updateDraft((plan) => ({
                        ...plan,
                        pages: (plan.pages ?? []).map((item) =>
                          item.id === page.id ? { ...item, panels: (item.panels ?? []).filter((entry) => entry.id !== panel.id) } : item,
                        ),
                      }))
                    }
                  >
                    コマを削除
                  </Button>
                </div>
                <div className="drawing-plan-grid">
                  <Field label="目的">
                    <Input aria-label={`コマ ${panel.id} の目的`} value={panel.purpose ?? ""} onChange={(event) => updatePanel(page.id, panel.id, { purpose: event.target.value })} />
                  </Field>
                  <Field label="描く一瞬">
                    <Input aria-label={`コマ ${panel.id} の描く一瞬`} value={panel.instant ?? ""} onChange={(event) => updatePanel(page.id, panel.id, { instant: event.target.value })} />
                  </Field>
                  <Field label="構図・配置">
                    <Input aria-label={`コマ ${panel.id} の構図`} value={panel.composition ?? ""} onChange={(event) => updatePanel(page.id, panel.id, { composition: event.target.value })} />
                  </Field>
                </div>
                {(panel.appearances ?? []).map((appearance, appearanceIndex) => (
                  <div className="drawing-plan-appearance-row" key={appearance.id}>
                    <Select
                      aria-label={`登場 ${appearance.id} の人物`}
                      value={appearance.character_id}
                      onChange={(event) => {
                        const patch: DrawingPlanAppearance = { ...appearance, character_id: event.target.value };
                        updatePanel(page.id, panel.id, {
                          appearances: (panel.appearances ?? []).map((item, itemIndex) => (itemIndex === appearanceIndex ? patch : item)),
                        });
                      }}
                    >
                      <option value="">人物を選択</option>
                      {(draft.characters ?? []).map((character) => (
                        <option key={character.id} value={character.id}>
                          {character.name || character.id}
                        </option>
                      ))}
                    </Select>
                    <Input aria-label={`登場 ${appearance.id} の行動`} value={appearance.action ?? ""} placeholder="行動"
                      onChange={(event) => updatePanel(page.id, panel.id, { appearances: (panel.appearances ?? []).map((item, itemIndex) => (itemIndex === appearanceIndex ? { ...item, action: event.target.value } : item)) })} />
                    <Input aria-label={`登場 ${appearance.id} の表情`} value={appearance.expression ?? ""} placeholder="表情"
                      onChange={(event) => updatePanel(page.id, panel.id, { appearances: (panel.appearances ?? []).map((item, itemIndex) => (itemIndex === appearanceIndex ? { ...item, expression: event.target.value } : item)) })} />
                    <Input aria-label={`登場 ${appearance.id} の配置`} value={appearance.placement ?? ""} placeholder="配置"
                      onChange={(event) => updatePanel(page.id, panel.id, { appearances: (panel.appearances ?? []).map((item, itemIndex) => (itemIndex === appearanceIndex ? { ...item, placement: event.target.value } : item)) })} />
                    <Button disabled={busy !== undefined} onClick={() => updatePanel(page.id, panel.id, { appearances: (panel.appearances ?? []).filter((_, itemIndex) => itemIndex !== appearanceIndex) })}>
                      削除
                    </Button>
                  </div>
                ))}
                <Button
                  disabled={busy !== undefined}
                  onClick={() =>
                    updatePanel(page.id, panel.id, {
                      appearances: [...(panel.appearances ?? []), { id: nextId("ap"), character_id: draft.characters?.[0]?.id ?? "" }],
                    })
                  }
                >
                  登場を追加
                </Button>
                {(panel.dialogues ?? []).map((dialogue, dialogueIndex) => (
                  <div className="drawing-plan-dialogue-row" key={dialogue.id}>
                    <Input aria-label={`台詞 ${dialogue.id} の本文`} value={dialogue.text}
                      onChange={(event) => updatePanel(page.id, panel.id, { dialogues: (panel.dialogues ?? []).map((item, itemIndex) => (itemIndex === dialogueIndex ? { ...item, text: event.target.value } : item)) })} />
                    <Select aria-label={`台詞 ${dialogue.id} の種別`} value={dialogue.kind ?? "unknown"}
                      onChange={(event) => updatePanel(page.id, panel.id, { dialogues: (panel.dialogues ?? []).map((item, itemIndex) => (itemIndex === dialogueIndex ? { ...item, kind: event.target.value as DrawingPlanDialogue["kind"] } : item)) })}>
                      <option value="spoken">発話</option>
                      <option value="inner">内心</option>
                      <option value="quotation">引用</option>
                      <option value="unknown">不明</option>
                    </Select>
                    <Select aria-label={`台詞 ${dialogue.id} の話者`} value={dialogue.speaker_character_id ?? "__unknown__"}
                      onChange={(event) => updatePanel(page.id, panel.id, { dialogues: (panel.dialogues ?? []).map((item, itemIndex) => (itemIndex === dialogueIndex ? { ...item, speaker_character_id: event.target.value === "__unknown__" ? null : event.target.value } : item)) })}>
                      <option value="__unknown__">話者不明</option>
                      {(draft.characters ?? []).map((character) => (
                        <option key={character.id} value={character.id}>
                          {character.name || character.id}
                        </option>
                      ))}
                    </Select>
                    <Input aria-label={`台詞 ${dialogue.id} の配置`} value={dialogue.placement ?? ""} placeholder="配置"
                      onChange={(event) => updatePanel(page.id, panel.id, { dialogues: (panel.dialogues ?? []).map((item, itemIndex) => (itemIndex === dialogueIndex ? { ...item, placement: event.target.value } : item)) })} />
                    <Button disabled={busy !== undefined} onClick={() => updatePanel(page.id, panel.id, { dialogues: (panel.dialogues ?? []).filter((_, itemIndex) => itemIndex !== dialogueIndex) })}>
                      削除
                    </Button>
                  </div>
                ))}
                <Button
                  disabled={busy !== undefined}
                  onClick={() => updatePanel(page.id, panel.id, { dialogues: [...(panel.dialogues ?? []), { id: nextId("d"), text: "", kind: "spoken", speaker_character_id: null }] })}
                >
                  台詞を追加
                </Button>
                <span className="drawing-plan-hint">コマ {panelIndex + 1}</span>
              </div>
            ))}
            <Button
              disabled={busy !== undefined}
              onClick={() =>
                updatePage(page.id, {
                  panels: [
                    ...(page.panels ?? []),
                    { id: nextId("pn"), reading_order: (page.panels ?? []).length + 1, appearances: [], dialogues: [], source_ranges: [] },
                  ],
                })
              }
            >
              コマを追加
            </Button>
            <span className="drawing-plan-hint">ページ {pageIndex + 1}</span>
          </div>
        ))}
        <div className="drawing-plan-actions">
          <Button
            disabled={busy !== undefined}
            onClick={() =>
              updateDraft((plan) => ({
                ...plan,
                pages: [...(plan.pages ?? []), { id: nextId("pg"), ordinal: (plan.pages ?? []).length + 1, reading_direction: "rtl", panels: [] }],
              }))
            }
          >
            ページを追加
          </Button>
        </div>
        {(draft.utterances ?? []).length > 0 && (
          <div className="drawing-plan-utterances">
            <h5>発話一覧 (原文対応)</h5>
            <ul>
              {(draft.utterances ?? []).map((utterance) => (
                <li key={utterance.id}>
                  {utterance.id}: {utterance.kind ?? "unknown"} / 話者 {utterance.speaker_character_id ?? "不明"} / {utterance.text ?? ""}
                </li>
              ))}
            </ul>
            {(draft.unconfirmed_utterances ?? []).length > 0 && (
              <p className="drawing-plan-issue">
                未確認の発話:{" "}
                {(draft.unconfirmed_utterances ?? []).map((entry) => (entry.reason ? `${entry.utterance_id}: ${entry.reason}` : entry.utterance_id)).join(" / ")}
                。発話一覧全体の確認は未完了です。
              </p>
            )}
          </div>
        )}
        <div className="drawing-plan-decisions">
          <h5>翻案の判断 (省略・短縮・統合・追加には理由が必要)</h5>
          {(draft.adaptation_decisions ?? []).map((decision, index) => (
            <div className="drawing-plan-decision-row" key={decision.id}>
              <Select
                aria-label={`翻案 ${decision.id} の種別`}
                value={decision.action}
                onChange={(event) =>
                  updateDraft((plan) => ({
                    ...plan,
                    adaptation_decisions: (plan.adaptation_decisions ?? []).map((item, itemIndex) =>
                      itemIndex === index ? { ...item, action: event.target.value as DrawingPlanAdaptationDecision["action"] } : item,
                    ),
                  }))
                }
              >
                <option value="preserve">保持</option>
                <option value="shorten">短縮</option>
                <option value="merge">統合</option>
                <option value="omit">省略</option>
                <option value="addition">追加</option>
              </Select>
              <Input
                aria-label={`翻案 ${decision.id} の理由`}
                value={decision.reason ?? ""}
                placeholder="理由"
                onChange={(event) =>
                  updateDraft((plan) => ({
                    ...plan,
                    adaptation_decisions: (plan.adaptation_decisions ?? []).map((item, itemIndex) =>
                      itemIndex === index ? { ...item, reason: event.target.value } : item,
                    ),
                  }))
                }
              />
              <Button
                disabled={busy !== undefined}
                onClick={() => updateDraft((plan) => ({ ...plan, adaptation_decisions: (plan.adaptation_decisions ?? []).filter((_, itemIndex) => itemIndex !== index) }))}
              >
                削除
              </Button>
            </div>
          ))}
          <Button
            disabled={busy !== undefined}
            onClick={() =>
              updateDraft((plan) => ({
                ...plan,
                adaptation_decisions: [...(plan.adaptation_decisions ?? []), { id: nextId("ad"), action: "preserve", source_ranges: [], utterance_ids: [], target_ids: [] }],
              }))
            }
          >
            翻案を追加
          </Button>
          {decisionIssues.map((issue) => (
            <p key={issue.id} className="drawing-plan-issue">
              {issue.message}
            </p>
          ))}
        </div>
      </section>

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-save-title">
        <h4 id="drawing-plan-save-title">検証と保存</h4>
        <div className="drawing-plan-actions">
          <Button loading={busy === "validate"} disabled={busy !== undefined || Boolean(authStopped)} onClick={() => void runValidate()}>
            検証する
          </Button>
          <Button variant="primary" loading={busy === "save"} disabled={busy !== undefined || Boolean(authStopped)} onClick={() => void runSave()}>
            保存する
          </Button>
          <Button loading={busy === "load"} disabled={busy !== undefined} onClick={() => void loadAll()}>
            再読込
          </Button>
          {unsaved && <Badge tone="warning">未保存の変更があります (正式保存はサーバー保存だけです)</Badge>}
          {saved && <span className="drawing-plan-hint">保存済み SHA: {shortSha(saved.plan_sha256)} / Sequence rev {saved.sequence_revision}</span>}
        </div>
        {validation && (
          <div className="drawing-plan-validation">
            {validation.valid ? (
              <p>枠組みエラーはありません。</p>
            ) : (
              <ul>
                {validation.errors.map((issue, index) => (
                  <li key={index} className="drawing-plan-issue">
                    {issue.path ? `${issue.path}: ` : ""}
                    {issue.message}
                  </li>
                ))}
              </ul>
            )}
            {(validation.needs_confirmation ?? []).length > 0 && (
              <>
                <h5>要確認事項</h5>
                <ul>
                  {validation.needs_confirmation.map((issue, index) => (
                    <li key={index}>
                      {issue.path ? `${issue.path}: ` : ""}
                      {issue.message}
                    </li>
                  ))}
                </ul>
              </>
            )}
          </div>
        )}
      </section>

      <section className="drawing-plan-section" aria-labelledby="drawing-plan-execute-title">
        <h4 id="drawing-plan-execute-title">生成 (対象ページ・能力確認・初回確認)</h4>
        {!saved && <p className="drawing-plan-hint">保存済み計画があると生成できます。</p>}
        {saved && (
          <>
            <div className="drawing-plan-pages-select">
              {(saved.plan.pages ?? []).map((page) => (
                <Checkbox
                  key={page.id}
                  label={`ページ ${page.ordinal}`}
                  checked={selectedPageIds.includes(page.id)}
                  onChange={(event) =>
                    setSelectedPageIds((current) => (event.target.checked ? [...current, page.id] : current.filter((id) => id !== page.id)))
                  }
                />
              ))}
            </div>
            {imageSelections.length > 0 ? (
              <Field label="画像モデル (既存カタログから選択)">
                <Select aria-label="画像モデル" value={imageModelSelectionId} onChange={(event) => setImageModelSelectionId(event.target.value)}>
                  <option value="">選択してください</option>
                  {imageSelections.map((selection) => (
                    <option key={selection.imageModelSelectionId} value={selection.imageModelSelectionId} disabled={!selection.available}>
                      {selection.label}
                      {selection.available ? "" : " (利用不可)"}
                    </option>
                  ))}
                </Select>
              </Field>
            ) : (
              <Field label="画像モデル選択 ID (カタログ未接続のため手入力)">
                <Input aria-label="画像モデル選択 ID" value={imageModelSelectionId} onChange={(event) => setImageModelSelectionId(event.target.value)} />
              </Field>
            )}
            <div className="drawing-plan-actions">
              <Button loading={busy === "prepare"} disabled={!(prepareReady || prepareUnknown) || busy !== undefined || Boolean(authStopped)} onClick={() => void runPrepare()}>
                生成準備を確認 (prepare)
              </Button>
              {!prepareReady && prepareUnknown && <span className="drawing-plan-hint">prepare API の登録状態は未確定です。操作を実行すると、その正式な応答で登録状態が確定します。</span>}
              {!prepareReady && !prepareUnknown && <span className="drawing-plan-hint">prepare API は未対応 (未登録) です。能力は未確認として実行できません。</span>}
            </div>
            {prepareResult && (
              <div className="drawing-plan-prepare">
                <p>
                  準備結果: {prepareResult.status} / 計画 SHA {shortSha(prepareResult.plan_sha256)} / モデル {prepareResult.provider_id ?? "—"} / {prepareResult.provider_model_id ?? "—"}
                </p>
                <ul>
                  {prepareResult.pages.map((page, index) => (
                    <li key={`${page.page_id ?? page.target_id ?? index}`}>
                      {page.page_id ?? page.target_id}: {page.status}
                      {page.status === "unsupported" && page.error?.message ? ` — ${page.error.message}` : ""}
                      {page.error?.message && page.status !== "unsupported" ? ` — ${page.error.message}` : ""}
                    </li>
                  ))}
                </ul>
                {(prepareResult.needs_confirmation ?? []).length > 0 && (
                  <>
                    <ul>
                      {prepareResult.needs_confirmation?.map((issue, index) => (
                        <li key={index}>{issue.message}</li>
                      ))}
                    </ul>
                    <Checkbox label="要確認事項を確認しました" checked={confirmNeeds} onChange={(event) => setConfirmNeeds(event.target.checked)} />
                  </>
                )}
              </div>
            )}
            <div className="drawing-plan-approval">
              {approvalStale ? (
                <>
                  <p className="drawing-plan-hint">
                    初回計画確認が必要です。対象: 計画 SHA {shortSha(saved.plan_sha256)} / 計画 rev {saved.plan_revision} / Sequence rev {saved.sequence_revision} / 対象{" "}
                    {selectedPageIds.length} ページ / 画像モデル {imageModelSelectionId || "未選択"} / 方式 {saved.plan.render_method}。
                  </p>
                  <Button
                    disabled={busy !== undefined || unsaved}
                    onClick={() =>
                      setApproval(
                        createDrawingPlanApproval({
                          planRevision: saved.plan_revision,
                          planSha256: saved.plan_sha256,
                          sequenceRevision: saved.sequence_revision,
                          pageIds: selectedPageIds,
                          imageModelSelectionId,
                          renderMethod: saved.plan.render_method,
                          confirmedAt: new Date().toISOString(),
                        }),
                      )
                    }
                  >
                    この計画で生成を確認する
                  </Button>
                </>
              ) : (
                <p>
                  初回計画確認済み ({approval?.confirmedAt})。計画・対象・モデルを変更すると確認は失効します。
                </p>
              )}
              {catalogMetered && (
                <Checkbox label="従量生成であることを理解し、同意します" checked={acceptMetered} onChange={(event) => setAcceptMetered(event.target.checked)} />
              )}
            </div>
            <div className="drawing-plan-actions">
              <Button variant="primary" loading={busy === "execute"} disabled={Boolean(executeBlocked) || busy !== undefined || Boolean(authStopped)} onClick={() => void runExecute()}>
                生成を実行
              </Button>
              {executeBlocked && <span className="drawing-plan-hint">{executeBlocked}</span>}
              {!executeBlocked && executeUnknown && <span className="drawing-plan-hint">生成実行 API の登録状態は未確定です。実行すると、その正式な応答で確定します。</span>}
              {currentAttempt?.unknown && !executeBlocked && (
                <span className="drawing-plan-hint">前回の実行は結果不明です。同じ条件で実行すると、同じ操作キーで受領を照会します (再送はしません)。</span>
              )}
            </div>
            {executeResult && (
              <div className="drawing-plan-execute-result">
                <p>実行結果: {executeResult.status}</p>
                {(executeResult.needs_confirmation ?? []).length > 0 && (
                  <ul>
                    {executeResult.needs_confirmation?.map((issue, index) => (
                      <li key={index} className="drawing-plan-issue">
                        要確認: {issue.message}
                      </li>
                    ))}
                  </ul>
                )}
                <ul>
                  {executeResult.pages.map((page, index) => (
                    <li key={`${page.page_id ?? page.target_id ?? index}`}>
                      {page.page_id ?? page.target_id}: {page.status}
                      {page.run_id ? ` / Run ${page.run_id}` : ""}
                      {page.output_version_id ? ` / 出力 ${page.output_version_id}` : ""}
                      {page.error?.message ? ` — ${page.error.message}` : ""}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </>
        )}
      </section>

      {adoption && (
        <section className="drawing-plan-section" aria-labelledby="drawing-plan-adoption-title">
          <h4 id="drawing-plan-adoption-title">成果物: 採用済みと候補</h4>
          <div className="drawing-plan-adoption">
            <div>
              <h5>採用済み</h5>
              {adoption.adopted.length === 0 ? (
                <p className="drawing-plan-hint">採用済みの出力はありません。</p>
              ) : (
                <ul>
                  {adoption.adopted.map((entry) => (
                    <li key={`${entry.itemId}-${entry.outputVersionId}`}>
                      {entry.itemId}: {entry.outputVersionId}
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div>
              <h5>候補 (未採用)</h5>
              {adoption.candidates.length === 0 ? (
                <p className="drawing-plan-hint">候補の出力はありません。</p>
              ) : (
                <ul>
                  {adoption.candidates.map((entry) => (
                    <li key={`${entry.itemId}-${entry.outputVersionId}`}>
                      {entry.itemId}: {entry.outputVersionId}
                      {entry.runId ? ` (Run ${entry.runId})` : ""}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
          <p className="drawing-plan-hint">採用済みは既存の採用 ID だけを根拠に表示します。最新の失敗・保留で上書きしません。</p>
        </section>
      )}
    </Panel>
  );
}

export default DrawingPlanWorkspace;

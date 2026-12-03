/**
 * 作画計画 UI の純粋ロジック（DOM・fetch を持たない）。
 * 計画の版・承認・未保存変更・原稿範囲・採用一覧の区別をここで扱い、
 * コンポーネントは表示と操作だけに専念する。
 */

import type {
  DrawingPlan,
  DrawingPlanAdaptationAction,
  DrawingPlanExecuteResult,
  DrawingPlanPrepareResult,
  DrawingPlanRenderMethod,
  ManuscriptSourceDocument,
  ManuscriptSourceRange,
} from "./api/drawingPlanTypes";

export class DrawingPlanLogicError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "DrawingPlanLogicError";
    this.code = code;
  }
}

export type Sha256Hasher = (text: string) => Promise<string>;

async function defaultHasher(text: string): Promise<string> {
  const subtle = typeof crypto !== "undefined" ? crypto.subtle : undefined;
  if (!subtle) {
    throw new DrawingPlanLogicError(
      "sha256_unavailable",
      "SHA-256 がこの環境で利用できません。原稿の版を確定できないため取り込みを中断します。",
    );
  }
  const digest = await subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

export interface ManuscriptInput {
  workId: string;
  /** 作品タイトル (任意)。snapshot の同一性に含まれる。 */
  workTitle?: string;
  episodeId: string;
  title?: string;
  text: string;
  /** 章の版。未指定なら 1。同一性判定は text_sha256 が担う。 */
  currentRevNo?: number;
  bodyEtag?: string;
}

/**
 * Python の json.dumps(ensure_ascii=False, sort_keys=True,
 * separators=(",", ":")) と同一の canonical JSON 文字列。
 * キーは再帰的にソートし、undefined のキーは落とす (キーの欠落と
 * 同じ意味)。SHA の正本計算を Python / JS で一致させるための基礎。
 */
export function canonicalJsonStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "null";
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalJsonStringify(item)).join(",")}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, entryValue]) => entryValue !== undefined)
    .sort(([left], [right]) => (left < right ? -1 : left > right ? 1 : 0));
  return `{${entries.map(([key, entryValue]) => `${JSON.stringify(key)}:${canonicalJsonStringify(entryValue)}`).join(",")}}`;
}

export interface ManuscriptSnapshotEpisode {
  id: string;
  title?: string;
  body: string;
  body_etag?: string | null;
  current_rev_no?: number | null;
}

/** snapshot_sha256 の入力。正本 (golden fixture) の snapshot と同じ形。 */
export interface ManuscriptSnapshotLike {
  work: { id: string; title?: string };
  episodes: ManuscriptSnapshotEpisode[];
  characters: unknown[];
}

/**
 * snapshot 全体の SHA-256。本文だけの SHA とは別で、作品・章の ID と
 * 版 (current_rev_no / body_etag) も同一性に含む。正本の生成式
 * (export_drawing_plan_contract_fixture.py) と同じ canonical JSON /
 * UTF-8 計算で、golden の snapshot_sha256 と一致する。
 */
export async function computeManuscriptSnapshotSha256(
  snapshot: ManuscriptSnapshotLike,
  hasher: Sha256Hasher = defaultHasher,
): Promise<string> {
  const canonical = {
    work: { id: snapshot.work.id, title: snapshot.work.title ?? "" },
    episodes: snapshot.episodes.map((episode) => ({
      id: episode.id,
      title: episode.title ?? "",
      body: episode.body,
      body_etag: episode.body_etag ?? null,
      current_rev_no: episode.current_rev_no ?? null,
    })),
    characters: snapshot.characters ?? [],
  };
  return hasher(canonicalJsonStringify(canonical));
}

/**
 * 73単独入力（貼り付けた全文）から manuscript_source.v1 を組み立てる。
 * 本文は改変しない。SHA は Web Crypto で計算し、利用できない環境では
 * 推測の SHA を作らずエラーにする。snapshot_sha256 は本文の SHA では
 * なく、作品・章・版を含む snapshot 全体の canonical SHA。
 */
export async function buildManuscriptSourceDocument(
  input: ManuscriptInput,
  hasher: Sha256Hasher = defaultHasher,
): Promise<ManuscriptSourceDocument> {
  const text = input.text;
  const workId = input.workId.trim() || "work-73";
  const episodeId = input.episodeId.trim() || "episode-1";
  const currentRevNo = input.currentRevNo ?? 1;
  const textSha256 = await hasher(text);
  const snapshotSha256 = await computeManuscriptSnapshotSha256(
    {
      work: { id: workId, title: input.workTitle ?? "" },
      episodes: [
        {
          id: episodeId,
          title: input.title ?? "",
          body: text,
          body_etag: input.bodyEtag ?? null,
          current_rev_no: currentRevNo,
        },
      ],
      characters: [],
    },
    hasher,
  );
  return {
    schema: "manuscript_source.v1",
    work_id: workId,
    snapshot_sha256: snapshotSha256,
    passages: [
      {
        episode_id: episodeId,
        title: input.title?.trim() || undefined,
        current_rev_no: currentRevNo,
        body_etag: input.bodyEtag,
        text,
        text_sha256: textSha256,
        body_available: text.length > 0,
      },
    ],
  };
}

/** Unicode コードポイント数。サロゲートペア（絵文字等）を 1 文字と数える。 */
export function codePointLength(text: string): number {
  return Array.from(text).length;
}

export interface SourceRangeIssue {
  index: number;
  code: string;
  message: string;
}

/**
 * 対象範囲を原稿本文と照合する。サーバー検証の前段の即時検査。
 * end は排他・0始まり・コードポイント単位。
 */
export function validateSourceRanges(
  document: ManuscriptSourceDocument,
  ranges: ManuscriptSourceRange[],
): { valid: boolean; issues: SourceRangeIssue[] } {
  const issues: SourceRangeIssue[] = [];
  if (ranges.length === 0) {
    issues.push({ index: -1, code: "source_range_required", message: "対象範囲を 1 つ以上指定します。" });
    return { valid: false, issues };
  }
  if (ranges.length > 64) {
    issues.push({ index: -1, code: "source_range_too_many", message: "対象範囲は 64 件までです。" });
  }
  const passages = new Map(document.passages.map((passage) => [passage.episode_id, passage]));
  ranges.forEach((range, index) => {
    const passage = passages.get(range.episode_id);
    if (!passage) {
      issues.push({ index, code: "source_range_unknown_episode", message: `範囲 ${index + 1}: 未知の章 ${range.episode_id} です。` });
      return;
    }
    if (range.text_sha256 !== passage.text_sha256) {
      issues.push({ index, code: "source_range_sha_mismatch", message: `範囲 ${index + 1}: 本文の版 (SHA) が変わっています。再読込して選び直します。` });
      return;
    }
    if (!Number.isInteger(range.start) || !Number.isInteger(range.end)) {
      issues.push({ index, code: "source_range_not_integer", message: `範囲 ${index + 1}: 開始・終了は整数で指定します。` });
      return;
    }
    const length = codePointLength(passage.text);
    if (range.start < 0 || range.end <= range.start || range.end > length) {
      issues.push({
        index,
        code: "source_range_out_of_bounds",
        message: `範囲 ${index + 1}: 0〜${length} の範囲で start < end を指定します。`,
      });
    }
  });
  return { valid: issues.length === 0, issues };
}

export interface ManuscriptCoverage {
  episode_id: string;
  total_chars: number;
  selected_chars: number;
  unprocessed_chars: number;
  overlap_chars: number;
}

/**
 * 章ごとの選択状況（選択済み・未処理・重複）を数える。サーバー側の
 * episode_stats と同じ考え方で、UI 表示用の目安。最終判定はサーバー。
 */
export function manuscriptCoverage(
  document: ManuscriptSourceDocument,
  ranges: ManuscriptSourceRange[],
): ManuscriptCoverage[] {
  return document.passages.map((passage) => {
    const total = codePointLength(passage.text);
    const selected = new Set<number>();
    let overlap = 0;
    for (const range of ranges) {
      if (range.episode_id !== passage.episode_id) continue;
      for (let i = Math.max(0, range.start); i < Math.min(total, range.end); i += 1) {
        if (selected.has(i)) overlap += 1;
        selected.add(i);
      }
    }
    return {
      episode_id: passage.episode_id,
      total_chars: total,
      selected_chars: selected.size,
      unprocessed_chars: total - selected.size,
      overlap_chars: overlap,
    };
  });
}

/** 対象範囲の本文を切り出す（表示・確認用）。範囲外は空文字。 */
export function sliceSourceRange(document: ManuscriptSourceDocument, range: ManuscriptSourceRange): string {
  const passage = document.passages.find((item) => item.episode_id === range.episode_id);
  if (!passage) return "";
  return Array.from(passage.text).slice(range.start, range.end).join("");
}

export interface PlanDraftInput {
  planId?: string;
  title?: string;
  sourceDocument?: ManuscriptSourceDocument;
  sourceRanges?: ManuscriptSourceRange[];
}

/** 新規計画の下書き。既定は faithful / page_direct / manga。 */
export function createEmptyDrawingPlan(input: PlanDraftInput = {}): DrawingPlan {
  return {
    schema: "drawing_plan.v1",
    plan_id: input.planId ?? `dp_draft_${Date.now().toString(36)}`,
    title: input.title,
    mode: "manga",
    render_method: "page_direct",
    dialogue_policy: "faithful",
    source_document: input.sourceDocument,
    source_ranges: input.sourceRanges ?? [],
    characters: [],
    utterances: [],
    pages: [],
    adaptation_decisions: [],
    utterance_inventory_status: "partial",
    unconfirmed_utterances: [],
  };
}

/**
 * 初回計画確認（承認）の記録。計画の版・SHA・対象 Sequence 版に加え、
 * 対象 page 集合・画像 model・方式 (render_method) にも結び付ける。
 * 一致検査は fingerprint で行い、画面側の一時リセットだけに依存しない。
 */
export interface DrawingPlanApproval {
  planRevision: number;
  planSha256: string;
  sequenceRevision: number;
  pageIds: string[];
  imageModelSelectionId: string;
  renderMethod: DrawingPlanRenderMethod;
  fingerprint: string;
  confirmedAt: string;
}

export interface ApprovalBindingInput {
  planRevision: number;
  planSha256: string;
  sequenceRevision: number;
  pageIds: string[];
  imageModelSelectionId?: string;
  renderMethod: DrawingPlanRenderMethod;
}

/** 承認の結び付きを表す fingerprint (canonical JSON)。 */
export function approvalFingerprint(input: ApprovalBindingInput): string {
  return canonicalJsonStringify({
    plan_revision: input.planRevision,
    plan_sha256: input.planSha256,
    sequence_revision: input.sequenceRevision,
    page_ids: [...input.pageIds].sort(),
    image_model_selection_id: input.imageModelSelectionId ?? "",
    render_method: input.renderMethod,
  });
}

export function createDrawingPlanApproval(input: ApprovalBindingInput & { confirmedAt: string }): DrawingPlanApproval {
  return {
    planRevision: input.planRevision,
    planSha256: input.planSha256,
    sequenceRevision: input.sequenceRevision,
    pageIds: [...input.pageIds].sort(),
    imageModelSelectionId: input.imageModelSelectionId ?? "",
    renderMethod: input.renderMethod,
    fingerprint: approvalFingerprint(input),
    confirmedAt: input.confirmedAt,
  };
}

/** 承認の有効性検査に使う現在の対象選択。 */
export interface ApprovalSelection {
  pageIds: string[];
  imageModelSelectionId?: string;
}

/**
 * 承認が今の計画・Sequence 版・対象選択に有効かどうか。計画の編集・
 * 再保存・Sequence の変更だけでなく、対象 page・画像 model・方式の
 * 変更でも古くなり、実行前に再確認を求める。SHA が無い下書きの承認と
 * fingerprint を持たない旧形式の承認は常に無効。
 */
export function isApprovalStale(
  approval: DrawingPlanApproval | undefined,
  plan: DrawingPlan,
  sequenceRevision: number,
  selection?: ApprovalSelection,
): boolean {
  if (!approval) return true;
  if (!plan.sha256) return true;
  if (approval.planSha256 !== plan.sha256) return true;
  if (approval.planRevision !== (plan.revision ?? 0)) return true;
  if (approval.sequenceRevision !== sequenceRevision) return true;
  if (approval.renderMethod !== plan.render_method) return true;
  if (!approval.fingerprint) return true;
  if (selection) {
    const current = approvalFingerprint({
      planRevision: approval.planRevision,
      planSha256: approval.planSha256,
      sequenceRevision: approval.sequenceRevision,
      pageIds: selection.pageIds,
      imageModelSelectionId: selection.imageModelSelectionId ?? "",
      renderMethod: plan.render_method,
    });
    if (approval.fingerprint !== current) return true;
  }
  return false;
}

export interface ExecuteRequestKeyInput {
  sequenceId: string;
  sequenceRevision: number;
  planSha256: string;
  pageIds: string[];
  imageModelSelectionId?: string;
  renderMethod: DrawingPlanRenderMethod;
  confirm: boolean;
  acceptMeteredGeneration: boolean;
}

/**
 * 実行要求の同一性を表す fingerprint。同じ fingerprint の再実行は
 * 同じ操作キーを使い (結果不明時の照会・冪等な再利用)、fingerprint が
 * 変われば別の要求として新しい操作キーを使う。
 */
export function executeRequestFingerprint(input: ExecuteRequestKeyInput): string {
  return canonicalJsonStringify({
    sequence_id: input.sequenceId,
    sequence_revision: input.sequenceRevision,
    plan_sha256: input.planSha256,
    page_ids: [...input.pageIds].sort(),
    image_model_selection_id: input.imageModelSelectionId ?? "",
    render_method: input.renderMethod,
    confirm: input.confirm,
    accept_metered_generation: input.acceptMeteredGeneration,
  });
}

export interface PreparePinsExpectation {
  planSha256: string;
  planRevision: number;
  sequenceRevision: number;
  pageIds: string[];
  imageModelSelectionId?: string;
}

/**
 * prepare 結果の pins (計画 SHA・版・Sequence 版・対象 page 集合・
 * 画像 model) が現在の実行条件と一致するか。prepare の後に計画・
 * 対象・model が変わっていたら古い prepare を使わせない。
 * ページ明細が無い prepare 結果は pins 不完全として一致扱いにしない。
 */
export function preparePinsMatch(
  prepare: DrawingPlanPrepareResult | undefined,
  expected: PreparePinsExpectation,
): boolean {
  if (!prepare) return false;
  if (prepare.plan_sha256 !== expected.planSha256) return false;
  if (prepare.plan_revision !== expected.planRevision) return false;
  if (prepare.sequence_revision !== expected.sequenceRevision) return false;
  if ((prepare.image_model_selection_id ?? "") !== (expected.imageModelSelectionId ?? "")) return false;
  const preparedIds = (prepare.pages ?? [])
    .map((page) => page.page_id ?? page.target_id)
    .filter((id): id is string => Boolean(id))
    .sort();
  const wanted = [...expected.pageIds].sort();
  if (preparedIds.length !== wanted.length) return false;
  return preparedIds.every((id, index) => id === wanted[index]);
}

/**
 * 実行結果の状態別メッセージ。unknown / conflict / needs_confirmation
 * を一律に「キューへ入れた」と表示しない。
 */
export function executeResultNotice(result: DrawingPlanExecuteResult): string {
  switch (result.status) {
    case "done":
      return "生成をキューへ入れました。結果は各ページの状態で確認してください。";
    case "partial":
      return "一部のページだけキューへ入りました。入らなかったページの状態を確認してください。";
    case "unknown":
      return "生成の結果が不明です。再送はしていません。同じ条件のまま実行すると、同じ操作キーで受領を照会します。";
    case "conflict":
      return "同じ操作キーで内容の異なる要求が既にあります (競合)。再送はしません。再読込して内容を確認してください。";
    case "needs_confirmation":
      return "確認が必要なため、生成はキューへ入れていません。要確認事項を確認してから実行してください。";
    case "unsupported":
      return "対応していない方式のため、生成はキューへ入れていません。unsupported の理由を確認してください。";
    case "failed":
      return "生成のキュー投入に失敗しました。各ページの状態とエラーを確認してください。";
    default:
      return `生成の結果は「${result.status}」です。各ページの状態で確認してください。`;
  }
}

/**
 * 実行要求の認証 scope (App の projectSession 由来)。操作キーの耐久記録は
 * この scope と結び付け、scope が違う記録は再利用しない (別 account /
 * project へ漏らさない)。scope が未指定の場合は未指定同士でのみ一致する。
 */
export interface DrawingPlanExecutionScope {
  workspaceId?: string;
  projectId?: string;
  principalId?: string;
}

/**
 * 耐久記録する 1 件の実行要求。計画本文は含まない (操作キーと同一性だけ)。
 * 画面の unmount / 再表示 / 再認証をまたいで同じ要求を照合するための記録で、
 * 正式な計画保存ではない (未保存の下書きは引き続き未保存と表示する)。
 */
export interface DurableExecutionEntry {
  fingerprint: string;
  operationKey: string;
  /** 最後に把握した結果が不明かどうか。不明のまま残る要求は、条件変更時の
   * 別要求の notice で上書きしない (fingerprint 別に保持する)。 */
  unknown: boolean;
  updatedAt: string;
}

export const DURABLE_EXECUTION_RECORD_VERSION = 1;
/** 1 Sequence あたりに保持する実行要求の上限。不明の要求を優先して残す。 */
export const DURABLE_EXECUTION_RECORD_MAX_ENTRIES = 8;

export function durableExecutionRecordKey(sequenceId: string): string {
  return `drawing-plan-execution-record.v1:${sequenceId}`;
}

/** scope の一致検査。未指定は未指定同士でのみ一致する。 */
export function executionScopeEquals(
  left: DrawingPlanExecutionScope | undefined,
  right: DrawingPlanExecutionScope | undefined,
): boolean {
  return (
    (left?.workspaceId ?? undefined) === (right?.workspaceId ?? undefined) &&
    (left?.projectId ?? undefined) === (right?.projectId ?? undefined) &&
    (left?.principalId ?? undefined) === (right?.principalId ?? undefined)
  );
}

export type DurableExecutionStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

interface DurableExecutionEnvelope {
  version: number;
  sequence_id: string;
  scope: DrawingPlanExecutionScope;
  entries: DurableExecutionEntry[];
}

export function serializeDurableExecutionRecord(
  sequenceId: string,
  scope: DrawingPlanExecutionScope | undefined,
  entries: DurableExecutionEntry[],
): string {
  const envelope: DurableExecutionEnvelope = {
    version: DURABLE_EXECUTION_RECORD_VERSION,
    sequence_id: sequenceId,
    scope: {
      workspaceId: scope?.workspaceId,
      projectId: scope?.projectId,
      principalId: scope?.principalId,
    },
    entries,
  };
  return JSON.stringify(envelope);
}

/**
 * 耐久記録の読取と検証。version・Sequence・scope のいずれかが合わない記録
 * (壊れた記録・別 scope の記録) は再利用しない。欠落した項目は既定で
 * 補わず、その項目を落とす。記録が無い場合は空配列、検証に失敗した場合は
 * undefined を返す。
 */
export function parseDurableExecutionRecord(
  raw: string | null | undefined,
  sequenceId: string,
  scope: DrawingPlanExecutionScope | undefined,
): DurableExecutionEntry[] | undefined {
  if (!raw) return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return undefined;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return undefined;
  const envelope = parsed as Partial<DurableExecutionEnvelope>;
  if (envelope.version !== DURABLE_EXECUTION_RECORD_VERSION) return undefined;
  if (envelope.sequence_id !== sequenceId) return undefined;
  if (!executionScopeEquals(envelope.scope, scope)) return undefined;
  if (!Array.isArray(envelope.entries)) return undefined;
  const entries: DurableExecutionEntry[] = [];
  for (const item of envelope.entries) {
    if (!item || typeof item !== "object") continue;
    const entry = item as Partial<DurableExecutionEntry>;
    if (typeof entry.fingerprint !== "string" || !entry.fingerprint) continue;
    if (typeof entry.operationKey !== "string" || !entry.operationKey) continue;
    if (typeof entry.unknown !== "boolean") continue;
    entries.push({
      fingerprint: entry.fingerprint,
      operationKey: entry.operationKey,
      unknown: entry.unknown,
      updatedAt: typeof entry.updatedAt === "string" ? entry.updatedAt : "",
    });
  }
  return entries;
}

/**
 * 耐久記録を読む。記録領域が無い・読めない・壊れている・別 scope の場合は
 * 空として扱い、次の保存で上書きする。再利用できないキーは再送の根拠に
 * しない。
 */
export function loadDurableExecutionEntries(
  storage: DurableExecutionStorage | undefined | null,
  sequenceId: string,
  scope: DrawingPlanExecutionScope | undefined,
): DurableExecutionEntry[] {
  if (!storage) return [];
  let raw: string | null;
  try {
    raw = storage.getItem(durableExecutionRecordKey(sequenceId));
  } catch {
    return [];
  }
  return parseDurableExecutionRecord(raw, sequenceId, scope) ?? [];
}

/** 耐久記録を書く。保存できなければ false (呼び出し元は送信しない)。 */
export function saveDurableExecutionEntries(
  storage: DurableExecutionStorage | undefined | null,
  sequenceId: string,
  scope: DrawingPlanExecutionScope | undefined,
  entries: DurableExecutionEntry[],
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(durableExecutionRecordKey(sequenceId), serializeDurableExecutionRecord(sequenceId, scope, entries));
    return true;
  } catch {
    return false;
  }
}

export function findDurableExecutionEntry(
  entries: readonly DurableExecutionEntry[],
  fingerprint: string,
): DurableExecutionEntry | undefined {
  return entries.find((entry) => entry.fingerprint === fingerprint);
}

/**
 * 1 件を追加・更新する。同じ fingerprint は置き換え、異なる fingerprint
 * は別要求として残す (不明のまま残る要求を上書きしない)。上限を超えたら
 * 解決済み (unknown でない) ものから古い順に捨て、すべて不明の場合は
 * 最も古いものから捨てる。
 */
export function upsertDurableExecutionEntry(
  entries: readonly DurableExecutionEntry[],
  entry: DurableExecutionEntry,
): DurableExecutionEntry[] {
  const next = entries.filter((item) => item.fingerprint !== entry.fingerprint);
  next.push(entry);
  while (next.length > DURABLE_EXECUTION_RECORD_MAX_ENTRIES) {
    const evictable = next.findIndex((item) => !item.unknown);
    next.splice(evictable >= 0 ? evictable : 0, 1);
  }
  return next;
}

export function removeDurableExecutionEntry(
  entries: readonly DurableExecutionEntry[],
  fingerprint: string,
): DurableExecutionEntry[] {
  return entries.filter((item) => item.fingerprint !== fingerprint);
}

/** 保存済み計画のページ 1 件 (page-item 対応付け用)。 */
export interface DrawingPlanPageItemRef {
  id: string;
  ordinal: number;
}

export interface DrawingPlanPageItemsToEnsure {
  /** 新規に作る正式 Sequence 項目。 */
  toCreate: Array<{ pageId: string; ordinal: number; itemId: string }>;
  /** `sqi_<page_id>` に使えない page id。作成せず呼び出し元へ返す。 */
  invalidPageIds: string[];
}

/**
 * 保存済み計画の各ページに対応する正式 Sequence 項目 `sqi_<page_id>` の
 * うち、まだ無いものを求める。B の新ゲートは対応項目のないページを
 * queue0 で拒否するため、旧 6 画像を経由せずこの対応付けで実行可能に
 * する。既存項目・重複ページは作り直さない。
 */
export function drawingPlanPageItemsToEnsure(
  existingItemIds: readonly string[],
  pages: readonly DrawingPlanPageItemRef[],
): DrawingPlanPageItemsToEnsure {
  const existing = new Set(existingItemIds);
  const toCreate: Array<{ pageId: string; ordinal: number; itemId: string }> = [];
  const invalidPageIds: string[] = [];
  for (const page of pages) {
    const itemId = `sqi_${page.id}`;
    if (!/^sqi_[A-Za-z0-9_-]+$/.test(itemId)) {
      invalidPageIds.push(page.id);
      continue;
    }
    if (existing.has(itemId)) continue;
    existing.add(itemId);
    toCreate.push({ pageId: page.id, ordinal: page.ordinal, itemId });
  }
  return { toCreate, invalidPageIds };
}

/** page-item 対応付けの受領。保存側は進んだ Sequence revision を使う。 */
export interface DrawingPlanPageItemsEnsureResult {
  addedItemIds: string[];
  sequenceRevision: number;
}

/** shorten / merge / omit / addition は理由が必須。 */
export function adaptationActionRequiresReason(action: DrawingPlanAdaptationAction): boolean {
  return action !== "preserve";
}

export interface AdaptationDecisionIssue {
  id: string;
  message: string;
}

export function validateAdaptationDecisions(plan: DrawingPlan): AdaptationDecisionIssue[] {
  const issues: AdaptationDecisionIssue[] = [];
  for (const decision of plan.adaptation_decisions ?? []) {
    if (adaptationActionRequiresReason(decision.action) && !decision.reason?.trim()) {
      issues.push({ id: decision.id, message: `翻案 ${decision.id}: ${decision.action} には理由が必要です。` });
    }
  }
  return issues;
}

export interface PlanSummary {
  pages: number;
  panels: number;
  dialogues: number;
  characters: number;
  utterances: number;
  unconfirmedUtterances: number;
  decisions: number;
}

export function summarizePlan(plan: DrawingPlan): PlanSummary {
  const panels = (plan.pages ?? []).flatMap((page) => page.panels ?? []);
  return {
    pages: plan.pages?.length ?? 0,
    panels: panels.length,
    dialogues: panels.flatMap((panel) => panel.dialogues ?? []).length,
    characters: plan.characters?.length ?? 0,
    utterances: plan.utterances?.length ?? 0,
    unconfirmedUtterances: plan.unconfirmed_utterances?.length ?? 0,
    decisions: plan.adaptation_decisions?.length ?? 0,
  };
}

/**
 * 未保存変更の判定。保存直後のスナップショットと現在の下書きを比べる。
 * 比較は JSON 直列化で行い、キー順序の違いは正規化済みの計画では
 * 発生しない前提（保存・読込は同じ正規化を通る）。
 */
export function hasUnsavedPlanChanges(saved: DrawingPlan | undefined, draft: DrawingPlan): boolean {
  if (!saved) return true;
  return JSON.stringify(saved) !== JSON.stringify(draft);
}

/** 採用済みと候補の区別。Sequence の既存項目から読み取るだけで、書き換えない。 */
export interface AdoptionSequenceItemLike {
  itemId: string;
  adoptedOutputVersionId?: string;
  runs?: Array<{ runId: string; status?: string; outputs?: Array<{ outputVersionId: string }> }>;
}

export interface AdoptionEntry {
  itemId: string;
  outputVersionId: string;
  runId?: string;
  adopted: boolean;
}

export interface AdoptionSummary {
  adopted: AdoptionEntry[];
  candidates: AdoptionEntry[];
}

/**
 * 過去の採用 ID を最新状態で上書きしない。採用済みは
 * `adoptedOutputVersionId` のみを採用とし、それ以外の Run 出力は
 * 候補として区別する。Run の失敗・保留は候補に含めない。
 */
export function adoptionSummary(items: AdoptionSequenceItemLike[]): AdoptionSummary {
  const adopted: AdoptionEntry[] = [];
  const candidates: AdoptionEntry[] = [];
  for (const item of items) {
    const adoptedId = item.adoptedOutputVersionId;
    for (const run of item.runs ?? []) {
      // 失敗・保留中 Run の出力は候補に入れない (状態が無い旧データは含める)。
      if (run.status && !["succeeded", "completed"].includes(run.status.toLowerCase())) continue;
      for (const output of run.outputs ?? []) {
        const entry: AdoptionEntry = {
          itemId: item.itemId,
          outputVersionId: output.outputVersionId,
          runId: run.runId,
          adopted: output.outputVersionId === adoptedId,
        };
        if (entry.adopted) adopted.push(entry);
        else candidates.push(entry);
      }
    }
    // 採用 ID があっても対応する Run 出力が残っていない場合は、
    // 採用自体は残す（欠落として表示側で扱えるようにする）。
    if (adoptedId && !adopted.some((entry) => entry.itemId === item.itemId && entry.outputVersionId === adoptedId)) {
      adopted.push({ itemId: item.itemId, outputVersionId: adoptedId, adopted: true });
    }
  }
  return { adopted, candidates };
}

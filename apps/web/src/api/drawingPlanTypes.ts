/**
 * 作画計画 (drawing_plan.v1 / v2) と原稿入力 (manuscript_source.v1) の
 * ブラウザ向け契約。サーバー側の正本は次の通り。
 *
 * - `docs/DRAWING_PLAN_CONTRACT.md` / `packages/generation_studio/drawing_plan.py`
 * - `docs/DRAWING_PLAN_PLANNER.md` / `packages/generation_studio/drawing_plan_planner.py`
 * - `docs/MANUSCRIPT_SOURCE_CONTRACT.md` / `packages/generation_studio/manuscript_source.py`
 *
 * このモジュールは型と正規化だけを持つ。検証の正本はサーバー
 * (`POST .../drawing-plan/validate`) で、ブラウザ側の検査は
 * 入力の欠落や範囲外などの即時フィードバックに限る。
 * 固定サンプルで成功を装う値はここには置かない。
 */


export type DrawingPlanSchema = "drawing_plan.v1" | "drawing_plan.v2";

/** v2: コマ内の人物位置などに使う正規化座標 (0..1)。 */
export interface DrawingPlanNormalizedPoint {
  x: number;
  y: number;
}

/** v2: 左上原点・正の面積を持つ正規化矩形。 */
export interface DrawingPlanNormalizedRect extends DrawingPlanNormalizedPoint {
  width: number;
  height: number;
}

/** ページ全体に対するコマ枠。画像内の crop とは別の座標系。 */
export interface DrawingPlanPanelFrame extends DrawingPlanNormalizedRect {
  kind: "rect";
}

/** v2: 合成キャンバスのピクセル寸法。 */
export interface DrawingPlanPageCanvas {
  width: number;
  height: number;
}

/**
 * v2: 編集上の出力参照。保存されているだけでは採用・存在・アクセス権を
 * 保証しない。crop は参照画像内の座標で、frame の変更に追従させない。
 */
export type DrawingPlanPanelVisual =
  | { kind: "output"; output_version_id: string; crop?: DrawingPlanNormalizedRect }
  | { kind: "page_crop"; output_version_id: string; crop: DrawingPlanNormalizedRect };

/**
 * v2: 台詞の組版意図。bounds はコマ内座標、font_size は Page.canvas
 * 基準のピクセル。保存対応と実際の文字描画対応は別の能力として扱う。
 */
export interface DrawingPlanLettering {
  mode: "overlay" | "generated";
  bounds?: DrawingPlanNormalizedRect;
  writing_mode?: "vertical-rl" | "horizontal-tb";
  bubble_shape?: "ellipse" | "rectangle" | "none";
  font_id?: string;
  font_size?: number;
}

export type DrawingPlanMode = "manga" | "illustration";
export type DrawingPlanRenderMethod = "page_direct" | "individual_panels";
export type DrawingPlanDialoguePolicy = "faithful" | "preserve_all";
export type DrawingPlanUtteranceKind = "spoken" | "inner" | "quotation" | "unknown";
export type DrawingPlanAdaptationAction = "preserve" | "shorten" | "merge" | "omit" | "addition";
export type DrawingPlanUtteranceInventoryStatus = "partial" | "confirmed";
export type DrawingPlanReadingDirection = "rtl" | "ltr";

/** サーバー未登録・未対応の API を UI が区別するための状態。 */
export type DrawingPlanEndpointState = "registered" | "unregistered" | "unknown" | "auth_error";

export interface DrawingPlanEndpointAvailability {
  /** 計画生成 (POST .../drawing-plan/plan)。未登録の間は UI で無効化する。 */
  planning: DrawingPlanEndpointState;
  /** 生成準備 (POST .../drawing-plan/prepare)。 */
  prepare: DrawingPlanEndpointState;
  /** 生成実行 (POST .../drawing-plan/execute)。 */
  execute: DrawingPlanEndpointState;
  /** 計画ジョブ照会 (GET .../drawing-plan/jobs/{job_id})。plan と同じ登録単位。 */
  jobs: DrawingPlanEndpointState;
  checkedAt: string;
}

export interface ManuscriptPassage {
  episode_id: string;
  /**
   * 章タイトル。保存済み snapshot では空文字 "" も正式な値で、欠落と
   * 同じ意味ではない。表示側は `?? ""` で扱う。
   */
  title?: string;
  /** 章の版。保存済み snapshot では null も正式な値 (A の snapshot 保護と同一)。 */
  current_rev_no?: number | null;
  /** 本文 etag。保存済み snapshot では null も正式な値。 */
  body_etag?: string | null;
  /** 本文そのもの。summary や抜粋への置換はしない。 */
  text: string;
  /** `text` を UTF-8 で SHA-256 した値。 */
  text_sha256: string;
  body_available: boolean;
}

export interface ManuscriptSourceDocument {
  schema: "manuscript_source.v1";
  work_id: string;
  snapshot_sha256: string;
  passages: ManuscriptPassage[];
}

export interface ManuscriptSourceRange {
  episode_id: string;
  /** Unicode コードポイント単位・0始まり・end 排他。 */
  start: number;
  end: number;
  text_sha256: string;
}

export interface DrawingPlanMaterialRef {
  id: string;
  revision?: number;
}

export interface DrawingPlanCharacter {
  id: string;
  name?: string;
  appearance?: string;
  material_refs?: DrawingPlanMaterialRef[];
}

export interface DrawingPlanUtterance {
  id: string;
  source_ranges?: ManuscriptSourceRange[];
  kind?: DrawingPlanUtteranceKind;
  speaker_character_id?: string | null;
  text?: string;
}

export interface DrawingPlanAppearance {
  /** v2: コマ内の人物位置。 */
  position?: DrawingPlanNormalizedPoint;
  id: string;
  character_id: string;
  action?: string;
  expression?: string;
  clothing?: string;
  props?: string;
  placement?: string;
  source_ranges?: ManuscriptSourceRange[];
}

export interface DrawingPlanDialogue {
  /** v2: 台詞本文を変えず保持する組版設定。 */
  lettering?: DrawingPlanLettering;
  id: string;
  text: string;
  kind?: DrawingPlanUtteranceKind;
  speaker_character_id?: string | null;
  utterance_spans?: Array<{ utterance_id: string; start: number; end: number }>;
  placement?: string;
}

export interface DrawingPlanPanel {
  /** v2: ページ内の枠。reading_order / id から推測しない。 */
  frame?: DrawingPlanPanelFrame;
  visual?: DrawingPlanPanelVisual;
  id: string;
  reading_order: number;
  purpose?: string;
  /** 描く一瞬。 */
  instant?: string;
  composition?: string;
  source_ranges?: ManuscriptSourceRange[];
  appearances?: DrawingPlanAppearance[];
  dialogues?: DrawingPlanDialogue[];
}

export interface DrawingPlanPage {
  /** v2: 明示した合成解像度。 */
  canvas?: DrawingPlanPageCanvas;
  id: string;
  ordinal: number;
  reading_direction?: DrawingPlanReadingDirection;
  layout?: string;
  panels?: DrawingPlanPanel[];
}

/** 未確認発話の正式な形 (backend の unconfirmed_utterances と同じ)。 */
export interface DrawingPlanUnconfirmedUtterance {
  utterance_id: string;
  reason: string;
}

export interface DrawingPlanAdaptationDecision {
  id: string;
  action: DrawingPlanAdaptationAction;
  source_ranges?: ManuscriptSourceRange[];
  utterance_ids?: string[];
  target_ids?: string[];
  /** shorten / merge / omit / addition では必須。 */
  reason?: string;
}

export interface DrawingPlan {
  schema: DrawingPlanSchema;
  plan_id: string;
  revision?: number;
  sha256?: string;
  title?: string;
  mode: DrawingPlanMode;
  render_method: DrawingPlanRenderMethod;
  dialogue_policy: DrawingPlanDialoguePolicy;
  source_document?: ManuscriptSourceDocument;
  source_ranges: ManuscriptSourceRange[];
  characters: DrawingPlanCharacter[];
  utterances?: DrawingPlanUtterance[];
  pages: DrawingPlanPage[];
  adaptation_decisions?: DrawingPlanAdaptationDecision[];
  utterance_inventory_status?: DrawingPlanUtteranceInventoryStatus;
  unconfirmed_utterances?: DrawingPlanUnconfirmedUtterance[];
}

/** GET /sequences/{id}/drawing-plan の返却。未保存は 404 として扱う。 */
export interface SavedDrawingPlan {
  sequence_id: string;
  sequence_revision: number;
  plan_revision: number;
  plan_sha256: string;
  source_snapshot_sha256?: string;
  plan: DrawingPlan;
  versions?: Array<{ revision: number; sha256: string; sequence_revision: number; updated_at?: string }>;
  utterance_inventory_status?: DrawingPlanUtteranceInventoryStatus;
  unconfirmed_utterances?: DrawingPlanUnconfirmedUtterance[];
}

export interface DrawingPlanValidationIssue {
  code?: string;
  message: string;
  path?: string;
}

export interface DrawingPlanValidationResult {
  valid: boolean;
  errors: DrawingPlanValidationIssue[];
  needs_confirmation: DrawingPlanValidationIssue[];
  plan_sha256?: string;
  source_snapshot_sha256?: string;
  utterance_inventory_status?: DrawingPlanUtteranceInventoryStatus;
  unconfirmed_utterances?: DrawingPlanUnconfirmedUtterance[];
}

/** POST .../drawing-plan/plan が 201 で返す計画候補。 */
export interface DrawingPlanCandidate {
  plan: DrawingPlan;
  plan_id: string;
  sequence_id: string;
  sequence_revision: number;
  plan_sha256?: string;
  source_snapshot_sha256?: string;
  validation?: DrawingPlanValidationResult;
  source?: { provider_id?: string; model_id?: string; job_id?: string; draft_id?: string };
}

export type DrawingPlanJobStatus = "pending" | "running" | "succeeded" | "failed" | "cancelled" | string;

export interface DrawingPlanJob {
  job_id: string;
  status: DrawingPlanJobStatus;
  draft_id?: string;
  request_digest?: string;
}

export type DrawingPlanPageExecutionStatus =
  | "prepared"
  | "queued"
  | "running"
  | "succeeded"
  | "failed"
  | "unsupported"
  | "needs_confirmation"
  | "skipped"
  | string;

export interface DrawingPlanPageExecutionResult {
  page_id?: string;
  target_id?: string;
  status: DrawingPlanPageExecutionStatus;
  run_id?: string;
  output_version_id?: string;
  output_version_ids?: string[];
  operation_key?: string;
  request_digest?: string;
  reused?: boolean;
  error?: { code?: string; message?: string };
  needs_confirmation?: DrawingPlanValidationIssue[];
}

export interface DrawingPlanPrepareResult {
  sequence_id: string;
  sequence_revision: number;
  plan_revision: number;
  plan_sha256: string;
  source_snapshot_sha256?: string;
  image_model_selection_id?: string;
  provider_id?: string;
  provider_model_id?: string;
  status: string;
  needs_confirmation?: DrawingPlanValidationIssue[];
  pages: DrawingPlanPageExecutionResult[];
}

export interface DrawingPlanExecuteResult {
  sequence_id: string;
  sequence_revision: number;
  plan_revision: number;
  plan_sha256: string;
  source_snapshot_sha256?: string;
  image_model_selection_id?: string;
  provider_id?: string;
  provider_model_id?: string;
  status: string;
  needs_confirmation?: DrawingPlanValidationIssue[];
  pages: DrawingPlanPageExecutionResult[];
}

export interface DrawingPlanPlanInput {
  sequence_revision?: number;
  source_document?: ManuscriptSourceDocument;
  source_ranges: ManuscriptSourceRange[];
  characters?: DrawingPlanCharacter[];
  mode?: DrawingPlanMode;
  render_method?: DrawingPlanRenderMethod;
  dialogue_policy?: DrawingPlanDialoguePolicy;
  direction?: string;
  provider_id?: string;
  model_id?: string;
  operation_idempotency_key?: string;
  external_egress_approved?: boolean;
  plan_id?: string;
  title?: string;
  recovery_job_id?: string;
  signal?: AbortSignal;
}

export interface DrawingPlanSaveInput {
  sequence_revision: number;
  plan: DrawingPlan;
}

export interface DrawingPlanPrepareInput {
  sequence_revision: number;
  page_ids?: string[];
  image_model_selection_id?: string;
  confirm?: boolean;
  accept_metered_generation?: boolean;
  seed?: number;
}

export interface DrawingPlanExecuteInput extends DrawingPlanPrepareInput {
  regenerate?: boolean;
  operation_idempotency_key?: string;
}

type JsonRecord = Record<string, unknown>;

const record = (value: unknown): JsonRecord =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : {};

const textValue = (value: unknown, fallback = ""): string => (typeof value === "string" ? value : fallback);
const numberValue = (value: unknown, fallback = 0): number =>
  typeof value === "number" && Number.isFinite(value) ? value : fallback;
const arrayValue = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

function enumValue<T extends string>(value: unknown, allowed: readonly T[], fallback: T): T {
  return typeof value === "string" && (allowed as readonly string[]).includes(value) ? (value as T) : fallback;
}

/**
 * 契約違反を表すエラー。正規化で未知の enum / schema を既定値へ
 * 書き換えて情報を失わせる代わりに、呼び出し元へ明示的に返す。
 */
export class DrawingPlanContractError extends Error {
  readonly code = "drawing_plan_contract";
  readonly path?: string;

  constructor(message: string, path?: string) {
    super(message);
    this.name = "DrawingPlanContractError";
    this.path = path;
  }
}

/**
 * 存在する値が未知なら既定値へ落とさず契約エラーにする。欠落だけは
 * 既定値を補う (検証の正本はサーバーで、欠落はサーバーが落とす)。
 */
function strictEnumValue<T extends string>(value: unknown, allowed: readonly T[], fallback: T, field: string): T {
  if (value === undefined || value === null) return fallback;
  if (typeof value === "string" && (allowed as readonly string[]).includes(value)) return value as T;
  throw new DrawingPlanContractError(
    `${field} の値 ${JSON.stringify(value)} は契約外です。既定値へ書き換えず中断します。`,
    field,
  );
}

function requireSchema(value: unknown, expected: string, field: string): void {
  if (value === undefined || value === null) return;
  if (value !== expected) {
    throw new DrawingPlanContractError(`${field} の値 ${JSON.stringify(value)} は契約外です (${expected} のみ)。`, field);
  }
}

/**
 * 未確認発話は正式形 {utterance_id, reason} のオブジェクトだけを保持する。
 * 文字列だけの項目など契約外の形は、黙って捨てず契約エラーにする。
 */
function normalizeUnconfirmedUtterances(value: unknown): DrawingPlanUnconfirmedUtterance[] {
  return arrayValue(value).map((item, index) => {
    const entry = record(item);
    const utteranceId = textValue(entry.utterance_id ?? entry.utteranceId);
    if (!utteranceId) {
      throw new DrawingPlanContractError(
        `unconfirmed_utterances[${index}] は {utterance_id, reason} のオブジェクトで指定してください。`,
        `unconfirmed_utterances[${index}]`,
      );
    }
    return { utterance_id: utteranceId, reason: textValue(entry.reason) };
  });
}

function normalizeRange(value: unknown): ManuscriptSourceRange {
  const source = record(value);
  return {
    episode_id: textValue(source.episode_id ?? source.episodeId),
    start: numberValue(source.start),
    end: numberValue(source.end),
    text_sha256: textValue(source.text_sha256 ?? source.textSha256),
  };
}

function normalizePassage(value: unknown): ManuscriptPassage {
  const source = record(value);
  // null は正式な値なので ?? では落とさない (null ?? x は x になる)。
  const rawRevNo = source.current_rev_no !== undefined ? source.current_rev_no : source.currentRevNo;
  const rawEtag = source.body_etag !== undefined ? source.body_etag : source.bodyEtag;
  return {
    episode_id: textValue(source.episode_id ?? source.episodeId),
    // 保存済み snapshot は無損失で往復させる。Python の build_manuscript_source
    // が正式に返す title="" / current_rev_no=null / body_etag=null は欠落
    // ではなく snapshot の同一性そのものなので、空文字・null を落とさない。
    // 落とすと再保存の CAS payload が変わり source_snapshot_sha_conflict
    // になる (A の不変 snapshot 保護を弱めるものではない)。表示側は従来
    // 通り `?? ""` / `?? "—"` で扱う。未知の enum / schema の厳密扱いは
    // 変えない。
    title: typeof source.title === "string" ? source.title : undefined,
    current_rev_no: rawRevNo === null ? null : typeof rawRevNo === "number" ? rawRevNo : undefined,
    body_etag: rawEtag === null ? null : typeof rawEtag === "string" ? rawEtag : undefined,
    text: textValue(source.text),
    text_sha256: textValue(source.text_sha256 ?? source.textSha256),
    body_available: source.body_available !== false,
  };
}

export function normalizeManuscriptSourceDocument(value: unknown): ManuscriptSourceDocument {
  const source = record(value);
  requireSchema(source.schema, "manuscript_source.v1", "schema");
  return {
    schema: "manuscript_source.v1",
    work_id: textValue(source.work_id ?? source.workId),
    snapshot_sha256: textValue(source.snapshot_sha256 ?? source.snapshotSha256),
    passages: arrayValue(source.passages).map(normalizePassage),
  };
}

function normalizeCharacter(value: unknown): DrawingPlanCharacter {
  const source = record(value);
  return {
    id: textValue(source.id),
    name: textValue(source.name) || undefined,
    appearance: textValue(source.appearance) || undefined,
    material_refs: arrayValue(source.material_refs ?? source.materialRefs).map((item) => {
      const ref = record(item);
      return {
        id: textValue(ref.id),
        revision: typeof ref.revision === "number" ? ref.revision : undefined,
      };
    }),
  };
}


/** v2 編集値は、既定値への補正や未知キーの破棄で保存内容を変えない。 */
function metadataRecord(value: unknown, allowedKeys: readonly string[], path: string): JsonRecord {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new DrawingPlanContractError(`${path} はオブジェクトで指定してください。`, path);
  }
  const source = value as JsonRecord;
  for (const key of Object.keys(source)) {
    if (!allowedKeys.includes(key)) {
      throw new DrawingPlanContractError(`${path}.${key} は未対応の編集項目です。`, `${path}.${key}`);
    }
  }
  return source;
}

function metadataNumber(value: unknown, path: string, min: number, max: number, exclusiveMin = false): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value > max ||
      (exclusiveMin ? value <= min : value < min)) {
    throw new DrawingPlanContractError(`${path} は範囲内の有限数で指定してください。`, path);
  }
  return value;
}

function metadataEnum<T extends string>(value: unknown, allowed: readonly T[], path: string): T {
  if (typeof value !== "string" || !(allowed as readonly string[]).includes(value)) {
    throw new DrawingPlanContractError(`${path} は未対応の値です。`, path);
  }
  return value as T;
}

function requireLayoutSchema(source: JsonRecord, schema: DrawingPlanSchema, keys: readonly string[], path: string): void {
  if (schema === "drawing_plan.v2") return;
  const key = keys.find((name) => Object.prototype.hasOwnProperty.call(source, name));
  if (key !== undefined) {
    throw new DrawingPlanContractError(`${path}.${key} は drawing_plan.v2 でのみ保存できます。`, `${path}.${key}`);
  }
}

function normalizeLayoutPoint(value: unknown, path: string): DrawingPlanNormalizedPoint {
  const source = metadataRecord(value, ["x", "y"], path);
  return {
    x: metadataNumber(source.x, `${path}.x`, 0, 1),
    y: metadataNumber(source.y, `${path}.y`, 0, 1),
  };
}

function normalizeLayoutRect(value: unknown, path: string, extraKeys: readonly string[] = []): DrawingPlanNormalizedRect {
  const source = metadataRecord(value, ["x", "y", "width", "height", ...extraKeys], path);
  const result = {
    x: metadataNumber(source.x, `${path}.x`, 0, 1),
    y: metadataNumber(source.y, `${path}.y`, 0, 1),
    width: metadataNumber(source.width, `${path}.width`, 0, 1, true),
    height: metadataNumber(source.height, `${path}.height`, 0, 1, true),
  };
  if (result.x + result.width > 1 + 1e-9 || result.y + result.height > 1 + 1e-9) {
    throw new DrawingPlanContractError(`${path} は参照する領域の外にはみ出しています。`, path);
  }
  return result;
}

function normalizePanelFrame(value: unknown, path: string): DrawingPlanPanelFrame {
  const rect = normalizeLayoutRect(value, path, ["kind"]);
  const kind = metadataEnum(record(value).kind, ["rect"] as const, `${path}.kind`);
  return { kind, ...rect };
}

function normalizePageCanvas(value: unknown, path: string): DrawingPlanPageCanvas {
  const source = metadataRecord(value, ["width", "height"], path);
  const width = metadataNumber(source.width, `${path}.width`, 32, 16384);
  const height = metadataNumber(source.height, `${path}.height`, 32, 16384);
  if (!Number.isInteger(width) || !Number.isInteger(height) || width * height > 64 * 1024 * 1024) {
    throw new DrawingPlanContractError(`${path} は整数寸法・総面積 64MP 以下で指定してください。`, path);
  }
  return { width, height };
}

function normalizePanelVisual(value: unknown, path: string): DrawingPlanPanelVisual {
  const source = metadataRecord(value, ["kind", "output_version_id", "crop"], path);
  const kind = metadataEnum(source.kind, ["output", "page_crop"] as const, `${path}.kind`);
  if (typeof source.output_version_id !== "string" || !/^outv_[A-Za-z0-9_-]{2,160}$/.test(source.output_version_id)) {
    throw new DrawingPlanContractError(`${path}.output_version_id の形式が不正です。`, `${path}.output_version_id`);
  }
  if (kind === "page_crop") {
    return { kind, output_version_id: source.output_version_id, crop: normalizeLayoutRect(source.crop, `${path}.crop`) };
  }
  return {
    kind, output_version_id: source.output_version_id,
    ...(source.crop === undefined ? {} : { crop: normalizeLayoutRect(source.crop, `${path}.crop`) }),
  };
}

function normalizeLettering(value: unknown, path: string): DrawingPlanLettering {
  const source = metadataRecord(value, ["mode", "bounds", "writing_mode", "bubble_shape", "font_id", "font_size"], path);
  const result: DrawingPlanLettering = {
    mode: metadataEnum(source.mode, ["overlay", "generated"] as const, `${path}.mode`),
  };
  if (source.bounds !== undefined) result.bounds = normalizeLayoutRect(source.bounds, `${path}.bounds`);
  if (source.writing_mode !== undefined) {
    result.writing_mode = metadataEnum(source.writing_mode, ["vertical-rl", "horizontal-tb"] as const, `${path}.writing_mode`);
  }
  if (source.bubble_shape !== undefined) {
    result.bubble_shape = metadataEnum(source.bubble_shape, ["ellipse", "rectangle", "none"] as const, `${path}.bubble_shape`);
  }
  if (source.font_id !== undefined) {
    if (typeof source.font_id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$/.test(source.font_id)) {
      throw new DrawingPlanContractError(`${path}.font_id は登録フォントの ID で指定してください。`, `${path}.font_id`);
    }
    result.font_id = source.font_id;
  }
  if (source.font_size !== undefined) {
    result.font_size = metadataNumber(source.font_size, `${path}.font_size`, 0, 16384, true);
  }
  return result;
}

function normalizeDialogue(value: unknown, schema: DrawingPlanSchema, path: string): DrawingPlanDialogue {
  const source = record(value);
  requireLayoutSchema(source, schema, ["lettering"], path);
  return {
    id: textValue(source.id),
    ...(source.lettering === undefined ? {} : { lettering: normalizeLettering(source.lettering, `${path}.lettering`) }),
    text: textValue(source.text),
    kind: strictEnumValue(source.kind, ["spoken", "inner", "quotation", "unknown"] as const, "unknown", "dialogue.kind"),
    speaker_character_id:
      source.speaker_character_id === null ? null : textValue(source.speaker_character_id ?? source.speakerCharacterId) || undefined,
    utterance_spans: arrayValue(source.utterance_spans ?? source.utteranceSpans).map((span) => {
      const item = record(span);
      return {
        utterance_id: textValue(item.utterance_id ?? item.utteranceId),
        start: numberValue(item.start),
        end: numberValue(item.end),
      };
    }),
    placement: textValue(source.placement) || undefined,
  };
}

function normalizeAppearance(value: unknown, schema: DrawingPlanSchema, path: string): DrawingPlanAppearance {
  const source = record(value);
  requireLayoutSchema(source, schema, ["position"], path);
  return {
    id: textValue(source.id),
    ...(source.position === undefined ? {} : { position: normalizeLayoutPoint(source.position, `${path}.position`) }),
    character_id: textValue(source.character_id ?? source.characterId),
    action: textValue(source.action) || undefined,
    expression: textValue(source.expression) || undefined,
    clothing: textValue(source.clothing) || undefined,
    props: textValue(source.props) || undefined,
    placement: textValue(source.placement) || undefined,
    source_ranges: arrayValue(source.source_ranges ?? source.sourceRanges).map(normalizeRange),
  };
}

function normalizePanel(value: unknown, schema: DrawingPlanSchema, path: string): DrawingPlanPanel {
  const source = record(value);
  requireLayoutSchema(source, schema, ["frame", "visual"], path);
  return {
    id: textValue(source.id),
    reading_order: numberValue(source.reading_order ?? source.readingOrder, 1),
    purpose: textValue(source.purpose) || undefined,
    instant: textValue(source.instant) || undefined,
    composition: textValue(source.composition) || undefined,
    source_ranges: arrayValue(source.source_ranges ?? source.sourceRanges).map(normalizeRange),
    appearances: arrayValue(source.appearances).map((item, index) => normalizeAppearance(item, schema, `${path}.appearances[${index}]`)),
    dialogues: arrayValue(source.dialogues).map((item, index) => normalizeDialogue(item, schema, `${path}.dialogues[${index}]`)),
    ...(source.frame === undefined ? {} : { frame: normalizePanelFrame(source.frame, `${path}.frame`) }),
    ...(source.visual === undefined ? {} : { visual: normalizePanelVisual(source.visual, `${path}.visual`) }),
  };
}

function normalizePage(value: unknown, schema: DrawingPlanSchema, path: string): DrawingPlanPage {
  const source = record(value);
  requireLayoutSchema(source, schema, ["canvas"], path);
  return {
    id: textValue(source.id),
    ordinal: numberValue(source.ordinal, 1),
    reading_direction: strictEnumValue(source.reading_direction ?? source.readingDirection, ["rtl", "ltr"] as const, "rtl", "page.reading_direction"),
    layout: textValue(source.layout) || undefined,
    panels: arrayValue(source.panels).map((item, index) => normalizePanel(item, schema, `${path}.panels[${index}]`)),
    ...(source.canvas === undefined ? {} : { canvas: normalizePageCanvas(source.canvas, `${path}.canvas`) }),
  };
}

function normalizeDecision(value: unknown): DrawingPlanAdaptationDecision {
  const source = record(value);
  return {
    id: textValue(source.id),
    action: strictEnumValue(source.action, ["preserve", "shorten", "merge", "omit", "addition"] as const, "preserve", "adaptation_decision.action"),
    source_ranges: arrayValue(source.source_ranges ?? source.sourceRanges).map(normalizeRange),
    utterance_ids: arrayValue(source.utterance_ids ?? source.utteranceIds).filter(
      (item): item is string => typeof item === "string",
    ),
    target_ids: arrayValue(source.target_ids ?? source.targetIds).filter(
      (item): item is string => typeof item === "string",
    ),
    reason: textValue(source.reason) || undefined,
  };
}

/**
 * サーバー返却の作画計画を UI 形へ正規化する。欠落した配列は空配列に
 * するが、存在する未知の enum / schema は既定値へ書き換えず
 * DrawingPlanContractError にする (情報を黙って失わせない)。
 * 検証の正本はサーバー側。
 */
export function normalizeDrawingPlan(value: unknown): DrawingPlan {
  const source = record(value);
  const schema = strictEnumValue(source.schema, ["drawing_plan.v1", "drawing_plan.v2"] as const, "drawing_plan.v1", "schema");
  return {
    schema,
    plan_id: textValue(source.plan_id ?? source.planId, "dp_draft"),
    revision: typeof source.revision === "number" ? source.revision : undefined,
    sha256: textValue(source.sha256) || undefined,
    title: textValue(source.title) || undefined,
    mode: strictEnumValue(source.mode, ["manga", "illustration"] as const, "manga", "mode"),
    render_method: strictEnumValue(source.render_method ?? source.renderMethod, ["page_direct", "individual_panels"] as const, "page_direct", "render_method"),
    dialogue_policy: strictEnumValue(source.dialogue_policy ?? source.dialoguePolicy, ["faithful", "preserve_all"] as const, "faithful", "dialogue_policy"),
    source_document: source.source_document ? normalizeManuscriptSourceDocument(source.source_document) : undefined,
    source_ranges: arrayValue(source.source_ranges ?? source.sourceRanges).map(normalizeRange),
    characters: arrayValue(source.characters).map(normalizeCharacter),
    utterances: arrayValue(source.utterances).map((item) => {
      const utterance = record(item);
      return {
        id: textValue(utterance.id),
        source_ranges: arrayValue(utterance.source_ranges ?? utterance.sourceRanges).map(normalizeRange),
        kind: strictEnumValue(utterance.kind, ["spoken", "inner", "quotation", "unknown"] as const, "unknown", "utterance.kind"),
        speaker_character_id:
          utterance.speaker_character_id === null
            ? null
            : textValue(utterance.speaker_character_id ?? utterance.speakerCharacterId) || undefined,
        text: textValue(utterance.text) || undefined,
      };
    }),
    pages: arrayValue(source.pages).map((item, index) => normalizePage(item, schema, `pages[${index}]`)),
    adaptation_decisions: arrayValue(source.adaptation_decisions ?? source.adaptationDecisions).map(normalizeDecision),
    utterance_inventory_status: strictEnumValue(
      source.utterance_inventory_status ?? source.utteranceInventoryStatus,
      ["partial", "confirmed"] as const,
      "partial",
      "utterance_inventory_status",
    ),
    unconfirmed_utterances: normalizeUnconfirmedUtterances(source.unconfirmed_utterances ?? source.unconfirmedUtterances),
  };
}

export function normalizeSavedDrawingPlan(value: unknown): SavedDrawingPlan {
  const source = record(value);
  const plan = normalizeDrawingPlan(source.plan ?? {});
  return {
    sequence_id: textValue(source.sequence_id ?? source.sequenceId),
    sequence_revision: numberValue(source.sequence_revision ?? source.sequenceRevision, 1),
    plan_revision: numberValue(source.plan_revision ?? source.planRevision, plan.revision ?? 1),
    plan_sha256: textValue(source.plan_sha256 ?? source.planSha256),
    source_snapshot_sha256: textValue(source.source_snapshot_sha256 ?? source.sourceSnapshotSha256) || undefined,
    plan,
    versions: arrayValue(source.versions).map((item) => {
      const version = record(item);
      return {
        revision: numberValue(version.revision, 1),
        sha256: textValue(version.sha256),
        sequence_revision: numberValue(version.sequence_revision ?? version.sequenceRevision, 1),
        updated_at: textValue(version.updated_at ?? version.updatedAt) || undefined,
      };
    }),
    utterance_inventory_status: strictEnumValue(
      source.utterance_inventory_status ?? source.utteranceInventoryStatus,
      ["partial", "confirmed"] as const,
      plan.utterance_inventory_status ?? "partial",
      "utterance_inventory_status",
    ),
    unconfirmed_utterances: normalizeUnconfirmedUtterances(source.unconfirmed_utterances ?? source.unconfirmedUtterances),
  };
}

function normalizeValidationIssues(value: unknown): DrawingPlanValidationIssue[] {
  return arrayValue(value).map((item) => {
    if (typeof item === "string") return { message: item };
    const issue = record(item);
    return {
      code: textValue(issue.code) || undefined,
      message: textValue(issue.message ?? issue.detail, "検証結果の詳細がありません"),
      path: textValue(issue.path) || undefined,
    };
  });
}

export function normalizeValidationResult(value: unknown): DrawingPlanValidationResult {
  const source = record(value);
  return {
    valid: source.valid === true,
    errors: normalizeValidationIssues(source.errors),
    needs_confirmation: normalizeValidationIssues(source.needs_confirmation ?? source.needsConfirmation),
    plan_sha256: textValue(source.plan_sha256 ?? source.planSha256) || undefined,
    source_snapshot_sha256: textValue(source.source_snapshot_sha256 ?? source.sourceSnapshotSha256) || undefined,
    utterance_inventory_status: strictEnumValue(
      source.utterance_inventory_status ?? source.utteranceInventoryStatus,
      ["partial", "confirmed"] as const,
      "partial",
      "utterance_inventory_status",
    ),
    unconfirmed_utterances: normalizeUnconfirmedUtterances(source.unconfirmed_utterances ?? source.unconfirmedUtterances),
  };
}

export function normalizeDrawingPlanCandidate(value: unknown): DrawingPlanCandidate {
  const source = record(value);
  return {
    plan: normalizeDrawingPlan(source.plan ?? {}),
    plan_id: textValue(source.plan_id ?? source.planId),
    sequence_id: textValue(source.sequence_id ?? source.sequenceId),
    sequence_revision: numberValue(source.sequence_revision ?? source.sequenceRevision, 1),
    plan_sha256: textValue(source.plan_sha256 ?? source.planSha256) || undefined,
    source_snapshot_sha256: textValue(source.source_snapshot_sha256 ?? source.sourceSnapshotSha256) || undefined,
    validation: source.validation ? normalizeValidationResult(source.validation) : undefined,
    source: source.source
      ? {
          provider_id: textValue(record(source.source).provider_id ?? record(source.source).providerId) || undefined,
          model_id: textValue(record(source.source).model_id ?? record(source.source).modelId) || undefined,
          job_id: textValue(record(source.source).job_id ?? record(source.source).jobId) || undefined,
          draft_id: textValue(record(source.source).draft_id ?? record(source.source).draftId) || undefined,
        }
      : undefined,
  };
}

function normalizePageExecutionResult(value: unknown): DrawingPlanPageExecutionResult {
  const source = record(value);
  return {
    page_id: textValue(source.page_id ?? source.pageId) || undefined,
    target_id: textValue(source.target_id ?? source.targetId) || undefined,
    status: textValue(source.status, "unknown"),
    run_id: textValue(source.run_id ?? source.runId) || undefined,
    output_version_id: textValue(source.output_version_id ?? source.outputVersionId) || undefined,
    output_version_ids: arrayValue(source.output_version_ids ?? source.outputVersionIds).filter(
      (item): item is string => typeof item === "string",
    ),
    operation_key:
      textValue(source.operation_key ?? source.operationKey ?? source.idempotency_key ?? source.idempotencyKey) || undefined,
    request_digest: textValue(source.request_digest ?? source.requestDigest) || undefined,
    reused: source.reused === true,
    error: source.error
      ? {
          code: textValue(record(source.error).code) || undefined,
          message: textValue(record(source.error).message),
        }
      : undefined,
    needs_confirmation: source.needs_confirmation
      ? normalizeValidationIssues(source.needs_confirmation)
      : undefined,
  };
}

export function normalizePrepareResult(value: unknown): DrawingPlanPrepareResult {
  const source = record(value);
  return {
    sequence_id: textValue(source.sequence_id ?? source.sequenceId),
    sequence_revision: numberValue(source.sequence_revision ?? source.sequenceRevision, 1),
    plan_revision: numberValue(source.plan_revision ?? source.planRevision, 1),
    plan_sha256: textValue(source.plan_sha256 ?? source.planSha256),
    source_snapshot_sha256: textValue(source.source_snapshot_sha256 ?? source.sourceSnapshotSha256) || undefined,
    image_model_selection_id:
      textValue(source.image_model_selection_id ?? source.imageModelSelectionId) || undefined,
    provider_id: textValue(source.provider_id ?? source.providerId) || undefined,
    provider_model_id: textValue(source.provider_model_id ?? source.providerModelId) || undefined,
    status: textValue(source.status, "unknown"),
    needs_confirmation: source.needs_confirmation
      ? normalizeValidationIssues(source.needs_confirmation)
      : undefined,
    pages: arrayValue(source.pages).map(normalizePageExecutionResult),
  };
}

export function normalizeExecuteResult(value: unknown): DrawingPlanExecuteResult {
  const prepared = normalizePrepareResult(value);
  return { ...prepared };
}

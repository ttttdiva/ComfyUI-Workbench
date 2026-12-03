/**
 * 作画計画 (drawing_plan.v1) の HTTP クライアント。
 * `api/sequenceClient.ts` と同じ通信パターン（baseUrl / getToken /
 * fetchImpl / AbortSignal）を使う。
 *
 * 未登録 API の扱い（重要）:
 * - 計画生成 (C)・実行準備/実行 (B) のルーターは `apps/api/main.py` に
 *   登録済み。`GET` によるプローブで 405 が返れば原則登録済み
 *   (Allow ヘッダーがある場合だけ POST の有無で判定する)、
 *   FastAPI 既定の 404 ({"detail": "Not Found"}) が返れば未登録と
 *   判定する（POST 系ルートへの GET は副作用が無い）。未登録の操作は
 *   `drawing_plan_endpoint_unregistered` の型付きエラーにし、固定サンプル
 *   や推測の成功応答は絶対に返さない。
 * - 404 の区別: FastAPI の未登録ルートは detail `"Not Found"` を返す。
 *   登録済みルートの 404 は「Sequence not found」等の具体的な detail を
 *   返すため、その違いで判定する（サーバー実装に依存する発見的な判定で
 *   あることを明記する。登録後に挙動が変わればここを直す）。
 * - 401/403 は認可エラーとしてそのまま伝え、呼び出し元は対象と
 *   未実行/不明を報告して停止する。再送はしない。
 * - 静的ファイル配信 (StaticFiles) を同居させると、API ルートに存在しない
 *   GET は StaticFiles の 404 (plain text) になる。JSON の detail が
 *   "Not Found" でない 404 は登録有無が判定不能のため unknown (未確定)
 *   とし、未登録と誤判定しない。POST は API ルートが StaticFiles より
 *   先に照合されるため、POST 自体の到達には影響しない。
 * - その他 (ネットワーク断など) は unknown として「未確定」と表示し、
 *   明示操作の正式な応答で登録状態を確定させる。
 */

import {
  normalizeDrawingPlanCandidate,
  normalizeExecuteResult,
  normalizePrepareResult,
  normalizeSavedDrawingPlan,
  normalizeValidationResult,
  type DrawingPlanCandidate,
  type DrawingPlanEndpointAvailability,
  type DrawingPlanEndpointState,
  type DrawingPlanExecuteInput,
  type DrawingPlanExecuteResult,
  type DrawingPlanJob,
  type DrawingPlanPlanInput,
  type DrawingPlanPrepareInput,
  type DrawingPlanPrepareResult,
  type DrawingPlanSaveInput,
  type DrawingPlanValidationResult,
  type SavedDrawingPlan,
} from "./drawingPlanTypes";

type JsonRecord = Record<string, unknown>;

export type DrawingPlanApiErrorCode =
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "invalid_request"
  | "conflict"
  | "unavailable"
  | "drawing_plan_endpoint_unregistered"
  | "drawing_plan_planning_pending"
  | "request_error";

export class DrawingPlanApiError extends Error {
  readonly status: number;
  readonly code: DrawingPlanApiErrorCode;
  readonly retryable: boolean;
  readonly detail?: JsonRecord;
  /** 202 で返された計画ジョブの ID（復旧用）。 */
  readonly jobId?: string;

  constructor(
    status: number,
    code: DrawingPlanApiErrorCode,
    message: string,
    retryable = false,
    detail?: JsonRecord,
    jobId?: string,
  ) {
    super(message);
    this.name = "DrawingPlanApiError";
    this.status = status;
    this.code = code;
    this.retryable = retryable;
    this.detail = detail;
    this.jobId = jobId;
  }
}

export interface DrawingPlanApiClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
}

/**
 * 計画生成・実行の安定した操作キー。同じ入力の再送は同じキーを使い、
 * 盲目的な再送で二重生成しないためのもの。入力が変われば呼び出し元が
 * 新しいキーを作る。
 */
export function createDrawingPlanOperationKey(): string {
  const random =
    typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}-${Math.floor(Math.random() * 0xffffffff).toString(36)}`;
  return `dp-${random}`;
}

export interface DrawingPlanApiClient {
  /** 計画生成・実行ルートの登録状態を副作用なしで調べる。 */
  probeAvailability(sequenceId: string, signal?: AbortSignal): Promise<DrawingPlanEndpointAvailability>;
  /** 保存済み計画。未保存は null。Sequence 自体が無ければ not_found。 */
  getDrawingPlan(sequenceId: string, signal?: AbortSignal): Promise<SavedDrawingPlan | null>;
  /** 計画を検証して保存する。古い sequence_revision は 409。 */
  saveDrawingPlan(sequenceId: string, input: DrawingPlanSaveInput, signal?: AbortSignal): Promise<SavedDrawingPlan>;
  /** 計画だけを検証する読取操作。書き込まない。 */
  validateDrawingPlan(sequenceId: string, plan: unknown, signal?: AbortSignal): Promise<DrawingPlanValidationResult>;
  /** 計画候補を生成する。処理中は 202 相当の pending エラーを投げる。 */
  planDrawingPlan(sequenceId: string, input: DrawingPlanPlanInput): Promise<DrawingPlanCandidate>;
  /** 計画ジョブの状態だけを返す。計画本文は plan + recovery_job_id で取る。 */
  getDrawingPlanJob(sequenceId: string, jobId: string, signal?: AbortSignal): Promise<DrawingPlanJob>;
  /** 指定ページの生成準備（読取操作。Run を作らない）。 */
  prepareDrawingPlanExecution(
    sequenceId: string,
    input: DrawingPlanPrepareInput,
    signal?: AbortSignal,
  ): Promise<DrawingPlanPrepareResult>;
  /** 指定ページを既存 Run 境界へキューする。 */
  executeDrawingPlan(
    sequenceId: string,
    input: DrawingPlanExecuteInput,
    signal?: AbortSignal,
  ): Promise<DrawingPlanExecuteResult>;
}

const record = (value: unknown): JsonRecord =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as JsonRecord) : {};

/** FastAPI が未登録ルートに返す既定の detail。本文がこれと完全一致する場合のみ未登録と判定する。 */
function isFastApiRouteNotFound(detail: unknown): boolean {
  return detail === "Not Found";
}

function toDrawingPlanError(status: number, payload: unknown): DrawingPlanApiError {
  const body = record(payload);
  const detail = record(body.detail);
  const detailText = typeof body.detail === "string" ? body.detail : undefined;
  const message =
    typeof detail.message === "string"
      ? detail.message
      : detailText ?? "作画計画の要求を完了できませんでした。";
  const retryable = detail.retryable === true || record(body.error).retryable === true;
  const errorDetail = Object.keys(detail).length ? detail : undefined;

  if (status === 401) {
    return new DrawingPlanApiError(status, "unauthorized", "認証が必要です。作画計画の操作は実行していません。", false, errorDetail);
  }
  if (status === 403) {
    return new DrawingPlanApiError(status, "forbidden", "このセッションには作画計画の操作権限がありません。実行していません。", false, errorDetail);
  }
  if (status === 405) {
    // この path には POST が登録されていない。StaticFiles 同居時も POST は
    // API ルートが先に照合されるため、405 は未登録の証拠になる。
    return new DrawingPlanApiError(status, "drawing_plan_endpoint_unregistered", "endpoint not registered", false, errorDetail);
  }
  if (status === 404 && isFastApiRouteNotFound(body.detail)) {
    return new DrawingPlanApiError(
      status,
      "drawing_plan_endpoint_unregistered",
      "この作画計画 API はサーバーに未登録です。登録されるまで利用できません。",
      false,
      errorDetail,
    );
  }
  if (status === 404) {
    return new DrawingPlanApiError(status, "not_found", message, false, errorDetail);
  }
  if (status === 409) {
    return new DrawingPlanApiError(status, "conflict", message || "対象が変更されています。再読込してから続けます。", false, errorDetail);
  }
  if (status === 422) {
    return new DrawingPlanApiError(status, "invalid_request", message, false, errorDetail);
  }
  if (status === 503) {
    return new DrawingPlanApiError(status, "unavailable", message || "作画計画の保存先が設定されていません。", retryable, errorDetail);
  }
  return new DrawingPlanApiError(status, "request_error", message, retryable, errorDetail);
}

function planRequestBody(input: DrawingPlanPlanInput): JsonRecord {
  return {
    ...(input.sequence_revision !== undefined ? { sequence_revision: input.sequence_revision } : {}),
    ...(input.source_document !== undefined ? { source_document: input.source_document } : {}),
    source_ranges: input.source_ranges,
    characters: input.characters ?? [],
    mode: input.mode ?? "manga",
    render_method: input.render_method ?? "page_direct",
    dialogue_policy: input.dialogue_policy ?? "faithful",
    direction: input.direction ?? "",
    ...(input.provider_id !== undefined ? { provider_id: input.provider_id } : {}),
    ...(input.model_id !== undefined ? { model_id: input.model_id } : {}),
    ...(input.operation_idempotency_key !== undefined
      ? { operation_idempotency_key: input.operation_idempotency_key }
      : {}),
    external_egress_approved: input.external_egress_approved ?? false,
    ...(input.plan_id !== undefined ? { plan_id: input.plan_id } : {}),
    ...(input.title !== undefined ? { title: input.title } : {}),
    ...(input.recovery_job_id !== undefined ? { recovery_job_id: input.recovery_job_id } : {}),
  };
}

export function createDrawingPlanApiClient(options: DrawingPlanApiClientOptions = {}): DrawingPlanApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchImpl ?? fetch;

  async function rawRequest(
    path: string,
    init: RequestInit = {},
  ): Promise<{ status: number; payload: unknown; headers: Record<string, string> }> {
    const headers = new Headers(init.headers);
    headers.set("Accept", "application/json");
    if (init.body !== undefined) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await fetchImpl(`${baseUrl}${path}`, { ...init, headers });
    const text = await response.text();
    let payload: unknown;
    try {
      payload = text ? JSON.parse(text) : undefined;
    } catch {
      payload = undefined;
    }
    const responseHeaders: Record<string, string> = {};
    response.headers.forEach((value, name) => {
      responseHeaders[name.toLowerCase()] = value;
    });
    return { status: response.status, payload, headers: responseHeaders };
  }

  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const { status, payload } = await rawRequest(path, init);
    if (status >= 200 && status < 300) return payload as T;
    throw toDrawingPlanError(status, payload);
  }

  /**
   * POST 系ルートへの GET。副作用なし。405 は原則登録済み (Allow ヘッダー
   * がある場合だけ POST の有無で判定)。404 は FastAPI 既定の
   * {"detail": "Not Found"} の場合だけ未登録で、それ以外は unknown
   * (StaticFiles 同居時は登録済みでも plain text の 404 になるため)。
   */
  async function probePostRoute(path: string, signal?: AbortSignal): Promise<DrawingPlanEndpointState> {
    try {
      const { status, payload, headers } = await rawRequest(path, { method: "GET", ...(signal ? { signal } : {}) });
      if (status === 405) {
        const allow = headers["allow"];
        if (allow === undefined) return "registered";
        const methods = allow.split(",").map((method) => method.trim().toUpperCase());
        return methods.includes("POST") ? "registered" : "unregistered";
      }
      if (status === 404) return isFastApiRouteNotFound(record(payload).detail) ? "unregistered" : "unknown";
      if (status === 401 || status === 403) return "auth_error";
      return "unknown";
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") throw error;
      return "unknown";
    }
  }

  const encoded = (sequenceId: string) => encodeURIComponent(sequenceId);
  const base = (sequenceId: string) => `/api/v1/sequences/${encoded(sequenceId)}/drawing-plan`;

  return {
    async probeAvailability(sequenceId, signal) {
      const [planning, prepare, execute] = await Promise.all([
        probePostRoute(`${base(sequenceId)}/plan`, signal),
        probePostRoute(`${base(sequenceId)}/prepare`, signal),
        probePostRoute(`${base(sequenceId)}/execute`, signal),
      ]);
      return {
        planning,
        prepare,
        execute,
        // ジョブ照会は計画生成と同じルーターに属する。
        jobs: planning,
        checkedAt: new Date().toISOString(),
      };
    },

    async getDrawingPlan(sequenceId, signal) {
      const { status, payload } = await rawRequest(base(sequenceId), { ...(signal ? { signal } : {}) });
      if (status === 200) return normalizeSavedDrawingPlan(payload);
      if (status === 404) {
        const detail = record(payload).detail;
        // 未保存は null。Sequence 自体が無い 404 はエラーにする。
        if (typeof detail === "string" && detail.includes("Drawing plan is not saved")) return null;
        if (isFastApiRouteNotFound(detail)) {
          throw new DrawingPlanApiError(
            status,
            "drawing_plan_endpoint_unregistered",
            "作画計画の保存 API はサーバーに未登録です。",
          );
        }
        throw toDrawingPlanError(status, payload);
      }
      if (status >= 200 && status < 300) return normalizeSavedDrawingPlan(payload);
      throw toDrawingPlanError(status, payload);
    },

    async saveDrawingPlan(sequenceId, input, signal) {
      const saved = await request<unknown>(base(sequenceId), {
        method: "PUT",
        body: JSON.stringify({ sequence_revision: input.sequence_revision, plan: input.plan }),
        ...(signal ? { signal } : {}),
      });
      return normalizeSavedDrawingPlan(saved);
    },

    async validateDrawingPlan(sequenceId, plan, signal) {
      const result = await request<unknown>(`${base(sequenceId)}/validate`, {
        method: "POST",
        body: JSON.stringify({ plan }),
        ...(signal ? { signal } : {}),
      });
      return normalizeValidationResult(result);
    },

    async planDrawingPlan(sequenceId, input) {
      const { status, payload } = await rawRequest(`${base(sequenceId)}/plan`, {
        method: "POST",
        body: JSON.stringify(planRequestBody(input)),
        ...(input.signal ? { signal: input.signal } : {}),
      });
      if (status === 201) return normalizeDrawingPlanCandidate(payload);
      if (status === 202) {
        const detail = record(record(payload).detail);
        const jobId =
          typeof detail.job_id === "string"
            ? detail.job_id
            : typeof record(payload).job_id === "string"
              ? (record(payload).job_id as string)
              : undefined;
        throw new DrawingPlanApiError(
          status,
          "drawing_plan_planning_pending",
          "計画生成が処理中です。ジョブ ID で復旧できます。",
          true,
          Object.keys(detail).length ? detail : undefined,
          jobId,
        );
      }
      throw toDrawingPlanError(status, payload);
    },

    async getDrawingPlanJob(sequenceId, jobId, signal) {
      const job = await request<unknown>(`${base(sequenceId)}/jobs/${encodeURIComponent(jobId)}`, {
        ...(signal ? { signal } : {}),
      });
      const value = record(job);
      return {
        job_id: typeof value.job_id === "string" ? value.job_id : jobId,
        status: typeof value.status === "string" ? value.status : "unknown",
        draft_id: typeof value.draft_id === "string" ? value.draft_id : undefined,
        request_digest: typeof value.request_digest === "string" ? value.request_digest : undefined,
      };
    },

    async prepareDrawingPlanExecution(sequenceId, input, signal) {
      const result = await request<unknown>(`${base(sequenceId)}/prepare`, {
        method: "POST",
        body: JSON.stringify({
          sequence_revision: input.sequence_revision,
          ...(input.page_ids !== undefined ? { page_ids: input.page_ids } : {}),
          ...(input.image_model_selection_id !== undefined
            ? { image_model_selection_id: input.image_model_selection_id }
            : {}),
          confirm: input.confirm ?? false,
          accept_metered_generation: input.accept_metered_generation ?? false,
          ...(input.seed !== undefined ? { seed: input.seed } : {}),
        }),
        ...(signal ? { signal } : {}),
      });
      return normalizePrepareResult(result);
    },

    async executeDrawingPlan(sequenceId, input, signal) {
      const result = await request<unknown>(`${base(sequenceId)}/execute`, {
        method: "POST",
        body: JSON.stringify({
          sequence_revision: input.sequence_revision,
          ...(input.page_ids !== undefined ? { page_ids: input.page_ids } : {}),
          ...(input.image_model_selection_id !== undefined
            ? { image_model_selection_id: input.image_model_selection_id }
            : {}),
          confirm: input.confirm ?? false,
          regenerate: input.regenerate ?? false,
          ...(input.operation_idempotency_key !== undefined
            ? { operation_idempotency_key: input.operation_idempotency_key }
            : {}),
          accept_metered_generation: input.accept_metered_generation ?? false,
          ...(input.seed !== undefined ? { seed: input.seed } : {}),
        }),
        ...(signal ? { signal } : {}),
      });
      return normalizeExecuteResult(result);
    },
  };
}

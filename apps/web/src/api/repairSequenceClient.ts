import type {
  BodyRepairGenerateResult,
  BodyRepairGenerateSettings,
  BodyRepairPlan,
} from "./imageGenerationTypes";
import type { ImageToolRunResult } from "./imageToolsClient";
import { StudioApiError } from "./client";

export type RepairSequenceStage =
  | "focus_prepare"
  | "focus_generation"
  | "focus_composite"
  | "body_repair"
  | "completed"
  | "failed"
  | "cancelled";

export interface RepairMaskPreset {
  id: string;
  label: string;
  phrase: string;
}

export interface RepairMaskPresetCatalog {
  schema?: "repair-mask-presets/v1";
  available: boolean;
  reason: "ok" | "missing" | "invalid_json" | "unknown_schema" | "invalid_content";
  presets: RepairMaskPreset[];
}

export interface RepairSequenceSnapshot {
  schemaVersion: "1.0";
  status: RepairSequenceStage;
  sourceOutputVersionId: string;
  /** Canonical Output identity returned by the server (usually `out_…`). */
  sourceOutputId?: string;
  /** The original source Run used for client-side attestation. */
  sourceRunId?: string;
  sourceAssetId: string;
  sourceChecksum: string;
  maskAssetId: string;
  maskChecksum: string;
  focusRunId?: string;
  focusCompositeRunId?: string;
  focusOutputVersionId?: string;
  bodyRepairPlanId?: string;
  bodyRepairStatus?: string;
  bodyRepairRunId?: string;
  resultOutputVersionId?: string;
  errorCode?: string;
  errorMessage?: string;
}

export interface RepairSequenceContinueInput {
  sourceOutputVersionId: string;
  focusOutputVersionId: string;
  maskAssetId: string;
  idempotencyKey: string;
  sourceChecksum?: string;
  maskChecksum?: string;
  focusRunId?: string;
  focusCompositeRunId: string;
}

export interface RepairSequenceResponse {
  sequence: RepairSequenceSnapshot;
  plan: BodyRepairPlan;
}

export interface RepairSequenceApiClient {
  continueSequence(input: RepairSequenceContinueInput): Promise<RepairSequenceResponse>;
  cancelSequence?(input: { planId?: string; idempotencyKey: string; expectedRevision?: number }): Promise<BodyRepairPlan>;
  getBodyRepairPlan(planId: string): Promise<BodyRepairPlan>;
  autoSelectTarget(input: { planId: string; maskAssetId: string; expectedRevision: number; minOverlapRatio?: number; tieMargin?: number }): Promise<BodyRepairPlan>;
  listMaskPresets?(): Promise<RepairMaskPresetCatalog>;
}

export interface RepairSequenceClientOptions {
  baseUrl?: string;
  getToken?: () => string | undefined;
  fetchImpl?: typeof fetch;
  /** Optional authenticated transport used by the existing API clients. */
  fetchWithAuth?: typeof fetch;
}

type RecordValue = Record<string, unknown>;

const record = (value: unknown): RecordValue => (
  value && typeof value === "object" && !Array.isArray(value)
    ? value as RecordValue
    : {}
);

const stringValue = (value: unknown): string | undefined => (
  typeof value === "string" && value.length > 0 ? value : undefined
);

const numberValue = (value: unknown): number | undefined => (
  typeof value === "number" && Number.isFinite(value) ? value : undefined
);

const arrayValue = (value: unknown): unknown[] => Array.isArray(value) ? value : [];
const SERVER_RUN_ID_PATTERN = /^run_[A-Za-z0-9_-]{8,160}$/;

function requiredString(value: unknown, label: string): string {
  const result = stringValue(value);
  if (!result) throw new Error(`Repair sequence response is missing ${label}.`);
  return result;
}

function mapBodyRepairPlan(value: unknown): BodyRepairPlan {
  const source = record(value);
  const rawPersons = arrayValue(source.persons);
  return {
    planId: requiredString(source.plan_id ?? source.planId, "plan id"),
    status: requiredString(source.status, "plan status") as BodyRepairPlan["status"],
    revision: numberValue(source.revision) ?? 1,
    sourceOutputVersionId: requiredString(source.source_output_version_id ?? source.sourceOutputVersionId, "source output version"),
    sourceOutputId: requiredString(source.source_output_id ?? source.sourceOutputId, "source output"),
    sourceAssetId: requiredString(source.source_asset_id ?? source.sourceAssetId, "source asset"),
    sourceChecksum: requiredString(source.source_checksum ?? source.sourceChecksum, "source checksum"),
    sourceContentUrl: requiredString(source.source_content_url ?? source.sourceContentUrl, "source content URL"),
    sourceWidth: numberValue(source.source_width ?? source.sourceWidth) ?? 1,
    sourceHeight: numberValue(source.source_height ?? source.sourceHeight) ?? 1,
    persons: rawPersons.map((value) => {
      const person = record(value);
      const bbox = Array.isArray(person.bbox_xyxy ?? person.bboxXyxy)
        ? (person.bbox_xyxy ?? person.bboxXyxy) as unknown[]
        : [];
      return {
        personIndex: numberValue(person.person_index ?? person.personIndex) ?? 0,
        maskAssetId: requiredString(person.mask_asset_id ?? person.maskAssetId, "person mask asset"),
        maskChecksum: requiredString(person.mask_checksum ?? person.maskChecksum, "person mask checksum"),
        maskContentUrl: requiredString(person.mask_content_url ?? person.maskContentUrl, "person mask URL"),
        bboxXyxy: [
          numberValue(bbox[0]) ?? 0,
          numberValue(bbox[1]) ?? 0,
          numberValue(bbox[2]) ?? 0,
          numberValue(bbox[3]) ?? 0,
        ],
        areaRatio: numberValue(person.area_ratio ?? person.areaRatio) ?? 0,
      };
    }),
    ...(stringValue(source.selected_person_index ?? source.selectedPersonIndex) === undefined && numberValue(source.selected_person_index ?? source.selectedPersonIndex) === undefined
      ? {}
      : { selectedPersonIndex: numberValue(source.selected_person_index ?? source.selectedPersonIndex) }),
    ...(stringValue(source.observed_mask_asset_id ?? source.observedMaskAssetId) ? { observedMaskAssetId: stringValue(source.observed_mask_asset_id ?? source.observedMaskAssetId) } : {}),
    ...(stringValue(source.inferred_mask_asset_id ?? source.inferredMaskAssetId) ? { inferredMaskAssetId: stringValue(source.inferred_mask_asset_id ?? source.inferredMaskAssetId) } : {}),
    ...(stringValue(source.auto_mask_asset_id ?? source.autoMaskAssetId) ? { autoMaskAssetId: stringValue(source.auto_mask_asset_id ?? source.autoMaskAssetId) } : {}),
    ...(stringValue(source.final_mask_asset_id ?? source.finalMaskAssetId) ? { finalMaskAssetId: stringValue(source.final_mask_asset_id ?? source.finalMaskAssetId) } : {}),
    ...(stringValue(source.overlay_asset_id ?? source.overlayAssetId) ? { overlayAssetId: stringValue(source.overlay_asset_id ?? source.overlayAssetId) } : {}),
    ...(stringValue(source.observed_mask_content_url ?? source.observedMaskContentUrl) ? { observedMaskContentUrl: stringValue(source.observed_mask_content_url ?? source.observedMaskContentUrl) } : {}),
    ...(stringValue(source.inferred_mask_content_url ?? source.inferredMaskContentUrl) ? { inferredMaskContentUrl: stringValue(source.inferred_mask_content_url ?? source.inferredMaskContentUrl) } : {}),
    ...(stringValue(source.auto_mask_content_url ?? source.autoMaskContentUrl) ? { autoMaskContentUrl: stringValue(source.auto_mask_content_url ?? source.autoMaskContentUrl) } : {}),
    ...(stringValue(source.final_mask_content_url ?? source.finalMaskContentUrl) ? { finalMaskContentUrl: stringValue(source.final_mask_content_url ?? source.finalMaskContentUrl) } : {}),
    ...(stringValue(source.overlay_content_url ?? source.overlayContentUrl) ? { overlayContentUrl: stringValue(source.overlay_content_url ?? source.overlayContentUrl) } : {}),
    ...(stringValue(source.repair_run_id ?? source.repairRunId) ? { repairRunId: stringValue(source.repair_run_id ?? source.repairRunId) } : {}),
    ...(stringValue(source.result_output_version_id ?? source.resultOutputVersionId) ? { resultOutputVersionId: stringValue(source.result_output_version_id ?? source.resultOutputVersionId) } : {}),
    warnings: arrayValue(source.warnings).filter((item): item is string => typeof item === "string"),
    ...(stringValue(source.error_code ?? source.errorCode) ? { errorCode: stringValue(source.error_code ?? source.errorCode) } : {}),
    ...(stringValue(source.error_message ?? source.errorMessage) ? { errorMessage: stringValue(source.error_message ?? source.errorMessage) } : {}),
  };
}

function mapSequence(value: unknown): RepairSequenceSnapshot {
  const source = record(value);
  const status = requiredString(source.status, "sequence status");
  if (!["focus_prepare", "focus_generation", "focus_composite", "body_repair", "completed", "failed", "cancelled"].includes(status)) {
    throw new Error("Repair sequence response contains an unknown stage.");
  }
  const sourceOutputId = requiredString(source.source_output_id ?? source.sourceOutputId, "source output");
  const rawSourceRunId = stringValue(source.source_run_id ?? source.sourceRunId);
  if (rawSourceRunId && !SERVER_RUN_ID_PATTERN.test(rawSourceRunId)) {
    throw new Error("Repair sequence response contains an invalid source Run.");
  }
  return {
    schemaVersion: "1.0",
    status: status as RepairSequenceStage,
    sourceOutputVersionId: requiredString(source.source_output_version_id ?? source.sourceOutputVersionId, "source output version"),
    sourceOutputId,
    ...(rawSourceRunId ? { sourceRunId: rawSourceRunId } : {}),
    sourceAssetId: requiredString(source.source_asset_id ?? source.sourceAssetId, "source asset"),
    sourceChecksum: requiredString(source.source_checksum ?? source.sourceChecksum, "source checksum"),
    maskAssetId: requiredString(source.mask_asset_id ?? source.maskAssetId, "mask asset"),
    maskChecksum: requiredString(source.mask_checksum ?? source.maskChecksum, "mask checksum"),
    ...(stringValue(source.focus_run_id ?? source.focusRunId) ? { focusRunId: stringValue(source.focus_run_id ?? source.focusRunId) } : {}),
    ...(stringValue(source.focus_composite_run_id ?? source.focusCompositeRunId) ? { focusCompositeRunId: stringValue(source.focus_composite_run_id ?? source.focusCompositeRunId) } : {}),
    ...(stringValue(source.focus_output_version_id ?? source.focusOutputVersionId) ? { focusOutputVersionId: stringValue(source.focus_output_version_id ?? source.focusOutputVersionId) } : {}),
    ...(stringValue(source.body_repair_plan_id ?? source.bodyRepairPlanId) ? { bodyRepairPlanId: stringValue(source.body_repair_plan_id ?? source.bodyRepairPlanId) } : {}),
    ...(stringValue(source.body_repair_status ?? source.bodyRepairStatus) ? { bodyRepairStatus: stringValue(source.body_repair_status ?? source.bodyRepairStatus) } : {}),
    ...(stringValue(source.body_repair_run_id ?? source.bodyRepairRunId) ? { bodyRepairRunId: stringValue(source.body_repair_run_id ?? source.bodyRepairRunId) } : {}),
    ...(stringValue(source.result_output_version_id ?? source.resultOutputVersionId) ? { resultOutputVersionId: stringValue(source.result_output_version_id ?? source.resultOutputVersionId) } : {}),
    ...(stringValue(source.error_code ?? source.errorCode) ? { errorCode: stringValue(source.error_code ?? source.errorCode) } : {}),
    ...(stringValue(source.error_message ?? source.errorMessage) ? { errorMessage: stringValue(source.error_message ?? source.errorMessage) } : {}),
  };
}

function mapResponse(value: unknown): RepairSequenceResponse {
  const source = record(value);
  return {
    sequence: mapSequence(source.sequence ?? source),
    plan: mapBodyRepairPlan(source.plan),
  };
}

function mapMaskPresetCatalog(value: unknown): RepairMaskPresetCatalog {
  const source = record(value);
  const reason = stringValue(source.reason);
  const allowedReasons = new Set(["ok", "missing", "invalid_json", "unknown_schema", "invalid_content"]);
  const presets = Array.isArray(source.presets)
    ? source.presets.map((item) => {
      const preset = record(item);
      const id = stringValue(preset.id);
      const label = stringValue(preset.label);
      const phrase = stringValue(preset.phrase);
      return id && label && phrase ? { id, label, phrase } : undefined;
    }).filter((item): item is RepairMaskPreset => Boolean(item))
    : [];
  return {
    ...(source.schema === "repair-mask-presets/v1" ? { schema: "repair-mask-presets/v1" as const } : {}),
    available: source.available === true && presets.length > 0,
    reason: allowedReasons.has(reason ?? "") ? reason as RepairMaskPresetCatalog["reason"] : "invalid_content",
    presets,
  };
}

export function createRepairSequenceIdempotencyKey(): string {
  const uuid = typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  return `repair-sequence-${uuid}`;
}

export function createHttpRepairSequenceApiClient(options: RepairSequenceClientOptions = {}): RepairSequenceApiClient {
  const baseUrl = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetchImpl = options.fetchWithAuth ?? options.fetchImpl ?? fetch;

  async function request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = new Headers(init?.headers);
    headers.set("Accept", "application/json");
    if (init?.body && !(init.body instanceof Blob)) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await fetchImpl(`${baseUrl}${path}`, { ...init, headers });
    if (!response.ok) {
      let detail = "";
      try {
        const body = record(await response.json());
        const candidate = body.detail;
        if (typeof candidate === "string") detail = `: ${candidate}`;
        else if (candidate && typeof candidate === "object") {
          const detailRecord = record(candidate);
          const code = stringValue(detailRecord.code);
          const message = stringValue(detailRecord.message);
          const manualSelectionRequired = detailRecord.manual_selection_required === true;
          if (code || message || manualSelectionRequired) {
            detail = `: ${[
              manualSelectionRequired ? "manual_selection_required" : undefined,
              code,
              message,
            ].filter(Boolean).join(" ")}`;
          }
        }
      } catch {
        // Keep status-only error when the server did not return JSON.
      }
      throw new StudioApiError(
        response.status,
        response.status === 404 ? "not_found" : "request_error",
        `Repair sequence request failed (${response.status})${detail}`,
      );
    }
    return await response.json() as T;
  }

  return {
    async continueSequence(input) {
      const raw = await request<unknown>("/api/v1/body-repairs/sequence", {
        method: "POST",
        body: JSON.stringify({
          source_output_version_id: input.sourceOutputVersionId,
          focus_output_version_id: input.focusOutputVersionId,
          mask_asset_id: input.maskAssetId,
          idempotency_key: input.idempotencyKey,
          ...(input.sourceChecksum ? { source_checksum: input.sourceChecksum } : {}),
          ...(input.maskChecksum ? { mask_checksum: input.maskChecksum } : {}),
          ...(input.focusRunId ? { focus_run_id: input.focusRunId } : {}),
          ...(input.focusCompositeRunId ? { focus_composite_run_id: input.focusCompositeRunId } : {}),
        }),
      });
      return mapResponse(raw);
    },
    async cancelSequence(input) {
      const path = input.planId
        ? `/api/v1/body-repairs/sequence/${encodeURIComponent(input.planId)}/cancel`
        : "/api/v1/body-repairs/sequence/cancel";
      const raw = await request<unknown>(path, {
        method: "POST",
        body: JSON.stringify({
          idempotency_key: input.idempotencyKey,
          ...(input.expectedRevision === undefined ? {} : { expected_revision: input.expectedRevision }),
        }),
      });
      return mapBodyRepairPlan(raw);
    },
    async getBodyRepairPlan(planId) {
      const raw = await request<unknown>(`/api/v1/body-repairs/${encodeURIComponent(planId)}`);
      return mapBodyRepairPlan(raw);
    },
    async autoSelectTarget(input) {
      const raw = await request<unknown>(`/api/v1/body-repairs/sequence/${encodeURIComponent(input.planId)}/target`, {
        method: "POST",
        body: JSON.stringify({
          mask_asset_id: input.maskAssetId,
          expected_revision: input.expectedRevision,
          ...(input.minOverlapRatio === undefined ? {} : { min_overlap_ratio: input.minOverlapRatio }),
          ...(input.tieMargin === undefined ? {} : { tie_margin: input.tieMargin }),
        }),
      });
      return mapBodyRepairPlan(raw);
    },
    async listMaskPresets() {
      const raw = await request<unknown>("/api/v1/body-repairs/mask-presets");
      return mapMaskPresetCatalog(raw);
    },
  };
}

export interface RepairSequenceContinuationDependencies {
  api: RepairSequenceApiClient;
  getCompositeRun: (runId: string) => Promise<ImageToolRunResult>;
  sourceOutputVersionId: string;
  sourceChecksum: string;
  maskAssetId: string;
  maskChecksum: string;
  idempotencyKey: string;
  focusRunId?: string;
  focusCompositeRunId: string;
}

/**
 * Continue after the existing Image Tools worker publishes a composite
 * OutputVersion.  The in-flight map is process-local duplicate suppression;
 * the derived API idempotency key remains the durable guard after reload.
 */
export function createRepairSequenceContinuation() {
  const inFlight = new Map<string, Promise<RepairSequenceResponse | undefined>>();
  return async (dependencies: RepairSequenceContinuationDependencies): Promise<RepairSequenceResponse | undefined> => {
    const existing = inFlight.get(dependencies.idempotencyKey);
    if (existing) return existing;
    const operation = (async () => {
      const composite = await dependencies.getCompositeRun(dependencies.focusCompositeRunId);
      if (["failed", "cancelled", "quarantined"].includes(composite.status)) return undefined;
      if (composite.status !== "succeeded") return undefined;
      const focusOutputVersionId = composite.outputVersionIds[0];
      if (!focusOutputVersionId) throw new Error("Focus composite completed without an OutputVersion.");
      return dependencies.api.continueSequence({
        sourceOutputVersionId: dependencies.sourceOutputVersionId,
        focusOutputVersionId,
        maskAssetId: dependencies.maskAssetId,
        sourceChecksum: dependencies.sourceChecksum,
        maskChecksum: dependencies.maskChecksum,
        idempotencyKey: dependencies.idempotencyKey,
        ...(dependencies.focusRunId ? { focusRunId: dependencies.focusRunId } : {}),
        focusCompositeRunId: dependencies.focusCompositeRunId,
      });
    })();
    inFlight.set(dependencies.idempotencyKey, operation);
    try {
      return await operation;
    } finally {
      inFlight.delete(dependencies.idempotencyKey);
    }
  };
}

export interface AutomaticBodyRepairOptions {
  api: RepairSequenceApiClient;
  plan: BodyRepairPlan;
  maskAssetId: string;
  generation: BodyRepairGenerateSettings;
  generateBodyRepair: (planId: string, expectedRevision: number, settings: BodyRepairGenerateSettings) => Promise<BodyRepairGenerateResult>;
  onPlan?: (plan: BodyRepairPlan) => void;
  signal?: AbortSignal;
  pollIntervalMs?: number;
  maxPolls?: number;
}

function waitFor(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException("The repair sequence was cancelled.", "AbortError"));
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, Math.max(0, ms));
    const cancel = () => {
      clearTimeout(timer);
      reject(new DOMException("The repair sequence was cancelled.", "AbortError"));
    };
    signal?.addEventListener("abort", cancel, { once: true });
  });
}

/**
 * Drive the existing Body Repair plan from detection through generation.
 * Target selection is server-side and stops on no-overlap/ambiguous masks;
 * generation still goes through the existing image-generation API and Run.
 */
export async function autoStartBodyRepair(
  options: AutomaticBodyRepairOptions,
): Promise<BodyRepairGenerateResult | undefined> {
  let plan = options.plan;
  let generated: BodyRepairGenerateResult | undefined;
  const pollIntervalMs = options.pollIntervalMs ?? 800;
  const maxPolls = options.maxPolls ?? 240;
  const publish = (next: BodyRepairPlan) => {
    plan = next;
    options.onPlan?.(next);
  };

  for (let count = 0; count <= maxPolls; count += 1) {
    if (options.signal?.aborted) throw new DOMException("The repair sequence was cancelled.", "AbortError");
    if (plan.status === "failed") {
      if (plan.errorCode === "cancelled") return undefined;
      throw new Error(plan.errorMessage || "Body Repair failed.");
    }
    if (plan.status === "completed") return generated;

    if (plan.status === "awaiting_target") {
      publish(await options.api.autoSelectTarget({
        planId: plan.planId,
        maskAssetId: options.maskAssetId,
        expectedRevision: plan.revision,
      }));
      continue;
    }

    if (plan.status === "ready" && !generated) {
      if (!plan.finalMaskAssetId) {
        const manualMaskWarning = plan.warnings.find((warning) => /repair mask.*manually/i.test(warning));
        throw new Error(manualMaskWarning || "Body Repair requires a saved manual repair mask before generation.");
      }
      generated = await options.generateBodyRepair(
        plan.planId,
        plan.revision,
        options.generation,
      );
      publish(generated.plan);
      continue;
    }

    if (count === maxPolls) break;
    await waitFor(pollIntervalMs, options.signal);
    publish(await options.api.getBodyRepairPlan(plan.planId));
  }
  throw new Error("Body Repair did not reach a terminal state in time.");
}

export async function cancelRepairSequenceRuns(
  runIds: readonly string[],
  cancelRun: (runId: string) => Promise<unknown>,
): Promise<void> {
  const ids = [...new Set(runIds.filter((value): value is string => /^run_[A-Za-z0-9_-]{8,160}$/.test(value)))];
  await Promise.all(ids.map((runId) => cancelRun(runId)));
}

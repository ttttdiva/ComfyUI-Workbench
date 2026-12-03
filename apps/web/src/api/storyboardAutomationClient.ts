import { SequenceApiError, type SequenceApiClientOptions } from "./sequenceClient";

export interface AutomationState {
  sequence_id: string;
  stage: string;
  operation_idempotency_key?: string;
  materials?: { provenance?: { materials?: Partial<Record<"background" | "character" | "outfit" | "expression" | "pose", { component_id: string; component_revision_id: string; revision: number; label: string }>> } };
  schedule?: { enabled?: boolean; interval_seconds?: number | null; status?: string };
  scenes?: Array<{ item_id: string; title?: string; ordinal?: number; status?: string; run_id?: string; attempts?: Array<{ run_id?: string; prompt?: string; negative_prompt?: string; requested_seed?: number | null; actual_seed?: number | null; generation_settings?: Record<string, unknown>; prompt_component_bindings?: unknown; image_semantics?: unknown; selection?: unknown; output_version_ids?: string[]; review?: { status?: string; accepted?: boolean; score?: number | null; reason?: string }; postprocess?: { status?: string; input_output_version_ids?: string[]; receipt?: Record<string, unknown> } }> }>;
  dependency?: string;
  last_error?: { code?: string };
  /** シナリオ先行（Stage B）で確定した場面ごとの素材割当て。template本文は含まない。 */
  scene_selection?: Array<{ ordinal?: number; beat_ref?: number; pose?: string | null; pose_component_id?: string | null; pose_slug?: string | null; pose_template_applied?: boolean; outfit_state?: { component?: string; state?: string }; party_size?: number }>;
}
export interface AutomationPostprocessStage {
  operation: "upscale" | "mosaic";
  parameters: Record<string, unknown>;
  mask_asset_id?: string;
}
export interface AutomationStart {
  operation_idempotency_key: string; revision: number; image_model_selection_id: string;
  seed?: number; variables: Record<string, unknown>; planner_direction?: string;
  planner_scene_count?: number; planner_provider_id?: string; planner_model_id?: string;
  planner_external_egress_approved?: boolean;
  review_enabled: boolean; review_provider_id?: string; review_model_id?: string;
  max_retries: number; postprocess_enabled: boolean;
  // 最大2件まで。件数・順序・内容の検証はbackendが行う
  postprocess_stages?: AutomationPostprocessStage[];
}
export interface NovelGraphPreview {
  provenance: { novel_graph: { sha256: string } };
  planner_material_metadata: { synopsis_omitted_chars?: number; episodes?: Array<{ episode_id?: string; included_chars?: number; omitted_chars?: number }> };
  sequence_items?: Array<{ title?: string }>;
}
export interface StoryboardAutomationClient {
  preview86?(workId: string, episodeIds: string[]): Promise<NovelGraphPreview>;
  import86?(workId: string, episodeIds: string[], sha256: string, modelId: string, key: string): Promise<void>;
  get(id: string): Promise<AutomationState | null>;
  start(id: string, input: AutomationStart): Promise<AutomationState>;
  resume(id: string): Promise<AutomationState>;
  schedule(id: string, input: { operation_idempotency_key: string; enabled: boolean; interval_seconds?: number }): Promise<AutomationState>;
}
export function createStoryboardAutomationClient(options: SequenceApiClientOptions = {}): StoryboardAutomationClient {
  const request = async (id: string, suffix = "", method = "GET", body?: unknown): Promise<AutomationState | null> => {
    const headers = new Headers({ Accept: "application/json" });
    if (body !== undefined) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.fetchImpl ?? fetch)(`${options.baseUrl ?? ""}/api/v1/sequences/${encodeURIComponent(id)}/automation${suffix}`, { method, headers, ...(body === undefined ? {} : { body: JSON.stringify(body) }) });
    const raw: unknown = await response.json().catch(() => undefined);
    const obj = raw && typeof raw === "object" ? raw as Record<string, unknown> : {};
    const detail = obj.detail && typeof obj.detail === "object" ? obj.detail as Record<string, unknown> : {};
    if (!response.ok) {
      if (method === "GET" && response.status === 404 && detail.code === "storyboard_automation_not_found") return null;
      throw new SequenceApiError(response.status, String(detail.code ?? "request_error"), typeof detail.message === "string" ? detail.message : "自動実行の通信に失敗しました。", detail.retryable === true);
    }
    if (typeof obj.stage !== "string" || obj.sequence_id !== id) throw new Error("自動実行の応答が不正です。");
    return obj as unknown as AutomationState;
  };
  const required = async (p: Promise<AutomationState | null>) => { const value = await p; if (!value) throw new Error("自動実行の応答が空です。"); return value; };
  const novelRequest = async (action: string, body: unknown): Promise<Record<string, unknown>> => {
    const headers = new Headers({ Accept: "application/json", "Content-Type": "application/json" });
    const token = options.getToken?.(); if (token) headers.set("Authorization", `Bearer ${token}`);
    const response = await (options.fetchImpl ?? fetch)(`${options.baseUrl ?? ""}/api/v1/novel-graph/storyboard/${action}`, { method: "POST", headers, body: JSON.stringify(body) });
    const raw: unknown = await response.json().catch(() => undefined);
    const obj = raw && typeof raw === "object" ? raw as Record<string, unknown> : {};
    const detail = obj.detail && typeof obj.detail === "object" ? obj.detail as Record<string, unknown> : {};
    if (!response.ok) throw new SequenceApiError(response.status, String(detail.code ?? "request_error"), typeof detail.message === "string" ? detail.message : "86連携に失敗しました。");
    return obj;
  };
  return {
    async preview86(workId, episodeIds) {
      const value = await novelRequest("preview", { work_id: workId, episode_ids: episodeIds });
      const preview = value as unknown as NovelGraphPreview;
      if (!/^[0-9a-f]{64}$/.test(preview.provenance?.novel_graph?.sha256 ?? "") || !preview.planner_material_metadata) throw new Error("86のプレビュー応答が不正です。");
      return preview;
    },
    async import86(workId, episodeIds, sha256, modelId, operationKey) { await novelRequest("import", { work_id: workId, episode_ids: episodeIds, expected_sha256: sha256, image_model_selection_id: modelId, operation_idempotency_key: operationKey }); },
    get: (id) => request(id),
    start: (id, input) => required(request(id, "/start", "POST", input)),
    resume: (id) => required(request(id, "/resume", "POST", {})),
    schedule: (id, input) => required(request(id, "/schedule", "PUT", input)),
  };
}

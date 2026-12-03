import type { AuthTransport } from "./auth";

export type ReferenceCategory = "character" | "outfit" | "style" | "image" | "video" | "audio";
export interface ProductionReference {
  id: string; revision: number; title: string; category: ReferenceCategory;
  asset_id: string; checksum: string; mime_type: string; content_url: string; tags: string[]; notes: string;
}
export interface ReferenceUse { reference_id: string; revision: number; strength: number; refmod_id?: string | null; refmod_revision?: number | null; }
export type RefModVariant = "full" | "compressed";
export interface RefModArtifact {
  refmod_id: string; revision: number; source_reference_id: string; source_reference_revision: number;
  profile_id: string; profile_checksum: string;
  source_asset_id: string; source_checksum: string; variant: RefModVariant;
  status: "pending" | "running" | "succeeded" | "failed" | "cancelled" | "submission_uncertain";
  run_id: string | null; sha256: string | null; byte_size: number | null; created_at: string; error_code: string | null;
}
export interface RefModCreate {
  source_reference_id: string; source_reference_revision: number; variant: RefModVariant;
  profile_id: string; idempotency_key: string;
}
export interface ProductionScene { scene_id: string; title: string; prompt: string; frame_count: number; seed: string; context_length?: number | null; references: ReferenceUse[]; }
export interface ProductionDraft { title: string; brief: string; profile_id: string; scenes: ProductionScene[]; }
export interface SceneTemplateScene { title: string; prompt: string; frame_count: number; seed: string; }
export interface H3SceneTemplate {
  preset_id: string; revision_id: string; revision: number; name: string; description: string;
  schema_version: 1; scenes: SceneTemplateScene[];
}
export interface H3SceneTemplateCandidate {
  candidate_id: string; name: string; description: string; schema_version: 1 | "h3-nsfw-lora-notes/v1";
  scenes: SceneTemplateScene[]; prompt?: string; origin: "scene_templates" | "h3_nsfw_lora_notes";
  candidate_type: "scene_template" | "prompt_only"; composition_status: "structured" | "interval_unspecified";
}
export interface SceneTemplateApplyResult { template: H3SceneTemplate; draft: ProductionDraft; }
export interface ProductionRunReference {
  reference_id: string; revision: number; asset_id: string; checksum: string; strength: number;
  refmod?: { refmod_id: string; revision: number; variant: RefModVariant; sha256: string };
}
export interface ProductionRun {
  operation_key: string; action: string; scene_id?: string; run_id?: string;
  status: string; submission_uncertain?: boolean; output_asset_ids: string[]; output_version_id?: string; created_at: string;
  references?: ProductionRunReference[];
}
export interface Production extends ProductionDraft {
  id: string; revision: number; published: boolean; created_at: string; updated_at: string;
  runs?: ProductionRun[];
}
export interface ProductionProfile {
  profile_id: string; title: string; fps: number; frame_lengths: number[]; max_frames: number;
  reference_slots: string[]; assembly: boolean; repositories: Record<string, string>;
  artifacts: Record<string, string>; lora_artifact_ids: string[]; generation_workflow_hash: string;
  assembly_workflow_hash?: string; evidence_id: string; checksum: string;
  adapter_revision: string; purpose: "validation" | "production"; refmod_creation: boolean;
}
export interface Readiness { profiles: ProductionProfile[]; ready: boolean; issues: { code: string; message: string }[]; }
export interface NativeReview { review_id: string; scene_index: number; scene_id: string; prompt: string; seed: string; actionable: boolean; has_preview: boolean; durable: boolean; candidate_batch: boolean; }
export interface NativeCheckpoint { scene: number; ready: boolean; scene_id?: string; }
export interface RuntimeState { authority: "context_loop"; reviews: NativeReview[]; checkpoints: NativeCheckpoint[]; }
export type ReviewAction = "approve" | "retry" | "reroll" | "stop";
export interface H3ProductionClient {
  list(): Promise<Production[]>;
  get(id: string): Promise<Production>;
  save(id: string | undefined, draft: ProductionDraft, revision: number, key: string): Promise<Production>;
  sceneTemplates?: () => Promise<H3SceneTemplate[]>;
  getSceneTemplate?: (id: string) => Promise<H3SceneTemplate>;
  saveSceneTemplate?: (input: { name: string; description?: string; draft: ProductionDraft; preset_id?: string; expected_revision?: number; idempotency_key?: string }) => Promise<H3SceneTemplate>;
  applySceneTemplate?: (id: string, draft: ProductionDraft) => Promise<SceneTemplateApplyResult>;
  sceneTemplateCandidates?: () => Promise<H3SceneTemplateCandidate[]>;
  importSceneTemplateCandidate?: (id: string, input?: { name?: string; description?: string; idempotency_key?: string; frame_count?: number; seed?: string }) => Promise<H3SceneTemplate>;
  fork(id: string, key: string): Promise<Production>;
  references(): Promise<ProductionReference[]>;
  createReference(input: { title: string; category: ReferenceCategory; asset_id: string; notes: string; tags: string[]; idempotency_key: string }): Promise<ProductionReference>;
  refmods(): Promise<RefModArtifact[]>;
  createRefMod(input: RefModCreate): Promise<RefModArtifact>;
  refmod(id: string): Promise<RefModArtifact>;
  dispatchRefMod(id: string): Promise<RefModArtifact>;
  readiness(id?: string): Promise<Readiness>;
  runtime(id: string): Promise<RuntimeState>;
  command(id: string, action: "generate" | "resume" | "assemble", revision: number, sceneId: string | undefined, key: string): Promise<Production>;
  cancel(id: string, key: string): Promise<Production>;
  dispatch(id: string, key: string): Promise<Production>;
  review(id: string, reviewId: string, action: ReviewAction, prompt: string, seed: string, key: string): Promise<{ acknowledged: boolean }>;
  media(route: string): Promise<Blob>;
}
export class H3ProductionError extends Error {
  constructor(public status: number, public code: string, message: string) { super(message); }
}
const BASE = "/api/v1/h3-productions";
const safeSourceMessages: Record<string, string> = {
  scene_template_source_invalid: "bundled H3 Scene Templateの形式が不正です。",
};
export const operationKey = () => `h3-${crypto.randomUUID()}`;
export const newScene = (index = 1): ProductionScene => ({ scene_id: `shot_${crypto.randomUUID().replaceAll("-", "")}`, title: `Scene ${index}`, prompt: "", frame_count: 124, seed: "0", references: [] });
export const asDraft = (value: Production): ProductionDraft => ({ title: value.title, brief: value.brief, profile_id: value.profile_id, scenes: structuredClone(value.scenes) });
// 保存応答とcommand応答（PostgreSQL jsonb）ではobjectのキー順が異なる。未保存判定は内容だけで比較する。
const canonical = (value: unknown): unknown => Array.isArray(value) ? value.map(canonical)
  : value && typeof value === "object" ? Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical((value as Record<string, unknown>)[key])])) : value;
export const sameDraft = (left: ProductionDraft, right: ProductionDraft) => JSON.stringify(canonical(left)) === JSON.stringify(canonical(right));

export function createH3ProductionClient(options: { baseUrl?: string; auth?: AuthTransport; getToken?: () => string | undefined; fetchImpl?: typeof fetch } = {}): H3ProductionClient {
  const base = (options.baseUrl ?? "").replace(/\/$/, "");
  const fetcher = options.auth?.fetch ?? options.fetchImpl ?? fetch;
  const response = async (path: string, init: RequestInit = {}) => {
    const headers = new Headers({ Accept: "application/json" });
    if (init.body) headers.set("Content-Type", "application/json");
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    const result = await fetcher(base + path, { ...init, headers });
    if (!result.ok) {
      let body: Record<string, unknown> = {};
      try {
        const parsed = await result.json() as unknown;
        if (parsed && typeof parsed === "object") body = parsed as Record<string, unknown>;
      } catch { /* Untrusted HTML is never displayed. */ }
      const detail = body.detail && typeof body.detail === "object" ? body.detail as Record<string, unknown> : {};
      const envelope = body.error && typeof body.error === "object" ? body.error as Record<string, unknown> : {};
      const code = typeof body.code === "string" ? body.code : typeof detail.code === "string" ? detail.code : typeof envelope.code === "string" ? envelope.code : "request_failed";
      const message = safeSourceMessages[code] ?? (typeof detail.message === "string" ? detail.message : typeof envelope.message === "string" ? envelope.message : typeof body.message === "string" ? body.message : "H3 Productionの要求を完了できません。状態を更新してください。");
      throw new H3ProductionError(result.status, code, message);
    }
    return result;
  };
  const json = async <T>(path: string, method = "GET", body?: unknown): Promise<T> => (await response(path, { method, body: body === undefined ? undefined : JSON.stringify(body) })).json() as Promise<T>;
  const route = (id: string) => `${BASE}/${encodeURIComponent(id)}`;
  return {
    list: () => json(BASE), get: id => json(route(id)),
    save: (id, draft, revision, key) => json(id ? route(id) : BASE, id ? "PUT" : "POST", { ...draft, expected_revision: revision, idempotency_key: key }),
    sceneTemplates: () => json(`${BASE}/scene-templates`),
    getSceneTemplate: id => json(`${BASE}/scene-templates/${encodeURIComponent(id)}`),
    saveSceneTemplate: input => json(`${BASE}/scene-templates`, "POST", { ...input, idempotency_key: input.idempotency_key ?? operationKey() }),
    applySceneTemplate: (id, draft) => json(`${BASE}/scene-templates/${encodeURIComponent(id)}/apply`, "POST", { draft }),
    sceneTemplateCandidates: () => json(`${BASE}/scene-template-candidates`),
    importSceneTemplateCandidate: (id, input = {}) => json(`${BASE}/scene-template-candidates/${encodeURIComponent(id)}/import`, "POST", { ...input, idempotency_key: input.idempotency_key ?? operationKey() }),
    fork: (id, key) => json(`${route(id)}/fork`, "POST", { idempotency_key: key }),
    references: () => json(`${BASE}/references`),
    createReference: input => json(`${BASE}/references`, "POST", input),
    refmods: async () => (await json<{ refmods: RefModArtifact[] }>(`${BASE}/refmods`)).refmods,
    createRefMod: input => json(`${BASE}/refmods`, "POST", input),
    refmod: id => json(`${BASE}/refmods/${encodeURIComponent(id)}`),
    dispatchRefMod: id => json(`${BASE}/refmods/${encodeURIComponent(id)}/dispatch`, "POST"),
    readiness: id => json(id ? `${route(id)}/readiness` : `${BASE}/profiles`),
    runtime: id => json(`${route(id)}/runtime`),
    command: (id, action, revision, sceneId, key) => json(`${route(id)}/commands`, "POST", { action, expected_revision: revision, scene_id: sceneId ?? null, idempotency_key: key }),
    cancel: (id, key) => json(`${route(id)}/cancel`, "POST", { idempotency_key: key }),
    dispatch: (id, key) => json(`${route(id)}/dispatch`, "POST", { idempotency_key: key }),
    review: (id, reviewId, action, prompt, seed, key) => json(`${route(id)}/review`, "POST", { token: reviewId, action, scene_prompt: prompt, seed, idempotency_key: key }),
    media: async path => {
      if (!/^\/api\/v1\/(assets\/[A-Za-z0-9_-]+\/(?:content|thumbnail)|h3-productions\/h3prod_[a-f0-9]{32}\/previews\/[a-f0-9]{64})$/.test(path)) throw new Error("保護media routeが不正です。");
      return (await response(path)).blob();
    },
  };
}

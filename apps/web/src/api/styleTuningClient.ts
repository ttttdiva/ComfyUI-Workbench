import type { AuthTransport } from "./auth";
import { StudioApiError } from "./client";
import { snakeImageSemantics } from "./imageGenerationSemantics";
import type { ImageGenerationSemanticInput } from "./imageGenerationTypes";
import type { StyleTuningApiClient } from "./styleTuningTypes";

/** 比較用の独立Run。元Creationの所有pinと費用同意は引き継がない。 */
export function styleTuningImageRequest(input: ImageGenerationSemanticInput): Record<string, unknown> {
  return {
    prompt: input.prompt,
    negative_prompt: input.negativePrompt ?? "",
    input_asset_ids: input.inputAssetIds,
    attachment_roles: input.attachmentRoles,
    image_model_selection_id: input.imageModelSelectionId,
    generation_settings: Object.fromEntries(Object.entries(input.generationSettings ?? {}).filter(([key]) => key !== "accept_metered_generation")),
    image_semantics: snakeImageSemantics(input.imageSemantics),
    prompt_fragments: input.promptFragments?.map(row => ({ component_id: row.componentId, component_revision_id: row.componentRevisionId, label: row.label, namespace_path: row.namespacePath })),
    preset_ids: input.presetIds,
    seed: input.seed,
    size_preset_id: input.sizePresetId,
    width: input.width,
    height: input.height,
    aspect_ratio: input.aspectRatio,
    accept_metered_generation: false,
  };
}

export function createHttpStyleTuningApiClient(options: { baseUrl?: string; auth?: AuthTransport; fetchImpl?: typeof fetch; getToken?: () => string | undefined } = {}): StyleTuningApiClient {
  const root = `${(options.baseUrl ?? "").replace(/\/$/, "")}/api/v1/style-tuning`;
  const fetchImpl = options.auth?.fetch ?? options.fetchImpl ?? fetch;
  async function request<T>(path: string, input?: unknown): Promise<T> {
    const headers = new Headers({ Accept: "application/json" });
    const token = options.getToken?.();
    if (token) headers.set("Authorization", `Bearer ${token}`);
    if (input !== undefined) headers.set("Content-Type", "application/json");
    // POSTは明示操作から一度だけ送る。自動retryは行わない。
    const response = await fetchImpl(root + path, { method: input === undefined ? "GET" : "POST", headers, ...(input === undefined ? {} : { body: JSON.stringify(input) }) });
    if (!response.ok) {
      let message = "Style tuning request failed.";
      try {
        const payload = await response.json();
        if (typeof payload.error?.message === "string") message = payload.error.message;
        else if (typeof payload.detail === "string") message = payload.detail;
        else if (typeof payload.detail?.message === "string") message = payload.detail.message;
      } catch { /* 通信失敗はユーザー操作で照合する。 */ }
      throw new StudioApiError(response.status, response.status === 409 ? "conflict" : "request_error", message, false);
    }
    return await response.json() as T;
  }
  const path = (id: string) => `/sessions/${encodeURIComponent(id)}`;
  return {
    getWorkspaceCatalog: () => request("/catalog"),
    startAtlasImport: input => request("/atlas/imports", input),
    getAtlasImport: id => request(`/atlas/imports/${encodeURIComponent(id)}`),
    cancelAtlasImport: id => request(`/atlas/imports/${encodeURIComponent(id)}/cancel`, {}),
    getAtlasCatalog: id => request(`/atlas/imports/${encodeURIComponent(id)}/catalog`),
    listSessions: () => request("/sessions"),
    createSession: ({ imageRequest, ...input }) => request("/sessions", { ...input, image_request: styleTuningImageRequest(imageRequest) }),
    forkSession: (id, { imageRequest, ...input }) => request(path(id) + "/fork", { ...input, ...(imageRequest ? { image_request: styleTuningImageRequest(imageRequest) } : {}) }),
    getHistory: id => request(path(id) + "/history"),
    getPresets: id => request(path(id) + "/presets"),
    savePreset: (id, input) => request(path(id) + "/presets", input),
    getSession: id => request(path(id)),
    nextPair: (id, input) => request(path(id) + "/next", input),
    ratePair: (id, input) => request(path(id) + "/rate", input),
    skipPair: (id, input) => request(path(id) + "/skip", input),
    undo: (id, input) => request(path(id) + "/undo", input),
    setPhase: (id, input) => request(path(id) + "/phase", input),
  };
}

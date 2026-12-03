import { describe, expect, it, vi } from "vitest";
import { StudioApiError } from "./client";
import { createHttpLLMApiClient, mapAssistantCapabilities, resolveImagePromptProfileId, selectAutomaticAssistantCapability } from "./llmClient";

const runtimeSession = { scope: { workspace_id: "wsp_test_scope", project_id: "prj_test_scope" } };
const runtimeCapabilities = {
  providers: [{
    provider_id: "llp_test_provider",
    label: "Test assistant",
    kind: "local_openai",
    enabled: true,
    default: true,
    verification: "verified",
    configured: true,
    available: true,
    server_issued: true,
    models: [{ model_id: "lmd_test_model", label: "Test assistant model", capabilities: ["assistant_editing"], enabled: true, default: true, verification: "verified", server_issued: true }],
  }],
};
const localQwenCapabilities = {
  providers: [{
    provider_id: "local_openai",
    public_provider_id: "llp_local_openai",
    label: "Local LLM",
    provider_kind: "local_openai",
    enabled: true,
    default: true,
    configured: true,
    available: true,
    server_issued: true,
    models: [{ model_id: "qwen3.8-27b", public_model_id: "lmd_qwen3_8_27b", served_alias: "qwen3.8-27b", label: "Qwen3.8-27B", enabled: true, configured: true, available: true, status: "configured", reason: "runtime_unverified", default: true, server_issued: true, capabilities: ["image_prompt"] }],
  }],
};

describe("LLM capability adapter", () => {
  it("reads the canonical provider catalog and exposes no PromptDraft facade", async () => {
    const paths: string[] = [];
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      const path = String(input);
      paths.push(path);
      const headers = new Headers(init?.headers);
      expect(headers.get("X-Role")).toBeNull();
      expect(headers.get("X-Scope")).toBeNull();
      if (path.endsWith("/session")) return new Response(JSON.stringify(runtimeSession), { status: 200 });
      if (path.endsWith("/assistant/capabilities")) return new Response(JSON.stringify(runtimeCapabilities), { status: 200 });
      if (path.endsWith("/render-profiles")) return new Response(JSON.stringify([]), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpLLMApiClient({ fetchImpl });

    const capabilities = await client.getAssistantCapabilities();
    expect(capabilities).toEqual(expect.arrayContaining([
      expect.objectContaining({ key: "llp_test_provider", providerId: "llp_test_provider" }),
      expect.objectContaining({ key: "llp_test_provider:lmd_test_model", providerId: "llp_test_provider", modelId: "lmd_test_model" }),
    ]));
    expect(Object.keys(client).sort()).toEqual(["getAssistantCapabilities", "getRuntime", "invalidateRuntime", "refreshAssistantCapabilities"]);
    expect(paths).toEqual(["/api/v1/session", "/api/v1/assistant/capabilities", "/api/v1/render-profiles"]);
  });

  it("maps server-owned dynamic catalog metadata and refreshes through the explicit route", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.endsWith("/assistant/capabilities?refresh=true")) {
        return new Response(JSON.stringify({ providers: [{
          provider_id: "llp_deepinfra_cloud",
          label: "DeepInfra",
          enabled: true,
          server_issued: true,
          catalog: { source: "deepinfra_api", status: "fresh", fetched_at: "2026-10-18T03:00:00Z", expires_at: "2026-10-18T04:00:00Z" },
          models: [
            { public_model_id: "lmd_deepseek_v4_flash_0731", label: "DeepSeek V4 Flash", enabled: true, server_issued: true, capabilities: ["image_prompt"], max_context_tokens: 131072, deprecated: true, replaced_by: "lmd_deepseek_v41_flash_1017" },
            { public_model_id: "lmd_deepseek_v41_flash_1017", label: "DeepSeek V4.1 Flash 1017", enabled: true, server_issued: true, capabilities: ["image_prompt", "video_prompt"], max_context_tokens: 262144 },
          ],
        }] }), { status: 200 });
      }
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpLLMApiClient({ fetchImpl });

    const capabilities = await client.refreshAssistantCapabilities?.();
    expect(capabilities?.find((item) => item.modelId === "lmd_deepseek_v4_flash_0731")).toMatchObject({
      providerId: "llp_deepinfra_cloud",
      modelId: "lmd_deepseek_v4_flash_0731",
      maxContextTokens: 131072,
      deprecated: true,
      replacedBy: "lmd_deepseek_v41_flash_1017",
      catalog: { source: "deepinfra_api", status: "fresh", fetchedAt: "2026-10-18T03:00:00Z", expiresAt: "2026-10-18T04:00:00Z" },
    });
    expect(capabilities?.find((item) => item.modelId === "lmd_deepseek_v41_flash_1017")).toMatchObject({
      maxContextTokens: 262144,
      stale: false,
      models: [expect.objectContaining({ capabilities: ["image_prompt", "video_prompt"] })],
    });
    expect(fetchImpl).toHaveBeenCalledWith("/api/v1/assistant/capabilities?refresh=true", expect.anything());
  });

  it("caches runtime discovery and refreshes it only after explicit invalidation", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.endsWith("/session")) return new Response(JSON.stringify(runtimeSession), { status: 200 });
      if (path.endsWith("/assistant/capabilities")) return new Response(JSON.stringify(runtimeCapabilities), { status: 200 });
      if (path.endsWith("/render-profiles")) return new Response(JSON.stringify([]), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpLLMApiClient({ fetchImpl });

    await expect(client.getRuntime?.()).resolves.toMatchObject({ workspaceId: "wsp_test_scope", projectId: "prj_test_scope", providerId: "llp_test_provider", modelId: "lmd_test_model" });
    await client.getAssistantCapabilities();
    expect(fetchImpl).toHaveBeenCalledTimes(3);
    client.invalidateRuntime?.();
    await client.getAssistantCapabilities();
    expect(fetchImpl).toHaveBeenCalledTimes(6);
  });

  it("retries capability discovery after an empty server-issued catalog", async () => {
    const capabilityPaths: string[] = [];
    let capabilityReads = 0;
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.endsWith("/session")) return new Response(JSON.stringify(runtimeSession), { status: 200 });
      if (path.endsWith("/assistant/capabilities")) {
        capabilityPaths.push(path);
        capabilityReads += 1;
        return new Response(JSON.stringify(capabilityReads === 1 ? { providers: [] } : localQwenCapabilities), { status: 200 });
      }
      if (path.endsWith("/render-profiles")) return new Response(JSON.stringify([]), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpLLMApiClient({ fetchImpl });

    await expect(client.getAssistantCapabilities()).rejects.toThrow("No server-issued assistant provider is available");
    const recovered = await client.getAssistantCapabilities();

    expect(recovered).toEqual(expect.arrayContaining([
      expect.objectContaining({ providerId: "llp_local_openai", modelId: "lmd_qwen3_8_27b", providerKind: "local_openai", enabled: true, available: true }),
    ]));
    expect(capabilityPaths).toHaveLength(2);
  });

  it.each([401, 403] as const)("returns a safe error for %s without echoing details", async (status) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({ error: { message: "secret detail", request_id: "opaque-request", retryable: false } }), { status }));
    const client = createHttpLLMApiClient({ fetchImpl });
    const error = await client.getAssistantCapabilities().catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(StudioApiError);
    expect((error as Error).message).not.toContain("secret detail");
  });

  it("keeps both server-issued local model aliases selectable during catalog rollout", () => {
    const capabilities = mapAssistantCapabilities({
      providers: [{
        provider_id: "local_openai",
        public_provider_id: "llp_local_openai",
        label: "Local LLM",
        provider_kind: "local_openai",
        enabled: true,
        server_issued: true,
        configured: true,
        available: true,
        verification: "configured",
        models: [
          { model_id: "qwen3.8-27b", public_model_id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, server_issued: true, capabilities: ["image_prompt"] },
          { model_id: "qwen3.8-27b-heretic", public_model_id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen3.8-27B Heretic", enabled: true, server_issued: true, capabilities: ["image_prompt"] },
        ],
      }],
    });

    expect(capabilities.filter((item) => item.modelId).map((item) => `${item.providerId}:${item.modelId}`)).toEqual([
      "llp_local_openai:lmd_qwen3_8_27b",
      "llp_local_openai:lmd_qwen3_8_27b_heretic_uncensored",
    ]);
  });

  it("retains a Heretic model's unavailable reason without changing sibling availability", () => {
    const capabilities = mapAssistantCapabilities({
      providers: [
        {
          provider_id: "llp_local_openai",
          label: "Local LLM",
          provider_kind: "local_openai",
          enabled: true,
          server_issued: true,
          configured: true,
          available: true,
          verification: "configured",
          models: [
            { model_id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, server_issued: true, configured: true, available: true, status: "available", capabilities: ["image_prompt"] },
            { model_id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen3.8-27B Heretic", enabled: true, server_issued: true, configured: true, available: false, status: "unavailable", reason: "Heretic profile is not available in this runtime.", capabilities: ["image_prompt"] },
          ],
        },
        {
          provider_id: "llp_grok_gateway",
          label: "Grok / AI Gateway",
          provider_kind: "remote_api",
          enabled: true,
          server_issued: true,
          configured: true,
          available: true,
          verification: "configured",
          models: [{ model_id: "lmd_grok_4", label: "Grok 4", enabled: true, server_issued: true, configured: true, available: true, status: "available", capabilities: ["image_prompt"] }],
        },
      ],
    });

    expect(capabilities.find((item) => item.modelId === "lmd_qwen3_8_27b")).toMatchObject({ providerId: "llp_local_openai", available: true });
    expect(capabilities.find((item) => item.modelId === "lmd_qwen3_8_27b_heretic_uncensored")).toMatchObject({ providerId: "llp_local_openai", available: false, reason: "Heretic profile is not available in this runtime." });
    expect(capabilities.find((item) => item.modelId === "lmd_grok_4")).toMatchObject({ providerId: "llp_grok_gateway", available: true });
  });

  it("does not auto-select a runnable local sibling when the server-preferred profile is unavailable", () => {
    const rows = mapAssistantCapabilities({ providers: [{
      provider_id: "llp_local_openai",
      label: "Local LLM",
      provider_kind: "local_openai",
      enabled: true,
      server_issued: true,
      models: [
        { model_id: "lmd_qwen3_8_27b", label: "Qwen normal", enabled: true, server_issued: true, default: true, configured: true, available: false, status: "unavailable", capabilities: ["image_prompt"] },
        { model_id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen Heretic", enabled: true, server_issued: true, configured: true, available: true, status: "available", capabilities: ["image_prompt"] },
      ],
    }] });
    expect(selectAutomaticAssistantCapability(rows)).toBeUndefined();
  });

  it("does not auto-select a deprecated or unavailable catalog model", () => {
    const rows = mapAssistantCapabilities({ providers: [{
      provider_id: "llp_deepinfra_cloud",
      label: "DeepInfra",
      provider_kind: "remote_api",
      enabled: true,
      server_issued: true,
      configured: true,
      available: true,
      verification: "configured",
      catalog: { source: "deepinfra_api", status: "fresh" },
      models: [{ model_id: "lmd_deepseek_v4_flash_0731", label: "DeepSeek V4 Flash", enabled: true, server_issued: true, configured: true, available: true, verification: "configured", deprecated: true, capabilities: ["image_prompt"] }],
    }] });
    expect(selectAutomaticAssistantCapability(rows)).toBeUndefined();
  });

  it("honors an explicitly server-default Heretic profile while keeping other providers eligible", () => {
    const rows = mapAssistantCapabilities({ providers: [{
      provider_id: "llp_local_openai",
      label: "Local LLM",
      provider_kind: "local_openai",
      enabled: true,
      server_issued: true,
      verification: "configured",
      models: [
        { model_id: "lmd_qwen3_8_27b", label: "Qwen normal", enabled: true, server_issued: true, verification: "configured", configured: true, available: true, status: "available", capabilities: ["image_prompt"] },
        { model_id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen Heretic", enabled: true, server_issued: true, default: true, verification: "configured", configured: true, available: true, status: "available", capabilities: ["image_prompt"] },
      ],
    }, {
      provider_id: "llp_grok_gateway",
      label: "Grok / AI Gateway",
      provider_kind: "remote_api",
      enabled: true,
      server_issued: true,
      verification: "configured",
      models: [{ model_id: "lmd_grok_4", label: "Grok 4", enabled: true, server_issued: true, configured: true, available: true, status: "available", capabilities: ["image_prompt"] }],
    }] });
    expect(selectAutomaticAssistantCapability(rows)?.modelId).toBe("lmd_qwen3_8_27b_heretic_uncensored");
  });

  it("keeps the unavailable server-preferred local snapshot when only a sibling is runnable", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const path = String(input);
      if (path.endsWith("/session")) return new Response(JSON.stringify(runtimeSession), { status: 200 });
      if (path.endsWith("/assistant/capabilities")) return new Response(JSON.stringify({ providers: [{
        provider_id: "llp_local_openai",
        label: "Local LLM",
        provider_kind: "local_openai",
        enabled: true,
        server_issued: true,
        models: [
          { model_id: "lmd_qwen3_8_27b", label: "Qwen normal", enabled: true, server_issued: true, default: true, configured: true, available: false, status: "unavailable", capabilities: ["image_prompt"] },
          { model_id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen Heretic", enabled: true, server_issued: true, configured: true, available: true, status: "available", capabilities: ["image_prompt"] },
        ],
      }] }), { status: 200 });
      throw new Error(`unexpected route ${path}`);
    });
    const client = createHttpLLMApiClient({ fetchImpl });
    await expect(client.getRuntime?.()).resolves.toMatchObject({ providerId: "llp_local_openai", modelId: "lmd_qwen3_8_27b", available: false, status: "unavailable" });
    expect(fetchImpl).toHaveBeenCalledTimes(3);
  });
});

describe("resolveImagePromptProfileId", () => {
  it("画像モデル選択からサーバーと同じ優先順でProfile IDを解決する", () => {
    expect(resolveImagePromptProfileId({ baseModelLabel: "Illustrious XL", familyId: "anima" })).toBe("sdxl");
    expect(resolveImagePromptProfileId({ familyId: "anima-3.8b", executorKind: "comfy" })).toBe("anima");
    expect(resolveImagePromptProfileId({ familyLabel: "NovelAI V5 Full", executorKind: "remote_image" })).toBe("novelai");
    expect(resolveImagePromptProfileId({ familyLabel: "Flux.1 Dev" })).toBe("flux");
    expect(resolveImagePromptProfileId({ providerFamily: "qwen" })).toBe("qwen");
    expect(resolveImagePromptProfileId({ providerFamily: "chatgpt", executorKind: "remote_image" })).toBe("openai_image");
    expect(resolveImagePromptProfileId({ familyId: "moss-image-kaloscope", executorKind: "comfy" })).toBe("moss_image");
    expect(resolveImagePromptProfileId({ familyId: "moss-serenity", familyLabel: "MOSS Serenity" })).toBe("moss_serenity");
    expect(resolveImagePromptProfileId({ providerFamily: "gemini", executorKind: "remote_image" })).toBe("generic_image");
    expect(resolveImagePromptProfileId({})).toBe("generic_image");
  });
});

import { describe, expect, it, vi } from "vitest";
import { createHttpLLMSettingsApiClient, createFakeLLMSettingsApiClient } from "./llmSettingsClient";

const response = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

describe("provider settings client", () => {
  it("reads status without accepting secret fields from the response", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ providers: [
      { provider_id: "novelai", configured: true, api_key: "must-not-reach-state" },
      { provider_id: "google", configured: false },
    ] }));
    const client = createHttpLLMSettingsApiClient({ fetchImpl });
    const statuses = await client.getProviderStatuses();
    expect(statuses).toEqual(expect.arrayContaining([
      expect.objectContaining({ providerId: "novelai", configured: true }),
      expect.objectContaining({ providerId: "google", configured: false }),
    ]));
    expect(JSON.stringify(statuses)).not.toContain("must-not-reach-state");
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/settings/llm/providers");
    expect(fetchImpl.mock.calls[0][1]?.method).toBe("GET");
  });

  it("sends a credential only in the authenticated write request body", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ providers: [{ provider_id: "novelai", configured: true }] }));
    const client = createHttpLLMSettingsApiClient({ fetchImpl });
    await expect(client.saveProviderCredential({ providerId: "novelai", credential: " pst-write-only " })).resolves.toEqual([
      expect.objectContaining({ providerId: "novelai", configured: true }),
    ]);
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/settings/llm/providers/novelai/credential");
    expect(fetchImpl.mock.calls[0][1]?.method).toBe("PUT");
    expect(JSON.parse(String(fetchImpl.mock.calls[0][1]?.body))).toEqual({ credential: "pst-write-only" });
  });

  it("reads refusal fallback public ids without secret fields", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({
      providers: [{ provider_id: "vercel_ai_gateway", configured: true, api_key: "must-not-reach-state" }],
      refusal_fallback: {
        enabled: true,
        order: ["llp_grok_gateway", "llp_deepinfra_cloud"],
        available_order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
      },
    }));
    const client = createHttpLLMSettingsApiClient({ fetchImpl });
    await expect(client.getRefusalFallback()).resolves.toEqual({
      enabled: true,
      order: ["llp_grok_gateway", "llp_deepinfra_cloud"],
      availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
    });
    expect(JSON.stringify(await client.getRefusalFallback())).not.toContain("must-not-reach-state");
  });

  it("saves refusal fallback as public ids only", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({
      providers: [],
      refusal_fallback: {
        enabled: false,
        order: ["llp_grok_gateway"],
        available_order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
      },
    }));
    const client = createHttpLLMSettingsApiClient({ fetchImpl });
    await expect(client.saveRefusalFallback({ enabled: false, order: ["llp_grok_gateway"] })).resolves.toEqual({
      enabled: false,
      order: ["llp_grok_gateway"],
      availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
    });
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/settings/llm/refusal-fallback");
    expect(JSON.parse(String(fetchImpl.mock.calls[0][1]?.body))).toEqual({ enabled: false, order: ["llp_grok_gateway"] });
  });

  it("rejects malformed configuration instead of coercing strings", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ providers: [{ provider_id: "openai", configured: "true" }] }));
    await expect(createHttpLLMSettingsApiClient({ fetchImpl }).getProviderStatuses()).rejects.toMatchObject({ status: 502 });
  });

  it("does not echo error bodies", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => response({ detail: "must-not-leak" }, 500));
    await expect(createHttpLLMSettingsApiClient({ fetchImpl }).getProviderStatuses()).rejects.toMatchObject({ message: "Provider status could not be read." });
  });

  it("keeps the simulation client secret-free", async () => {
    const client = createFakeLLMSettingsApiClient();
    expect(Object.keys(client)).toEqual(["getProviderStatuses", "saveProviderCredential", "getRefusalFallback", "saveRefusalFallback"]);
    expect(await client.getProviderStatuses()).toHaveLength(7);
    expect(await client.getRefusalFallback()).toMatchObject({ enabled: true });
  });
});

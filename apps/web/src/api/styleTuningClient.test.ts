import { describe, expect, it, vi } from "vitest";
import { createHttpStyleTuningApiClient, styleTuningImageRequest } from "./styleTuningClient";
import { manualStyleCatalog } from "../StyleTuningPanel";

describe("style tuning HTTP contract", () => {
  it("strips inherited payment consent and creation pins from the frozen request", () => {
    const body = styleTuningImageRequest({ prompt: "garden", negativePrompt: "blur", inputAssetIds: [], seed: 123, imageModelSelectionId: "ims_test00001", generationSettings: { steps: 28, accept_metered_generation: true }, acceptMeteredGeneration: true, creationArtifactPin: { artifactId: "pdr_test", revisionId: "rev_test", revisionChecksum: "checksum" }, assistantArtifactId: "art_test" });
    expect(body).toMatchObject({ prompt: "garden", negative_prompt: "blur", image_model_selection_id: "ims_test00001", seed: 123, generation_settings: { steps: 28 }, accept_metered_generation: false });
    expect(body).not.toHaveProperty("creation_artifact_pin"); expect(body).not.toHaveProperty("assistant_artifact_id");
  });
  it("uses the session endpoints without automatic POST retries", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: "uncertain" }), { status: 503 }));
    const client = createHttpStyleTuningApiClient({ fetchImpl });
    await expect(client.nextPair("sty_test", { expected_revision: 3, idempotency_key: "style-key", action: "next", accept_metered_generation: false })).rejects.toThrow("uncertain");
    expect(fetchImpl).toHaveBeenCalledTimes(1);
    expect(fetchImpl.mock.calls[0][0]).toBe("/api/v1/style-tuning/sessions/sty_test/next");
  });
  it("serializes creation with the supplied catalog and performs no generation call", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ session_id: "sty_test" }), { status: 200 }));
    const client = createHttpStyleTuningApiClient({ fetchImpl });
    await client.createSession({ title: "study", catalog: manualStyleCatalog("artist:a\nartist:b"), imageRequest: { prompt: "garden", inputAssetIds: [], seed: 12 }, idempotency_key: "style-key" });
    const body = JSON.parse(fetchImpl.mock.calls[0][1].body);
    expect(body).toMatchObject({ title: "study", image_request: { prompt: "garden", seed: 12, accept_metered_generation: false } });
    expect(body).not.toHaveProperty("imageRequest"); expect(fetchImpl).toHaveBeenCalledTimes(1);
  });
});

it("serializes a batch rating, fork, and profile preset without extra requests", async () => {
  const fetchImpl = vi.fn().mockImplementation(async () => new Response(JSON.stringify({ session_id: "sty_fork" }), { status: 200 }));
  const client = createHttpStyleTuningApiClient({ fetchImpl });
  await client.ratePair("sty_test", { expected_revision: 3, idempotency_key: "rate", batch_id: "batch_a", ratings: { slot_a: 5, slot_b: null } });
  expect(JSON.parse(fetchImpl.mock.calls[0][1].body)).toMatchObject({ batch_id: "batch_a", ratings: { slot_a: 5, slot_b: null } });
  await client.forkSession!("sty_test", { idempotency_key: "fork", profile: { name: "new" }, base_prompts: ["garden", "studio"], algorithm: "hierarchical-gaussian-thompson.v1", manual_pool: [{ kind: "positive", tag: "soft colors", weight: .7 }] });
  expect(fetchImpl.mock.calls[1][0]).toBe("/api/v1/style-tuning/sessions/sty_test/fork");
  expect(JSON.parse(fetchImpl.mock.calls[1][1].body)).not.toHaveProperty("image_request");
  await client.savePreset!("sty_test", { name: "soft", expected_revision: 4, idempotency_key: "preset" });
  expect(fetchImpl.mock.calls[2][0]).toBe("/api/v1/style-tuning/sessions/sty_test/presets");
  expect(fetchImpl).toHaveBeenCalledTimes(3);
});

it("shows the production error envelope and never promotes it to auto-retry", async () => {
  const fetchImpl = vi.fn().mockResolvedValue(new Response(JSON.stringify({ error: { code: "tuning_revision_conflict", message: "このセッションは更新されています。再読込してください。", retryable: true } }), { status: 409 }));
  const api = createHttpStyleTuningApiClient({ fetchImpl });
  await expect(api.nextPair("stun_test", { expected_revision: 1, idempotency_key: "style-key", action: "next", accept_metered_generation: false })).rejects.toMatchObject({ message: "このセッションは更新されています。再読込してください。", retryable: false });
  expect(fetchImpl).toHaveBeenCalledTimes(1);
});

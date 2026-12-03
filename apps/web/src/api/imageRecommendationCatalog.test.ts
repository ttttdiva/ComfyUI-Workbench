import { describe, expect, it, vi } from "vitest";
import { createHttpImageGenerationApiClient } from "./imageGenerationClient";

describe("image catalog recommendation projection", () => {
  it("maps model and LoRA recommendation provenance from snake_case catalog rows", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      available: true,
      selections: [{
        image_model_selection_id: "ims_recommendation",
        label: "SDXL recommendation model",
        available: true,
        base_model_label: "SDXL",
        recommendation_available: true,
        recommendation_source_ref: "https://example.com/model",
        recommendation_revision: "model-r1",
        recommendation: {
          available: true,
          resource_id: "ims_recommendation",
          source_ref: "https://example.com/model",
          revision: "model-r1",
          settings: { cfg: 6, sampler: "euler" },
          positive_prompt: "soft light",
          negative_prompt: "blurry",
        },
        lora_options: [{
          adapter_id: "wad_recommendation",
          label: "style/recommendation.safetensors",
          base_model_label: "SDXL",
          recommendation_available: true,
          recommendation_source_ref: "https://example.com/lora",
          recommendation_revision: "lora-r1",
          recommendation: {
            available: true,
            resource_id: "wad_recommendation",
            source_ref: "https://example.com/lora",
            revision: "lora-r1",
            settings: { cfg: 7 },
            positive_prompt: "ink wash",
            negative_prompt: "blur",
          },
        }],
      }],
    }), { status: 200 }));
    const api = createHttpImageGenerationApiClient({ fetchImpl });

    const catalog = await api.getImageGenerationCatalog!();
    const selection = catalog.selections[0];
    expect(selection).toMatchObject({
      baseModelLabel: "SDXL",
      recommendationAvailable: true,
      recommendationSourceRef: "https://example.com/model",
      recommendationRevision: "model-r1",
      recommendation: {
        available: true,
        sourceRef: "https://example.com/model",
        revision: "model-r1",
        settings: { cfg: 6, sampler: "euler" },
      },
    });
    expect(selection.loraOptions?.[0]).toMatchObject({
      baseModelLabel: "SDXL",
      recommendationAvailable: true,
      recommendationSourceRef: "https://example.com/lora",
      recommendationRevision: "lora-r1",
      recommendation: {
        sourceRef: "https://example.com/lora",
        revision: "lora-r1",
        settings: { cfg: 7 },
      },
    });
  });
});

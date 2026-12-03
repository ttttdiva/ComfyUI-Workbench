import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LoraBrowser } from "./LoraBrowser";
import { createHttpImageGenerationApiClient } from "./api/imageGenerationClient";

describe("catalog API to LoRA browser mapping", () => {
  it("renders the server-provided base model label after snake_case catalog parsing", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      available: true,
      selections: [{
        image_model_selection_id: "ims_lora_browser",
        label: "SDXL",
        available: true,
        lora_options: [{
          adapter_id: "wad_lora_browser",
          label: "style/ink.safetensors",
          base_model_label: "SDXL",
          recommendation_available: true,
          recommendation_source_ref: "https://example.com/lora",
          recommendation_revision: "r1",
        }],
      }],
    }), { status: 200 }));
    const api = createHttpImageGenerationApiClient({ fetchImpl });
    const catalog = await api.getImageGenerationCatalog!();
    const options = catalog.selections[0].loraOptions ?? [];

    render(<LoraBrowser open onClose={vi.fn()} options={options} selected={new Set()} limit={4} onAdd={vi.fn()} />);
    expect(await screen.findByLabelText("Base model SDXL")).toBeInTheDocument();
    expect(options[0]).toMatchObject({ recommendationAvailable: true, recommendationSourceRef: "https://example.com/lora", recommendationRevision: "r1" });
  });
});

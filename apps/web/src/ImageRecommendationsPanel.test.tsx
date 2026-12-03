import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ImageRecommendationsPanel } from "./ImageRecommendationsPanel";

const model = {
  imageModelSelectionId: "ims_model",
  label: "SDXL model",
  available: true,
  issues: [],
  controls: [],
  defaults: {},
  executorKind: "comfy",
  recommendation: { available: true, resourceId: "ims_model", sourceRef: "https://example.com/model", revision: "v1", settings: { cfg: 6 }, positivePrompt: "soft light", negativePrompt: "low quality" },
} as never;
const lora = { adapterId: "wad_lora123456", label: "style/ink.safetensors", recommendation: { available: true, resourceId: "wad_lora123456", sourceRef: "https://example.com/lora", settings: { cfg: 7 }, positivePrompt: "ink wash", negativePrompt: "blur" } } as never;

describe("ImageRecommendationsPanel", () => {
  it("keeps model and LoRA settings/prompt switches independent and exposes applied values", () => {
    const onSwitchesChange = vi.fn();
    render(<ImageRecommendationsPanel model={model} loras={[lora]} draftPositivePrompt="free draft" draftNegativePrompt="avoid" draftSettings={{ cfg: 4 }} onSwitchesChange={onSwitchesChange} />);
    const settings = screen.getAllByRole("checkbox", { name: /推奨設定有効化/ });
    const prompts = screen.getAllByRole("checkbox", { name: /推奨プロンプト有効化/ });
    expect(settings).toHaveLength(2);
    expect(settings[0]).not.toBeChecked();
    expect(settings[1]).not.toBeChecked();
    fireEvent.click(prompts[0]);
    fireEvent.click(settings[0]);
    fireEvent.click(prompts[1]);
    fireEvent.click(settings[1]);
    expect(onSwitchesChange).toHaveBeenCalled();
    expect(screen.getByText(/free draft, soft light, ink wash/)).toBeInTheDocument();
    expect(screen.getByText(/cfg=/)).toBeInTheDocument();
    expect(screen.getAllByText(/style\/ink\.safetensors/).length).toBeGreaterThan(0);
  });

  it("shows an unavailable state without fabricating a recommendation or duplicate paragraph", () => {
    const unavailableModel = { imageModelSelectionId: "ims_model", label: "SDXL model", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", recommendation: null } as never;
    render(<ImageRecommendationsPanel model={unavailableModel} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} />);
    expect(screen.getByText("推奨値:未登録")).toBeInTheDocument();
    expect(screen.queryByText("Unavailable")).not.toBeInTheDocument();
    expect(screen.queryByText(/No active recommendation/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Applied recommendation/)).not.toBeInTheDocument();
  });

  it("enables switches only after a saved recommendation definition is hydrated", () => {
    const unavailableLora = { adapterId: "wad_lora123456", label: "style/ink.safetensors", recommendation: null } as never;
    render(<ImageRecommendationsPanel model={model} loras={[unavailableLora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} persistedEdits={{ "lora:wad_lora123456": { settings: { cfg: 6 }, positivePrompt: "ink", negativePrompt: "" } }} savedRecommendationResourceKeys={{ "lora:wad_lora123456": true }} />);
    expect(screen.getByRole("checkbox", { name: "style/ink.safetensors 推奨設定有効化" })).toBeEnabled();
    expect(screen.getByRole("checkbox", { name: "style/ink.safetensors 推奨プロンプト有効化" })).toBeEnabled();
  });

  it("keeps source-only metadata as a short row and removes permanent disabled switches", () => {
    const sourceOnlyLora = { adapterId: "wad_lora123456", label: "style/ink.safetensors", recommendation: null } as never;
    render(<ImageRecommendationsPanel model={model} loras={[sourceOnlyLora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} persistedEdits={{ "lora:wad_lora123456": { sourceRef: "https://example.com/source-only" } }} savedRecommendationResourceKeys={{ "lora:wad_lora123456": true }} />);
    expect(screen.queryByRole("checkbox", { name: "style/ink.safetensors 推奨設定有効化" })).not.toBeInTheDocument();
    expect(screen.queryByRole("checkbox", { name: "style/ink.safetensors 推奨プロンプト有効化" })).not.toBeInTheDocument();
    expect(screen.getByText("推奨:出典のみ")).toBeInTheDocument();
    expect(screen.queryByText(/No active recommendation/)).not.toBeInTheDocument();
  });

  it("does not fall back to the catalog source link when a pinned definition has no hydrated source", () => {
    const savedLora = { adapterId: "wad_lora123456", label: "style/ink.safetensors", recommendation: { available: false, sourceRef: "https://example.com/catalog", settings: {}, positivePrompt: "", negativePrompt: "" } } as never;
    render(<ImageRecommendationsPanel model={model} loras={[savedLora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} persistedEdits={{ "lora:wad_lora123456": { settings: { cfg: 6 }, positivePrompt: "saved", negativePrompt: "" } }} savedRecommendationResourceKeys={{ "lora:wad_lora123456": true }} />);
    const loraCard = document.querySelector('[data-recommendation-resource="wad_lora123456"]');
    expect(loraCard).not.toBeNull();
    expect(loraCard?.querySelector('a[rel="noreferrer"]')).toBeNull();
  });

  it("edits source and settings per resource and saves that definition", () => {
    const onSaveRecommendation = vi.fn();
    render(<ImageRecommendationsPanel model={model} loras={[lora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} onSaveRecommendation={onSaveRecommendation} />);
    const detailButtons = screen.getAllByRole("button", { name: "[詳細]" });
    fireEvent.click(detailButtons[1]);
    fireEvent.click(screen.getByRole("button", { name: "Edit recommendation" }));
    fireEvent.change(screen.getByLabelText("Source reference"), { target: { value: "https://example.com/edited" } });
    fireEvent.change(screen.getByDisplayValue("7"), { target: { value: "8" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save recommendation" })[0]);
    expect(onSaveRecommendation).toHaveBeenCalledWith(expect.objectContaining({ id: "wad_lora123456" }), expect.objectContaining({ sourceRef: "https://example.com/edited", settings: { cfg: 8 } }));
  });

  it("offers the selected model controls when a metadata-free LoRA recommendation adds a setting", () => {
    const onSaveRecommendation = vi.fn();
    const modelWithControls = { ...(model as unknown as Record<string, unknown>), controls: [{ id: "cfg", label: "CFG", type: "number", min: 1, max: 20, step: 0.5, defaultValue: 5 }] } as never;
    const metadataFreeLora = { adapterId: "wad_lora123456", label: "style/ink.safetensors", recommendation: { available: true, resourceId: "wad_lora123456", sourceRef: "https://example.com/lora", settings: {}, positivePrompt: "", negativePrompt: "" } } as never;
    render(<ImageRecommendationsPanel model={modelWithControls} loras={[metadataFreeLora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} onSaveRecommendation={onSaveRecommendation} />);
    const detailButtons = screen.getAllByRole("button", { name: "[詳細]" });
    fireEvent.click(detailButtons[1]);
    fireEvent.click(screen.getByRole("button", { name: "Edit recommendation" }));
    fireEvent.change(screen.getByLabelText("Add recommended setting"), { target: { value: "cfg" } });
    fireEvent.click(screen.getAllByRole("button", { name: "追加" })[0]);
    fireEvent.change(screen.getByDisplayValue("5"), { target: { value: "6" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Save recommendation" })[0]);
    expect(onSaveRecommendation).toHaveBeenCalledWith(expect.objectContaining({ id: "wad_lora123456" }), expect.objectContaining({ settings: { cfg: 6 } }));
  });

  it("uses server snapshot values and hides opaque LoRA ids from the result", () => {
    render(<ImageRecommendationsPanel model={model} loras={[lora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} serverSnapshot={{ prompt: "server prompt", negativePrompt: "server negative", settings: { cfg: 5, lora_1_id: "wad_lora123456", lora_1_strength: 1, lora_1_enabled: false }, loraSelections: [{ adapterId: "wad_lora123456", strength: 1, enabled: false }], recommendationTrace: [{ resourceKind: "lora", resourceId: "wad_lora123456", settingsApplied: {}, ignoredReasons: [] }] }} />);
    expect(screen.getByText("server prompt")).toBeInTheDocument();
    expect(screen.queryByText("wad_lora123456")).not.toBeInTheDocument();
    expect(screen.getAllByText(/style\/ink\.safetensors/).length).toBeGreaterThan(0);
    expect(screen.getByText(/style\/ink\.safetensors × 1 · disabled/)).toBeInTheDocument();
    expect(screen.queryByText(/lora_1_enabled/)).not.toBeInTheDocument();
  });

  it("keeps a model editor override when a LoRA is added and the card key remounts", () => {
    const edited = { "model:ims_model": { sourceRef: "https://example.com/edited", positivePrompt: "edited prompt", settings: { cfg: 5 } } };
    const { rerender } = render(<ImageRecommendationsPanel model={model} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} persistedEdits={edited} />);
    rerender(<ImageRecommendationsPanel model={model} loras={[lora]} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} persistedEdits={edited} />);
    const detailButtons = screen.getAllByRole("button", { name: "[詳細]" });
    fireEvent.click(detailButtons[0]);
    fireEvent.click(screen.getByRole("button", { name: "Edit recommendation" }));
    expect(screen.getByDisplayValue("https://example.com/edited")).toBeInTheDocument();
    expect(screen.getByDisplayValue("edited prompt")).toBeInTheDocument();
    expect(screen.getByDisplayValue("5")).toBeInTheDocument();
  });

  it("distinguishes unregistered from specific failure issues and keeps error reasons visible", () => {
    // 1. Unregistered resource with no issues: shows 推奨値:未登録 in compact row, no Unavailable badge, no duplicate paragraph
    const unregisteredModel = { imageModelSelectionId: "ims_unregistered", label: "Blank model", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", recommendation: { available: false, resourceId: "ims_unregistered", settings: {}, positivePrompt: "", negativePrompt: "", issues: [] } } as never;
    const { rerender } = render(<ImageRecommendationsPanel model={unregisteredModel} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} />);
    expect(screen.getByText("推奨値:未登録")).toBeInTheDocument();
    expect(screen.queryByText("Unavailable")).not.toBeInTheDocument();
    expect(screen.queryByText(/No active recommendation/)).not.toBeInTheDocument();

    // 2. Specific issue: does not disguise as 未登録, keeps issue reason visible
    const errorModel = { imageModelSelectionId: "ims_error", label: "Error model", available: true, issues: [], controls: [], defaults: {}, executorKind: "comfy", recommendation: { available: false, resourceId: "ims_error", settings: {}, positivePrompt: "", negativePrompt: "", issues: ["network_fetch_failed"] } } as never;
    rerender(<ImageRecommendationsPanel model={errorModel} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} />);
    expect(screen.getByText(/network_fetch_failed/)).toBeInTheDocument();
    expect(screen.queryByText("推奨値:未登録")).not.toBeInTheDocument();
  });

  it("persists edited input values even when details are toggled and proves hidden accessibility", () => {
    render(<ImageRecommendationsPanel model={model} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} />);
    const toggleButton = screen.getByRole("button", { name: "[詳細]" });
    expect(toggleButton).toHaveAttribute("aria-expanded", "false");
    const bodyId = toggleButton.getAttribute("aria-controls");
    expect(bodyId).toBeTruthy();
    const detailsBody = document.getElementById(bodyId!);
    expect(detailsBody).toHaveAttribute("hidden");

    // CSS contract: .image-recommendation-details-body[hidden] must explicitly set display:none
    // so that HTML hidden attribute is not overridden by .image-recommendation-details-body { display:grid }
    const cssPath = path.resolve(__dirname, "ImageRecommendationsPanel.css");
    const cssContent = fs.readFileSync(cssPath, "utf8");
    expect(cssContent).toMatch(/\.image-recommendation-details-body\[hidden\]\s*\{\s*display:\s*none;?\s*\}/);

    // Open details first
    fireEvent.click(toggleButton);
    expect(toggleButton).toHaveAttribute("aria-expanded", "true");
    expect(detailsBody).not.toHaveAttribute("hidden");

    // Open editing
    fireEvent.click(screen.getByRole("button", { name: "Edit recommendation" }));

    const input = screen.getByLabelText("Source reference");
    fireEvent.change(input, { target: { value: "https://example.com/in-progress" } });
    expect(screen.getByDisplayValue("https://example.com/in-progress")).toBeInTheDocument();

    // Toggle details to closed
    fireEvent.click(screen.getByRole("button", { name: "[閉じる]" }));
    expect(toggleButton).toHaveAttribute("aria-expanded", "false");
    expect(detailsBody).toHaveAttribute("hidden");
    // Value remains in DOM and is preserved
    expect(screen.getByDisplayValue("https://example.com/in-progress")).toBeInTheDocument();

    // Reopen details
    fireEvent.click(screen.getByRole("button", { name: "[詳細]" }));
    expect(toggleButton).toHaveAttribute("aria-expanded", "true");
    expect(detailsBody).not.toHaveAttribute("hidden");
    expect(screen.getByDisplayValue("https://example.com/in-progress")).toBeInTheDocument();
  });

  it("keeps checkbox operation separate from details open/close toggle", () => {
    render(<ImageRecommendationsPanel model={model} draftPositivePrompt="draft" draftNegativePrompt="" draftSettings={{}} />);
    const toggleButton = screen.getByRole("button", { name: "[詳細]" });
    expect(toggleButton).toHaveAttribute("aria-expanded", "false");

    const settingCheckbox = screen.getByRole("checkbox", { name: "SDXL model 推奨設定有効化" });
    fireEvent.click(settingCheckbox);
    expect(settingCheckbox).toBeChecked();
    // Details toggle state is unchanged
    expect(toggleButton).toHaveAttribute("aria-expanded", "false");
  });

  it("distinguishes server snapshot applied values from client preview overlay and keeps conflicts visible", () => {
    // Snapshot preview distinction: resolved preview when no server snapshot
    const conflictingLora = { adapterId: "wad_conflict", label: "Conflict LoRA", recommendation: { available: true, resourceId: "wad_conflict", settings: { cfg: 9 }, positivePrompt: "override", negativePrompt: "" } } as never;
    render(<ImageRecommendationsPanel model={model} loras={[conflictingLora]} draftPositivePrompt="base" draftNegativePrompt="" draftSettings={{ cfg: 5 }} persistedSwitches={{ model: { settingsEnabled: true, promptEnabled: true }, loras: { wad_conflict: { settingsEnabled: true, promptEnabled: true } } }} />);

    expect(screen.getByText("適用プレビュー")).toBeInTheDocument();
    expect(screen.getByText("Generate時にserverで解決されるoverlay")).toBeInTheDocument();
    // Conflict warning is displayed outside preview details
    expect(screen.getByRole("status")).toHaveTextContent("Order conflicts");
  });
});


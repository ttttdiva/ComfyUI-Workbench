import React, { forwardRef, useImperativeHandle } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CanvasImageBranchSubmit, CanvasNode } from "../api/canvasTypes";
import type { ImageGenerationCatalog } from "../api/imageGenerationTypes";

vi.mock("../components/ImageMaskEditor", () => ({
  ImageMaskEditor: forwardRef((_props: unknown, ref) => {
    useImperativeHandle(ref, () => ({ exportPNG: async () => new File(["mask"], "mask.png", { type: "image/png" }), clear: vi.fn() }));
    return <div data-testid="image-mask-editor" />;
  }),
}));

import { CanvasImageBranchPanel } from "./CanvasImageBranchPanel";

function parent(overrides: Partial<CanvasNode> = {}): CanvasNode {
  return {
    nodeId: "cvn_branch_panel",
    kind: "image",
    title: "Source image",
    instruction: "Keep the subject and change the background",
    status: "accepted",
    staleInputs: [],
    candidates: [],
    currentOutput: {
      bindingId: "cvb_branch_panel",
      sourceType: "asset",
      sourceId: "ast_branch_panel",
      assetId: "ast_branch_panel",
      sourceChecksum: "a".repeat(64),
      previewUrl: "blob:branch-panel-source",
    },
    ...overrides,
  };
}

function catalog(overrides: Partial<ImageGenerationCatalog["selections"][number]> = {}): ImageGenerationCatalog {
  return {
    selections: [{
      imageModelSelectionId: "ims_branch_panel",
      label: "Reference model",
      available: true,
      issues: [],
      controls: [],
      defaults: { steps: 28 },
      maxReferenceAssets: 2,
      genericReferenceRequiresMeteredConfirmation: true,
      structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "native", vibeTransfer: false, maxVibes: 0, alphaOutput: true },
      ...overrides,
    }],
    engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "",
  };
}

describe("CanvasImageBranchPanel", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("submits an unbound region plan once, gates model/ratio switches and discards source drafts", async () => {
    class TestImage { naturalWidth = 640; naturalHeight = 480; onload?: () => void; set src(_value: string) { queueMicrotask(() => this.onload?.()); } }
    vi.stubGlobal("Image", TestImage);
    const models = catalog({ controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", options: [{ value: "4:3", label: "4:3" }, { value: "1:1", label: "1:1" }] }, { id: "grounding", label: "Grounding", type: "boolean", defaultValue: false, description: "Optional external search is off by default." }], defaults: { aspect_ratio: "4:3", grounding: false }, structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, inpaintMode: "unsupported", regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"] } });
    models.selections.push({ ...models.selections[0], imageModelSelectionId: "ims_no_regions", label: "No region support", structuredCapabilities: { ...models.selections[0].structuredCapabilities!, regionEdit: false } });
    let finish: (() => void) | undefined;
    const submit = vi.fn(async (_draft: CanvasImageBranchSubmit) => new Promise<void>((resolve) => { finish = resolve; }));
    const props = { parent: parent(), catalog: models, onSubmit: submit, onClose: vi.fn(), initialOperation: "region_edit" as const };
    const view = render(<CanvasImageBranchPanel {...props} />);
    await screen.findByRole("button", { name: "Add region" });
    expect(screen.getByRole("switch", { name: "Grounding" })).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "Replace the cup" } });
    fireEvent.click(screen.getByRole("switch", { name: /metered generation/i }));
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    fireEvent.change(screen.getByLabelText("Aspect ratio"), { target: { value: "1:1" } });
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Use 1:1 output frame" }));
    fireEvent.change(screen.getByLabelText("Image model"), { target: { value: "ims_no_regions" } });
    expect(screen.getByLabelText("Region description")).toHaveValue("Replace the cup");
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Image model"), { target: { value: "ims_branch_panel" } });
    fireEvent.click(screen.getByRole("button", { name: "Use 4:3 output frame" }));
    fireEvent.click(screen.getByRole("switch", { name: /metered generation/i }));
    const generate = screen.getByRole("button", { name: "Generate" });
    fireEvent.click(generate); fireEvent.click(generate);
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    expect(submit.mock.calls[0][0].regionPlan?.regions[0]).toMatchObject({ operation: "replace", sourceBox: expect.any(Object), targetBox: expect.any(Object) });
    expect(submit.mock.calls[0][0].regionPlan?.regions[0]).not.toHaveProperty("sourceAssetId");
    finish?.(); await waitFor(() => expect(generate).toBeEnabled());
    view.rerender(<CanvasImageBranchPanel {...props} parent={parent({ currentOutput: { ...parent().currentOutput!, bindingId: "cvb_new_source", sourceId: "ast_new_source", assetId: "ast_new_source", previewUrl: "blob:new-source" } })} />);
    await waitFor(() => expect(screen.queryByLabelText("Region description")).not.toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
  });

  it("derives the local region frame from dimensions, preserves boxes, and updates it only on explicit use", async () => {
    class TestImage { naturalWidth = 640; naturalHeight = 480; onload?: () => void; set src(_value: string) { queueMicrotask(() => this.onload?.()); } }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async (_draft: CanvasImageBranchSubmit) => undefined);
    const local = catalog({
      executorKind: "comfy",
      transport: "local",
      genericReferenceRequiresMeteredConfirmation: false,
      defaults: { width: 512, height: 768, steps: 8, cfg: 1, seed: 730442 },
      controls: [
        { id: "width", label: "Width", type: "number", min: 256, max: 2048, step: 16, defaultValue: 512 },
        { id: "height", label: "Height", type: "number", min: 256, max: 2048, step: 16, defaultValue: 768 },
        { id: "steps", label: "Steps", type: "number", defaultValue: 8 },
        { id: "cfg", label: "CFG", type: "number", defaultValue: 1 },
        { id: "seed", label: "Seed", type: "number", defaultValue: 730442 },
      ],
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"] },
    });
    render(<CanvasImageBranchPanel parent={parent()} catalog={local} initialOperation="region_edit" onSubmit={submit} onClose={vi.fn()} />);

    fireEvent.click(await screen.findByRole("button", { name: "Output frame" }));
    expect(screen.getByText(/Output frame · 2:3/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Source frame" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Source frame" })).toHaveAttribute("aria-pressed", "true"));
    fireEvent.click(screen.getByRole("button", { name: "Add region" }));
    fireEvent.change(await screen.findByLabelText("Region description"), { target: { value: "Keep the subject" } });
    fireEvent.change(screen.getByLabelText("Region x percent"), { target: { value: "14" } });
    fireEvent.change(screen.getByLabelText("Region y percent"), { target: { value: "40" } });
    fireEvent.change(screen.getByLabelText("Region width percent"), { target: { value: "79" } });
    fireEvent.change(screen.getByLabelText("Region height percent"), { target: { value: "34" } });
    fireEvent.click(screen.getByRole("button", { name: "Output frame" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Output frame" })).toHaveAttribute("aria-pressed", "true"));
    fireEvent.change(screen.getByLabelText("Region x percent"), { target: { value: "4" } });
    fireEvent.change(screen.getByLabelText("Region y percent"), { target: { value: "40" } });
    fireEvent.change(screen.getByLabelText("Region width percent"), { target: { value: "60" } });
    fireEvent.change(screen.getByLabelText("Region height percent"), { target: { value: "34" } });

    fireEvent.change(screen.getByLabelText("Width"), { target: { value: "1024" } });
    fireEvent.change(screen.getByLabelText("Height"), { target: { value: "512" } });
    expect(screen.getByText(/Output frame · 2:3/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Use 2:1 output frame" })).toBeInTheDocument();
    expect(screen.getByLabelText("Region x percent")).toHaveValue(4);
    expect(screen.getByLabelText("Region width percent")).toHaveValue(60);
    fireEvent.click(screen.getByRole("button", { name: "Use 2:1 output frame" }));
    expect(screen.getByText(/Output frame · 2:1/)).toBeInTheDocument();
    expect(screen.getByLabelText("Region x percent")).toHaveValue(4);
    expect(screen.getByLabelText("Region y percent")).toHaveValue(40);
    expect(screen.getByLabelText("Region width percent")).toHaveValue(60);
    expect(screen.getByLabelText("Region height percent")).toHaveValue(34);

    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    expect(submit.mock.calls[0][0].regionPlan).toMatchObject({ targetAspectRatio: "2:1", regions: [{ sourceBox: { x: 0.14, y: 0.4, width: 0.79, height: 0.34 }, targetBox: { x: 0.04, y: 0.4, width: 0.6, height: 0.34 } }] });
  });

  it("keeps a remote provider aspect ratio authoritative over its dimensions", async () => {
    class TestImage { naturalWidth = 640; naturalHeight = 480; onload?: () => void; set src(_value: string) { queueMicrotask(() => this.onload?.()); } }
    vi.stubGlobal("Image", TestImage);
    const remote = catalog({
      executorKind: "remote_image",
      transport: "api",
      defaults: { aspect_ratio: "4:3", width: 512, height: 768 },
      controls: [
        { id: "aspect_ratio", label: "Aspect ratio", type: "select", options: [{ value: "4:3", label: "4:3" }, { value: "1:1", label: "1:1" }] },
        { id: "width", label: "Width", type: "number", defaultValue: 512 },
        { id: "height", label: "Height", type: "number", defaultValue: 768 },
      ],
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"] },
    });
    render(<CanvasImageBranchPanel parent={parent()} catalog={remote} initialOperation="region_edit" onSubmit={vi.fn()} onClose={vi.fn()} />);

    fireEvent.click(await screen.findByRole("button", { name: "Output frame" }));
    expect(screen.getByText(/Output frame · 4:3/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Use 2:3 output frame" })).not.toBeInTheDocument();
  });

  it("ignores a late old-source media response after a new source has loaded", async () => {
    class TestImage { naturalWidth = 640; naturalHeight = 480; onload?: () => void; set src(_value: string) { queueMicrotask(() => this.onload?.()); } }
    class TestURL extends URL { static createObjectURL = vi.fn(() => "blob:current"); static revokeObjectURL = vi.fn(); }
    vi.stubGlobal("Image", TestImage); vi.stubGlobal("URL", TestURL);
    const pending: Array<(blob: Blob) => void> = [];
    const load = vi.fn(() => new Promise<Blob>((resolve) => pending.push(resolve)));
    const models = catalog({ controls: [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", options: [{ value: "4:3", label: "4:3" }] }], defaults: { aspect_ratio: "4:3" }, structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, regionEdit: true, regionOperations: ["create", "keep", "move", "replace", "remove"] } });
    const first = parent({ currentOutput: { ...parent().currentOutput!, previewUrl: "/api/v1/assets/ast_branch_panel/content" } });
    const props = { parent: first, catalog: models, onSubmit: vi.fn(), onClose: vi.fn(), loadAssetMedia: load, initialOperation: "region_edit" as const };
    const view = render(<CanvasImageBranchPanel {...props} />);
    await waitFor(() => expect(load).toHaveBeenCalledTimes(1));
    const second = parent({ currentOutput: { ...first.currentOutput!, bindingId: "cvb_second", sourceId: "ast_second_source", assetId: "ast_second_source", previewUrl: "/api/v1/assets/ast_second_source/content" } });
    view.rerender(<CanvasImageBranchPanel {...props} parent={second} />);
    await waitFor(() => expect(load).toHaveBeenCalledTimes(2));
    await act(async () => { pending[1](new Blob(["new"], { type: "image/png" })); });
    fireEvent.click(await screen.findByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "Only the new source" } });
    await act(async () => { pending[0](new Blob(["old"], { type: "image/png" })); });
    expect(screen.getByLabelText("Region description")).toHaveValue("Only the new source");
    expect(TestURL.createObjectURL).toHaveBeenCalledTimes(1);
    view.unmount();
  });

  it("keeps the prompt when switching models and resets metered acknowledgement", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      onerror?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async (_draft: CanvasImageBranchSubmit) => undefined);
    const models = catalog();
    models.selections.push({ ...models.selections[0], imageModelSelectionId: "ims_branch_panel_two", label: "Second model", genericReferenceRequiresMeteredConfirmation: false });
    render(<CanvasImageBranchPanel parent={parent()} catalog={models} onSubmit={submit} onClose={vi.fn()} />);

    const instruction = screen.getByLabelText(/Instruction/);
    expect(instruction).toHaveValue("Keep the subject and change the background");
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled());
    fireEvent.click(screen.getByRole("switch", { name: /metered generation/i }));
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
    fireEvent.change(screen.getByLabelText("Image model"), { target: { value: "ims_branch_panel_two" } });
    expect(instruction).toHaveValue("Keep the subject and change the background");
    expect(screen.queryByRole("switch", { name: /metered generation/i })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled();
  });

  it("starts an API parent branch on the same provider's browser default without API fallback", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async (_draft: CanvasImageBranchSubmit) => undefined);
    const models = catalog({
      imageModelSelectionId: "ims_api_chatgpt",
      label: "ChatGPT API · GPT Image 2",
      providerFamily: "chatgpt",
      transport: "api",
      defaultForProvider: false,
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, inpaintMode: "unsupported" },
    });
    models.selections.push({
      ...models.selections[0],
      imageModelSelectionId: "ims_browser_chatgpt",
      label: "ChatGPT Web · Image generation",
      providerFamily: "chatgpt",
      transport: "browser",
      defaultForProvider: true,
      available: false,
      issues: [{ code: "browser_connection_required", message: "Browser session is not connected." }],
    });
    render(<CanvasImageBranchPanel parent={parent({ execution: { kind: "image", providerId: "openai", modelId: "ims_api_chatgpt" } })} catalog={models} onSubmit={submit} onClose={vi.fn()} />);

    await waitFor(() => expect(screen.getByLabelText("Image model")).toHaveValue("ims_browser_chatgpt"));
    expect(screen.getByText(/Browser generation uses the signed-in Web session/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Browser session is not connected/i).length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(screen.getByLabelText("Image model")).toHaveValue("ims_browser_chatgpt");
    fireEvent.change(screen.getByLabelText("Image model"), { target: { value: "ims_api_chatgpt" } });
    expect(screen.getByLabelText("Image model")).toHaveValue("ims_api_chatgpt");
  });

  it("gates AI Edit by generic reference capacity and uses the inpaint capability separately", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async () => undefined);
    const noReference = catalog({ maxReferenceAssets: 0, requiresMeteredConfirmation: true, structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, imageToImage: true, inpaintMode: "native" } });
    render(<CanvasImageBranchPanel parent={parent()} catalog={noReference} onSubmit={submit} onClose={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/does not accept a Canvas reference/i)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();

    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "inpaint" } });
    await waitFor(() => expect(screen.getByTestId("image-mask-editor")).toBeInTheDocument());
    expect(screen.getByRole("switch", { name: /metered generation/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("switch", { name: /metered generation/i }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(submit).toHaveBeenCalledWith(expect.objectContaining({ operation: "inpaint", maskFile: expect.any(File) })));
  });

  it("uses canonical Asset content instead of a thumbnail for inpaint dimensions", async () => {
    class TestImage {
      naturalWidth = 1024;
      naturalHeight = 768;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:canonical-source"), revokeObjectURL: vi.fn() }));
    const loadAssetMedia = vi.fn(async () => new Blob(["canonical"], { type: "image/png" }));
    render(<CanvasImageBranchPanel parent={parent({ currentOutput: { ...parent().currentOutput!, previewUrl: "/api/v1/assets/ast_foreign/content", thumbnailUrl: "/api/v1/assets/ast_branch_panel/thumb" } })} catalog={catalog()} loadAssetMedia={loadAssetMedia} initialOperation="inpaint" onSubmit={vi.fn()} onClose={vi.fn()} />);

    await waitFor(() => expect(screen.getByText("1024 × 768")).toBeInTheDocument());
    expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_branch_panel/content");
    expect(loadAssetMedia).not.toHaveBeenCalledWith("/api/v1/assets/ast_branch_panel/thumb");
  });

  it("locks local inpaint dimensions to the canonical source and submits no resize", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async () => undefined);
    const local = catalog({
      executorKind: "comfy",
      defaults: { width: 1024, height: 1024, steps: 28 },
      controls: [
        { id: "width", label: "Width", type: "number", min: 64, max: 4096, step: 8, defaultValue: 1024 },
        { id: "height", label: "Height", type: "number", min: 64, max: 4096, step: 8, defaultValue: 1024 },
      ],
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, inpaintMode: "fallback" },
    });
    render(<CanvasImageBranchPanel parent={parent()} catalog={local} initialOperation="inpaint" onSubmit={submit} onClose={vi.fn()} />);

    await waitFor(() => expect(screen.getByText("640 × 480")).toBeInTheDocument());
    const width = screen.getByLabelText("Width");
    const height = screen.getByLabelText("Height");
    expect(width).toHaveValue(640);
    expect(height).toHaveValue(480);
    expect(width).toBeDisabled();
    expect(height).toBeDisabled();
    expect(screen.getByText(/original image size \(640 × 480\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(submit).toHaveBeenCalledWith(expect.objectContaining({ operation: "inpaint", generationSettings: expect.objectContaining({ width: 640, height: 480 }) })));
  });

  it("does not submit catalog selection metadata as image controls", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const submit = vi.fn(async (_draft: CanvasImageBranchSubmit) => undefined);
    const local = catalog({
      executorKind: "comfy",
      maxReferenceAssets: 0,
      defaults: {
        image_model_selection_id: "ims_catalog_default",
        checkpoint: "imd_catalog_checkpoint",
        width: 1024,
        height: 1024,
        seed: 0,
        steps: 28,
        cfg: 7,
        denoise: 1,
        sampler_name: "sam_ddim",
        scheduler: "sch_beta",
      },
      controls: [
        { id: "width", label: "Width", type: "number", defaultValue: 1024 },
        { id: "height", label: "Height", type: "number", defaultValue: 1024 },
        { id: "seed", label: "Seed", type: "number", defaultValue: 0 },
        { id: "steps", label: "Steps", type: "number", defaultValue: 28 },
        { id: "cfg", label: "CFG", type: "number", defaultValue: 7 },
        { id: "denoise", label: "Denoise", type: "number", defaultValue: 1 },
        { id: "sampler_name", label: "Sampler", type: "select", defaultValue: "sam_ddim", options: [{ value: "sam_ddim", label: "ddim" }] },
        { id: "scheduler", label: "Scheduler", type: "select", defaultValue: "sch_beta", options: [{ value: "sch_beta", label: "beta" }] },
      ],
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, inpaintMode: "fallback" },
    });
    render(<CanvasImageBranchPanel parent={parent()} catalog={local} initialOperation="inpaint" onSubmit={submit} onClose={vi.fn()} />);

    await waitFor(() => expect(screen.getByText("640 × 480")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
    const settings = submit.mock.calls[0]?.[0]?.generationSettings;
    expect(settings).toEqual(expect.objectContaining({ width: 640, height: 480, sampler_name: "sam_ddim", scheduler: "sch_beta" }));
    expect(settings).not.toHaveProperty("image_model_selection_id");
    expect(settings).not.toHaveProperty("checkpoint");
  });

  it("keeps remote inpaint size controls editable", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const remote = catalog({
      executorKind: "remote_image",
      defaults: { width: 1024, height: 1024 },
      controls: [
        { id: "width", label: "Width", type: "number", min: 64, max: 2048, step: 64, defaultValue: 1024 },
        { id: "height", label: "Height", type: "number", min: 64, max: 2048, step: 64, defaultValue: 1024 },
      ],
      structuredCapabilities: { ...catalog().selections[0].structuredCapabilities!, inpaintMode: "native" },
    });
    render(<CanvasImageBranchPanel parent={parent()} catalog={remote} initialOperation="inpaint" onSubmit={vi.fn()} onClose={vi.fn()} />);
    await waitFor(() => expect(screen.getByText("640 × 480")).toBeInTheDocument());
    expect(screen.getByLabelText("Width")).toHaveValue(1024);
    expect(screen.getByLabelText("Height")).toHaveValue(1024);
    expect(screen.getByLabelText("Width")).toBeEnabled();
    expect(screen.getByLabelText("Height")).toBeEnabled();
    expect(screen.queryByText(/original image size/i)).not.toBeInTheDocument();
  });
});

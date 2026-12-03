import React, { forwardRef, useImperativeHandle, type ReactNode } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const flowHarness = vi.hoisted(() => ({ props: undefined as Record<string, unknown> | undefined }));

vi.mock("./canvas/CanvasViewportToolbar", () => ({ CanvasViewportToolbar: () => null }));
vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return {
    ...actual,
    Background: () => null,
    Controls: () => null,
    MiniMap: () => null,
    ReactFlow: (props: Record<string, unknown>) => {
      flowHarness.props = props;
      return <div data-testid="image-branch-flow">{props.children as ReactNode}</div>;
    },
  };
});

vi.mock("./canvas/CanvasSelectionToolbar", () => ({
  CanvasSelectionToolbar: ({ onAction }: { onAction?: (action: string) => void }) => <><button type="button" onClick={() => onAction?.("edit")}>Edit</button><button type="button" onClick={() => onAction?.("inpaint")}>Inpaint</button></>,
}));

vi.mock("./components/ImageMaskEditor", () => ({
  ImageMaskEditor: (() => {
    let exportCount = 0;
    const createMaskFile = () => {
      const bytes = new Uint8Array([115, 97, 109, 101, 45, 109, 97, 115, 107]);
      const file = new File([bytes], "mask.png", { type: "image/png", lastModified: Date.now() + ++exportCount });
      Object.defineProperty(file, "arrayBuffer", { configurable: true, value: async () => bytes.slice().buffer });
      return file;
    };
    return forwardRef((_props: unknown, ref) => {
      useImperativeHandle(ref, () => ({ exportPNG: async () => createMaskFile(), clear: vi.fn() }));
      return <div data-testid="workspace-image-mask-editor" />;
    });
  })(),
}));

import { CanvasWorkspace } from "./CanvasWorkspace";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import type { CanvasFlowNode } from "./canvas/canvasProjection";
import type { CanvasHydration } from "./api/canvasTypes";
import type { ImageGenerationApiClient, ImageGenerationCapabilities, ImageGenerationCatalog } from "./api/imageGenerationTypes";

function fixture(): CanvasHydration {
  const at = "2026-09-01T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_image_branch", title: "Image branches", brief: "", status: "active", createdAt: at, updatedAt: at, currentRevisionId: "cvr_image_branch", currentRevisionChecksum: "a".repeat(64) },
    revision: { revisionId: "cvr_image_branch", canvasId: "cvs_image_branch", revision: 1, parentRevisionId: null, checksum: "a".repeat(64), createdBy: "system", createdAt: at, graph: {
      schemaVersion: 1,
      nodes: [{ nodeId: "cvn_image_branch_parent", kind: "image", title: "Adopted source", instruction: "Keep the subject", status: "accepted", staleInputs: [], candidates: [], execution: null, currentOutput: { bindingId: "cvb_image_branch_parent", sourceType: "asset", sourceId: "ast_image_branch_parent", assetId: "ast_image_branch_parent", sourceChecksum: "b".repeat(64), previewUrl: "blob:image-branch-source" }, orderIndex: 0 }],
      edges: [], groups: [],
    } },
    layout: { canvasId: "cvs_image_branch", revision: 1, nodes: { cvn_image_branch_parent: { x: 0, y: 0 } }, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: at },
  };
}

function imageClient(): ImageGenerationApiClient {
  return {
    getCapabilities: vi.fn(async (): Promise<ImageGenerationCapabilities> => ({ enabled: true, available: true, maxInputAssets: 2, maxReferenceAssets: 1, singleImageOnly: true, freeTierProfile: "legacy", defaultSteps: 28, baseImageFreeEligible: false, defaultWidth: 1024, defaultHeight: 1024, aspectRatios: [], sizePresets: [], customSize: false, requiresMeteredConfirmation: false, sizeAlignment: 1, minWidth: 64, maxWidth: 2048, minHeight: 64, maxHeight: 2048, maxPixels: 4_000_000, capabilities: [], refreshedAt: "" })),
    getImageGenerationCatalog: vi.fn(async (): Promise<ImageGenerationCatalog> => ({ selections: [{ imageModelSelectionId: "ims_image_branch", label: "Canvas model", available: true, issues: [], controls: [], defaults: {}, maxReferenceAssets: 1, genericReferenceRequiresMeteredConfirmation: false, structuredCapabilities: { multiCharacter: false, maxCharacterPrompts: 0, characterPositioning: false, perCharacterNegativePrompt: false, imageToImage: false, inpaintMode: "native", vibeTransfer: false, maxVibes: 0, alphaOutput: true } }], engines: [], families: [], models: [], controls: [], defaults: {}, available: true, issues: [], serverTime: "" })),
    createGeneration: vi.fn(async () => { throw new Error("unused"); }),
    uploadAsset: vi.fn(async () => "ast_image_branch_mask"),
  };
}

describe("CanvasWorkspace image branches", () => {
  afterEach(() => {
    window.sessionStorage.clear();
    vi.unstubAllGlobals();
  });

  it("dispatches an unbound region plan and preserves it on the child without changing the parent", async () => {
    class TestImage { naturalWidth = 640; naturalHeight = 480; onload?: () => void; set src(_value: string) { queueMicrotask(() => this.onload?.()); } }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture(); const client = createFakeCanvasApiClient(initial); const createAction = vi.spyOn(client, "createAction");
    const image = imageClient(); const catalog = await image.getImageGenerationCatalog!();
    catalog.selections[0].structuredCapabilities = { ...catalog.selections[0].structuredCapabilities!, inpaintMode: "unsupported", regionEdit: true, regionLayout: true, regionOperations: ["create", "keep", "move", "replace", "remove"] };
    catalog.selections[0].controls = [{ id: "aspect_ratio", label: "Aspect ratio", type: "select", options: [{ value: "4:3", label: "4:3" }] }];
    catalog.selections[0].defaults = { aspect_ratio: "4:3" }; image.getImageGenerationCatalog = async () => catalog;
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={image} />);
    await screen.findByRole("heading", { name: "Image branches" });
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await screen.findByRole("dialog", { name: /AI Edit from Adopted source/ });
    fireEvent.change(screen.getByLabelText("Operation"), { target: { value: "region_edit" } });
    fireEvent.click(await screen.findByRole("button", { name: "Add region" }));
    fireEvent.change(screen.getByLabelText("Region description"), { target: { value: "Replace the background" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(2));
    const source = createAction.mock.calls[0][1].action.payload?.branch_source as { region_plan: { regions: Array<Record<string, unknown>> } };
    expect(source).toMatchObject({ source_node_id: "cvn_image_branch_parent", operation: "region_edit", region_plan: { schema_version: 1, kind: "edit", target_aspect_ratio: "4:3" } });
    expect(source.region_plan.regions[0]).not.toHaveProperty("source_asset_id");
    const after = await client.getCanvas("cvs_image_branch");
    expect(after.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_branch_parent")?.currentOutput).toEqual(initial.revision.graph.nodes[0].currentOutput);
    const child = after.revision.graph.nodes.find((node) => node.nodeId !== "cvn_image_branch_parent");
    expect(child?.payload?.image_semantics).toMatchObject({ region_plan: { regions: [{ source_asset_id: "ast_image_branch_parent", operation: "replace" }] } });
    expect(createAction.mock.calls[1][1].action).toMatchObject({ actionType: "generate", payload: { generation_settings: { aspect_ratio: "4:3" } } });
  });

  it("creates a new sibling from an adopted image without requiring parent execution or a connect action", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(client, "createAction");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={imageClient()} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /AI Edit from Adopted source/ })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(2));

    expect(createAction.mock.calls.map(([, input]) => input.action.actionType)).toEqual(["add_node", "generate"]);
    expect(createAction.mock.calls[0][1].action.payload).toMatchObject({
      branch_source: { source_node_id: "cvn_image_branch_parent", operation: "ai_edit" },
      node: { execution: { kind: "image", model_id: "ims_image_branch" } },
    });
    const after = await client.getCanvas("cvs_image_branch");
    const parentNode = after.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_branch_parent");
    expect(parentNode?.currentOutput?.sourceId).toBe("ast_image_branch_parent");
    expect(after.revision.graph.nodes).toHaveLength(2);
    expect(after.revision.graph.edges).toHaveLength(1);
    expect(after.revision.graph.edges[0].relation).toBe("edit_input");
  });

  it("keeps video Edit on the existing selection action path", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const video = initial.revision.graph.nodes[0];
    video.kind = "video";
    video.execution = { kind: "video" };
    video.currentOutput = { ...video.currentOutput!, mimeType: "video/mp4", previewUrl: "blob:video-source" };
    const client = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(client, "createAction");
    const onSelectionAction = vi.fn();
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={imageClient()} onSelectionAction={onSelectionAction} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    expect(onSelectionAction).toHaveBeenCalledWith("edit", [expect.objectContaining({ kind: "video" })]);
    expect(screen.queryByRole("dialog", { name: /AI Edit/ })).not.toBeInTheDocument();
    expect(createAction).not.toHaveBeenCalled();
  });

  it("reuses the image branch winner and idempotency key after two lost generate responses", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let generateFailures = 2;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (...args) => {
      if (args[1].action.actionType === "generate" && generateFailures > 0) {
        generateFailures -= 1;
        throw new Error("response lost");
      }
      return originalCreateAction(...args);
    });
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={imageClient()} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /AI Edit from Adopted source/ })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/response lost/i));
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /AI Edit from Adopted source/ })).not.toBeInTheDocument());

    const addCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "add_node");
    const generateCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "generate");
    expect(addCalls).toHaveLength(1);
    expect(generateCalls).toHaveLength(3);
    expect(generateCalls[0][1].idempotencyKey).toBe(generateCalls[1][1].idempotencyKey);
    expect(generateCalls[1][1].idempotencyKey).toBe(generateCalls[2][1].idempotencyKey);
    expect((await client.getCanvas("cvs_image_branch")).revision.graph.nodes).toHaveLength(2);
  });

  it("reuses an inpaint intent when each retry exports a new File with the same mask bytes", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let generateFailures = 2;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (...args) => {
      if (args[1].action.actionType === "generate" && generateFailures > 0) {
        generateFailures -= 1;
        throw new Error("response lost");
      }
      return originalCreateAction(...args);
    });
    const catalogClient = imageClient();
    const uploadAsset = vi.mocked(catalogClient.uploadAsset!);
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={catalogClient} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Inpaint" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /Mask \/ Inpaint from Adopted source/ })).toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId("workspace-image-mask-editor")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/response lost/i));
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /Mask \/ Inpaint from Adopted source/ })).not.toBeInTheDocument());

    const addCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "add_node");
    const generateCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "generate");
    expect(uploadAsset).toHaveBeenCalledTimes(1);
    expect(addCalls).toHaveLength(1);
    expect(addCalls[0][1].action.payload).toMatchObject({ branch_source: { operation: "inpaint", mask_asset_id: "ast_image_branch_mask" } });
    expect(generateCalls).toHaveLength(3);
    expect(generateCalls[0][1].idempotencyKey).toBe(generateCalls[2][1].idempotencyKey);
    expect((await client.getCanvas("cvs_image_branch")).revision.graph.nodes).toHaveLength(2);
  });

  it("discards an upload result when the adopted source identity changes while it is pending", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    let uploadResolve!: (assetId: string) => void;
    const upload = vi.fn(() => new Promise<string>((resolve) => { uploadResolve = resolve; }));
    const catalogClient = imageClient();
    catalogClient.uploadAsset = upload;
    const createAction = vi.spyOn(client, "createAction");
    const view = render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={catalogClient} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Inpaint" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /Mask \/ Inpaint from Adopted source/ })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));

    const changed = structuredClone(initial);
    changed.canvas = { ...changed.canvas, currentRevisionId: "cvr_image_branch_source_switch", currentRevisionChecksum: changed.revision.checksum };
    changed.revision = { ...changed.revision, revisionId: "cvr_image_branch_source_switch" };
    changed.revision.graph.nodes[0].currentOutput = { ...changed.revision.graph.nodes[0].currentOutput!, sourceId: "ast_image_branch_new", assetId: "ast_image_branch_new" };
    view.rerender(<CanvasWorkspace initialHydration={changed} apiClient={client} presentation="primary" imageGenerationApiClient={catalogClient} />);
    uploadResolve("ast_image_branch_mask");
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(createAction).not.toHaveBeenCalled();
  });

  it("resumes a lost inpaint add receipt after reload without retaining mask bytes", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let lostAddResponses = 2;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (...args) => {
      if (args[1].action.actionType === "add_node" && lostAddResponses > 0) {
        lostAddResponses -= 1;
        await originalCreateAction(...args);
        throw new Error("response lost after inpaint add commit");
      }
      return originalCreateAction(...args);
    });
    const catalogClient = imageClient();
    const first = render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" imageGenerationApiClient={catalogClient} />);
    expect(await screen.findByRole("heading", { name: "Image branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: CanvasFlowNode[] };
    act(() => props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_branch_parent")?.data.onSelect?.("cvn_image_branch_parent"));
    fireEvent.click(await screen.findByRole("button", { name: "Inpaint" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /Mask \/ Inpaint from Adopted source/ })).toBeInTheDocument());
    await waitFor(() => expect(screen.getByTestId("workspace-image-mask-editor")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/response lost/i));
    expect(window.sessionStorage.length).toBe(1);
    const stored = window.sessionStorage.getItem(window.sessionStorage.key(0)!);
    expect(stored).not.toContain("same-mask");
    first.unmount();

    render(<CanvasWorkspace canvasId="cvs_image_branch" apiClient={client} presentation="primary" imageGenerationApiClient={catalogClient} />);
    fireEvent.click(await screen.findByRole("button", { name: "Resume branch" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Resume branch" })).not.toBeInTheDocument());
    const addCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "add_node");
    const generateCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "generate");
    expect(addCalls).toHaveLength(3);
    expect(new Set(addCalls.map(([, input]) => input.idempotencyKey)).size).toBe(1);
    expect(generateCalls).toHaveLength(1);
    expect((await client.getCanvas("cvs_image_branch")).revision.graph.nodes).toHaveLength(2);
    expect(window.sessionStorage.length).toBe(0);
  });
});

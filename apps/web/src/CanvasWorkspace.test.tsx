import React from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const reactFlowHarness = vi.hoisted(() => ({ capture: false, props: undefined as Record<string, unknown> | undefined, renders: 0 }));
vi.mock("@xyflow/react", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@xyflow/react")>();
  return {
    ...actual,
    ReactFlow: (props: Record<string, unknown>) => {
      if (reactFlowHarness.capture) {
        reactFlowHarness.renders += 1;
        reactFlowHarness.props = props;
        return React.createElement("div", { "data-testid": "react-flow-harness" });
      }
      return React.createElement(actual.ReactFlow, props);
    },
  };
});
import { branchNodeTitle, CanvasWorkspace } from "./CanvasWorkspace";
import { createFakeCanvasApiClient } from "./api/canvasClient";
import { StudioApiError } from "./api/client";
import type { CanvasActionResult, CanvasHydration, CanvasLayout } from "./api/canvasTypes";
import type { CanvasFlowNode } from "./canvas/canvasProjection";
import type { NodeChange, Viewport } from "@xyflow/react";

afterEach(() => {
  reactFlowHarness.capture = false;
  reactFlowHarness.props = undefined;
  reactFlowHarness.renders = 0;
  vi.unstubAllGlobals();
});

function fixture(): CanvasHydration {
  const createdAt = "2026-08-20T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_test_canvas", title: "PV Canvas", brief: "A short multimodal piece", status: "active", createdAt, updatedAt: createdAt, currentRevisionId: "cvr_test_1", currentRevisionChecksum: "checksum-test-1" },
    revision: {
      revisionId: "cvr_test_1", canvasId: "cvs_test_canvas", revision: 1, parentRevisionId: null, checksum: "checksum-test-1", createdBy: "system", createdAt,
      graph: {
        schemaVersion: 1,
        nodes: [
          { nodeId: "cvn_brief_test", kind: "brief", title: "Brief", instruction: "Build a short PV", status: "ready", staleInputs: [], candidates: [], currentOutput: null, execution: null, orderIndex: 0 },
          { nodeId: "cvn_image_test", kind: "image", title: "Character image", instruction: "Generate a character image", status: "stale", staleInputs: [{ sourceNodeId: "cvn_brief_test", reason: "Brief changed" }], candidates: [{ bindingId: "cvb_candidate_test", sourceType: "output_version", sourceId: "outv_test", label: "Candidate image", adoptedAt: createdAt }], currentOutput: null, execution: { kind: "image", summary: "Image generation" }, orderIndex: 1 },
          { nodeId: "cvn_review_test", kind: "review", title: "Review", instruction: "Choose a direction", status: "review", staleInputs: [], candidates: [], currentOutput: null, execution: { kind: "manual" }, payload: { question: "Choose a direction", choices: [{ id: "keep", label: "Keep direction", recommended: true }], allowFreeText: true }, orderIndex: 2 },
        ],
        edges: [{ edgeId: "cve2_test", sourceNodeId: "cvn_brief_test", targetNodeId: "cvn_image_test", relation: "depends_on" }], groups: [],
      },
    },
    layout: { canvasId: "cvs_test_canvas", revision: 1, nodes: { cvn_brief_test: { x: 10, y: 20 }, cvn_image_test: { x: 300, y: 20 }, cvn_review_test: { x: 590, y: 20 } }, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: createdAt },
  };
}

type CapturedFlowProps = {
  [key: string]: unknown;
  nodes: CanvasFlowNode[];
  defaultViewport: Viewport;
  onConnect: (connection: { source?: string | null; target?: string | null; sourceHandle?: string | null; targetHandle?: string | null }) => void;
  onNodesChange: (changes: NodeChange<CanvasFlowNode>[]) => void;
  onNodeDragStop: (event: unknown, node: CanvasFlowNode, nodes: CanvasFlowNode[]) => void;
  onMoveEnd: (event: unknown, viewport: Viewport) => void;
  deleteKeyCode: null;
  onlyRenderVisibleElements: boolean;
};

function flowProps(): CapturedFlowProps {
  if (!reactFlowHarness.props) throw new Error("React Flow props were not captured");
  return reactFlowHarness.props as unknown as CapturedFlowProps;
}

function flowNode(nodeId: string, x: number, y: number): CanvasFlowNode {
  const canvasNode = fixture().revision.graph.nodes.find((node) => node.nodeId === nodeId);
  if (!canvasNode) throw new Error(`Missing fixture node ${nodeId}`);
  return { id: nodeId, type: "canvas", position: { x, y }, data: { canvasNode }, width: 248, height: 156 };
}

function deferred<T>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((nextResolve) => { resolve = nextResolve; });
  return { promise, resolve };
}

describe("CanvasWorkspace", () => {
  it("shows the Canvas list without auto-opening or auto-creating the first item", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const list = vi.spyOn(client, "listCanvases");
    const get = vi.spyOn(client, "getCanvas");
    const create = vi.spyOn(client, "createCanvas");

    render(<CanvasWorkspace apiClient={client} />);

    expect(await screen.findByRole("heading", { name: "Canvases" })).toBeInTheDocument();
    expect(list).toHaveBeenCalledTimes(1);
    expect(get).not.toHaveBeenCalled();
    expect(create).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Open Canvas" }));
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    expect(get).toHaveBeenCalledWith("cvs_test_canvas");
  });

  it("loads only the exact Canvas ID supplied by the host", async () => {
    const exact = fixture();
    exact.canvas.canvasId = "cvs_exact_canvas";
    exact.canvas.currentRevisionId = "cvr_exact_canvas_1";
    exact.canvas.currentRevisionChecksum = "checksum-exact-1";
    exact.revision.canvasId = "cvs_exact_canvas";
    exact.revision.revisionId = "cvr_exact_canvas_1";
    exact.revision.checksum = "checksum-exact-1";
    exact.layout.canvasId = "cvs_exact_canvas";
    const client = createFakeCanvasApiClient(exact);
    const list = vi.spyOn(client, "listCanvases");
    const get = vi.spyOn(client, "getCanvas");

    render(<CanvasWorkspace canvasId="cvs_exact_canvas" apiClient={client} />);

    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    expect(get).toHaveBeenCalledWith("cvs_exact_canvas");
    expect(list).not.toHaveBeenCalled();
  });

  it("reuses a create intent only for a failed retry", async () => {
    const client = createFakeCanvasApiClient(fixture());
    client.listCanvases = vi.fn(async () => []);
    const create = vi.spyOn(client, "createCanvas");
    const onCanvasChange = vi.fn();
    create.mockRejectedValueOnce(new Error("response lost"));

    render(<CanvasWorkspace apiClient={client} onCanvasChange={onCanvasChange} />);
    fireEvent.click(await screen.findByRole("button", { name: "New Canvas" }));
    fireEvent.change(screen.getByLabelText(/^Name/), { target: { value: "Retry-safe Canvas" } });
    fireEvent.click(screen.getByRole("button", { name: "Create Canvas" }));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/could not be created/i));
    const firstKey = create.mock.calls[0][0].idempotencyKey;
    fireEvent.click(screen.getByRole("button", { name: "Create Canvas" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(2));
    expect(firstKey).toMatch(/^canvas-create-/);
    expect(create.mock.calls[1][0].idempotencyKey).toBe(firstKey);
    await waitFor(() => expect(onCanvasChange.mock.calls.at(-1)?.[1]).toEqual({ history: "push" }));
  });

  it("keeps a valid missing deep link in a safe not-found state without listing", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const list = vi.spyOn(client, "listCanvases");
    const onCanvasExit = vi.fn();
    render(<CanvasWorkspace canvasId="cvs_missing_canvas" apiClient={client} onCanvasExit={onCanvasExit} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "Canvas not found" })).toBeInTheDocument();
    expect(list).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Back to Canvases" }));
    await waitFor(() => expect(onCanvasExit).toHaveBeenCalledWith({ history: "push" }));
  });

  it("restores the New Canvas trigger after Escape and explicit Close", async () => {
    render(<CanvasWorkspace apiClient={createFakeCanvasApiClient(fixture())} presentation="primary" />);
    const unrelated = document.createElement("button");
    unrelated.textContent = "Previously focused";
    document.body.appendChild(unrelated);
    unrelated.focus();
    const opener = await screen.findByRole("button", { name: "New Canvas" });
    fireEvent.click(opener);
    let dialog = await screen.findByRole("dialog", { name: "Create Canvas" });
    let nameInput = screen.getByLabelText(/^Name/);
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(() => resolve())));
    expect(document.activeElement).toBe(nameInput);
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Create Canvas" })).not.toBeInTheDocument());
    expect(document.activeElement).toBe(opener);

    unrelated.focus();
    fireEvent.click(opener);
    dialog = await screen.findByRole("dialog", { name: "Create Canvas" });
    nameInput = screen.getByLabelText(/^Name/);
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(() => resolve())));
    expect(document.activeElement).toBe(nameInput);
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(document.activeElement).toBe(opener);
    unrelated.remove();
  });

  it("renders Primary Canvas without production-graph chrome or raw Canvas identifiers", async () => {
    const onOpenProductionGraph = vi.fn();
    const { container } = render(<CanvasWorkspace initialHydration={fixture()} apiClient={createFakeCanvasApiClient(fixture())} presentation="primary" onOpenProductionGraph={onOpenProductionGraph} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    expect(screen.queryByText("A short multimodal piece")).not.toBeInTheDocument();
    expect(screen.queryByRole("complementary", { name: "Canvas inspector" })).not.toBeInTheDocument();
    expect(screen.queryByText(/Graph and bindings are server-owned/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/Semantic revision/i)).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Add node" })).not.toBeInTheDocument();
    expect(container.querySelector("[data-node-id]")).toBeNull();
    expect(container.querySelector(".react-flow__handle")).not.toBeNull();
    expect(container.querySelector(".react-flow__handle.connectable")).toBeNull();
    expect(container.querySelector(".react-flow__minimap")).not.toBeNull();
    expect(container.querySelector(".react-flow__edge")).toBeNull();
    expect(container.textContent).not.toContain("cvn_");
    expect(container.textContent).not.toContain("depends on");
    fireEvent.click(screen.getByRole("button", { name: "Open Production Graph" }));
    expect(onOpenProductionGraph).toHaveBeenCalledWith("cvs_test_canvas");
  });

  it("projects protected current, candidate-only, stale, and text content as media-first Primary tiles", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_current_test", sourceType: "output_version", sourceId: "outv_current_test", label: "Current image", previewUrl: "/api/v1/assets/ast_current_test/content", mimeType: "image/png" };
    const review = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_review_test")!;
    review.candidates = [{ bindingId: "cvb_candidate_media", sourceType: "output_version", sourceId: "outv_candidate_media", label: "Candidate direction", previewUrl: "/api/v1/assets/ast_candidate_test/content", mimeType: "video/mp4" }];
    const createObjectURL = vi.fn((blob: Blob) => blob.type === "video/mp4" ? "blob:canvas-video" : "blob:canvas-image");
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL, revokeObjectURL: vi.fn() }));
    const loadAssetMedia = vi.fn(async (route: string) => new Blob(["asset"], { type: route.includes("candidate") ? "video/mp4" : "image/png" }));
    const client = createFakeCanvasApiClient(initial);
    const updateLayout = vi.spyOn(client, "updateLayout");
    const { container } = render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" loadAssetMedia={loadAssetMedia} />);

    await waitFor(() => expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_current_test/content"));
    expect(loadAssetMedia).not.toHaveBeenCalledWith("/api/v1/assets/ast_candidate_test/content");
    expect(await screen.findByRole("img", { name: "Current image" })).toHaveAttribute("src", "blob:canvas-image");
    fireEvent.click(screen.getByRole("button", { name: "Load Candidate direction preview" }));
    await waitFor(() => expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_candidate_test/content"));
    expect(await screen.findByLabelText("Candidate direction")).toHaveAttribute("src", "blob:canvas-video");
    expect(screen.getByLabelText("Candidate direction")).toHaveAttribute("preload", "metadata");
    const currentTile = screen.getByRole("heading", { name: "Character image" }).closest("[data-primary-canvas-node]");
    const candidateTile = screen.getByRole("heading", { name: "Review" }).closest("[data-primary-canvas-node]");
    const textTile = screen.getByRole("heading", { name: "Brief" }).closest("[data-primary-canvas-node]");
    expect(currentTile).toHaveAttribute("data-canvas-preview-state", "current");
    expect(currentTile).toHaveTextContent("Selected output");
    expect(currentTile).toHaveTextContent("Stale upstream · Brief changed");
    expect(candidateTile).toHaveAttribute("data-canvas-preview-state", "candidate");
    expect(candidateTile).toHaveTextContent("Candidate preview · review required");
    expect(candidateTile).toHaveTextContent("Candidate only · not adopted");
    expect(textTile).toHaveAttribute("data-canvas-preview-state", "none");
    expect(container.querySelector("[data-node-id]")).toBeNull();
    expect(container.querySelectorAll(".canvas-node-resize-handle")).toHaveLength(0);
    fireEvent.click(currentTile!);
    await waitFor(() => expect(container.querySelectorAll(".canvas-node-resize-handle")).toHaveLength(4));
    expect(container.querySelectorAll(".canvas-node-resize-line")).toHaveLength(4);
    expect(container.querySelector("[data-id='primary-node-2']")).toHaveAttribute("aria-label", "Character image. Stale. Canvas tile");
    expect(screen.getByRole("group", { name: "Resize Character image" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Make Character image larger" }));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(updateLayout.mock.calls[0][1].nodes.cvn_image_test).toMatchObject({ x: 300, y: 20, width: 370, height: 277 });
  });

  it("fails closed instead of mounting a foreign Canvas media URL", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_foreign_media", sourceType: "output_version", sourceId: "outv_foreign_media", label: "Foreign media", thumbnailUrl: "https://foreign.invalid/private.png", mimeType: "image/png" };
    const loadAssetMedia = vi.fn(async () => new Blob(["asset"], { type: "image/png" }));
    const { container } = render(<CanvasWorkspace initialHydration={initial} apiClient={createFakeCanvasApiClient(initial)} presentation="primary" loadAssetMedia={loadAssetMedia} />);
    expect(await screen.findByRole("img", { name: "Foreign media unavailable" })).toHaveTextContent("Preview unavailable");
    expect(container.querySelector("img[src^='https://foreign.invalid']")).toBeNull();
    expect(loadAssetMedia).not.toHaveBeenCalled();
  });

  it("loads Advanced Canvas previews through the authenticated media loader", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_advanced_media", sourceType: "asset", sourceId: "ast_advanced_media", label: "Advanced protected image", previewUrl: "/api/v1/assets/ast_advanced_media/content", mimeType: "image/png" };
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:advanced-canvas"), revokeObjectURL: vi.fn() }));
    const loadAssetMedia = vi.fn(async () => new Blob(["asset"], { type: "image/png" }));
    const { container } = render(<CanvasWorkspace initialHydration={initial} apiClient={createFakeCanvasApiClient(initial)} presentation="production-graph" loadAssetMedia={loadAssetMedia} />);
    await waitFor(() => expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_advanced_media/content"));
    expect(await screen.findByRole("img", { name: "Advanced protected image" })).toHaveAttribute("src", "blob:advanced-canvas");
    expect(container.querySelector("img[src^='/api/v1/assets/']")).toBeNull();
  });

  it("shows the selection-attached toolbar without leaking raw Canvas identifiers", async () => {
    const onSelectionAction = vi.fn();
    const { container } = render(<CanvasWorkspace initialHydration={fixture()} apiClient={createFakeCanvasApiClient(fixture())} presentation="primary" onSelectionAction={onSelectionAction} />);
    const imageTile = (await screen.findByRole("heading", { name: "Character image" })).closest("[data-primary-canvas-node]");
    expect(imageTile).toBeTruthy();
    fireEvent.click(imageTile!);
    const toolbar = await screen.findByRole("toolbar", { name: "Canvas selection actions" });
    expect(toolbar).toHaveAttribute("data-selection-mode", "single");
    expect(screen.getByRole("button", { name: "Edit" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Create video" })).toBeDisabled();
    expect(toolbar).toHaveTextContent(/Candidate only|not adopted/);
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    expect(onSelectionAction).toHaveBeenCalledWith("edit", [expect.objectContaining({ nodeId: "cvn_image_test" })]);
    expect(container.textContent).not.toContain("cvn_image_test");
    const briefTile = screen.getByRole("heading", { name: "Brief" }).closest("[data-primary-canvas-node]") as HTMLElement;
    briefTile.focus();
    fireEvent.keyDown(briefTile, { key: "Enter" });
    expect(screen.getByRole("button", { name: "Deselect Brief" })).toHaveAttribute("aria-pressed", "true");
    const reviewTile = screen.getByRole("heading", { name: "Review" }).closest("[data-primary-canvas-node]") as HTMLElement;
    fireEvent.click(reviewTile, { ctrlKey: true });
    expect(await screen.findByRole("toolbar", { name: "Canvas selection actions for 2 nodes" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Deselect Review" }));
    expect(screen.getByRole("button", { name: "Select Review" })).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByRole("toolbar", { name: "Canvas selection actions" })).toBeInTheDocument();
  });

  it("creates an adopted-parent child branch through add, connect, generate, and layout", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.staleInputs = [];
    parent.currentOutput = {
      bindingId: "cvb_parent_output",
      sourceType: "output_version",
      sourceId: "outv_parent_output",
      outputVersionId: "outv_parent_output",
      sourceChecksum: "a".repeat(64),
      label: "Adopted parent output",
    };
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    const onRunStarted = vi.fn();
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      const result = await originalCreateAction(canvasId, input);
      if (input.action.actionType === "generate" && "actionType" in result) return { ...result, result: { run_id: "run_canvas_branch_aaaaaaaa" } } as CanvasActionResult;
      return result;
    });
    const updateLayout = vi.spyOn(client, "updateLayout");
    const onSelectionAction = vi.fn();
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={onSelectionAction} onRunStarted={onRunStarted} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(onRunStarted).toHaveBeenCalledWith("run_canvas_branch_aaaaaaaa"));
    expect(onSelectionAction).not.toHaveBeenCalled();
    expect(createAction.mock.calls.map(([, input]) => input.action.actionType)).toEqual(["add_node", "connect", "generate"]);
    expect(createAction.mock.calls[0][1].action.payload?.node).toMatchObject({ kind: "image", title: "Character image · Edit branch", execution: { kind: "image" } });
    expect(createAction.mock.calls[0][1].action.payload?.node).not.toHaveProperty("node_id");
    expect(createAction.mock.calls[1][1].action.payload).toMatchObject({ relation: "edit_input", sourceSlot: "output", targetSlot: "input" });
    expect(createAction.mock.calls[2][1].action.nodeId).toMatch(/^cvn_/);
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    const layout = updateLayout.mock.calls[0][1];
    expect(Object.keys(layout.nodes)).toHaveLength(4);
    const childId = createAction.mock.calls[2][1].action.nodeId!;
    expect(layout.nodes[childId].x).toBeGreaterThan(layout.nodes.cvn_image_test.x);
    expect(layout.nodes[childId].y).toBeGreaterThanOrEqual(layout.nodes.cvn_image_test.y);
    expect(await screen.findByText("Candidate only · not adopted")).toBeInTheDocument();
  });

  it.each([
    ["edit", " · Edit branch"],
    ["variation", " · Variation"],
    ["create-video", " · Video branch"],
  ] as const)("keeps the %s branch suffix within the server title limit", (action, suffix) => {
    const title = branchNodeTitle("😀".repeat(240), action);
    expect(Array.from(title)).toHaveLength(240);
    expect(title.endsWith(suffix)).toBe(true);
  });

  it("replays the exact add idempotency winner after response loss", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.staleInputs = [];
    parent.currentOutput = { bindingId: "cvb_branch_add_retry", sourceType: "output_version", sourceId: "outv_branch_add_retry", outputVersionId: "outv_branch_add_retry", sourceChecksum: "d".repeat(64), label: "Retry parent" };
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let loseAddResponse = true;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      const result = await originalCreateAction(canvasId, input);
      if (loseAddResponse && input.action.actionType === "add_node") {
        loseAddResponse = false;
        throw new Error("add response lost after commit");
      }
      return result;
    });
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={vi.fn()} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByText(/created beside/i)).toBeInTheDocument());
    expect(createAction.mock.calls.map(([, input]) => input.action.actionType)).toEqual(["add_node", "add_node", "connect", "generate"]);
    expect(createAction.mock.calls[0][1].idempotencyKey).toBe(createAction.mock.calls[1][1].idempotencyKey);
    const recovered = await client.getCanvas("cvs_test_canvas");
    expect(recovered.revision.graph.nodes.filter((node) => node.title === "Character image · Edit branch")).toHaveLength(1);
  });

  it("fails closed when an unrelated concurrent add makes the response-loss diff ambiguous", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.staleInputs = [];
    parent.currentOutput = { bindingId: "cvb_branch_ambiguous", sourceType: "output_version", sourceId: "outv_branch_ambiguous", outputVersionId: "outv_branch_ambiguous", sourceChecksum: "e".repeat(64), label: "Ambiguous parent" };
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let injectConcurrentAdd = true;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      if (injectConcurrentAdd && input.action.actionType === "add_node") {
        injectConcurrentAdd = false;
        const current = await client.getCanvas(canvasId);
        await originalCreateAction(canvasId, {
          action: { actionType: "add_node", payload: { node: { kind: "image", title: "Concurrent unrelated node", instruction: "Different instruction", execution: { kind: "image" } } } },
          expectedRevisionId: current.revision.revisionId,
          expectedRevisionChecksum: current.revision.checksum,
          idempotencyKey: "canvas-concurrent-add-test",
        });
        throw new Error("add response lost before branch commit");
      }
      return originalCreateAction(canvasId, input);
    });
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={vi.fn()} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/paused because the Canvas changed/i));
    expect(createAction.mock.calls.map(([, input]) => input.action.actionType)).toEqual(["add_node", "add_node"]);
    expect(createAction.mock.calls.some(([, input]) => input.action.actionType === "connect")).toBe(false);
    const recovered = await client.getCanvas("cvs_test_canvas");
    expect(recovered.revision.graph.nodes.some((node) => node.title === "Concurrent unrelated node")).toBe(true);
    expect(recovered.revision.graph.nodes.some((node) => node.title === "Character image · Edit branch")).toBe(false);
  });

  it("replays a lost generate response instead of inferring success from child status", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.staleInputs = [];
    parent.currentOutput = { bindingId: "cvb_branch_generate_retry", sourceType: "output_version", sourceId: "outv_branch_generate_retry", outputVersionId: "outv_branch_generate_retry", sourceChecksum: "1".repeat(64), label: "Generate retry parent" };
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let loseGenerateResponse = true;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      const result = await originalCreateAction(canvasId, input);
      if (loseGenerateResponse && input.action.actionType === "generate") {
        loseGenerateResponse = false;
        throw new Error("generate response lost after commit");
      }
      return result;
    });
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={vi.fn()} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByText(/created beside/i)).toBeInTheDocument());
    const generateCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "generate");
    expect(generateCalls).toHaveLength(2);
    expect(generateCalls[0][1].idempotencyKey).toBe(generateCalls[1][1].idempotencyKey);
    const recovered = await client.getCanvas("cvs_test_canvas");
    const child = recovered.revision.graph.nodes.find((node) => node.title === "Character image · Edit branch");
    expect(child?.candidates).toHaveLength(1);
    expect(child?.currentOutput).toBeNull();
  });

  it("does not branch from an executable node carrying stale inputs", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.currentOutput = { bindingId: "cvb_branch_stale_input", sourceType: "output_version", sourceId: "outv_branch_stale_input", outputVersionId: "outv_branch_stale_input", sourceChecksum: "f".repeat(64), label: "Stale input parent" };
    parent.staleInputs = [{ sourceNodeId: "cvn_brief_test", reason: "Upstream changed" }];
    const client = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(client, "createAction");
    const onSelectionAction = vi.fn();
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={onSelectionAction} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    expect(createAction).not.toHaveBeenCalled();
    expect(onSelectionAction).toHaveBeenCalledWith("edit", [expect.objectContaining({ nodeId: "cvn_image_test" })]);
  });

  it("keeps candidate review separate from explicit adopt and uses a stable key", async () => {
    const initial = fixture();
    const candidateNode = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    candidateNode.status = "review";
    candidateNode.staleInputs = [];
    candidateNode.candidates = [{
      bindingId: "cvb_candidate_adopt",
      sourceType: "output_version",
      sourceId: "outv_candidate_adopt",
      outputVersionId: "outv_candidate_adopt",
      sourceChecksum: "b".repeat(64),
      label: "Review candidate",
    }];
    const client = createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(client, "createAction");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("button", { name: "Adopt candidate for Character image" })).toBeEnabled();
    fireEvent.click(screen.getByRole("button", { name: "Adopt candidate for Character image" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(1));
    expect(createAction.mock.calls[0][1]).toMatchObject({
      action: { actionType: "adopt_output", nodeId: "cvn_image_test", payload: { candidateId: "cvb_candidate_adopt" } },
      expectedRevisionId: "cvr_test_1",
      expectedRevisionChecksum: "checksum-test-1",
      idempotencyKey: "canvas-adopt:cvn_image_test:cvb_candidate_adopt",
    });
    await waitFor(() => expect(screen.queryByRole("button", { name: "Adopt candidate for Character image" })).not.toBeInTheDocument());
  });

  it("recovers a lost branch response from the durable child and does not repeat semantic actions", async () => {
    const initial = fixture();
    const parent = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    parent.status = "ready";
    parent.staleInputs = [];
    parent.currentOutput = { bindingId: "cvb_branch_retry", sourceType: "output_version", sourceId: "outv_branch_retry", outputVersionId: "outv_branch_retry", sourceChecksum: "c".repeat(64), label: "Retry parent" };
    const client = createFakeCanvasApiClient(initial);
    const originalCreateAction = client.createAction.bind(client);
    let loseConnectResponse = true;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      const result = await originalCreateAction(canvasId, input);
      if (loseConnectResponse && input.action.actionType === "connect") {
        loseConnectResponse = false;
        throw new Error("connect response lost after commit");
      }
      return result;
    });
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" onSelectionAction={vi.fn()} />);
    fireEvent.click(await screen.findByRole("heading", { name: "Character image" }));
    fireEvent.click(await screen.findByRole("button", { name: "Edit" }));
    await waitFor(() => expect(screen.getByText(/created beside/i)).toBeInTheDocument());
    expect(createAction.mock.calls.map(([, input]) => input.action.actionType)).toEqual(["add_node", "connect", "generate"]);
  });

  it("places an existing material through add, bind, and layout CAS steps", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const createAction = vi.spyOn(client, "createAction");
    const updateLayout = vi.spyOn(client, "updateLayout").mockResolvedValue({ ...fixture().layout, revision: 2, updatedAt: "2026-08-20T00:00:01Z" });
    const material = { key: "asset:ast_material_place", origin: "asset" as const, title: "Placeable reference", sourceType: "asset" as const, sourceId: "ast_material_place", assetId: "ast_material_place", sourceChecksum: "a".repeat(64), mediaType: "picture" as const, placeable: true };
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" materials={[material]} onSelectionAction={vi.fn()} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Materials & History" }));
    fireEvent.click(await screen.findByRole("button", { name: "Add Placeable reference to Canvas" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(2));
    expect(createAction.mock.calls[0][1]).toMatchObject({
      action: { actionType: "add_node", payload: { kind: "image", title: "Placeable reference" } },
      expectedRevisionId: "cvr_test_1",
      expectedRevisionChecksum: "checksum-test-1",
    });
    expect(createAction.mock.calls[0][1].action.payload).toEqual({ kind: "image", title: "Placeable reference" });
    expect(createAction.mock.calls[0][1].action).not.toHaveProperty("params");
    expect(createAction.mock.calls[1][1]).toMatchObject({
      action: { actionType: "bind", payload: { binding: { sourceType: "asset", sourceId: "ast_material_place", assetId: "ast_material_place", sourceChecksum: "a".repeat(64) } } },
    });
    const addKey = createAction.mock.calls[0][1].idempotencyKey ?? "";
    const bindKey = createAction.mock.calls[1][1].idempotencyKey ?? "";
    expect(addKey.replace(/:add$/, "")).toBe(bindKey.replace(/:bind$/, ""));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    const layoutSnapshot = updateLayout.mock.calls[0][1];
    expect(Object.keys(layoutSnapshot.nodes)).toHaveLength(4);
    expect(Object.keys(layoutSnapshot.nodes)).toEqual(expect.arrayContaining(["cvn_brief_test", "cvn_image_test", "cvn_review_test"]));
    const placedNodeId = Object.keys(layoutSnapshot.nodes).find((id) => !["cvn_brief_test", "cvn_image_test", "cvn_review_test"].includes(id));
    expect(placedNodeId).toBeTruthy();
    expect(layoutSnapshot.nodes[placedNodeId!]).toMatchObject({ x: expect.any(Number), y: expect.any(Number) });
  });

  it("blocks stale-scope placement at both the tray and drop mutation seams", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const createAction = vi.spyOn(client, "createAction");
    const material = { key: "asset:ast_scope_block", origin: "asset" as const, title: "Scope blocked", sourceType: "asset" as const, sourceId: "ast_scope_block", assetId: "ast_scope_block", sourceChecksum: "a".repeat(64), mediaType: "picture" as const, placeable: true };
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" materials={[material]} projectScopeReady={false} onSelectionAction={vi.fn()} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Materials & History" }));
    expect(await screen.findByRole("status")).toHaveTextContent(/Project scope is unavailable/i);
    expect(screen.getByRole("button", { name: "Add Scope blocked to Canvas" })).toBeDisabled();
    fireEvent.drop(screen.getByLabelText("Canvas board"), { dataTransfer: { types: ["application/x-canvas-material"], getData: () => material.key } });
    await new Promise((resolve) => setTimeout(resolve, 30));
    expect(createAction).not.toHaveBeenCalled();
  });

  it("reuses the immutable add winner when bind retries after a concurrent semantic advance", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const originalCreateAction = client.createAction.bind(client);
    let failFirstBind = true;
    const createAction = vi.spyOn(client, "createAction").mockImplementation(async (canvasId, input) => {
      if (input.action.actionType === "bind" && failFirstBind) {
        failFirstBind = false;
        const latest = await client.getCanvas(canvasId);
        await originalCreateAction(canvasId, {
          action: { actionType: "update_node", nodeId: "cvn_brief_test", payload: { title: "Concurrent winner" } },
          expectedRevisionId: latest.revision.revisionId,
          expectedRevisionChecksum: latest.revision.checksum,
          idempotencyKey: "external-semantic-advance",
        });
        throw new StudioApiError(409, "conflict", "Canvas changed during placement");
      }
      return originalCreateAction(canvasId, input);
    });
    vi.spyOn(client, "updateLayout").mockImplementation(async (canvasId, input) => ({ canvasId, revision: input.revision + 1, nodes: input.nodes, viewport: input.viewport, updatedAt: "2026-08-20T00:00:02Z" }));
    const material = { key: "asset:ast_retry_scope", origin: "asset" as const, title: "Retry reference", sourceType: "asset" as const, sourceId: "ast_retry_scope", assetId: "ast_retry_scope", sourceChecksum: "a".repeat(64), mediaType: "picture" as const, placeable: true };
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" materials={[material]} projectScopeReady onSelectionAction={vi.fn()} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Materials & History" }));
    const placeButton = await screen.findByRole("button", { name: "Add Retry reference to Canvas" });
    fireEvent.click(placeButton);
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/Placement paused/i));
    fireEvent.click(screen.getByRole("button", { name: "Add Retry reference to Canvas" }));
    await waitFor(() => expect(createAction.mock.calls.filter(([, input]) => input.action.actionType === "bind")).toHaveLength(2));
    expect(createAction.mock.calls.filter(([, input]) => input.action.actionType === "add_node")).toHaveLength(1);
    const bindCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "bind");
    expect(bindCalls[1][1].expectedRevisionId).not.toBe("cvr_test_1");
  });

  it("defers protected image loading until the tile approaches the viewport", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_lazy_media", sourceType: "asset", sourceId: "ast_lazy_media", label: "Lazy image", previewUrl: "/api/v1/assets/ast_lazy_media/content", mimeType: "image/png" };
    let intersectionCallback: IntersectionObserverCallback | undefined;
    class TestIntersectionObserver {
      readonly root = null;
      readonly rootMargin = "240px";
      readonly thresholds = [0];
      constructor(callback: IntersectionObserverCallback) { intersectionCallback = callback; }
      observe() { /* test seam */ }
      unobserve() { /* test seam */ }
      disconnect() { /* test seam */ }
      takeRecords(): IntersectionObserverEntry[] { return []; }
    }
    vi.stubGlobal("IntersectionObserver", TestIntersectionObserver);
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:lazy-canvas"), revokeObjectURL: vi.fn() }));
    const loadAssetMedia = vi.fn(async () => new Blob(["asset"], { type: "image/png" }));
    render(<CanvasWorkspace initialHydration={initial} apiClient={createFakeCanvasApiClient(initial)} presentation="primary" loadAssetMedia={loadAssetMedia} />);
    expect(await screen.findByText("Preview queued…")).toBeInTheDocument();
    expect(loadAssetMedia).not.toHaveBeenCalled();
    act(() => intersectionCallback?.([{ isIntersecting: true } as IntersectionObserverEntry], {} as IntersectionObserver));
    await waitFor(() => expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_lazy_media/content"));
    expect(await screen.findByRole("img", { name: "Lazy image" })).toHaveAttribute("src", "blob:lazy-canvas");
  });

  it("requires an explicit full-media load again when a video binding changes", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_video_a", sourceType: "asset", sourceId: "ast_video_a", label: "Video A", previewUrl: "/api/v1/assets/ast_video_a/content", mimeType: "video/mp4" };
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:video-a"), revokeObjectURL: vi.fn() }));
    const loader = vi.fn(async () => new Blob(["video"], { type: "video/mp4" }));
    const client = createFakeCanvasApiClient(initial);
    const view = render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" loadAssetMedia={loader} />);
    fireEvent.click(await screen.findByRole("button", { name: "Load Video A preview" }));
    await waitFor(() => expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_video_a/content"));
    const changed = structuredClone(initial);
    changed.canvas = { ...changed.canvas, currentRevisionId: "cvr_video_b", currentRevisionChecksum: "checksum-video-b" };
    changed.revision = { ...changed.revision, revisionId: "cvr_video_b", checksum: "checksum-video-b", revision: 2 };
    const changedImage = changed.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    changedImage.currentOutput = { bindingId: "cvb_video_b", sourceType: "asset", sourceId: "ast_video_b", label: "Video B", previewUrl: "/api/v1/assets/ast_video_b/content", mimeType: "video/mp4" };
    view.rerender(<CanvasWorkspace initialHydration={changed} apiClient={client} presentation="primary" loadAssetMedia={loader} />);
    expect(await screen.findByRole("button", { name: "Load Video B preview" })).toBeInTheDocument();
    expect(loader).not.toHaveBeenCalledWith("/api/v1/assets/ast_video_b/content");
  });

  it("keeps Advanced compact protected video fallback inside its preview frame", async () => {
    const initial = fixture();
    const image = initial.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")!;
    image.currentOutput = { bindingId: "cvb_advanced_video", sourceType: "asset", sourceId: "ast_advanced_video", label: "Advanced video", previewUrl: "/api/v1/assets/ast_advanced_video/content", mimeType: "video/mp4" };
    const loader = vi.fn(async () => { throw new Error("expired"); });
    class NeverIntersectingObserver {
      readonly root = null;
      readonly rootMargin = "240px";
      readonly thresholds = [0];
      constructor(_callback: IntersectionObserverCallback) { /* callback intentionally remains unfired */ }
      observe() { /* test seam */ }
      unobserve() { /* test seam */ }
      disconnect() { /* test seam */ }
      takeRecords(): IntersectionObserverEntry[] { return []; }
    }
    vi.stubGlobal("IntersectionObserver", NeverIntersectingObserver);
    const { container } = render(<CanvasWorkspace initialHydration={initial} apiClient={createFakeCanvasApiClient(initial)} presentation="production-graph" loadAssetMedia={loader} />);
    expect(loader).not.toHaveBeenCalled();
    fireEvent.click(await screen.findByRole("button", { name: "Load Advanced video preview" }));
    await waitFor(() => expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_advanced_video/content"));
    expect(screen.queryByText("Preview queued…")).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Retry" })).toBeInTheDocument());
    expect(container.querySelector(".canvas-node-advanced-media .canvas-primary-media-fallback.compact")).toBeInTheDocument();
    expect(container.querySelector(".canvas-node-advanced-media .canvas-primary-media-content.compact")).toBeInTheDocument();
  });

  it("renames with the current checksum and keeps a conflict draft while loading the winner", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const latest = fixture();
    latest.canvas.title = "Remote winner";
    latest.canvas.currentRevisionChecksum = "checksum-remote-2";
    latest.revision.revisionId = "cvr_remote_2";
    latest.revision.revision = 2;
    latest.revision.checksum = "checksum-remote-2";
    const update = vi.spyOn(client, "updateCanvas").mockRejectedValueOnce(new StudioApiError(409, "conflict", "stale"));
    const get = vi.spyOn(client, "getCanvas").mockResolvedValue(latest);
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" />);
    fireEvent.click(await screen.findByRole("button", { name: "Rename" }));
    fireEvent.change(screen.getByLabelText(/^Name/), { target: { value: "My local draft" } });
    fireEvent.click(screen.getByRole("button", { name: "Save name" }));
    await waitFor(() => expect(get).toHaveBeenCalledWith("cvs_test_canvas"));
    expect(update).toHaveBeenCalledWith("cvs_test_canvas", { title: "My local draft", expectedRevisionChecksum: "checksum-test-1" });
    expect(screen.getByLabelText(/^Name/)).toHaveValue("My local draft");
    expect(screen.getByRole("alert")).toHaveTextContent(/latest version was loaded/i);
  });

  it("duplicates from exact semantic and layout pins with one stable submit intent", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const sourceHistory = await client.listRevisions?.("cvs_test_canvas");
    const duplicate = vi.spyOn(client, "duplicateCanvas");
    const onCanvasChange = vi.fn();
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" onCanvasChange={onCanvasChange} />);
    fireEvent.click(await screen.findByRole("button", { name: "Duplicate" }));
    fireEvent.change(screen.getByLabelText(/^Name/), { target: { value: "PV Canvas independent" } });
    fireEvent.click(screen.getByRole("button", { name: "Duplicate Canvas" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "PV Canvas independent" })).toBeInTheDocument());
    expect(duplicate).toHaveBeenCalledWith("cvs_test_canvas", expect.objectContaining({ expectedRevisionId: "cvr_test_1", expectedRevisionChecksum: "checksum-test-1", expectedLayoutRevision: 1, title: "PV Canvas independent", idempotencyKey: expect.stringMatching(/^canvas-duplicate-/) }));
    const duplicated = onCanvasChange.mock.calls.at(-1)?.[0] as CanvasHydration;
    expect(onCanvasChange.mock.calls.at(-1)?.[1]).toEqual({ history: "push" });
    expect(duplicated.canvas.canvasId).not.toBe("cvs_test_canvas");
    expect(duplicated.revision.revision).toBe(1);
    expect(duplicated.revision.parentRevisionId).toBeNull();
    expect(duplicated.revision.graph.nodes.map((node) => node.nodeId)).not.toEqual(fixture().revision.graph.nodes.map((node) => node.nodeId));
    expect(await client.listRevisions?.("cvs_test_canvas")).toEqual(sourceHistory);
    expect(await client.listRevisions?.(duplicated.canvas.canvasId)).toEqual([duplicated.revision]);
  });

  it("archives to the library and restores an archived deep link without deleting history", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const update = vi.spyOn(client, "updateCanvas");
    const onCanvasExit = vi.fn();
    const view = render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" onCanvasExit={onCanvasExit} />);
    fireEvent.click(await screen.findByRole("button", { name: "Archive" }));
    fireEvent.click(screen.getByRole("button", { name: "Archive Canvas" }));
    expect(await screen.findByRole("heading", { name: "Canvases" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "View archived Canvas" })).toBeInTheDocument();
    expect(onCanvasExit).toHaveBeenCalledWith({ history: "replace" });
    expect(update).toHaveBeenCalledWith("cvs_test_canvas", { status: "archived", expectedRevisionChecksum: "checksum-test-1" });
    const archived = await client.getCanvas("cvs_test_canvas");
    view.rerender(<CanvasWorkspace canvasId="cvs_test_canvas" initialHydration={archived} apiClient={client} presentation="primary" />);
    expect(await screen.findByText(/read-only until restored/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Restore" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Duplicate" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Back to Canvases" })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Restore" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Archive" })).toBeInTheDocument());
  });

  it("hydrates graph and layout, renders node kinds, edge, and stale/candidate state", async () => {
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={createFakeCanvasApiClient(fixture())} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    expect(screen.getByText("Brief")).toBeInTheDocument();
    expect(screen.getByText("Character image")).toBeInTheDocument();
    expect(screen.getAllByText("Review").length).toBeGreaterThan(0);
    expect(screen.getAllByText("Stale").length).toBeGreaterThan(0);
    fireEvent.click(document.querySelector('[data-node-id="cvn_image_test"]') as HTMLElement);
    expect(screen.getByText("Candidate image")).toBeInTheDocument();
    expect(screen.getByText(/Drag.*updates layout only/i)).toBeInTheDocument();
  });

  it("routes Generate/Adopt through typed Canvas actions and keeps review controls visible", async () => {
    const client = createFakeCanvasApiClient(fixture());
    const action = vi.spyOn(client, "createAction");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    fireEvent.click(screen.getByText("Character image"));
    expect(await screen.findByRole("complementary", { name: "Canvas inspector" })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Regenerate" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Regenerate" }));
    await waitFor(() => expect(action).toHaveBeenCalledWith("cvs_test_canvas", expect.objectContaining({ action: expect.objectContaining({ actionType: "regenerate", nodeId: "cvn_image_test" }) })));
    expect(screen.getAllByRole("button", { name: "Adopt output" }).length).toBeGreaterThan(0);
    fireEvent.click(document.querySelector('[data-node-id="cvn_review_test"]') as HTMLElement);
    expect(screen.getByRole("region", { name: "Canvas review gate" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Accept" })).toBeInTheDocument();
  });

  it("hands off an explicitly selected semantic group with exact Canvas CAS identifiers", async () => {
    const grouped = fixture();
    grouped.revision.graph.groups = [{ groupId: "cvg_storyboard_test", title: "Opening scenes", nodeIds: ["cvn_brief_test", "cvn_image_test"], orderIndex: 0 }];
    grouped.revision.graph.nodes = grouped.revision.graph.nodes.map((node) => grouped.revision.graph.groups[0].nodeIds.includes(node.nodeId) ? { ...node, groupId: "cvg_storyboard_test" } : node);
    const onConvertGroupToStoryboard = vi.fn();

    render(<CanvasWorkspace initialHydration={grouped} apiClient={createFakeCanvasApiClient(grouped)} onConvertGroupToStoryboard={onConvertGroupToStoryboard} />);

    expect(await screen.findByRole("region", { name: "Storyboard conversion" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Create Storyboard" })).toBeDisabled();
    fireEvent.change(screen.getByLabelText("Canvas group"), { target: { value: "cvg_storyboard_test" } });
    fireEvent.click(screen.getByRole("button", { name: "Create Storyboard" }));
    await waitFor(() => expect(onConvertGroupToStoryboard).toHaveBeenCalledWith({
      canvasId: "cvs_test_canvas",
      revisionId: "cvr_test_1",
      revisionChecksum: "checksum-test-1",
      groupId: "cvg_storyboard_test",
      title: "Opening scenes",
    }));
  });

  it("keeps fake group and bind actions in semantic revision state", async () => {
    const client = createFakeCanvasApiClient(fixture());
    await client.createAction("cvs_test_canvas", {
      action: { actionType: "group", payload: { groupId: "cvg_group_test", title: "Hero shots", nodeIds: ["cvn_brief_test", "cvn_image_test"] } },
      expectedRevisionId: "cvr_test_1",
      expectedRevisionChecksum: "checksum-test-1",
    });
    const grouped = await client.getCanvas("cvs_test_canvas");
    expect(grouped.revision.graph.groups).toContainEqual({ groupId: "cvg_group_test", title: "Hero shots", nodeIds: ["cvn_brief_test", "cvn_image_test"], orderIndex: 0 });
    expect(grouped.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test")?.groupId).toBe("cvg_group_test");

    await client.createAction("cvs_test_canvas", {
      action: { actionType: "bind", nodeId: "cvn_image_test", payload: { binding: { bindingId: "cvb_bound_test", sourceType: "asset", sourceId: "ast_bound_test", sourceChecksum: "a".repeat(64), label: "Bound reference" } } },
      expectedRevisionId: grouped.revision.revisionId,
      expectedRevisionChecksum: grouped.revision.checksum,
    });
    const bound = await client.getCanvas("cvs_test_canvas");
    const imageNode = bound.revision.graph.nodes.find((node) => node.nodeId === "cvn_image_test");
    expect(imageNode).toMatchObject({ status: "ready", currentOutput: { bindingId: "cvb_bound_test", sourceType: "asset", sourceId: "ast_bound_test", label: "Bound reference" }, staleInputs: [] });
    expect(imageNode?.candidates).toEqual([expect.objectContaining({ bindingId: "cvb_candidate_test", sourceId: "outv_test" })]);
  });

  it("keeps measurement frames local and persists exactly one explicit resize-end geometry", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const imageNode = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test");
    if (!imageNode?.data.onResizeEnd) throw new Error("Primary image resize callback was not projected");
    act(() => flowProps().onNodesChange([{ type: "dimensions", id: imageNode.id, dimensions: { width: 512, height: 320 }, resizing: true }]));
    act(() => flowProps().onNodesChange([{ type: "select", id: imageNode.id, selected: true }]));
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(updateLayout).not.toHaveBeenCalled();
    act(() => imageNode.data.onResizeEnd?.("cvn_image_test", { x: 300, y: 20, width: 512, height: 320 }));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(updateLayout.mock.calls[0][1]).toMatchObject({
      revision: 1,
      nodes: {
        cvn_image_test: { x: 300, y: 20, width: 512, height: 320 },
        cvn_brief_test: { x: 10, y: 20, width: null, height: null },
      },
      viewport: { x: 0, y: 0, zoom: 1 },
    });
    const resizedNode = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test");
    if (!resizedNode) throw new Error("Resized Primary image node was not retained");
    const moved = { ...resizedNode, position: { x: 420, y: 72 } };
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(2));
    expect(updateLayout.mock.calls[1][1].nodes.cvn_image_test).toEqual({ x: 420, y: 72, width: 512, height: 320 });
    act(() => flowProps().onMoveEnd(undefined, { x: -96, y: 40, zoom: 1.2 }));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(3));
    expect(updateLayout.mock.calls[2][1]).toMatchObject({ nodes: { cvn_image_test: { width: 512, height: 320 } }, viewport: { x: -96, y: 40, zoom: 1.2 } });
  });

  it("does not expose or persist Primary resize on an archived Canvas", async () => {
    reactFlowHarness.capture = true;
    const initial = fixture();
    initial.canvas.status = "archived";
    const client = createFakeCanvasApiClient(initial);
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const imageNode = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test");
    expect(imageNode?.data.resizable).toBe(false);
    act(() => imageNode?.data.onResizeEnd?.("cvn_image_test", { x: 300, y: 20, width: 512, height: 320 }));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(updateLayout).not.toHaveBeenCalled();
  });

  it("preserves saved semantic dimensions when Primary uses opaque projection IDs", async () => {
    reactFlowHarness.capture = true;
    const initial = fixture();
    initial.layout.nodes.cvn_image_test = { x: 300, y: 20, width: 411, height: 233 };
    const client = createFakeCanvasApiClient(initial);
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const projected = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test");
    if (!projected) throw new Error("Primary image node was not projected");
    const moved = { ...projected, position: { x: 520, y: 85 } };
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(updateLayout.mock.calls[0][1].nodes.cvn_image_test).toEqual({ x: 520, y: 85, width: 411, height: 233 });
    expect(updateLayout.mock.calls[0][1].nodes).not.toHaveProperty(projected.id);
  });

  it("does not write for selection-only changes or an idle hydrated Canvas", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    act(() => flowProps().onNodesChange([{ type: "select", id: "cvn_image_test", selected: true }]));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(updateLayout).not.toHaveBeenCalled();
  });

  it("blocks native React Flow deletion and keeps every semantic node in later layout snapshots", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const imageNode = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test")!;
    expect(imageNode.deletable).toBe(false);
    expect(flowProps().deleteKeyCode).toBeNull();
    act(() => flowProps().onNodesChange([{ type: "remove", id: imageNode.id }]));
    expect(flowProps().nodes).toHaveLength(3);
    act(() => flowProps().onMoveEnd(undefined, { x: -20, y: 10, zoom: 1.1 }));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(Object.keys(updateLayout.mock.calls[0][1].nodes).sort()).toEqual(["cvn_brief_test", "cvn_image_test", "cvn_review_test"]);
  });

  it("coalesces settled keyboard position changes into one durable layout write", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} presentation="primary" />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const imageNode = flowProps().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_image_test")!;
    act(() => flowProps().onNodesChange([{ type: "position", id: imageNode.id, position: { x: 304, y: 20 }, dragging: false }]));
    act(() => flowProps().onNodesChange([{ type: "position", id: imageNode.id, position: { x: 308, y: 20 }, dragging: false }]));
    await new Promise((resolve) => setTimeout(resolve, 60));
    expect(updateLayout).not.toHaveBeenCalled();
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1), { timeout: 400 });
    expect(updateLayout.mock.calls[0][1].nodes.cvn_image_test).toMatchObject({ x: 308, y: 20 });
  });

  it("persists position only at node drag end and viewport only at move end", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const moved = flowNode("cvn_image_test", 430, 55);
    act(() => flowProps().onNodesChange([{ type: "position", id: moved.id, position: moved.position }]));
    expect(updateLayout).not.toHaveBeenCalled();
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(updateLayout.mock.calls[0][1]).toMatchObject({ revision: 1, nodes: { cvn_image_test: { x: 430, y: 55 } } });
    act(() => flowProps().onMoveEnd(undefined, { x: -120, y: 44, zoom: 1.25 }));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(2));
    expect(updateLayout.mock.calls[1][1]).toMatchObject({ revision: 2, viewport: { x: -120, y: 44, zoom: 1.25 } });
  });

  it("skips an identical acknowledged layout on the second gesture", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const moved = flowNode("cvn_image_test", 430, 55);
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(updateLayout).toHaveBeenCalledTimes(1);
  });

  it("serializes overlapping gestures from the first response revision", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const first = deferred<CanvasLayout>();
    const second = deferred<CanvasLayout>();
    const updateLayout = vi.spyOn(client, "updateLayout")
      .mockReturnValueOnce(first.promise)
      .mockReturnValueOnce(second.promise);
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const firstNode = flowNode("cvn_image_test", 430, 55);
    const secondNode = flowNode("cvn_image_test", 510, 95);
    act(() => flowProps().onNodeDragStop(undefined, firstNode, [firstNode]));
    act(() => flowProps().onNodeDragStop(undefined, secondNode, [secondNode]));
    expect(updateLayout).toHaveBeenCalledTimes(1);
    first.resolve({ ...fixture().layout, revision: 2, nodes: { ...fixture().layout.nodes, cvn_image_test: { x: 430, y: 55 } } });
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(2));
    expect(updateLayout.mock.calls[1][1]).toMatchObject({ revision: 2, nodes: { cvn_image_test: { x: 510, y: 95 } } });
    second.resolve({ ...fixture().layout, revision: 3, nodes: { ...fixture().layout.nodes, cvn_image_test: { x: 510, y: 95 } } });
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(2));
  });

  it("does not reload full Canvas hydration after a successful layout PUT", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const getCanvas = vi.spyOn(client, "getCanvas");
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const moved = flowNode("cvn_image_test", 430, 55);
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
    expect(getCanvas).not.toHaveBeenCalled();
  });

  it("refreshes the latest hydration on a stale layout conflict without replaying local changes", async () => {
    reactFlowHarness.capture = true;
    const initial = fixture();
    const latest: CanvasHydration = { ...fixture(), layout: { ...fixture().layout, revision: 7, nodes: { ...fixture().layout.nodes, cvn_image_test: { x: 900, y: 120 } }, viewport: { x: -240, y: 64, zoom: 1.4 } } };
    const client = createFakeCanvasApiClient(initial);
    const updateLayout = vi.spyOn(client, "updateLayout").mockRejectedValue(new StudioApiError(409, "conflict", "stale layout"));
    const getCanvas = vi.spyOn(client, "getCanvas").mockResolvedValue(latest);
    render(<CanvasWorkspace initialHydration={initial} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const moved = flowNode("cvn_image_test", 430, 55);
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(getCanvas).toHaveBeenCalledWith("cvs_test_canvas"));
    expect(updateLayout).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("status")).toHaveTextContent(/latest layout was loaded/i);
    const refreshedNodes = flowProps().nodes as unknown as CanvasFlowNode[];
    expect(refreshedNodes.find((node) => node.id === "cvn_image_test")?.position).toEqual({ x: 900, y: 120 });
    expect((flowProps().defaultViewport as Viewport)).toEqual({ x: -240, y: 64, zoom: 1.4 });
    expect(flowProps()["data-canvas-layout-epoch"]).toBe(1);
    expect(reactFlowHarness.renders).toBeGreaterThan(1);
  });

  it("keeps a pending gesture after a non-conflict failure and resumes on an identical explicit retry", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout")
      .mockRejectedValueOnce(new Error("temporary network failure"))
      .mockResolvedValue({ ...fixture().layout, revision: 2, nodes: { ...fixture().layout.nodes, cvn_image_test: { x: 720, y: 140 } } });
    render(<CanvasWorkspace initialHydration={fixture()} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const first = flowNode("cvn_image_test", 430, 55);
    const pending = flowNode("cvn_image_test", 510, 95);
    act(() => flowProps().onNodeDragStop(undefined, first, [first]));
    act(() => flowProps().onNodeDragStop(undefined, pending, [pending]));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/save is pending/i));
    expect(updateLayout).toHaveBeenCalledTimes(1);
    // The retained pending snapshot must not spin in an automatic retry loop.
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(updateLayout).toHaveBeenCalledTimes(1);
    act(() => flowProps().onNodeDragStop(undefined, pending, [pending]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(2));
    expect(updateLayout.mock.calls[1][1]).toMatchObject({ revision: 1, nodes: { cvn_image_test: { x: 510, y: 95 } } });
  });

  it("accepts layout writes after React 18 StrictMode setup/cleanup replay", async () => {
    reactFlowHarness.capture = true;
    const client = createFakeCanvasApiClient(fixture());
    const updateLayout = vi.spyOn(client, "updateLayout");
    render(<React.StrictMode><CanvasWorkspace initialHydration={fixture()} apiClient={client} /></React.StrictMode>);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    const moved = flowNode("cvn_image_test", 460, 70);
    act(() => flowProps().onNodeDragStop(undefined, moved, [moved]));
    await waitFor(() => expect(updateLayout).toHaveBeenCalledTimes(1));
  });

  it("ignores a deferred semantic action response after switching Canvas identity", async () => {
    reactFlowHarness.capture = true;
    const first = fixture();
    const second: CanvasHydration = {
      ...fixture(),
      canvas: { ...fixture().canvas, canvasId: "cvs_second_canvas", title: "Second Canvas", currentRevisionId: "cvr_second_1", currentRevisionChecksum: "checksum-second-1" },
      revision: { ...fixture().revision, canvasId: "cvs_second_canvas", revisionId: "cvr_second_1", checksum: "checksum-second-1" },
      layout: { ...fixture().layout, canvasId: "cvs_second_canvas" },
    };
    const client = createFakeCanvasApiClient(first);
    const actionResult = deferred<CanvasActionResult>();
    const createAction = vi.spyOn(client, "createAction").mockReturnValue(actionResult.promise);
    const view = render(<CanvasWorkspace canvasId="cvs_test_canvas" initialHydration={first} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "PV Canvas" })).toBeInTheDocument();
    act(() => flowProps().onConnect({ source: "cvn_brief_test", target: "cvn_image_test", sourceHandle: "output", targetHandle: "input" }));
    expect(createAction).toHaveBeenCalledTimes(1);
    view.rerender(<CanvasWorkspace canvasId="cvs_second_canvas" initialHydration={second} apiClient={client} />);
    expect(await screen.findByRole("heading", { name: "Second Canvas" })).toBeInTheDocument();
    actionResult.resolve({ actionId: "cva_old_action", actionType: "connect", status: "completed", hydration: first });
    await act(async () => { await actionResult.promise; });
    await waitFor(() => expect(screen.getByRole("heading", { name: "Second Canvas" })).toBeInTheDocument());
    expect(screen.queryByRole("heading", { name: "PV Canvas" })).not.toBeInTheDocument();
    view.unmount();
  });

});

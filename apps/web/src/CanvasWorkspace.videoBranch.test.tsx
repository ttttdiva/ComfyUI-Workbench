import React, { type ReactNode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CanvasWorkspace } from "./CanvasWorkspace";
import { StudioApiError } from "./api/client";
import type { CanvasActionResult, CanvasHydration, CanvasNode } from "./api/canvasTypes";
import type { VideoApiClient, VideoCapabilities, VideoProfile } from "./api/videoTypes";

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
      return <div data-testid="video-branch-flow">{props.children as ReactNode}</div>;
    },
  };
});

vi.mock("./canvas/CanvasSelectionToolbar", () => ({
  CanvasSelectionToolbar: ({ onAction }: { onAction?: (action: string) => void }) => <button type="button" onClick={() => onAction?.("create-video")}>Create video</button>,
}));

const checksum = "a".repeat(64);

function fixture(): CanvasHydration {
  const at = "2026-09-06T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_video_branch", title: "Video branches", brief: "", status: "active", createdAt: at, updatedAt: at, currentRevisionId: "cvr_video_branch", currentRevisionChecksum: checksum },
    revision: { revisionId: "cvr_video_branch", canvasId: "cvs_video_branch", revision: 1, parentRevisionId: null, checksum, createdBy: "system", createdAt: at, graph: {
      schemaVersion: 1,
      nodes: [{ nodeId: "cvn_video_source", kind: "image", title: "Adopted image", instruction: "A slow camera move", status: "accepted", staleInputs: [], candidates: [], execution: null, currentOutput: { bindingId: "cvb_video_source", sourceType: "output_version", sourceId: "outv_video_source", sourceChecksum: checksum, previewUrl: "blob:video-source", mimeType: "image/png" }, orderIndex: 0 }],
      edges: [], groups: [],
    } },
    layout: { canvasId: "cvs_video_branch", revision: 1, nodes: { cvn_video_source: { x: 0, y: 0 } }, groups: {}, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: at },
  };
}

function capabilities(): VideoCapabilities {
  return {
    capabilities: [{ key: "vcap_h3_i2va_20260906_01", name: "image_to_video", label: "MiniMax H3 I2VA", enabled: true, verification: "verified", mode: "I2VA", nativeH3: true, supportedBindingRoles: ["first_frame"], capabilities: ["image_to_video"] }],
    workflows: [{ value: "wsl_h3_i2va_20260906", label: "MiniMax H3 I2VA", enabled: true, verification: "verified" }],
    models: [], adapters: [], presets: [], stages: [], refreshedAt: "2026-09-06T00:00:00Z",
  };
}

function profile(): VideoProfile {
  return { value: "vpf_h3_i2va_20260906", label: "MiniMax H3 I2VA (formal local)", purpose: "image_to_video", mode: "I2VA", nativeH3: true, runtimeKind: "local_comfy", verification: "verified", enabled: true, workflowSelectorId: "wsl_h3_i2va_20260906", workflowVersionId: "wfv_FZo_Q14eFtbCXL8K9qwy8aYv", renderProfileId: "rpf_Q-eMGRuoDDhTMGWj7jyglO2_", modelId: "gmd_h3_t2va_20260906", adapterId: "wad_h3_native_20260906", capabilityIds: ["vcap_h3_i2va_20260906_01"], supportedBindingRoles: ["first_frame"], defaults: { frame_count: 121, duration_ms: 5000, fps: 24, width: 1024, height: 1024, codec: "h264", audio: true, poster_enabled: true }, durationMs: 5000, fps: 24, codec: "h264", audio: true, stages: [] };
}

function videoClient(): VideoApiClient {
  return { getCapabilities: vi.fn(async () => capabilities()), listProfiles: vi.fn(async () => [profile()]) } as unknown as VideoApiClient;
}

function legacyVideoRecovery(includeGenerateRequest = true): CanvasHydration {
  const current = fixture();
  const settings = { denoise: 1, frame_count: 39, duration_ms: 1625, fps: 24, width: 768, height: 768, codec: "h264", audio: true, poster_enabled: true };
  const child: CanvasNode = { nodeId: "cvn_video_child", kind: "video", title: "Adopted image · Video branch", instruction: "A slow camera move", status: "draft", staleInputs: [], candidates: [], execution: { kind: "video", workflowSelectorId: "wsl_h3_i2va_20260906" }, currentOutput: null, payload: { branch_operation: "video_i2va", branch_source_node_id: "cvn_video_source" }, orderIndex: 1 };
  current.revision = { ...current.revision, revision: 2, revisionId: "cvr_legacy_video_add", checksum: "b".repeat(64), graph: { ...current.revision.graph, nodes: [...current.revision.graph.nodes, child], edges: [{ edgeId: "cve_legacy_video", sourceNodeId: "cvn_video_source", targetNodeId: child.nodeId, relation: "edit_input" }] } };
  const intentId = "legacy-video-intent01";
  const generateRequest = { action: { actionType: "generate", nodeId: child.nodeId, payload: { request: child.instruction, generation_settings: settings } }, expectedRevisionId: current.revision.revisionId, expectedRevisionChecksum: current.revision.checksum, idempotencyKey: `canvas-video-branch:${intentId}:generate` };
  window.sessionStorage.setItem(`canvas-branch-recovery:v1::cvs_video_branch:video:${intentId}`, JSON.stringify({ version: 1, kind: "video", canvasId: "cvs_video_branch", parentNodeId: "cvn_video_source", operation: "video_i2va", intentId, sourceBindingId: "cvb_video_source", sourceType: "output_version", sourceId: "outv_video_source", sourceChecksum: checksum, instruction: child.instruction, workflowSelectorId: "wsl_h3_i2va_20260906", generationSettings: settings, childNodeId: child.nodeId, fingerprint: JSON.stringify(settings), addRequest: { action: { actionType: "add_node", payload: { node: { kind: "video" } } }, idempotencyKey: `canvas-video-branch:${intentId}:add` }, ...(includeGenerateRequest ? { generateRequest } : {}), createdAt: "2026-10-10T19:00:00Z" }));
  return current;
}

describe("CanvasWorkspace video branches", () => {
  afterEach(() => {
    window.sessionStorage.clear();
    vi.unstubAllGlobals();
  });

  it.each([true, false])("repairs a definitively rejected legacy receipt and replays a lost corrected response with the same child/key (saved request %s)", async (includeGenerateRequest) => {
    const current = legacyVideoRecovery(includeGenerateRequest);
    const base = (await import("./api/canvasClient")).createFakeCanvasApiClient(current);
    let runs = 0;
    let correctedCalls = 0;
    const createAction = vi.spyOn(base, "createAction").mockImplementation(async (_id, input) => {
      expect(input.action.actionType).toBe("generate");
      const settings = input.action.payload?.generation_settings as Record<string, unknown>;
      if (settings.denoise === 1) throw new StudioApiError(422, "canvas_video_legacy_settings_rejected", "rejected before dispatch");
      expect(settings).toEqual({ frame_count: 39, duration_ms: 1625, fps: 24, width: 768, height: 768, codec: "h264", audio: true, poster_enabled: true });
      correctedCalls += 1;
      if (correctedCalls === 1) { runs += 1; throw new Error("corrected response lost after commit"); }
      current.revision = { ...current.revision, graph: { ...current.revision.graph, nodes: current.revision.graph.nodes.map((node) => node.nodeId === "cvn_video_child" ? { ...node, status: "accepted", currentOutput: { bindingId: "cvb_video_done", sourceType: "output_version", sourceId: "outv_video_done", sourceChecksum: "e".repeat(64), previewUrl: "blob:video-done", mimeType: "video/mp4" } } : node) } };
      return { actionId: "cva_legacy_repaired", actionType: "generate", status: "completed", hydration: structuredClone(current) } as CanvasActionResult;
    });
    vi.spyOn(base, "getCanvas").mockImplementation(async () => structuredClone(current));
    render(<CanvasWorkspace canvasId="cvs_video_branch" apiClient={base} presentation="primary" videoApiClient={videoClient()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Resume branch" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Resume branch" })).not.toBeInTheDocument());
    expect(createAction).toHaveBeenCalledTimes(3);
    expect(new Set(createAction.mock.calls.map(([, input]) => input.idempotencyKey))).toEqual(new Set(["canvas-video-branch:legacy-video-intent01:generate"]));
    expect(createAction.mock.calls[1][1]).toEqual(createAction.mock.calls[2][1]);
    expect(runs).toBe(1);
    expect(current.revision.graph.nodes.filter((node) => node.kind === "video")).toHaveLength(1);
    expect(window.sessionStorage.length).toBe(0);
  });

  it.each(["conflict", "lost", "invalid"])("preserves the exact legacy payload when rejection is not confirmed (%s)", async (failure) => {
    const current = legacyVideoRecovery();
    const saved = window.sessionStorage.getItem(window.sessionStorage.key(0)!);
    const base = (await import("./api/canvasClient")).createFakeCanvasApiClient(current);
    const createAction = vi.spyOn(base, "createAction").mockImplementation(async () => { throw failure === "lost" ? new Error("response lost") : new StudioApiError(failure === "conflict" ? 409 : 422, failure === "conflict" ? "conflict" : "invalid_request", "operation outcome is not confirmed"); });
    vi.spyOn(base, "getCanvas").mockImplementation(async () => structuredClone(current));
    render(<CanvasWorkspace canvasId="cvs_video_branch" apiClient={base} presentation="primary" videoApiClient={videoClient()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Resume branch" }));
    await waitFor(() => expect(createAction).toHaveBeenCalledTimes(failure === "lost" ? 2 : 1));
    await waitFor(() => expect(screen.getByRole("button", { name: "Resume branch" })).toBeEnabled());
    expect(createAction.mock.calls.every(([, input]) => (input.action.payload?.generation_settings as Record<string, unknown>).denoise === 1)).toBe(true);
    expect(JSON.parse(window.sessionStorage.getItem(window.sessionStorage.key(0)!)!).generateRequest).toEqual(JSON.parse(saved!).generateRequest);
  });

  it("creates one server-resolved I2VA child and keeps the parent output pinned", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const current = structuredClone(initial);
    const base = (await import("./api/canvasClient")).createFakeCanvasApiClient(initial);
    const createAction = vi.spyOn(base, "createAction").mockImplementation(async (_canvasId, input) => {
      const action = input.action;
      const graph = current.revision.graph;
      if (action.actionType === "add_node") {
        const child: CanvasNode = { nodeId: "cvn_video_child", kind: "video", title: "Adopted image · Video branch", instruction: String(action.payload?.node && typeof action.payload.node === "object" && "instruction" in action.payload.node ? action.payload.node.instruction : ""), status: "draft", staleInputs: [], candidates: [], execution: { kind: "video", workflowSelectorId: "wsl_h3_i2va_20260906" }, currentOutput: null, payload: { branch_operation: "video_i2va" }, orderIndex: 1 };
        current.revision = { ...current.revision, revision: 2, revisionId: "cvr_video_branch_add", checksum: "b".repeat(64), graph: { ...graph, nodes: [...graph.nodes, child], edges: [{ edgeId: "cve_video_branch", sourceNodeId: "cvn_video_source", targetNodeId: child.nodeId, relation: "edit_input" }] } };
      } else if (action.actionType === "generate") {
        current.revision = { ...current.revision, revision: 3, revisionId: "cvr_video_branch_generate", checksum: "c".repeat(64), graph: { ...graph, nodes: graph.nodes.map((node) => node.nodeId === "cvn_video_child" ? { ...node, status: "queued" } : node) } };
      }
      return { actionId: `cva_${action.actionType}`, actionType: action.actionType, status: "queued", hydration: structuredClone(current) } as CanvasActionResult;
    });
    vi.spyOn(base, "getCanvas").mockImplementation(async () => structuredClone(current));
    render(<CanvasWorkspace initialHydration={initial} apiClient={base} presentation="primary" videoApiClient={videoClient()} />);
    expect(await screen.findByRole("heading", { name: "Video branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: Array<{ data: { canvasNode: CanvasNode; onSelect?: (nodeId: string) => void } }> };
    props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_video_source")?.data.onSelect?.("cvn_video_source");
    fireEvent.click(await screen.findByRole("button", { name: "Create video" }));
    // debug
    await waitFor(() => expect(screen.getByRole("dialog", { name: /Create video from Adopted image/ })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate video" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /Create video from Adopted image/ })).not.toBeInTheDocument());
    const add = createAction.mock.calls.find(([, input]) => input.action.actionType === "add_node");
    const generate = createAction.mock.calls.find(([, input]) => input.action.actionType === "generate");
    expect(add?.[1].action.payload).toEqual({ node: { kind: "video", title: "Adopted image · Video branch", instruction: "A slow camera move", execution: { kind: "video", workflow_selector_id: "wsl_h3_i2va_20260906" } }, branch_source: { source_node_id: "cvn_video_source", operation: "video_i2va" } });
    expect(generate?.[1].action.payload).toEqual({ request: "A slow camera move", generation_settings: { frame_count: 121, duration_ms: 5000, fps: 24, width: 1024, height: 1024, codec: "h264", audio: true, poster_enabled: true } });
    expect(current.revision.graph.nodes.find((node) => node.nodeId === "cvn_video_source")?.currentOutput?.sourceId).toBe("outv_video_source");
    expect(current.revision.graph.edges).toHaveLength(1);
  });

  it("resumes a lost add receipt after reload without creating a second sibling", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const initial = fixture();
    const current = structuredClone(initial);
    const base = (await import("./api/canvasClient")).createFakeCanvasApiClient(initial);
    let lostAddResponses = 2;
    let generateConfirmed = false;
    const createAction = vi.spyOn(base, "createAction").mockImplementation(async (_canvasId, input) => {
      const action = input.action;
      const graph = current.revision.graph;
      if (action.actionType === "add_node" && !graph.nodes.some((node) => node.nodeId === "cvn_video_child")) {
        const child: CanvasNode = { nodeId: "cvn_video_child", kind: "video", title: "Adopted image · Video branch", instruction: "A slow camera move", status: "draft", staleInputs: [], candidates: [], execution: { kind: "video", workflowSelectorId: "wsl_h3_i2va_20260906" }, currentOutput: null, payload: { branch_operation: "video_i2va", branch_source_node_id: "cvn_video_source" }, orderIndex: 1 };
        current.revision = { ...current.revision, revision: 2, revisionId: "cvr_video_recovery_add", checksum: "b".repeat(64), graph: { ...graph, nodes: [...graph.nodes, child], edges: [{ edgeId: "cve_video_recovery", sourceNodeId: "cvn_video_source", targetNodeId: child.nodeId, relation: "edit_input" }] } };
      }
      if (action.actionType === "add_node" && lostAddResponses > 0) {
        lostAddResponses -= 1;
        throw new Error("response lost after add commit");
      }
      if (action.actionType === "generate") {
        generateConfirmed = true;
        current.revision = { ...current.revision, revision: 3, revisionId: "cvr_video_recovery_generate", checksum: "c".repeat(64), graph: { ...graph, nodes: graph.nodes.map((node) => node.nodeId === "cvn_video_child" ? { ...node, status: "queued" } : node) } };
      }
      return { actionId: `cva_${action.actionType}`, actionType: action.actionType, status: "queued", hydration: structuredClone(current) } as CanvasActionResult;
    });
    vi.spyOn(base, "getCanvas").mockImplementation(async () => {
      if (generateConfirmed) current.revision = { ...current.revision, revision: 4, revisionId: "cvr_video_recovery_done", checksum: "d".repeat(64), graph: { ...current.revision.graph, nodes: current.revision.graph.nodes.map((node) => node.nodeId === "cvn_video_child" ? { ...node, status: "accepted", currentOutput: { bindingId: "cvb_video_done", sourceType: "output_version", sourceId: "outv_video_done", sourceChecksum: "e".repeat(64), assetId: "ast_video_done", outputVersionId: "outv_video_done", previewUrl: "/api/v1/assets/ast_video_done/content", mimeType: "video/mp4" } } : node) } };
      return structuredClone(current);
    });

    const first = render(<CanvasWorkspace initialHydration={initial} apiClient={base} presentation="primary" videoApiClient={videoClient()} />);
    expect(await screen.findByRole("heading", { name: "Video branches" })).toBeInTheDocument();
    const props = () => flowHarness.props as unknown as { nodes: Array<{ data: { canvasNode: CanvasNode; onSelect?: (nodeId: string) => void } }> };
    props().nodes.find((node) => node.data.canvasNode.nodeId === "cvn_video_source")?.data.onSelect?.("cvn_video_source");
    fireEvent.click(await screen.findByRole("button", { name: "Create video" }));
    await waitFor(() => expect(screen.getByRole("dialog", { name: /Create video from Adopted image/ })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Generate video" }));
    await waitFor(() => expect(createAction).toHaveBeenCalled());
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent(/response lost/i));
    expect(window.sessionStorage.length).toBe(1);
    first.unmount();

    render(<CanvasWorkspace canvasId="cvs_video_branch" apiClient={base} presentation="primary" videoApiClient={videoClient()} />);
    fireEvent.click(await screen.findByRole("button", { name: "Resume branch" }));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Resume branch" })).not.toBeInTheDocument());
    await waitFor(() => expect(current.revision.graph.nodes.find((node) => node.nodeId === "cvn_video_child")?.status).toBe("accepted"));
    const addCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "add_node");
    const generateCalls = createAction.mock.calls.filter(([, input]) => input.action.actionType === "generate");
    expect(addCalls).toHaveLength(3);
    expect(new Set(addCalls.map(([, input]) => input.idempotencyKey)).size).toBe(1);
    expect(generateCalls).toHaveLength(1);
    expect(current.revision.graph.nodes.filter((node) => node.kind === "video")).toHaveLength(1);
    expect(window.sessionStorage.length).toBe(0);
  });
});

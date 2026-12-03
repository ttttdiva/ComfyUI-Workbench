import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createFakeCanvasApiClient } from "../api/canvasClient";
import type { CanvasAgentJob, CanvasAgentPlan, CanvasApiClient, CanvasHydration } from "../api/canvasTypes";
import type { LLMApiClient } from "../api/llmTypes";
import { CanvasAgentPanel } from "./CanvasAgentPanel";

function fixture(): CanvasHydration {
  const createdAt = "2026-08-31T00:00:00Z";
  return {
    canvas: { canvasId: "cvs_agent_panel", title: "Agent Canvas", brief: "", status: "active", createdAt, updatedAt: createdAt, currentRevisionId: "cvr_agent_panel_1", currentRevisionChecksum: "a".repeat(64) },
    revision: {
      revisionId: "cvr_agent_panel_1", canvasId: "cvs_agent_panel", revision: 1, parentRevisionId: null, checksum: "a".repeat(64), createdBy: "system", createdAt,
      graph: {
        schemaVersion: 1,
        nodes: [
          { nodeId: "cvn_agent_brief", kind: "brief", title: "Brief", instruction: "Plan", status: "ready", staleInputs: [], candidates: [], currentOutput: null, execution: null },
          { nodeId: "cvn_agent_image", kind: "image", title: "Hero image", instruction: "Generate the hero image", status: "draft", staleInputs: [], candidates: [], currentOutput: null, execution: { kind: "image", summary: "Image generation" } },
        ],
        edges: [], groups: [],
      },
    },
    layout: { canvasId: "cvs_agent_panel", revision: 1, nodes: { cvn_agent_brief: { x: 0, y: 0 }, cvn_agent_image: { x: 240, y: 0 } }, viewport: { x: 0, y: 0, zoom: 1 }, updatedAt: createdAt },
  };
}

describe("CanvasAgentPanel", () => {
  it("submits a material instruction without selecting a Canvas node", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const create = vi.spyOn(client, "createAgentJob");
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} />);
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Add a synthetic background" } });
    const submit = screen.getByRole("button", { name: "Plan with Agent" });
    expect(submit).toBeEnabled();
    fireEvent.click(submit);
    await waitFor(() => expect(create).toHaveBeenCalledWith(hydration.canvas.canvasId, expect.objectContaining({ prompt: "Add a synthetic background", selectedNodeIds: [] })));
    await screen.findByTestId("canvas-agent-plan");
    expect(screen.getByRole("heading", { name: /Agent plan for: Add a synthetic background/ })).toBeInTheDocument();
    expect(screen.getByLabelText("Assistant review metadata")).toHaveTextContent("Statusjob succeeded");
    expect(screen.getByLabelText("Assistant review metadata")).not.toHaveTextContent("Awaiting review");
    expect(screen.queryByRole("button", { name: "Apply plan" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Discard" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Generate" })).not.toBeInTheDocument();
  });
  it("shows only validated material receipt references in an empty plan", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const create = client.createAgentJob!;
    client.createAgentJob = async (...args) => {
      const job = await create(...args);
      return { ...job, plan: { ...job.plan!, summary: "Other ast_12345678\nSynthetic background: vpc_12345678 / vpcr_12345678\nInvalid: vpc_12345678 / ast_12345678" } };
    };
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} />);
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Add a synthetic background" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    const heading = await screen.findByRole("heading", { name: /Synthetic background/ });
    expect(heading).toHaveTextContent("Synthetic background: vpc_12345678 / vpcr_12345678");
    expect(heading).not.toHaveTextContent("ast_12345678");
    expect(heading).toHaveTextContent("Invalid: [internal reference omitted] / [internal reference omitted]");
  });
  it.each(["running", "failed", "cancelled"] as const)("shows the actual %s status for an actionless job", async (status) => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const createdAt = "2026-08-31T00:00:00Z";
    const plan: CanvasAgentPlan = { planId: "cap_empty", canvasId: hydration.canvas.canvasId, baseRevisionId: hydration.revision.revisionId, baseRevisionChecksum: hydration.revision.checksum, summary: "Synthetic response", actions: [], status: "ready", createdAt };
    const job: CanvasAgentJob = { jobId: "cag_empty", canvasId: hydration.canvas.canvasId, prompt: "Synthetic request", status, plan, proposalStatus: "proposed", createdAt };
    client.createAgentJob = vi.fn().mockResolvedValue(job);
    client.getAgentJob = vi.fn().mockImplementation(() => new Promise(() => {}));
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} apiClient={client} />);
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Synthetic request" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    const metadata = await screen.findByLabelText("Assistant review metadata");
    expect(metadata).toHaveTextContent(`job ${status}`);
    expect(metadata).not.toHaveTextContent("succeeded");
    expect(metadata).not.toHaveTextContent("Awaiting review");
  });

  it.each(["stop", "selection", "instruction"])("consumes remote approval across %s and requires a new turn approval", async (change) => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const waiting: CanvasAgentJob = { jobId: "cag_remote_wait", canvasId: hydration.canvas.canvasId, prompt: "First instruction", status: "queued", createdAt: "2026-10-10T00:00:00Z" };
    client.createAgentJob = vi.fn().mockResolvedValue(waiting);
    client.getAgentJob = vi.fn().mockResolvedValue(waiting);
    client.cancelAgentJob = vi.fn().mockResolvedValue({ ...waiting, status: "cancelled" });
    const capabilityClient = { getAssistantCapabilities: vi.fn().mockResolvedValue([{ key: "remote:model", label: "Synthetic API model", enabled: true, verification: "configured", available: true, default: true, providerId: "remote", modelId: "model", providerKind: "remote_api", requiresExternalEgress: true }]) } as unknown as LLMApiClient;
    const props = { canvasId: hydration.canvas.canvasId, revisionId: hydration.revision.revisionId, revisionChecksum: hydration.revision.checksum, apiClient: client, capabilityClient };
    const { rerender } = render(<CanvasAgentPanel {...props} selectedNodeIds={["cvn_agent_image"]} />);
    await screen.findByRole("option", { name: "Synthetic API model" });
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "First instruction" } });
    fireEvent.click(screen.getByLabelText(/Allow this request to use the selected API model/));
    if (change === "instruction") {
      fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Different instruction" } });
    } else {
      fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
      await waitFor(() => expect(client.createAgentJob).toHaveBeenCalledTimes(1));
      expect(screen.getByLabelText(/Allow this request to use the selected API model/)).not.toBeChecked();
      if (change === "stop") {
        fireEvent.click(screen.getByRole("button", { name: /^Stop$/ }));
        await screen.findByText("Request stopped.");
      } else rerender(<CanvasAgentPanel {...props} selectedNodeIds={["cvn_agent_brief"]} />);
      fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Different instruction" } });
    }
    expect(screen.getByLabelText(/Allow this request to use the selected API model/)).not.toBeChecked();
    expect(screen.getByRole("button", { name: "Plan with Agent" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    expect(client.createAgentJob).toHaveBeenCalledTimes(change === "instruction" ? 0 : 1);
  });

  it("recovers from saved-job polling failure and resumes tracking after Reconnect", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const saved: CanvasAgentJob = { jobId: "cag_saved_running", canvasId: hydration.canvas.canvasId, prompt: "Saved instruction", status: "running", createdAt: "2026-10-10T00:00:00Z" };
    client.getConversation = vi.fn().mockResolvedValue({ version: 1, id: "canvas", context: [], messages: [{ id: "saved", role: "assistant", text: "Saved instruction", createdAt: saved.createdAt, run: { id: saved.jobId, status: "running" } }] });
    client.getAgentJob = vi.fn().mockResolvedValueOnce(saved).mockRejectedValueOnce(new Error("poll offline")).mockResolvedValueOnce(saved).mockResolvedValue({ ...saved, status: "failed" });
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} apiClient={client} selectedNodeIds={["cvn_agent_image"]} />);
    await screen.findByText(/tracking was interrupted/i);
    const reconnect = screen.getByRole("button", { name: "Reconnect" });
    expect(reconnect).toBeEnabled();
    fireEvent.click(reconnect);
    await screen.findByText(/saved request could not complete/i);
    expect(client.getAgentJob).toHaveBeenCalledTimes(4);
    expect(reconnect).toBeEnabled();
    expect(screen.queryByRole("button", { name: /^Stop$/ })).not.toBeInTheDocument();
  });

  it("releases Reconnect after a history request fails", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    client.getConversation = vi.fn().mockRejectedValue(new Error("offline"));
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} apiClient={client} />);
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Reconnect" }));
    await screen.findByText(/tracking was interrupted/i);
    expect(screen.getByRole("button", { name: "Reconnect" })).toBeEnabled();
  });
  it("requires fresh API approval for each turn and sends the server-owned model and budget", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const create = vi.spyOn(client, "createAgentJob");
    const refresh = vi.fn();
    window.addEventListener("studio:components-changed", refresh);
    const capabilityClient = { getAssistantCapabilities: vi.fn().mockResolvedValue([{ key: "remote:model", label: "Synthetic API model", enabled: true, verification: "configured", available: true, default: true, providerId: "remote", modelId: "model", providerKind: "remote_api", requiresExternalEgress: true, supportsCostBudget: true, defaultMaxCostMicros: 10000 }]) } as unknown as LLMApiClient;
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} capabilityClient={capabilityClient} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);
    await screen.findByRole("option", { name: "Synthetic API model" });
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Keep the lighting" } });
    expect(screen.getByRole("button", { name: "Plan with Agent" })).toBeDisabled();
    fireEvent.click(screen.getByLabelText(/Allow this request to use the selected API model/));
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    expect(refresh).toHaveBeenCalledTimes(1);
    window.removeEventListener("studio:components-changed", refresh);
    expect(create).toHaveBeenCalledWith(hydration.canvas.canvasId, expect.objectContaining({ providerId: "remote", modelId: "model", externalEgressApproved: true, maxCostMicros: 10000 }));
    await waitFor(() => expect(screen.getByLabelText(/Allow this request to use the selected API model/)).not.toBeChecked());
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Soften the expression" } });
    expect(screen.getByRole("button", { name: "Plan with Agent" })).toBeDisabled();
  });
  it("stops the host job and retains the durable history across selection switches", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const waiting: CanvasAgentJob = { jobId: "cag_stop_host", canvasId: hydration.canvas.canvasId, prompt: "Keep the lighting", status: "queued", createdAt: "2026-10-10T00:00:00Z" };
    client.createAgentJob = vi.fn().mockResolvedValue(waiting);
    client.getAgentJob = vi.fn().mockResolvedValue(waiting);
    client.cancelAgentJob = vi.fn().mockResolvedValue({ ...waiting, status: "cancelled" });
    client.getConversation = vi.fn().mockResolvedValue({ version: 1, id: "canvas", sessionId: "session", context: [], messages: [{ id: "user", role: "user", text: "Previous lighting instruction", createdAt: waiting.createdAt }] });
    const props = { canvasId: hydration.canvas.canvasId, revisionId: hydration.revision.revisionId, revisionChecksum: hydration.revision.checksum, apiClient: client };
    const { rerender } = render(<CanvasAgentPanel {...props} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);
    await screen.findByText("Previous lighting instruction");
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Keep the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await waitFor(() => expect(client.createAgentJob).toHaveBeenCalledTimes(1));
    fireEvent.click(screen.getByRole("button", { name: /^Stop$/ }));
    await waitFor(() => expect(client.cancelAgentJob).toHaveBeenCalledWith(hydration.canvas.canvasId, waiting.jobId));
    await screen.findByText("Request stopped.");
    rerender(<CanvasAgentPanel {...props} selectedNodeIds={["cvn_agent_brief"]} selectedNodes={[hydration.revision.graph.nodes[0]]} />);
    expect(screen.getByRole("log")).toHaveTextContent("Previous lighting instruction");
    expect(screen.getByTestId("canvas-agent-context")).toHaveTextContent("Brief");
  });

  it("retries a failed host request and injects the instruction into the selected editing tool", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const onOpenEdit = vi.fn();
    hydration.revision.graph.nodes[1].currentOutput = { bindingId: "csb_synthetic_fixture", sourceType: "asset", sourceId: "ast_synthetic_fixture", sourceChecksum: "b".repeat(64) };
    client.createAgentJob = vi.fn().mockRejectedValue(new Error("unavailable"));
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} onOpenEdit={onOpenEdit} />);
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Change the expression" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Retry instruction" }));
    await waitFor(() => expect(client.createAgentJob).toHaveBeenCalledTimes(2));
    await screen.findByRole("alert");
    const calls = vi.mocked(client.createAgentJob!).mock.calls;
    expect(calls[0][1].idempotencyKey).toBe(calls[1][1].idempotencyKey);
    fireEvent.click(screen.getByRole("button", { name: "Edit a region" }));
    expect(onOpenEdit).toHaveBeenCalledWith("inpaint", "Change the expression");
  });

  it("sends selected semantic node IDs and targets the fake plan at that selection", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const createJob = vi.spyOn(client, "createAgentJob");
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    await waitFor(() => expect(createJob).toHaveBeenCalledWith(hydration.canvas.canvasId, expect.objectContaining({ selectedNodeIds: ["cvn_agent_image"] })));
    expect(screen.getByTestId("canvas-agent-context")).toHaveTextContent("Hero image");
    expect(screen.getByTestId("canvas-agent-plan")).toHaveTextContent("Update Node");
    expect(screen.getByLabelText("Assistant review metadata")).toHaveTextContent("Awaiting review · job succeeded");
    expect(screen.getByRole("button", { name: "Apply plan" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Discard" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
  });

  it("keeps durable assistant lineage IDs out of the production DOM", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");

    const panelText = screen.getByTestId("canvas-agent-panel").textContent ?? "";
    expect(panelText).not.toMatch(/(?:aps|ses|atu|prv)_fake_/);
    expect(screen.queryByText("Turn")).not.toBeInTheDocument();
    expect(screen.getByText("Recorded")).toBeInTheDocument();
    expect(screen.getAllByText("Pinned")).toHaveLength(2);
  });

  it("scrubs provider summaries and semantic instructions before rendering", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const plan: CanvasAgentPlan = {
      planId: "cap_canvas_agent_provider_scrub_12345678",
      canvasId: hydration.canvas.canvasId,
      baseRevisionId: hydration.revision.revisionId,
      baseRevisionChecksum: hydration.revision.checksum,
      summary: "Use llp_provider_12345678 with lmd_model_12345678 (gen_generation_12345678, arv_aaaaaaaaaaaaaaaa)",
      actions: [{
        actionType: "update_node",
        nodeId: "cvn_agent_image",
        payload: { changes: { instruction: "Apply siv_system_12345678, fsv_fewshot_12345678, and ofv_output_12345678" } },
      }],
      status: "ready",
      createdAt: "2026-08-31T00:00:00Z",
    };
    client.createAgentJob = vi.fn<NonNullable<CanvasApiClient["createAgentJob"]>>().mockResolvedValue({
      jobId: "cag_canvas_agent_provider_scrub_12345678",
      canvasId: hydration.canvas.canvasId,
      prompt: "Warm the lighting",
      status: "succeeded",
      planId: plan.planId,
      plan,
      proposalId: "aps_canvas_agent_provider_scrub_12345678",
      proposalStatus: "proposed",
      sessionId: "ses_canvas_agent_provider_scrub_12345678",
      turnId: "atu_canvas_agent_provider_scrub_12345678",
      promptRevisionId: "prv_canvas_agent_provider_scrub_12345678",
      createdAt: plan.createdAt,
    });
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");

    const panelText = screen.getByTestId("canvas-agent-panel").textContent ?? "";
    expect(panelText).not.toMatch(/(?:llp|lmd|gen|siv|fsv|ofv|arv)_[A-Za-z0-9_-]+/);
    expect(panelText).toContain("[internal reference omitted]");
  });

  it("does not render transport-only fields from a legacy plan diff", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    client.createAgentJob = vi.fn<NonNullable<CanvasApiClient["createAgentJob"]>>().mockResolvedValue({
      jobId: "cag_canvas_agent_hidden_fields_12345678",
      canvasId: hydration.canvas.canvasId,
      prompt: "Warm the lighting",
      status: "succeeded",
      planId: "cap_canvas_agent_hidden_fields_12345678",
      plan: {
        planId: "cap_canvas_agent_hidden_fields_12345678",
        canvasId: hydration.canvas.canvasId,
        baseRevisionId: hydration.revision.revisionId,
        baseRevisionChecksum: hydration.revision.checksum,
        summary: "Semantic change",
        actions: [{
          actionType: "update_node",
          nodeId: "cvn_agent_image",
          payload: { changes: { modelId: "lmd_hidden_12345678", checksum: "a".repeat(64), instruction: "Warm the lighting" } },
        }],
        status: "ready",
        createdAt: "2026-08-31T00:00:00Z",
      },
      proposalStatus: "proposed",
      createdAt: "2026-08-31T00:00:00Z",
    });
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);
    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    const text = screen.getByTestId("canvas-agent-plan").textContent ?? "";
    expect(text).not.toContain("modelId");
    expect(text).not.toContain("checksum");
    expect(text).toContain("instruction");
  });

  it("requires an explicit Generate after Apply and never generates automatically", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const onGenerate = vi.fn();
    const onHydrated = vi.fn();
    const { rerender } = render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} onHydrated={onHydrated} onGenerate={onGenerate} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    fireEvent.click(screen.getByRole("button", { name: "Apply plan" }));
    await waitFor(() => expect(screen.getByText(/generation still requires your confirmation/i)).toBeInTheDocument());
    expect(onGenerate).not.toHaveBeenCalled();
    expect(onHydrated).toHaveBeenCalledTimes(1);
    const refreshed = await client.getCanvas(hydration.canvas.canvasId);
    rerender(<CanvasAgentPanel canvasId={refreshed.canvas.canvasId} revisionId={refreshed.revision.revisionId} revisionChecksum={refreshed.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[refreshed.revision.graph.nodes[1]]} onHydrated={onHydrated} onGenerate={onGenerate} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(onGenerate).toHaveBeenCalledWith(["cvn_agent_image"]));
  });

  it("blocks duplicate Generate and refuses a plan after an unrelated revision", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const completions: Array<() => void> = [];
    const onGenerate = vi.fn(() => new Promise<void>((resolve) => { completions.push(resolve); }));
    const { rerender } = render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} onHydrated={vi.fn()} onGenerate={onGenerate} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    fireEvent.click(screen.getByRole("button", { name: "Apply plan" }));
    await screen.findByText(/generation still requires your confirmation/i);
    const refreshed = await client.getCanvas(hydration.canvas.canvasId);
    rerender(<CanvasAgentPanel canvasId={refreshed.canvas.canvasId} revisionId={refreshed.revision.revisionId} revisionChecksum={refreshed.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[refreshed.revision.graph.nodes[1]]} onHydrated={vi.fn()} onGenerate={onGenerate} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());

    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(onGenerate).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Generation requested" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Generation requested" }));
    expect(onGenerate).toHaveBeenCalledTimes(1);

    await act(async () => { completions.shift()?.(); });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generation requested" })).toBeDisabled());

    rerender(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId="cvr_agent_panel_2" revisionChecksum={"b".repeat(64)} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} onHydrated={vi.fn()} onGenerate={onGenerate} />);
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    expect(onGenerate).toHaveBeenCalledTimes(1);
  });

  it("keeps Generate disabled when Apply cannot refresh the durable Canvas", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const onHydrated = vi.fn(async () => { throw new Error("refresh failed"); });
    const onGenerate = vi.fn();
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} onHydrated={onHydrated} onGenerate={onGenerate} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    fireEvent.click(screen.getByRole("button", { name: "Apply plan" }));
    await waitFor(() => expect(screen.getByText(/could not refresh/i)).toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
    expect(onGenerate).not.toHaveBeenCalled();
  });

  it("maps Discard to the proposal boundary without mutating the Canvas", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const apply = vi.spyOn(client, "applyAgentPlan");
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Discard this idea" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByTestId("canvas-agent-plan");
    fireEvent.click(screen.getByRole("button", { name: "Discard" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/plan discarded/i));
    expect(apply).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Apply plan" })).toBeDisabled();
  });

  it("polls queued, running, and recovering jobs before showing a succeeded plan", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    const plan: CanvasAgentPlan = {
      planId: "cap_canvas_agent_poll_plan",
      canvasId: hydration.canvas.canvasId,
      baseRevisionId: hydration.revision.revisionId,
      baseRevisionChecksum: hydration.revision.checksum,
      summary: "Polled agent plan",
      actions: [{ actionType: "update_node", nodeId: "cvn_agent_image", payload: { instruction: "Warm the lighting" } }],
      status: "ready",
      createdAt: "2026-08-31T00:00:00Z",
    };
    let pollCount = 0;
    const create = vi.fn<NonNullable<CanvasApiClient["createAgentJob"]>>().mockResolvedValue({
      jobId: "cag_canvas_agent_poll",
      canvasId: hydration.canvas.canvasId,
      prompt: "Warm the lighting",
      status: "queued",
      planId: plan.planId,
      proposalStatus: "proposed",
      createdAt: plan.createdAt,
    });
    const get = vi.fn<NonNullable<CanvasApiClient["getAgentJob"]>>().mockImplementation(async () => {
      pollCount += 1;
      const status: CanvasAgentJob["status"] = pollCount === 1 ? "running" : pollCount === 2 ? "recovering" : "succeeded";
      return { jobId: "cag_canvas_agent_poll", canvasId: hydration.canvas.canvasId, prompt: "Warm the lighting", status, plan: status === "succeeded" ? plan : null, planId: plan.planId, proposalStatus: "proposed", createdAt: plan.createdAt };
    });
    client.createAgentJob = create;
    client.getAgentJob = get;
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await waitFor(() => expect(get).toHaveBeenCalledTimes(1), { timeout: 1000 });
    await waitFor(() => expect(get).toHaveBeenCalledTimes(3), { timeout: 3000 });
    await screen.findByTestId("canvas-agent-plan");
    expect(create).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("canvas-agent-plan")).toHaveTextContent("Polled agent plan");
    expect(screen.getByRole("button", { name: "Apply plan" })).toBeEnabled();
  });

  it.each(["failed", "cancelled", "stale"] as const)("fails closed for a terminal %s job", async (status) => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    client.createAgentJob = vi.fn<NonNullable<CanvasApiClient["createAgentJob"]>>().mockResolvedValue({ jobId: `cag_canvas_agent_${status}`, canvasId: hydration.canvas.canvasId, prompt: "No plan", status, message: `job ${status}`, createdAt: "2026-08-31T00:00:00Z" });
    render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "No plan" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    await screen.findByRole("alert");
    expect(screen.queryByTestId("canvas-agent-plan")).not.toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent(status === "cancelled" ? /cancelled/i : status === "stale" ? /stale/i : /job failed/i);
  });

  it("ignores a late plan response after the selected Canvas context changes", async () => {
    const hydration = fixture();
    const client = createFakeCanvasApiClient(hydration);
    let resolveCreate!: (job: CanvasAgentJob) => void;
    client.createAgentJob = vi.fn<NonNullable<CanvasApiClient["createAgentJob"]>>().mockImplementation(() => new Promise((resolve) => { resolveCreate = resolve; }));
    const { rerender } = render(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_image"]} selectedNodes={[hydration.revision.graph.nodes[1]]} />);

    fireEvent.change(screen.getByLabelText("Instruction"), { target: { value: "Warm the lighting" } });
    fireEvent.click(screen.getByRole("button", { name: "Plan with Agent" }));
    rerender(<CanvasAgentPanel canvasId={hydration.canvas.canvasId} revisionId={hydration.revision.revisionId} revisionChecksum={hydration.revision.checksum} apiClient={client} selectedNodeIds={["cvn_agent_brief"]} selectedNodes={[hydration.revision.graph.nodes[0]]} />);
    await act(async () => resolveCreate({ jobId: "cag_canvas_agent_late", canvasId: hydration.canvas.canvasId, prompt: "Warm the lighting", status: "succeeded", planId: "cap_canvas_agent_late", plan: { planId: "cap_canvas_agent_late", canvasId: hydration.canvas.canvasId, baseRevisionId: hydration.revision.revisionId, baseRevisionChecksum: hydration.revision.checksum, summary: "Late plan", actions: [], status: "ready", createdAt: "2026-08-31T00:00:00Z" }, proposalStatus: "proposed", createdAt: "2026-08-31T00:00:00Z" }));
    expect(screen.queryByTestId("canvas-agent-plan")).not.toBeInTheDocument();
    expect(screen.getByTestId("canvas-agent-context")).toHaveTextContent("Brief");
  });
});

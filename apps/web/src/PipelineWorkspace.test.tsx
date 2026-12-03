import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PipelineWorkspace } from "./PipelineWorkspace";
import { createFakePipelineApiClient } from "./api/pipelineClient";
import type { PipelineRun } from "./api/pipelineTypes";
import { simulationPipelineIdentities, simulationPipelinePatterns, simulationPipelineStageContracts } from "./test/createSimulationAppProps";

const simulationPatterns = simulationPipelinePatterns;
const simulationIdentities = simulationPipelineIdentities;

describe("PipelineWorkspace", () => {
  it("sends REUSE-01 source intent without trusting a browser checksum", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const createPlan = vi.spyOn(api, "createPlan");
    render(
      <PipelineWorkspace
        patterns={simulationPatterns}
        identities={simulationIdentities}
        compositionSources={[
          {
            id: "ast_composition01",
            label: "Approved composition",
            sourceType: "asset",
            detail: "Scoped Asset",
          },
        ]}
        stageContracts={simulationPipelineStageContracts}
        apiClient={api}
      />,
    );

    await user.selectOptions(screen.getByLabelText("Composition source"), "asset:ast_composition01");
    await user.selectOptions(screen.getByLabelText("Composition mode"), "keep");
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));

    expect(createPlan).toHaveBeenCalledTimes(1);
    expect(createPlan.mock.calls[0][0].compositionSource).toEqual({
      sourceType: "asset",
      sourceId: "ast_composition01",
      weight: 1,
      mode: "keep",
    });
    expect(createPlan.mock.calls[0][0].compositionSource).not.toHaveProperty("checksum");

    const visible = screen.getByTestId("pipeline-workspace").textContent ?? "";
    expect(visible).not.toContain("ast_composition01");
    expect(visible).not.toMatch(/raw[_ -]?graph/i);
    expect(visible).not.toMatch(/[A-Za-z]:\\/);
  });

  it("sends REUSE-02 style intent without checksum/version and renders the resolved server binding", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const createPlan = vi.spyOn(api, "createPlan");
    render(
      <PipelineWorkspace
        patterns={simulationPatterns}
        identities={simulationIdentities}
        compositionSources={[
          { id: "ast_style_reference", label: "Editorial style", sourceType: "asset", detail: "Scoped image Asset" },
          { id: "outv_style_reference", label: "Reviewed style output", sourceType: "output_version", detail: "Immutable OutputVersion" },
          { id: "ptv_style_reference", label: "Pattern style", sourceType: "pattern_version", detail: "Published Pattern Version" },
        ]}
        stageContracts={simulationPipelineStageContracts}
        apiClient={api}
      />,
    );

    await user.selectOptions(screen.getByLabelText("Style source"), "asset:ast_style_reference");
    await user.selectOptions(screen.getByLabelText("Style mode"), "keep");
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));

    expect(createPlan).toHaveBeenCalledTimes(1);
    expect(createPlan.mock.calls[0][0].styleSource).toEqual({
      sourceType: "asset",
      sourceId: "ast_style_reference",
      weight: 1,
      mode: "keep",
    });
    expect(createPlan.mock.calls[0][0].styleSource).not.toHaveProperty("checksum");
    expect(createPlan.mock.calls[0][0].styleSource).not.toHaveProperty("version");

    const binding = await screen.findByTestId("pipeline-style-binding");
    expect(binding).toHaveTextContent(/Pinned style checksum|固定スタイルチェックサム/i);
    expect(binding.querySelector("[data-style-source-id]")).toHaveAttribute("data-style-source-id", "ast_style_reference");
    expect(binding.querySelector("[data-style-source-checksum]")?.textContent).toHaveLength(64);
  });

  it("sends REUSE-03 Identity Version intent without checksum or binding authority", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const createRun = vi.spyOn(api, "createRun");
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} />);

    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));

    expect(createRun).toHaveBeenCalledTimes(1);
    expect(createRun.mock.calls[0][0].identitySource).toEqual({
      sourceType: "identity_version",
      sourceId: simulationIdentities[0].id,
      mode: "change",
    });
    expect(createRun.mock.calls[0][0].identitySource).not.toHaveProperty("checksum");
    expect(createRun.mock.calls[0][0].identitySource).not.toHaveProperty("workspaceId");
    const binding = await screen.findByTestId("pipeline-identity-binding");
    expect(binding).toHaveAttribute("data-testid", "pipeline-identity-binding");
    expect(binding.querySelector("[data-identity-version-id]")).toHaveAttribute("data-identity-version-id", simulationIdentities[0].id);
    expect(binding.querySelector("[data-identity-version-checksum]")?.textContent).toHaveLength(64);
    expect(binding.querySelector("[data-identity-ready]")).toHaveAttribute("data-identity-ready", "true");
  });

  it("keeps root Identity mode on Change and fixes the parent selector for Keep", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const rerunFromStage = vi.spyOn(api, "rerunFromStage");
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} />);

    const mode = screen.getByLabelText("Pipeline identity mode");
    expect(mode).toHaveValue("change");
    expect(within(mode).getByRole("option", { name: /Keep parent|親Identity/i })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    await user.selectOptions(mode, "keep");
    expect(screen.getByLabelText("Pipeline character identity")).toBeDisabled();
    await user.click(within(screen.getByTestId("pipeline-stage-2")).getByRole("button", { name: "Rerun from here" }));
    await user.click(screen.getByRole("button", { name: "Confirm rerun" }));
    await waitFor(() => expect(rerunFromStage).toHaveBeenCalledTimes(1));
    expect(rerunFromStage.mock.calls[0][0].identitySource?.mode).toBe("keep");
    expect(rerunFromStage.mock.calls[0][0].identitySource?.sourceId).toBe(simulationIdentities[0].id);
  });

  it("renders dense tabs, three stages, and a manual no-LLM run", async () => {
    const user = userEvent.setup();
    const onRunChange = vi.fn();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={createFakePipelineApiClient()} onRunChange={onRunChange} />);
    expect(screen.getByRole("tab", { name: "Pipeline" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByTestId("pipeline-inspector")).toBeInTheDocument();
    await user.click(screen.getByLabelText("Manual operation (no LLM)"));
    await user.click(screen.getByRole("button", { name: "Run manually" }));
    await waitFor(() => expect(screen.getByTestId("pipeline-stage-1")).toBeInTheDocument());
    expect(screen.getByTestId("pipeline-stage-2")).toHaveTextContent(/Character Identity置換/);
    expect(screen.getByTestId("pipeline-stage-3")).toHaveTextContent("final");
    expect(onRunChange).toHaveBeenCalled();
    expect(onRunChange).toHaveBeenLastCalledWith(expect.objectContaining({ status: "succeeded" }), { origin: "user-start" });
    expect(screen.getByRole("status")).toHaveTextContent(/LLMは使用していません/i);
  });

  it("reports restore, user-start, and update origins for run changes", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    await api.createRun({ pipelineId: "pip_origin_fixture", identityRef: { refType: "identity", refId: "idv_origin_fixture", checksum: "o".repeat(64) }, idempotencyKey: "pipeline-origin-restore-0001", seed: 3 });
    const onRunChange = vi.fn();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} onRunChange={onRunChange} />);
    await waitFor(() => expect(onRunChange).toHaveBeenCalledWith(expect.objectContaining({ pipelineRunId: expect.any(String) }), { origin: "restore" }));
    await user.click(screen.getByRole("button", { name: /Reload/i }));
    await waitFor(() => expect(onRunChange).toHaveBeenLastCalledWith(expect.objectContaining({ pipelineRunId: expect.any(String) }), { origin: "update" }));
  });

  it("keeps an explicit Create Run ahead of a delayed history restore", async () => {
    const api = createFakePipelineApiClient();
    const oldRun = await api.createRun({ pipelineId: "pip_race_fixture", identityRef: { refType: "identity", refId: "idv_race_fixture", checksum: "r".repeat(64) }, idempotencyKey: "pipeline-race-old-0001", seed: 1 });
    let resolveListRuns: ((page: { items: PipelineRun[] }) => void) | undefined;
    vi.spyOn(api, "listRuns").mockImplementation(() => new Promise((resolve) => { resolveListRuns = resolve; }));
    const onRunChange = vi.fn();
    const user = userEvent.setup();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} onRunChange={onRunChange} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    await waitFor(() => expect(onRunChange).toHaveBeenLastCalledWith(expect.objectContaining({ pipelineRunId: expect.any(String) }), { origin: "user-start" }));
    const createdId = onRunChange.mock.lastCall?.[0].pipelineRunId;
    resolveListRuns?.({ items: [oldRun] });
    await waitFor(() => expect(onRunChange).not.toHaveBeenLastCalledWith(expect.objectContaining({ pipelineRunId: oldRun.pipelineRunId }), { origin: "restore" }));
    expect(screen.getByTestId("pipeline-stage-1")).toBeInTheDocument();
    expect(onRunChange.mock.lastCall?.[0].pipelineRunId).toBe(createdId);
  });

  it("supports library selection, functional sub-tabs, and same composition identity swap", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const createRun = vi.spyOn(api, "createRun");
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} />);
    await user.click(screen.getByRole("tab", { name: "Library" }));
    expect(screen.getByRole("region", { name: "Pattern library" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Pipeline" }));
    await user.selectOptions(screen.getByLabelText("Pipeline character identity"), simulationIdentities[1].id);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    expect(await screen.findByText(/3段階パイプラインのRunを作成/i)).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText("Pipeline identity mode"), "keep");
    await user.click(screen.getByRole("button", { name: /Render same composition/i }));
    expect(await screen.findByText(/3段階パイプラインのRunを作成/i)).toBeInTheDocument();
    expect(createRun).toHaveBeenCalledTimes(2);
    expect(createRun.mock.calls[1][0].identitySource).toMatchObject({ mode: "change" });
    expect(createRun.mock.calls[1][0].identitySource?.sourceId).not.toBe(simulationIdentities[1].id);
    await user.click(screen.getByRole("tab", { name: /Identity/i }));
    expect(screen.getByTestId("pipeline-stage-2")).toHaveStyle({ boxShadow: "0 0 0 2px color-mix(in srgb, var(--accent) 18%, var(--panel))" });
  });

  it("shows partial rerun confirmation and preserves upstream card", async () => {
    const user = userEvent.setup();
    const onRunChange = vi.fn();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={createFakePipelineApiClient()} onRunChange={onRunChange} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    await user.click(within(screen.getByTestId("pipeline-stage-2")).getByRole("button", { name: "Rerun from here" }));
    expect(screen.getByRole("dialog", { name: /Partial rerun confirmation/i })).toHaveTextContent(/不変/i);
    await user.click(screen.getByRole("button", { name: "Confirm rerun" }));
    await waitFor(() => expect(screen.queryByRole("dialog", { name: /Partial rerun confirmation/i })).not.toBeInTheDocument());
    expect(screen.getByTestId("pipeline-stage-1")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent(/再実行/i);
    expect(onRunChange).toHaveBeenLastCalledWith(expect.objectContaining({ pipelineRunId: expect.any(String) }), { origin: "user-start" });
  });

  it("forces identity Keep for a Stage-3-only rerun", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    const rerunFromStage = vi.spyOn(api, "rerunFromStage");
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    await user.click(within(screen.getByTestId("pipeline-stage-3")).getByRole("button", { name: "Rerun from here" }));
    await user.click(screen.getByRole("button", { name: "Confirm rerun" }));
    await waitFor(() => expect(rerunFromStage).toHaveBeenCalledTimes(1));
    expect(rerunFromStage.mock.calls[0][0].stageIndex).toBe(3);
    expect(rerunFromStage.mock.calls[0][0].identitySource).toMatchObject({ mode: "keep", sourceId: simulationIdentities[0].id });
  });

  it("previews and confirms downstream invalidation", async () => {
    const user = userEvent.setup();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={createFakePipelineApiClient()} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    await user.click(await screen.findByRole("button", { name: /Preview invalidation/i }));
    expect(screen.getByRole("dialog", { name: /Downstream invalidation confirmation/i })).toHaveTextContent(/ステージ2.*3/i);
    await user.click(screen.getByRole("button", { name: /Confirm invalidation/i }));
    expect(await screen.findByRole("status")).toHaveTextContent(/下流無効化/i);
  });

  it("pins an intermediate receipt during run creation and exposes run history", async () => {
    const user = userEvent.setup();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={createFakePipelineApiClient()} />);
    await user.click(screen.getByRole("checkbox", { name: /Pin composition intermediate for reuse/i }));
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    expect(within(screen.getByTestId("pipeline-stage-1")).getAllByText(/再利用のため固定/i)[0]).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: "Runs" }));
    expect(screen.getByRole("region", { name: "Pipeline run history" })).toHaveTextContent(/Run 1/i);
  });

  it("does not render transport identifiers in normal UI text", async () => {
    const user = userEvent.setup();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={createFakePipelineApiClient()} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    const text = screen.getByTestId("pipeline-workspace").textContent ?? "";
    expect(text).not.toMatch(/\b(?:pip|prun|run|sgr|stg|idv|ptv|wfv)_[A-Za-z0-9_-]+/i);
    expect(text).toMatch(/現在のRunレシート|最終チェックサム/);
  });

  it("renders an API error without leaking arbitrary server internals", async () => {
    const user = userEvent.setup();
    const api = createFakePipelineApiClient();
    vi.spyOn(api, "createRun").mockRejectedValue(new Error("unsafe local path C:\\secret"));
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} />);
    await user.click(screen.getByRole("button", { name: /Create 3-stage run/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/パイプライン操作に失敗/i);
    expect(screen.getByRole("alert")).not.toHaveTextContent(/C:\\secret/i);
  });

  it("hydrates durable run history after the workspace is recreated", async () => {
    const api = createFakePipelineApiClient();
    await api.createRun({ pipelineId: "pip_reload_fixture", identityRef: { refType: "identity", refId: "idv_reload_fixture", checksum: "d".repeat(64) }, idempotencyKey: "pipeline-reload-run-0001", seed: 7 });
    const onRunChange = vi.fn();
    render(<PipelineWorkspace patterns={simulationPatterns} identities={simulationIdentities} stageContracts={simulationPipelineStageContracts} apiClient={api} onRunChange={onRunChange} />);
    await waitFor(() => expect(onRunChange).toHaveBeenCalledWith(expect.objectContaining({ pipelineRunId: expect.any(String) }), { origin: "restore" }));
    expect(screen.getByTestId("pipeline-stage-1")).toBeInTheDocument();
    await userEvent.setup().click(screen.getByRole("tab", { name: "Runs" }));
    expect(screen.getByRole("region", { name: "Pipeline run history" })).toHaveTextContent(/Run 1/i);
  });
});

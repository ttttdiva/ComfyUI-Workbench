import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { H3Workspace, controlsForRegistry } from "./H3Workspace";
import { createFakeH3ApiClient } from "./api/h3Client";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { createDefaultDirectorDraft } from "./api/h3Draft";
import { defaultH3WorkflowControls } from "./api/h3Types";
import type { IdentityAssetInput } from "./api/coreTypes";
import type { H3ControlRegistry } from "./api/h3Types";
import type { H3ApiClient } from "./api/h3Types";
import type { H3Plan } from "./api/h3Types";
import type { AssistantArtifact } from "./api/assistantEditingTypes";

function renderH3(prompt = "A calm subject walks through warm evening light") {
  const api = createFakeH3ApiClient();
  render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt={prompt} setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
  return api;
}

async function plan(user: ReturnType<typeof userEvent.setup>) {
  await waitFor(() => expect(screen.getByRole("button", { name: /Plan H3/i })).toBeEnabled());
  await user.click(screen.getByRole("button", { name: /Plan H3/i }));
  await screen.findByText("Plan ready");
  const advanced = document.querySelector<HTMLDetailsElement>(".h3-advanced")!;
  if (!advanced.open) await user.click(advanced.querySelector("summary")!);
  await user.click(screen.getByRole("button", { name: "Preview" }));
  const details = document.querySelector<HTMLDetailsElement>(".h3-prompt-disclosure")!;
  if (!details.open) await user.click(within(details).getByText("送信内容を確認 / H3 Prompt"));
  expect(screen.getByRole("textbox", { name: "English H3 execution prompt" })).toBeInTheDocument();
}

async function assertDurationChangeClearsLifecycle(
  user: ReturnType<typeof userEvent.setup>,
  createJob: { mock: { calls: Array<[{ workflowControls?: { duration_seconds?: number | null } }]> } },
  surface: "quick" | "directed",
) {
  if (surface === "directed") {
    await user.click(screen.getByRole("tab", { name: /^Directed/ }));
  }
  const duration = screen.getByRole("spinbutton", { name: "Video duration" });
  fireEvent.change(duration, { target: { value: "5" } });
  await plan(user);
  fireEvent.change(duration, { target: { value: "10" } });
  expect(await screen.findByText("Duration changed; regenerate prompt")).toBeInTheDocument();
  expect(screen.queryByText("Plan ready")).not.toBeInTheDocument();
  expect(screen.queryByRole("textbox", { name: "English H3 execution prompt" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Preview" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Validate" })).not.toBeInTheDocument();
  expect(screen.queryByRole("button", { name: "Apply immutable revision" })).not.toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: /Plan H3/i }));
  await screen.findByText("Plan ready");
  const lastCall = createJob.mock.calls[createJob.mock.calls.length - 1];
  expect(lastCall?.[0].workflowControls?.duration_seconds).toBe(10);
  expect(lastCall?.[0].workflowControls?.duration_seconds).not.toBe(10000);
}

describe("H3 Base and Reference assistant", () => {
  it("部品から既存 Shot の後へ追加し、未対応項目を保持する", async () => {
    const api = createFakeH3ApiClient(); const variation = createFakeVariationProgramApiClient(); const user = userEvent.setup();
    vi.spyOn(variation, "listComponents").mockResolvedValue([{ componentId: "a", componentKind: "selectable", roleId: "situation", namespacePath: "a", status: "active", latestRevisionId: "rev", latestRevision: { label: "Scene" } }] as Awaited<ReturnType<typeof variation.listComponents>>);
    variation.promptFromVideoComponents = vi.fn().mockResolvedValue({ prompt: { scene: "scene", subject_action: "", motion: "", camera: "", timeline: "", audio_dialogue: "", reference_alignment: "", constraints: [] }, provenance: { profile_id: "minimax_h3" }, h3_composer: { draft: { shots: [{ shot_id: "shot_1", start_time_ms: null, description_ja: "Imported scene", camera: { preset: "Static", speed: null, amplitude: null, freeform: "pan" }, transition: "Cut" }] }, unmapped_fields: { camera_preset: "確認", timeline: "Later" }, guide: {} } });
    render(<H3Workspace variationProgramApiClient={variation} apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="Brief" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.click(screen.getByRole("tab", { name: /^Directed/ }));
    await user.type(screen.getByRole("textbox", { name: "Shot 1 scene" }), "Original");
    await user.click(screen.getByRole("button", { name: "部品から Shot を追加" }));
    await user.click(await screen.findByRole("checkbox", { name: "Scene" }));
    await user.click(screen.getByRole("button", { name: "プレビュー" }));
    expect(await screen.findByText(/Later/)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Shot を追加" }));
    expect(screen.getByRole("textbox", { name: "Shot 2 scene" })).toHaveValue("Imported scene");
    await user.click(screen.getByRole("tab", { name: "Select Shot 1" }));
    expect(screen.getByRole("textbox", { name: "Shot 1 scene" })).toHaveValue("Original");
    expect(variation.promptFromVideoComponents).toHaveBeenCalledWith(expect.objectContaining({ provider: "minimax_h3", selections: { situation: ["rev"] } }));
  });
  it("shows the current Plan H3 blocker and exposes it to keyboard users", async () => {
    renderH3("");
    const planButton = await screen.findByRole("button", { name: /Plan H3/i });
    await waitFor(() => expect(planButton).toBeDisabled());
    expect(planButton).toHaveAttribute("aria-describedby", "h3-planning-blocked-reason");
    expect(document.getElementById("h3-planning-blocked-reason")).toHaveTextContent("Promptに作りたい動画の内容を入力してください。");
  });

  it("shares one selected Shot between the list and timing without losing edits", async () => {
    const user = userEvent.setup(); renderH3();
    await user.click(screen.getByRole("tab", { name: /^Directed/ }));
    await user.type(screen.getByRole("textbox", { name: "Shot 1 scene" }), "Opening");
    await user.click(screen.getByRole("button", { name: "+ Shotを追加" }));
    expect(screen.queryByRole("textbox", { name: "Shot 1 scene" })).not.toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Shot 2 scene" }), "Second scene");
    await user.click(within(screen.getByRole("region", { name: "Shot timing" })).getByRole("button", { name: /Shot 1/ }));
    expect(screen.getByRole("textbox", { name: "Shot 1 scene" })).toHaveValue("Opening");
    expect(screen.getByRole("tab", { name: "Select Shot 1" })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("tab", { name: "Select Shot 2" }));
    expect(screen.getByRole("textbox", { name: "Shot 2 scene" })).toHaveValue("Second scene");
    await user.click(screen.getByRole("button", { name: "Delete Shot 2" }));
    expect(screen.getByRole("textbox", { name: "Shot 1 scene" })).toHaveValue("Opening");
  });

  beforeEach(() => window.sessionStorage.clear());

  it("enables server-configured and available H3 planner models without enabling unavailable ones", async () => {
    const api = createFakeH3ApiClient();
    const fake = (await api.getAssistantCapabilities!())[0];
    const provider = { ...fake, label: "Codex CLI", providerId: "llp_codex_cli", enabled: true, verification: "configured" as const, configured: true, available: true, status: "available" as const,
      models: [
        { id: "lmd_codex_cli_default", label: "Codex CLI", enabled: true, verification: "configured" as const, configured: true, available: true, status: "available" as const, capabilities: ["h3_reference", "h3_base"] },
        { id: "lmd_unavailable_test", label: "Unavailable", enabled: true, verification: "configured" as const, configured: true, available: false, status: "unavailable" as const, capabilities: ["h3_reference", "h3_base"] },
      ] };
    api.getRuntime = vi.fn(async () => ({ workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: "", modelId: "", verification: "verified" as const, verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"] }] }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: async () => [provider], getRuntime: () => api.getRuntime!() }} assets={[]} prompt="A calm scene" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} />);
    await userEvent.setup().click(screen.getByRole("tab", { name: /Reference assistant/i }));
    const providerSelect = await screen.findByRole("combobox", { name: "H3 provider" });
    await waitFor(() => expect(within(providerSelect).getByRole("option", { name: /Codex/i })).toBeEnabled());
    const modelSelect = screen.getByRole("combobox", { name: "H3 model" });
    await waitFor(() => expect(within(modelSelect).getByRole("option", { name: "Codex CLI" })).toBeEnabled());
    expect(within(modelSelect).getByRole("option", { name: /Unavailable/ })).toBeDisabled();
  });

  it("sends Codex planning consent only with the selected Codex request", async () => {
    const api = createFakeH3ApiClient();
    const createJob = vi.spyOn(api, "createJob");
    const capabilities = await api.getAssistantCapabilities!();
    const first = capabilities[0];
    const codex = { ...first, providerId: "llp_codex_cli", providerLabel: "Codex CLI", models: (first.models ?? []).map((model) => ({ ...model, id: "lmd_codex_cli_default" })) };
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: async () => [codex], getRuntime: () => api.getRuntime!() }} assets={[]} prompt="A calm scene" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate consolidatedPrimary allowSimulation />);
    await waitFor(() => expect(screen.getByText(/指示と参照の情報をCodexへ送信/)).toBeInTheDocument());
    await waitFor(() => expect(screen.getByRole("button", { name: /^Generate/ })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createJob).toHaveBeenCalledWith(expect.objectContaining({ providerId: "llp_codex_cli", workflowControls: expect.objectContaining({ planner_external_egress_approved: true }) })));
  });

  it("keeps the selected Project Video identity after async Primary Generate", async () => {
    const api = createFakeH3ApiClient();
    const createJob = vi.spyOn(api, "createJob");
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    let selectedIdentity: string | undefined = "pdr_project_video_1";
    const onAssistantArtifactChange = vi.fn((id?: string) => { selectedIdentity = id ?? selectedIdentity; });
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="A Project video" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} onAssistantArtifactChange={onAssistantArtifactChange} creationArtifactId="pdr_project_video_1" primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate consolidatedPrimary allowSimulation />);
    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await waitFor(() => expect(screen.getByRole("button", { name: /^Generate/ })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1));
    expect(createJob.mock.calls[0]?.[0].workflowControls?.planner_external_egress_approved).toBe(false);
    expect(selectedIdentity).toBe("pdr_project_video_1");
    expect(onAssistantArtifactChange).not.toHaveBeenCalledWith(expect.stringMatching(/^h3p_/), "h3");
  });

  it("does not restore a scope-wide Director draft over a selected Project Video", async () => {
    const api = createFakeH3ApiClient();
    const staleDraft = createDefaultDirectorDraft("A stale global Director brief");
    api.getDirectorDraft = vi.fn(async () => ({
      id: "h3d_scope_global_0001",
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      schemaVersion: 1,
      checksum: "a".repeat(64),
      draft: staleDraft,
      createdAt: "2026-08-30T00:00:00Z",
      updatedAt: "2026-08-30T00:00:00Z",
      storage: "memory_fixture" as const,
    }));
    const setPrompt = vi.fn();

    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="The selected Project Video prompt" setPrompt={setPrompt} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} creationArtifactId="pdr_project_video_selected" creationArtifactRevisionId="prv_project_video_selected" creationArtifactRevisionChecksum={"b".repeat(64)} consolidatedPrimary allowSimulation />);

    await waitFor(() => expect(screen.getByRole("button", { name: /^Generate/ })).toBeEnabled());
    expect(api.getDirectorDraft).not.toHaveBeenCalled();
    expect(setPrompt).not.toHaveBeenCalledWith("A stale global Director brief");
  });

  it("reports unavailable production planning without falling back", async () => {
    const api = createFakeH3ApiClient();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="A production-only Project video" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} primaryGenerateRef={primaryGenerateRef} hidePrimaryGenerate consolidatedPrimary allowSimulation={false} />);

    await waitFor(() => expect(primaryGenerateRef.current).toBeTypeOf("function"));
    await primaryGenerateRef.current?.();
    expect(await screen.findByText(/unavailable; no fallback was used/i)).toBeInTheDocument();
  });

  it("keeps the execution prompt collapsed and switches its language without duplicating textareas", async () => {
    const user = userEvent.setup(); renderH3();
    expect(document.querySelector(".h3-prompt-disclosure")).not.toHaveAttribute("open");
    expect(screen.queryByRole("textbox", { name: "English H3 execution prompt" })).not.toBeInTheDocument();
    await plan(user);
    expect(screen.getByRole("textbox", { name: "English H3 execution prompt" })).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /日本語確認/ }));
    expect(screen.getByRole("textbox", { name: "Japanese H3 prompt" })).toBeInTheDocument();
    expect(screen.queryByRole("textbox", { name: "English H3 execution prompt" })).not.toBeInTheDocument();
    await user.click(screen.getByText("送信内容を確認 / H3 Prompt"));
    expect(screen.queryByRole("textbox", { name: "Japanese H3 prompt" })).not.toBeInTheDocument();
  });
  it("plans Base with mode, exact preview, validation, immutable revision, and explicit confirmation", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    await plan(user);
    expect(screen.getByRole("combobox", { name: "H3 Base mode" })).toHaveValue("T2VA");
    expect(screen.queryByRole("button", { name: "Confirm H3 workflow" })).not.toBeInTheDocument();
    expect(screen.queryByText(/h3[gjpvarc]_fake/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("Validation passed")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    expect(await screen.findByText(/Immutable revision - v1/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Prepare verified H3 workflow/i })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    expect(await screen.findByRole("button", { name: /Confirm H3 workflow/i })).toBeEnabled();
    expect(screen.getByRole("heading", { name: "Stage proposal" })).toBeInTheDocument();
    expect(screen.getAllByText("Composition").length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Confirm H3 workflow" })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    expect((await screen.findAllByText(/queue action recorded/i)).length).toBeGreaterThan(0);
    expect(api.createRevision).toBeDefined();
  });

  it("reports an explicitly confirmed Run once and suppresses the callback during restore", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const onRunStarted = vi.fn();
    const getApplication = vi.spyOn(api, "getApplication");
    const props = {
      apiClient: api,
      capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() },
      assets: [{ label: "Test reference", role: "front" as const, weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }],
      prompt: "A calm subject walks through warm evening light",
      setPrompt: vi.fn(),
      onOpenLibrary: vi.fn(),
      onOpenGallery: vi.fn(),
      onRunStarted,
      allowSimulation: true,
    };
    const view = render(<H3Workspace {...props} />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(await screen.findByRole("button", { name: /Confirm H3 workflow/i }));
    await waitFor(() => expect(onRunStarted).toHaveBeenCalledTimes(1));
    expect(onRunStarted).toHaveBeenCalledWith(expect.stringMatching(/^run_fake_h3_/));
    await waitFor(() => expect(window.sessionStorage.getItem("generation-studio:h3:application")).toMatch(/^h3a_/));

    view.unmount();
    onRunStarted.mockClear();
    render(<H3Workspace {...props} />);
    await waitFor(() => expect(getApplication).toHaveBeenCalledTimes(1));
    expect(onRunStarted).not.toHaveBeenCalled();
  });

  it("hydrates the canonical Director draft without replaying a generation job", async () => {
    const api = createFakeH3ApiClient();
    const draft = createDefaultDirectorDraft("保存済みの日本語ディレクター指示");
    draft.mode = "directed";
    await api.saveDirectorDraft!(draft);
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="initial" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await waitFor(() => expect(screen.getByDisplayValue("保存済みの日本語ディレクター指示")).toBeInTheDocument());
    expect(screen.getByRole("tab", { name: /^Directed/ })).toHaveAttribute("aria-selected", "true");
    expect(createJob).not.toHaveBeenCalled();
  });

  it("uses backend-compatible dlg_ identifiers for newly added dialogue", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const saveDirectorDraft = vi.spyOn(api as H3ApiClient & { saveDirectorDraft: NonNullable<H3ApiClient["saveDirectorDraft"]> }, "saveDirectorDraft");
    await user.click(screen.getByRole("tab", { name: /^Directed/ }));
    await user.click(screen.getByRole("button", { name: "+ Dialogue" }));
    const dialogueRow = (await screen.findByRole("textbox", { name: "Exact dialogue" })).closest("[data-dialogue-id]");
    expect(dialogueRow?.getAttribute("data-dialogue-id")).toMatch(/^dlg_/);
    await waitFor(() => expect(saveDirectorDraft).toHaveBeenCalled());
    const savedDraft = saveDirectorDraft.mock.calls.at(-1)?.[0];
    expect(savedDraft?.shots[0]?.dialogues[0]?.dialogueId).toMatch(/^dlg_/);
  });

  it("shows Reference Subjects plus all six official sections", async () => {
    const user = userEvent.setup();
    renderH3();
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await plan(user);
    expect(screen.getByText("Subjects")).toBeInTheDocument();
    for (const label of ["Summary", "Retention", "Detailed", "Soundscape", "Music"]) expect(screen.getByText(label)).toBeInTheDocument();
    expect(screen.getByText("<Subject 1>")).toBeInTheDocument();
  });

  it("preserves Video and Audio reference roles and offers matching source assets", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Still reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_picture", mimeType: "image/png" }, { label: "Motion clip", role: "profile", weight: 1, approved: true, traits: [], mediaType: "picture", mimeType: "video/mp4", assetId: "ast_fake_h3_video" }, { label: "Room tone", role: "detail", weight: 1, approved: true, traits: [], mediaType: "picture", mimeType: "audio/wav", assetId: "ast_fake_h3_audio" }]} prompt="A reference subject moves" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await user.click(document.querySelector(".h3-reference-card > summary")!);
    await user.selectOptions(screen.getByRole("combobox", { name: "Reference media role 1" }), "video");
    await user.click(document.querySelector(".h3-reference-card > summary")!);
    expect(screen.getByRole("option", { name: "Motion clip" })).toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Reference media role 1" }), "audio");
    await user.click(document.querySelector(".h3-reference-card > summary")!);
    expect(screen.getByRole("option", { name: "Room tone" })).toBeInTheDocument();
    expect(screen.getByText(/<Audio 1>/)).toBeInTheDocument();
  });

  it("offers only server-classified image MIME assets for Base frame roles", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[
      { label: "Still frame", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_still", mediaType: "picture", mimeType: "image/webp", checksum: "a".repeat(64) },
      { label: "Motion clip", role: "profile", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_motion", mediaType: "picture", mimeType: "video/mp4", checksum: "b".repeat(64) },
      { label: "Unknown binary", role: "detail", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_binary", mediaType: "picture", mimeType: "application/octet-stream", checksum: "c".repeat(64) },
    ]} prompt="Animate the supplied first frame" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 Base mode" }), "I2VA");
    const framePicker = await screen.findByRole("combobox", { name: "First frame asset" });
    expect(within(framePicker).getByRole("option", { name: "Still frame" })).toBeInTheDocument();
    expect(within(framePicker).queryByRole("option", { name: "Motion clip" })).not.toBeInTheDocument();
    expect(within(framePicker).queryByRole("option", { name: "Unknown binary" })).not.toBeInTheDocument();
    await plan(user);
    expect(createJob).toHaveBeenCalledWith(expect.objectContaining({ assetBindings: [expect.objectContaining({ sourceId: "ast_fake_h3_still", mediaType: "picture", role: "first_frame" })] }));
  });

  it("blocks Apply until an edited raw output passes validation", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createRevision = vi.spyOn(api, "createRevision");
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Edit" }));
    const raw = screen.getByRole("textbox", { name: "English H3 execution prompt" });
    await user.clear(raw);
    const apply = screen.getByRole("button", { name: "Apply immutable revision" });
    expect(apply).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("Validation failed")).toBeInTheDocument();
    expect(createRevision).not.toHaveBeenCalled();
  });

  it("sends typed content when a structured field is edited", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createRevision = vi.spyOn(api, "createRevision");
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Edit" }));
    await user.type(screen.getByRole("textbox", { name: "H3 overall soundscape" }), " with a soft breeze.");
    await user.click(screen.getByRole("button", { name: "Validate" }));
    expect(await screen.findByText("Validation passed")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    expect(createRevision).toHaveBeenCalledWith(expect.objectContaining({ content: expect.objectContaining({ kind: "h3_base" }), expectedPlanChecksum: expect.any(String) }));
  });

  it("validates and applies two sequential typed edits against the latest checksum", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createRevision = vi.spyOn(api, "createRevision");
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Edit" }));
    await user.type(screen.getByRole("textbox", { name: "H3 overall soundscape" }), " with a soft breeze.");
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    const firstChecksum = createRevision.mock.calls[0]?.[0].expectedPlanChecksum;
    await user.type(screen.getByRole("textbox", { name: "H3 overall soundscape" }), " A distant bell carries through.");
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v2/i);
    expect(createRevision).toHaveBeenCalledTimes(2);
    expect(createRevision.mock.calls[1]?.[0].expectedPlanChecksum).toBeTruthy();
    expect(createRevision.mock.calls[1]?.[0].expectedPlanChecksum).not.toBe(firstChecksum);
  });

  it("keeps manual H3 revision separate from the generic image operation", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const genericImageOperation = vi.fn(async () => undefined);
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={genericImageOperation} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Edit" }));
    await user.type(screen.getByRole("textbox", { name: "H3 overall soundscape" }), " with a quiet room tone.");
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Save manual H3 video revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    expect(genericImageOperation).not.toHaveBeenCalled();
  });

  it("clears generated state on provider/model swap and offers history reuse", async () => {
    const user = userEvent.setup();
    renderH3();
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    expect(await screen.findByText(/Immutable revision - v1/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reuse" })).toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 model" }), "h3-planner-precise");
    await waitFor(() => expect(screen.queryByText(/Immutable revision - v1/i)).not.toBeInTheDocument());
    expect(screen.queryByRole("textbox", { name: "English H3 execution prompt" })).not.toBeInTheDocument();
  });

  it("does not rehydrate an old confirmed application after an intentional model swap", async () => {
    const user = userEvent.setup();
    renderH3();
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(await screen.findByRole("button", { name: /Confirm H3 workflow/i }));
    await waitFor(() => expect(window.sessionStorage.getItem("generation-studio:h3:application")).toMatch(/^h3a_/));
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 model" }), "h3-planner-precise");
    await waitFor(() => expect(screen.queryByText(/Immutable revision - v1/i)).not.toBeInTheDocument());
    expect(window.sessionStorage.getItem("generation-studio:h3:application")).toBeNull();
    await new Promise((resolve) => window.setTimeout(resolve, 50));
    expect(screen.queryByText(/Application confirmed/i)).not.toBeInTheDocument();
  });

  it("uses the H3 capability selector instead of a generic image selector", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    // Canonical H3 capability selectors intentionally carry no provider/model;
    // those are selected from the separate assistant capability envelope.
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "",
      modelId: "",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [
        { workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"] },
        { workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"] },
      ],
      verification: "verified" as const,
    }));
    const applyRevision = vi.spyOn(api, "applyRevision");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: async () => ({ workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: "image-provider", modelId: "image-model", selectorId: "wsl_image_generic", verification: "verified" }) }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    expect(applyRevision).toHaveBeenCalledWith(expect.objectContaining({ workflowSelectorId: "wsl_fake_h3_base" }));
  });

  it("refreshes global Assistant actions after a structured edit", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const validatePreview = vi.spyOn(api, "validatePreview");
    let assistant: import("./H3Workspace").H3AssistantState | undefined;
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} onAssistantStateChange={(next) => { assistant = next; }} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Edit" }));
    await user.type(screen.getByRole("textbox", { name: "H3 overall soundscape" }), " with a near-field bell.");
    await waitFor(() => expect(assistant?.validationValid).toBe(false));
    assistant?.actions.validate();
    await screen.findByText("Validation passed");
    expect(validatePreview.mock.calls.at(-1)?.[1]?.content).toEqual(expect.objectContaining({ kind: "h3_base", overall_soundscape: expect.stringContaining("near-field bell") }));
  });

  it("submits semantic workflow controls and keeps unsupported registry options disabled", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const variation = await screen.findByRole("spinbutton", { name: "H3 variation" });
    expect(variation).toBeEnabled();
    expect(screen.getByRole("combobox", { name: "H3 pipeline preset" })).toBeDisabled();
    const compositionStrength = screen.getByRole("spinbutton", { name: "Composition strength" });
    expect(compositionStrength).toBeEnabled();
    await user.clear(variation);
    await user.type(variation, "0.35");
    await user.type(compositionStrength, "0.6");
    await user.selectOptions(screen.getByRole("combobox", { name: "Composition generation model" }), "gmd_fake_h3_composition");
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    await user.click(screen.getByRole("button", { name: "Preview" }));
    expect(createJob.mock.calls[0]?.[0].workflowControls).toEqual(expect.objectContaining({ variation: 0.35, stage_settings: expect.arrayContaining([expect.objectContaining({ stage: "composition", enabled: true, strength: 0.6, generation_model_id: "gmd_fake_h3_composition" })]) }));
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    expect(await screen.findByRole("heading", { name: "Stage proposal" })).toBeInTheDocument();
    expect(screen.getByText(/strength 0.6/i)).toBeInTheDocument();
  });

  it("hydrates the source request and exact preview when a revision is reused", async () => {
    const user = userEvent.setup();
    renderH3();
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    const request = screen.getByRole("textbox", { name: "H3 natural-language request" });
    await user.clear(request);
    await user.type(request, "A temporary request that must not survive reuse");
    await user.click(screen.getByRole("button", { name: "Reuse" }));
    await screen.findByText("Plan ready");
    expect(request).toHaveValue("A calm subject walks through warm evening light");
    expect((screen.getByRole("textbox", { name: "English H3 execution prompt" }) as HTMLTextAreaElement).value).toContain("warm evening light");
  });

  it("revalidates registry controls after a mode change", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const runtime = vi.fn(api.getRuntime!.bind(api));
    api.getRuntime = runtime;
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!() }} prompt="A mode-aware motion" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const strength = await screen.findByRole("spinbutton", { name: "Composition strength" });
    await user.type(strength, "0.7");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 Base mode" }), "I2VA");
    await waitFor(() => expect(runtime.mock.calls.length).toBeGreaterThan(1));
    expect(screen.getByRole("spinbutton", { name: "Composition strength" })).toHaveValue(null);
  });

  it("hydrates durable request, typed plan, and exact output after a browser reload", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const previewMutation = vi.spyOn(api, "previewPlan");
    const reloadAssets: IdentityAssetInput[] = [{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }];
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!() }, assets: reloadAssets, setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), allowSimulation: true };
    const first = render(<H3Workspace {...props} prompt="A durable crane shot over a quiet courtyard" />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await screen.findByText("Validation passed");
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await screen.findByText(/Immutable revision - v1/i);
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(await screen.findByRole("button", { name: /Confirm H3 workflow/i }));
    await waitFor(() => expect(window.sessionStorage.getItem("generation-studio:h3:application")).toMatch(/^h3a_/));
    first.unmount();
    const previewRowsAfterFirstMount = previewMutation.mock.calls.length;

    render(<H3Workspace {...props} prompt="Browser placeholder" />);
    expect(await screen.findByRole("textbox", { name: "H3 natural-language request" })).toHaveValue("A durable crane shot over a quiet courtyard");
    await user.click(screen.getByText("送信内容を確認 / H3 Prompt"));
    expect((await screen.findByRole("textbox", { name: "English H3 execution prompt" }) as HTMLTextAreaElement).value).toContain("quiet courtyard");
    expect(props.setPrompt).toHaveBeenCalledWith("A durable crane shot over a quiet courtyard");
    cleanup();
    render(<H3Workspace {...props} prompt="Browser placeholder" />);
    await user.click(screen.getByText("送信内容を確認 / H3 Prompt"));
    await screen.findByRole("textbox", { name: "English H3 execution prompt" });
    expect(previewMutation.mock.calls.length).toBe(previewRowsAfterFirstMount);
  });

  it("keeps a bilingual prompt pair and applies Japanese edits to the current plan", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    await plan(user);


    const languageTabs = screen.getByRole("tablist", { name: "Prompt language" });
    const japaneseTab = within(languageTabs).getByRole("tab", { name: /日本語確認/ });
    const englishTab = within(languageTabs).getByRole("tab", { name: /English \/ H3|英語 \/ H3/ });

    const initialEnglishPrompt = document.getElementById("h3-result-panel-en") as HTMLTextAreaElement | null;
    expect(initialEnglishPrompt).not.toBeNull();
    expect(initialEnglishPrompt?.value).toBeTruthy();
    expect(document.getElementById("h3-result-panel-ja")).toBeNull();

    await user.click(japaneseTab);

    const initialJapanesePrompt = document.getElementById("h3-result-panel-ja") as HTMLTextAreaElement | null;
    expect(initialJapanesePrompt).not.toBeNull();
    expect(initialJapanesePrompt?.value).toBeTruthy();
    expect(document.getElementById("h3-result-panel-en")).toBeNull();

    const request = screen.getByRole("textbox", { name: "H3 natural-language request" });
    await user.clear(request);
    await user.type(request, "カメラをもっと人物に寄せて。BGMはいらない");
    await user.click(screen.getByRole("button", { name: /指示を反映/ }));
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(2));
    expect(createJob.mock.calls[1]?.[0]).toEqual(expect.objectContaining({
      currentPlanId: expect.stringMatching(/^h3p_/),
      editInstructionJa: "カメラをもっと人物に寄せて。BGMはいらない",
      expectedPlanChecksum: expect.any(String),
    }));
    await waitFor(() => expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue(""));
    await waitFor(() => {
      const japanesePrompt = document.getElementById("h3-result-panel-ja") as HTMLTextAreaElement | null;
      expect(japanesePrompt).not.toBeNull();
      expect(japanesePrompt?.value).toContain("カメラを人物へ寄せる");
    });

    await user.click(englishTab);

    expect(document.getElementById("h3-result-panel-ja")).toBeNull();

    await waitFor(() => {
      const englishPrompt = document.getElementById("h3-result-panel-en") as HTMLTextAreaElement | null;
      expect(englishPrompt).not.toBeNull();
      expect(englishPrompt?.value).toContain("camera moves closer");
    });
  });

  it("offers Extend and continuation timeline without labeling Shot Composer as Chain", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const extendRun = vi.spyOn(api as H3ApiClient & { extendRun: NonNullable<H3ApiClient["extendRun"]> }, "extendRun");
  render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="Continue the scene" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    expect(await screen.findByRole("button", { name: "Extend" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Use as reference" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Chain/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("tab", { name: /Chain/i })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Extend" }));
    await waitFor(() => expect(extendRun).toHaveBeenCalled());
    expect(extendRun.mock.calls[0]?.[1]).toEqual(expect.objectContaining({ asReference: false, workflowSelectorId: "wsl_fake_h3_reference" }));
  });

  it("prefers the verified RF2VA selector when both base and reference selectors exist", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const extendRun = vi.spyOn(api as H3ApiClient & { extendRun: NonNullable<H3ApiClient["extendRun"]> }, "extendRun");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="Continue the scene" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: "Extend" }));
    await waitFor(() => expect(extendRun).toHaveBeenCalled());
    expect(extendRun.mock.calls.at(-1)?.[1]).toEqual(expect.objectContaining({ workflowSelectorId: "wsl_fake_h3_reference" }));
  });

  it("lets Reference select the author workflow, clears the old plan, and preserves the choice for apply and extend", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const nativeRegistry: H3ControlRegistry = { supportedControls: ["model", "adapter", "seed"], pipelinePresetIds: [], modelIds: ["gmd_fake_h3_ref2va"], adapterIds: ["wad_fake_h3_lora_a"], adapterOptions: [{ id: "wad_fake_h3_lora_a", label: "Native LoRA" }], stageControls: [] };
    const authorRegistry: H3ControlRegistry = { supportedControls: ["model", "seed"], pipelinePresetIds: [], modelIds: ["gmd_fake_h3_gxs"], adapterIds: [], adapterOptions: [], stageControls: [] };
    api.getRuntime = vi.fn(async () => ({ workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: "fake-h3-provider", modelId: "h3-planner", verification: "fake" as const, verifiedSelectors: [
      { workflowSelectorId: "wsl_fake_h3_base", label: "Native Base", supportedPurposes: ["h3_base"], controlRegistry: nativeRegistry },
      { workflowSelectorId: "wsl_fake_h3_reference", label: "Native REF2VA", supportedPurposes: ["h3_reference"], controlRegistry: nativeRegistry },
      { workflowSelectorId: "wsl_fake_h3_author", label: "DaSiWa C-MMH3-33", supportedPurposes: ["h3_reference"], controlRegistry: authorRegistry },
    ] }));
    const apply = vi.spyOn(api, "applyRevision");
    const extend = vi.spyOn(api as H3ApiClient & { extendRun: NonNullable<H3ApiClient["extendRun"]> }, "extendRun");
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }, assets: [{ label: "Reference", role: "front" as const, weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }], prompt: "A calm scene", setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), allowSimulation: true };
    const view = render(<H3Workspace {...props} />);
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    const select = await screen.findByRole("combobox", { name: "H3 Reference workflow" });
    await waitFor(() => expect(select).toHaveValue("wsl_fake_h3_reference"));
    expect(within(select).getByRole("option", { name: "DaSiWa C-MMH3-33" })).toBeInTheDocument();
    const advanced = document.querySelector<HTMLDetailsElement>(".h3-advanced")!;
    if (!advanced.open) await user.click(advanced.querySelector("summary")!);
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 generation model" }), "gmd_fake_h3_ref2va");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 LoRA" }), "wad_fake_h3_lora_a");
    fireEvent.change(screen.getByRole("spinbutton", { name: "H3 seed" }), { target: { value: "731113" } });
    await plan(user);
    await user.selectOptions(select, "wsl_fake_h3_author");
    expect(screen.queryByText("Plan ready")).not.toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: "H3 generation model" })).toHaveValue("");
    expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toBeDisabled();
    expect(screen.getByRole("spinbutton", { name: "H3 seed" })).toHaveValue(731113);
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 generation model" }), "gmd_fake_h3_gxs");
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    expect(apply).toHaveBeenCalledWith(expect.objectContaining({ workflowSelectorId: "wsl_fake_h3_author" }));
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    await waitFor(() => expect(window.sessionStorage.getItem("generation-studio:h3:application")).toMatch(/^h3a_/));
    view.unmount();
    render(<H3Workspace {...props} />);
    const restoredSelect = await screen.findByRole("combobox", { name: "H3 Reference workflow" });
    await waitFor(() => expect(restoredSelect).toHaveValue("wsl_fake_h3_author"));
    await user.click(await screen.findByRole("button", { name: "Extend" }));
    await waitFor(() => expect(extend).toHaveBeenCalledWith(expect.anything(), expect.objectContaining({ workflowSelectorId: "wsl_fake_h3_author" })));
    await user.selectOptions(restoredSelect, "wsl_fake_h3_reference");
    expect(restoredSelect).toHaveValue("wsl_fake_h3_reference");
    expect(screen.getByRole("combobox", { name: "H3 generation model" })).toHaveValue("");
    expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toBeEnabled();
    await user.click(screen.getByRole("tab", { name: /Base assistant/i }));
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 Reference workflow" })).toHaveValue("wsl_fake_h3_reference"));
  });

  it("offers the official author workflow only for I2VA and retains the native Base selector", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const registry: H3ControlRegistry = { supportedControls: ["model", "seed"], pipelinePresetIds: [], modelIds: ["gmd_official_fl2va"], adapterIds: [], adapterOptions: [], stageControls: [] };
    api.getRuntime = vi.fn(async () => ({ workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: "fake-h3-provider", modelId: "h3-planner", verification: "fake" as const, verifiedSelectors: [
      { workflowSelectorId: "wsl_fake_h3_base", label: "Native Base", supportedPurposes: ["h3_base"], controlRegistry: registry },
      { workflowSelectorId: "wsl_fake_h3_i2va", label: "Author I2VA official FL2VA", supportedPurposes: ["h3_base"], supportedModes: ["I2VA"], controlRegistry: registry },
    ] }));
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }, assets: [{ label: "Still frame", role: "front" as const, weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_still", mediaType: "picture" as const, mimeType: "image/png", checksum: "a".repeat(64) }], prompt: "A calm scene", setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), allowSimulation: true };
    const view = render(<H3Workspace {...props} />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 Base mode" }), "I2VA");
    const select = await screen.findByRole("combobox", { name: "H3 I2VA workflow" });
    await waitFor(() => expect(select).toHaveValue("wsl_fake_h3_base"));
    await user.selectOptions(select, "wsl_fake_h3_i2va");
    expect(select).toHaveValue("wsl_fake_h3_i2va");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 Base mode" }), "T2VA");
    expect(screen.queryByRole("combobox", { name: "H3 I2VA workflow" })).not.toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 Base mode" }), "I2VA");
    await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 I2VA workflow" })).toHaveValue("wsl_fake_h3_i2va"));
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    await waitFor(() => expect(window.sessionStorage.getItem("generation-studio:h3:application")).toMatch(/^h3a_/));
    view.unmount();
    render(<H3Workspace {...props} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 I2VA workflow" })).toHaveValue("wsl_fake_h3_i2va"));
  });

  it("drops Base-only stage controls when switching to Reference", async () => {
    const user = userEvent.setup();
    renderH3();
    const compositionStrength = await screen.findByRole("spinbutton", { name: "Composition strength" });
    expect(compositionStrength).toBeEnabled();
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.queryByRole("spinbutton", { name: "Composition strength" })).not.toBeInTheDocument());
    expect(screen.queryByText("Stage settings")).not.toBeInTheDocument();
  });

  it("does not keep the Base selector when only a Base verified selector exists", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const baseRegistry: H3ControlRegistry = { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "stage_settings"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base_only",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base_only", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry }],
      verification: "fake" as const,
      controlRegistry: baseRegistry,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await waitFor(() => expect(screen.getByRole("spinbutton", { name: "Composition strength" })).toBeInTheDocument());
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.queryByRole("spinbutton", { name: "Composition strength" })).not.toBeInTheDocument());
    expect(screen.getByText("Unavailable until verified")).toBeInTheDocument();
  });

  it("keeps a Reference-only verified selector available after switching from Base", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const referenceRegistry: H3ControlRegistry = { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "",
      modelId: "",
      selectorId: "",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"], controlRegistry: referenceRegistry }],
      verification: "verified" as const,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await waitFor(() => expect(screen.getByText("Unavailable until verified")).toBeInTheDocument());
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.getByText("Verified selector")).toBeInTheDocument());
  });

  it("throws when Extend is requested without a verified RF2VA selector", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const baseRegistry: H3ControlRegistry = { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "stage_settings"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base_only",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base_only", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry }],
      verification: "fake" as const,
      controlRegistry: baseRegistry,
    }));
    const extendRun = vi.spyOn(api as H3ApiClient & { extendRun: NonNullable<H3ApiClient["extendRun"]> }, "extendRun");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await plan(user);
    await user.click(screen.getByRole("button", { name: "Validate" }));
    await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
    await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: /Confirm H3 workflow/i }));
    await user.click(screen.getByRole("button", { name: "Extend" }));
    await waitFor(() => expect(screen.getByText("No verified RF2VA workflow selector is available")).toBeInTheDocument());
    expect(extendRun).not.toHaveBeenCalled();
  });

  it("clears generated lifecycle when Quick duration changes after preview", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    await assertDurationChangeClearsLifecycle(user, createJob, "quick");
  });

  it("clears generated lifecycle when Directed duration changes after preview", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    await assertDurationChangeClearsLifecycle(user, createJob, "directed");
  });

  it("disables Video duration while createJob is in flight so an older duration cannot commit", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    let release: (() => void) | undefined;
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const original = api.createJob.bind(api);
    const createJob = vi.spyOn(api, "createJob").mockImplementation(async (input) => {
      const queued = await original(input);
      await gate;
      return queued;
    });
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const duration = await screen.findByRole("spinbutton", { name: "Video duration" });
    fireEvent.change(duration, { target: { value: "5" } });
    await waitFor(() => expect(screen.getByRole("button", { name: /Plan H3/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await waitFor(() => expect(duration).toBeDisabled());
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "H3 latent upscale" })).toBeDisabled());
    expect(createJob).toHaveBeenCalledTimes(1);
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(5);
    await user.type(duration, "10");
    expect(createJob).toHaveBeenCalledTimes(1);
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(5);
    release?.();
    await screen.findByText("Plan ready");
    expect(duration).toBeEnabled();
    expect(screen.getByRole("checkbox", { name: "H3 latent upscale" })).toBeEnabled();
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(5);
  });

  it("submits duration_seconds in seconds when Video duration is changed", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const duration = screen.getByRole("spinbutton", { name: "Video duration" });
    fireEvent.change(duration, { target: { value: "10" } });
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(10);
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).not.toBe(10000);
  });

  it("propagates a second distinct duration_seconds value to createJob", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const duration = screen.getByRole("spinbutton", { name: "Video duration" });
    fireEvent.change(duration, { target: { value: "5" } });
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(5);
  });

  it("keeps duration_seconds through controlsForRegistry when registry is undefined or lacks duration capability", () => {
    const current = { ...defaultH3WorkflowControls(), duration_seconds: 10 };
    expect(controlsForRegistry(undefined, current).duration_seconds).toBe(10);
    const registry: H3ControlRegistry = { supportedControls: ["variation"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    expect(controlsForRegistry(registry, current).duration_seconds).toBe(10);
  });

  it("defaults upscale off, gates it by the selector registry, and submits the boolean", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const checkbox = await screen.findByRole("checkbox", { name: "H3 latent upscale" });
    await waitFor(() => expect(checkbox).toBeEnabled());
    expect(screen.getByText("H3 Upscale")).toBeInTheDocument();
    expect(checkbox).not.toBeChecked();
    await user.click(checkbox);
    expect(checkbox).toBeChecked();
    await user.click(checkbox);
    expect(checkbox).not.toBeChecked();
    await user.click(checkbox);
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls.at(-1)?.[0].workflowControls?.h3_upscale).toEqual({ enabled: true });
  });

  it("disables upscale and explains unavailable runtime capability", async () => {
    const api = createFakeH3ApiClient();
    const registry: H3ControlRegistry = { supportedControls: ["variation"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_no_upscale",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_no_upscale", supportedPurposes: ["h3_base"], controlRegistry: registry }],
      verification: "fake" as const,
      controlRegistry: registry,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const checkbox = await screen.findByRole("checkbox", { name: "H3 latent upscale" });
    await waitFor(() => expect(checkbox).toBeDisabled());
    expect(checkbox).not.toBeChecked();
    expect(screen.getByText("この実行環境では利用できません")).toBeInTheDocument();
  });

  it("clears generated lifecycle when upscale changes after Plan while preserving the Draft", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const request = screen.getByRole("textbox", { name: "H3 natural-language request" });
    const originalRequest = (request as HTMLTextAreaElement).value;
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    const checkbox = screen.getByRole("checkbox", { name: "H3 latent upscale" });
    await user.click(checkbox);
    expect(await screen.findByText("Upscale setting changed; regenerate prompt")).toBeInTheDocument();
    expect(screen.queryByText("Plan ready")).not.toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue(originalRequest);
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls.at(-1)?.[0].workflowControls?.h3_upscale).toEqual({ enabled: true });
  });

  it("canonicalizes stale upscale state when switching to an unsupported selector", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const enabledRegistry: H3ControlRegistry = { supportedControls: ["variation", "h3_upscale"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    const disabledRegistry: H3ControlRegistry = { supportedControls: ["variation"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [
        { workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: enabledRegistry },
        { workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"], controlRegistry: disabledRegistry },
      ],
      verification: "fake" as const,
      controlRegistry: enabledRegistry,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const checkbox = await screen.findByRole("checkbox", { name: "H3 latent upscale" });
    await waitFor(() => expect(checkbox).toBeEnabled());
    await user.click(checkbox);
    expect(checkbox).toBeChecked();
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "H3 latent upscale" })).toBeDisabled());
    expect(screen.getByRole("checkbox", { name: "H3 latent upscale" })).not.toBeChecked();
  });

  it("keeps duration_seconds when switching purpose clears the control registry", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const baseRegistry: H3ControlRegistry = { supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "stage_settings"], pipelinePresetIds: [], modelIds: [], adapterIds: [], adapterOptions: [], stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }] };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base_only",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base_only", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry }],
      verification: "fake" as const,
      controlRegistry: baseRegistry,
    }));
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const duration = await screen.findByRole("spinbutton", { name: "Video duration" });
    fireEvent.change(duration, { target: { value: "10" } });
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    await waitFor(() => expect(screen.getByText("Unavailable until verified")).toBeInTheDocument());
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.duration_seconds).toBe(10);
  });

  it("disables LoRA strength until a LoRA is selected", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const adapterRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "adapter", "stage_settings"],
      pipelinePresetIds: [],
      modelIds: [],
      adapterIds: ["wad_fake_h3_lora_a"],
      adapterOptions: [{ id: "wad_fake_h3_lora_a", label: "Test LoRA" }],
      stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: adapterRegistry }],
      verification: "fake" as const,
      controlRegistry: adapterRegistry,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const strength = await screen.findByRole("spinbutton", { name: "H3 LoRA strength" });
    expect(strength).toBeDisabled();
    expect(strength).toHaveAttribute("placeholder", "Select a LoRA first");
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 LoRA" }), "wad_fake_h3_lora_a");
    expect(strength).toBeEnabled();
  });

  it("submits adapter_strength with adapter_id when LoRA strength is set", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const adapterRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "adapter", "stage_settings"],
      pipelinePresetIds: [],
      modelIds: [],
      adapterIds: ["wad_fake_h3_lora_a"],
      adapterOptions: [{ id: "wad_fake_h3_lora_a", label: "Test LoRA" }],
      stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: adapterRegistry }],
      verification: "fake" as const,
      controlRegistry: adapterRegistry,
    }));
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 LoRA" }), "wad_fake_h3_lora_a");
    const strength = await screen.findByRole("spinbutton", { name: "H3 LoRA strength" });
    await user.type(strength, "0.65");
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls).toEqual(expect.objectContaining({ adapter_id: "wad_fake_h3_lora_a", adapter_strength: 0.65 }));
  });

  it("clears adapter_strength when the LoRA selection is cleared", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const adapterRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "adapter", "stage_settings"],
      pipelinePresetIds: [],
      modelIds: [],
      adapterIds: ["wad_fake_h3_lora_a"],
      adapterOptions: [{ id: "wad_fake_h3_lora_a", label: "Test LoRA" }],
      stageControls: [{ stage: "composition", supportedControls: ["enabled", "strength", "model"], modelIds: ["gmd_fake_h3_composition"], adapterIds: [] }],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: adapterRegistry }],
      verification: "fake" as const,
      controlRegistry: adapterRegistry,
    }));
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 LoRA" }), "wad_fake_h3_lora_a");
    const strength = await screen.findByRole("spinbutton", { name: "H3 LoRA strength" });
    await user.type(strength, "0.65");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 LoRA" }), "");
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.adapter_id).toBeNull();
    expect(createJob.mock.calls[0]?.[0].workflowControls?.adapter_strength).toBeNull();
  });

  it("shows only H3 inventory labels in the Generation model dropdown", async () => {
    const api = createFakeH3ApiClient();
    const modelRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "model"],
      pipelinePresetIds: [],
      modelIds: ["gmd_fake_h3_fl2va", "gmd_fake_h3_ref2va", "gmd_fake_h3_eros"],
      adapterIds: [],
      adapterOptions: [],
      modelOptions: [
        { id: "gmd_fake_h3_fl2va", label: "minimax_h3_fl2va_pruned_int8_convrot.safetensors" },
        { id: "gmd_fake_h3_ref2va", label: "minimax_h3_ref2va_pruned_nvfp4.safetensors" },
        { id: "gmd_fake_h3_eros", label: "10erosMaxInt8Ref2va_v10Beta.safetensors" },
      ],
      stageControls: [],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: modelRegistry }],
      verification: "fake" as const,
      controlRegistry: modelRegistry,
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const select = await screen.findByRole("combobox", { name: "H3 generation model" });
    expect(within(select).getByRole("option", { name: "Workflow default" })).toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "minimax_h3_fl2va_pruned_int8_convrot.safetensors" })).toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "minimax_h3_ref2va_pruned_nvfp4.safetensors" })).toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "10erosMaxInt8Ref2va_v10Beta.safetensors" })).toBeInTheDocument();
    expect(within(select).queryByRole("option", { name: "wan22_high_noise.safetensors" })).not.toBeInTheDocument();
    expect(within(select).queryByRole("option", { name: "ltx2_video.safetensors" })).not.toBeInTheDocument();
    expect(within(select).queryByRole("option", { name: "animaCatTower_v01.safetensors" })).not.toBeInTheDocument();
    expect(within(select).queryByRole("option", { name: "Model option" })).not.toBeInTheDocument();
  });

  it("starts a fresh H3 draft with the server-certified Eros model and allows switching back", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const registry: H3ControlRegistry = {
      supportedControls: ["model"], pipelinePresetIds: [], modelIds: ["gmd_old", "gmd_eros"],
      adapterIds: [], adapterOptions: [], stageControls: [],
      modelOptions: [
        { id: "gmd_old", label: "Official MiniMax H3" },
        { id: "gmd_eros", label: "H3 Eros Max v1.0" },
      ],
    };
    const old = { workflowSelectorId: "wsl_h3_old", supportedPurposes: ["h3_base"], controlRegistry: registry };
    const eros = { workflowSelectorId: "wsl_h3_eros", supportedPurposes: ["h3_base"], preferred: true,
      preferredGenerationModelId: "gmd_eros", controlRegistry: registry };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3", projectId: "prj_fake_h3", providerId: "fake-h3-provider",
      modelId: "h3-planner", verification: "fake" as const, verifiedSelectors: [old, eros],
    }));
    render(<H3Workspace apiClient={api} capabilityClient={{
      getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!(),
    }} assets={[]} prompt="A calm lake" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)}
      onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    const model = await screen.findByRole("combobox", { name: "H3 generation model" });
    await waitFor(() => expect(model).toHaveValue("gmd_eros"));
    await user.selectOptions(model, "gmd_old");
    expect(model).toHaveValue("gmd_old");
  });

  it("writes the selected generation model into workflowControls.generation_model_id", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const modelRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "model"],
      pipelinePresetIds: [],
      modelIds: ["gmd_fake_h3_fl2va"],
      adapterIds: [],
      adapterOptions: [],
      modelOptions: [{ id: "gmd_fake_h3_fl2va", label: "minimax_h3_fl2va_pruned_int8_convrot.safetensors" }],
      stageControls: [],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [{ workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: modelRegistry }],
      verification: "fake" as const,
      controlRegistry: modelRegistry,
    }));
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 generation model" }), "gmd_fake_h3_fl2va");
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.generation_model_id).toBe("gmd_fake_h3_fl2va");
  });

  it("clears an invalid generation model when switching Base / Reference purpose", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    const baseRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "model"],
      pipelinePresetIds: [],
      modelIds: ["gmd_fake_h3_fl2va"],
      adapterIds: [],
      adapterOptions: [],
      modelOptions: [{ id: "gmd_fake_h3_fl2va", label: "minimax_h3_fl2va_pruned_int8_convrot.safetensors" }],
      stageControls: [],
    };
    const referenceRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "model"],
      pipelinePresetIds: [],
      modelIds: ["gmd_fake_h3_ref2va"],
      adapterIds: [],
      adapterOptions: [],
      modelOptions: [{ id: "gmd_fake_h3_ref2va", label: "minimax_h3_ref2va_pruned_nvfp4.safetensors" }],
      stageControls: [],
    };
    api.getRuntime = vi.fn(async () => ({
      workspaceId: "wsp_fake_h3",
      projectId: "prj_fake_h3",
      providerId: "fake-h3-provider",
      modelId: "h3-planner",
      selectorId: "wsl_fake_h3_base",
      verifiedSelectors: [
        { workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry },
        { workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"], controlRegistry: referenceRegistry },
      ],
      verification: "fake" as const,
      controlRegistry: baseRegistry,
    }));
    const createJob = vi.spyOn(api, "createJob");
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[{ label: "Test reference", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_h3_0001" }]} prompt="A calm subject walks through warm evening light" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
    await user.selectOptions(await screen.findByRole("combobox", { name: "H3 generation model" }), "gmd_fake_h3_fl2va");
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    const select = await screen.findByRole("combobox", { name: "H3 generation model" });
    expect(select).toHaveValue("");
    expect(within(select).queryByRole("option", { name: "minimax_h3_fl2va_pruned_int8_convrot.safetensors" })).not.toBeInTheDocument();
    expect(within(select).getByRole("option", { name: "minimax_h3_ref2va_pruned_nvfp4.safetensors" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /Plan H3/i }));
    await screen.findByText("Plan ready");
    expect(createJob.mock.calls[0]?.[0].workflowControls?.generation_model_id).toBeNull();
  });

  it("offers Motion graphics in Base style order and hides it for Reference", async () => {
    const user = userEvent.setup();
    renderH3();
    const style = await screen.findByRole("combobox", { name: "Video style" });
    const baseOptions = Array.from(style.querySelectorAll("option")).map((option) => option.textContent);
    expect(baseOptions.indexOf("Auto")).toBeLessThan(baseOptions.indexOf("Motion graphics"));
    expect(baseOptions.indexOf("Motion graphics")).toBeLessThan(baseOptions.indexOf("Cinematic"));
    await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
    const referenceStyle = screen.getByRole("combobox", { name: "Video style" });
    expect(within(referenceStyle).queryByRole("option", { name: "Motion graphics" })).not.toBeInTheDocument();
  });

  it("builds the deterministic Motion graphics envelope for Quick Plan", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const request = screen.getByRole("textbox", { name: "H3 natural-language request" });
    await user.clear(request);
    await user.type(request, "AI革命");
    await user.selectOptions(await screen.findByRole("combobox", { name: "Video style" }), "motion_graphics");
    expect(screen.getByText("短いテーマから、タイポ・図形・カット・SE/BGMまでH3向けに展開します。")).toBeInTheDocument();
    const planButton = screen.getAllByRole("button", { name: /Motion Graphicsを設計 · Generate prompt/ })[0];
    await waitFor(() => expect(planButton).toBeEnabled());
    await user.click(planButton);
    await screen.findByText("Plan ready");
    const naturalRequest = createJob.mock.calls.at(-1)?.[0].naturalRequest ?? "";
    expect(naturalRequest).toContain("creative_profile: motion_graphics_v1");
    expect(naturalRequest).toContain("target_beat_count:");
    expect(naturalRequest).toContain('primary_on_screen_text_exact: "AI革命"');
    expect(naturalRequest).toContain("Motion graphics contract:");
  });

  it("preserves the short Motion brief across Plan hydration without duplicating the profile", async () => {
    const user = userEvent.setup();
    const api = renderH3();
    const createJob = vi.spyOn(api, "createJob");
    const request = screen.getByRole("textbox", { name: "H3 natural-language request" });
    await user.clear(request);
    await user.type(request, "AI革命");
    await user.selectOptions(await screen.findByRole("combobox", { name: "Video style" }), "motion_graphics");
    await user.click(screen.getAllByRole("button", { name: /Motion Graphicsを設計 · Generate prompt/ })[0]);
    await screen.findByText("Plan ready");
    expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue("AI革命");
    expect(screen.queryByText("Prompt needs update")).not.toBeInTheDocument();
    await user.click(screen.getAllByRole("button", { name: /Motion Graphicsを設計 · Generate prompt/ })[0]);
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(2));
    for (const call of createJob.mock.calls.slice(0, 2)) {
      const naturalRequest = call[0].naturalRequest;
      expect(naturalRequest.match(/creative_profile: motion_graphics_v1/g)?.length).toBe(1);
    }
    await user.click(screen.getByRole("tab", { name: /^Directed/ }));
    expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue("AI革命");
  });

  it("forces T2VA when Motion graphics is selected and resets it on non-T2VA", async () => {
    const user = userEvent.setup();
    renderH3();
    const mode = await screen.findByRole("combobox", { name: "H3 Base mode" });
    await user.selectOptions(mode, "I2VA");
    await user.selectOptions(screen.getByRole("combobox", { name: "Video style" }), "motion_graphics");
    expect(mode).toHaveValue("T2VA");
    expect(screen.getByRole("combobox", { name: "Video style" })).toHaveValue("motion_graphics");
    await user.selectOptions(mode, "I2VA");
    expect(screen.getByRole("combobox", { name: "Video style" })).toHaveValue("auto");
  });

  it("uses the Motion graphics Plan label", async () => {
    const user = userEvent.setup();
    renderH3();
    await user.selectOptions(await screen.findByRole("combobox", { name: "Video style" }), "motion_graphics");
    expect(screen.getAllByRole("button", { name: /Motion Graphicsを設計 · Generate prompt/ }).length).toBeGreaterThan(0);
  });

  it("keeps generated lifecycle when switching between normal styles", async () => {
    const user = userEvent.setup();
    renderH3();
    await plan(user);
    await user.selectOptions(screen.getByRole("combobox", { name: "Video style" }), "cinematic");
    expect(screen.getByText("Plan ready")).toBeInTheDocument();
  });

  it("clears a generated Motion plan when leaving the Motion style", async () => {
    const user = userEvent.setup();
    renderH3();
    const style = await screen.findByRole("combobox", { name: "Video style" });
    await user.selectOptions(style, "motion_graphics");
    const motionPlan = screen.getAllByRole("button", { name: /Motion Graphicsを設計 · Generate prompt/ })[0];
    await waitFor(() => expect(motionPlan).toBeEnabled());
    await user.click(motionPlan);
    await screen.findByText("Plan ready");
    await user.selectOptions(screen.getByRole("combobox", { name: "Video style" }), "cinematic");
    expect(screen.queryByText("Plan ready")).not.toBeInTheDocument();
    expect(screen.getByText("Motion graphics style changed; regenerate prompt")).toBeInTheDocument();
  });

  it("renders Japanese production chrome for advanced, result, and history surfaces", async () => {
    const user = userEvent.setup();
    renderH3();
    await plan(user);
    expect(screen.getByText("プラン準備完了")).toBeInTheDocument();
    expect(screen.getByText("H3高度構造")).toBeInTheDocument();
    expect(screen.getByText("履歴 / ギャラリー")).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "成果物" })).toBeInTheDocument();
  });

  it("reports the durable h3p artifact to the shared Assistant boundary", async () => {
    const user = userEvent.setup();
    const api = createFakeH3ApiClient();
    let artifact: { id?: string; media?: string } | undefined;
    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="A durable H3 scene" setPrompt={vi.fn()} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} onAssistantArtifactChange={(id, media) => { artifact = id ? { id, media } : undefined; }} allowSimulation />);
    await user.click(await screen.findByRole("button", { name: /Plan H3/i }));
    await waitFor(() => expect(artifact?.id).toMatch(/^h3p_/));
    expect(artifact?.media).toBe("h3");
  });

  it("keeps the newest Assistant H3 plan when an older hydration resolves late", async () => {
    const api = createFakeH3ApiClient();
    const seed = await api.createJob({ kind: "base", mode: "T2VA", naturalRequest: "Old H3 scene", assetBindings: [], providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: "h3g_fake_base_0001", workflowControls: defaultH3WorkflowControls(), idempotencyKey: "assistant-race-job" });
    await api.getJob(seed.id);
    const completed = await api.getJob(seed.id);
    const sourcePlan = await api.getPlan(completed.planId!);
    const newerPlan: H3Plan = { ...sourcePlan, naturalRequest: "New H3 scene", content: sourcePlan.content.kind === "h3_base" ? { ...sourcePlan.content, integrated_multimodal_description: "new typed content" } : sourcePlan.content, englishPrompt: "new typed content", updatedAt: "2026-08-30T00:00:02Z" };
    const artifact = (checksum: string): AssistantArtifact => ({ artifactId: sourcePlan.id, workspaceId: sourcePlan.workspaceId, projectId: sourcePlan.projectId, media: "h3", currentRevisionId: `h3r_${checksum.slice(0, 12)}`, currentRevisionChecksum: checksum, currentRevision: { revisionId: `h3r_${checksum.slice(0, 12)}`, artifactId: sourcePlan.id, workspaceId: sourcePlan.workspaceId, projectId: sourcePlan.projectId, media: "h3", canonicalPrompt: sourcePlan.content as unknown as Record<string, unknown>, references: [], settings: {}, revision: 1, parentRevisionId: null, source: "baseline", checksum, createdAt: sourcePlan.createdAt }, revisions: [], references: [], settings: {}, outputIds: [], createdAt: sourcePlan.createdAt });
    const firstArtifact = artifact("a".repeat(64));
    const secondArtifact = artifact("b".repeat(64));
    const pending: Array<(plan: H3Plan) => void> = [];
    api.getPlan = vi.fn(() => new Promise<H3Plan>((resolve) => pending.push(resolve)));
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }, assets: [], prompt: "placeholder", setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), assistantArtifact: firstArtifact, allowSimulation: true };
    const view = render(<H3Workspace {...props} />);
    await waitFor(() => expect(pending.length).toBeGreaterThanOrEqual(1));
    view.rerender(<H3Workspace {...props} assistantArtifact={secondArtifact} />);
    await waitFor(() => expect(pending.length).toBeGreaterThanOrEqual(2));
    pending[0](sourcePlan);
    await Promise.resolve();
    expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue("placeholder");
    pending[1](newerPlan);
    await waitFor(() => expect(screen.getByRole("textbox", { name: "H3 natural-language request" })).toHaveValue("New H3 scene"));
  });

  it("does not let delayed artifact-plan hydration replace a newly queued job", async () => {
    const api = createFakeH3ApiClient();
    const artifactId = "pdr_h3_delayed_artifact";
    const seed = await api.createJob({ kind: "base", mode: "T2VA", naturalRequest: "Old linked H3 scene", assetBindings: [], providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: "h3g_fake_base_0001", workflowControls: defaultH3WorkflowControls(), idempotencyKey: "artifact-hydration-seed", promptDraftId: artifactId });
    await api.getJob(seed.id);
    const completed = await api.getJob(seed.id);
    const oldPlan = await api.getPlan(completed.planId!);
    let resolvePlans: ((plans: H3Plan[]) => void) | undefined;
    const pendingPlans = new Promise<H3Plan[]>((resolve) => { resolvePlans = resolve; });
    api.listPlansForArtifact = vi.fn(() => pendingPlans);
    const createJob = vi.spyOn(api, "createJob");
    const setPrompt = vi.fn();
    const primaryGenerateRef: { current?: () => void | Promise<void> } = {};

    render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="New linked H3 scene" setPrompt={setPrompt} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} creationArtifactId={artifactId} creationArtifactRevisionId="prv_h3_delayed_current" creationArtifactRevisionChecksum={"c".repeat(64)} primaryGenerateRef={primaryGenerateRef} consolidatedPrimary allowSimulation />);
    await waitFor(() => expect(screen.getByRole("button", { name: /^Generate/ })).toBeEnabled());
    await primaryGenerateRef.current?.();
    await waitFor(() => expect(createJob).toHaveBeenCalledWith(expect.objectContaining({ naturalRequest: "New linked H3 scene", promptDraftId: artifactId })));
    await act(async () => { resolvePlans?.([oldPlan]); await pendingPlans; });

    expect(setPrompt).not.toHaveBeenCalledWith("Old linked H3 scene");
  });

  it.each([true, false])("preserves saved state while author selection hydrates (matching scope: %s)", async (matchingScope) => {
    const api = createFakeH3ApiClient();
    const artifactId = "pdr_selector_restore";
    const seed = await api.createJob({ kind: "base", mode: "I2VA", naturalRequest: "Scene", assetBindings: [], providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: "h3g_fake_base_0001", workflowControls: { ...defaultH3WorkflowControls(), generation_model_id: "gmd_author" }, idempotencyKey: "selector-restore", promptDraftId: artifactId });
    await api.getJob(seed.id); const completed = await api.getJob(seed.id);
    const linked = await api.getPlan(completed.planId!);
    api.listPlansForArtifact = vi.fn(async () => [linked]);
    const registry = (model: string): H3ControlRegistry => ({ supportedControls: ["model"], pipelinePresetIds: [], modelIds: [model], adapterIds: [], adapterOptions: [], stageControls: [] });
    api.getRuntime = vi.fn(async () => ({ workspaceId: linked.workspaceId, projectId: linked.projectId, providerId: "fake-h3-provider", modelId: "h3-planner", verification: "fake" as const, verifiedSelectors: [
      { workflowSelectorId: "wsl_native", label: "Native", supportedPurposes: ["h3_base"], controlRegistry: registry("gmd_native") },
      { workflowSelectorId: "wsl_author", label: "Author", supportedPurposes: ["h3_base"], supportedModes: ["I2VA"], controlRegistry: registry("gmd_author") },
    ] }));
    let resolveApplication!: (value: Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>) => void;
    api.getApplicationForRun = vi.fn(() => new Promise<Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>>((resolve) => { resolveApplication = resolve; }));
    const state = vi.fn();
    const stage = { id: artifactId, latestOutput: { runId: "run_saved" } } as NonNullable<React.ComponentProps<typeof H3Workspace>["stageArtifact"]>;
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }, assets: [], prompt: "Scene", setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), creationArtifactId: artifactId, stageArtifact: stage, onCurrentCreationStateChange: state, allowSimulation: true };
    const view = render(<H3Workspace {...props} creationArtifactSettings={{}} />);
    await waitFor(() => expect(api.getApplicationForRun).toHaveBeenCalled());
    const currentState = () => state.mock.lastCall?.[0].settings as Record<string, unknown>;
    expect(currentState()).not.toHaveProperty("h3_workflow_selector_id");
    expect(currentState()).not.toHaveProperty("h3_generation_model_id");
    await act(async () => resolveApplication({ workspaceId: matchingScope ? linked.workspaceId : "wsp_other", projectId: linked.projectId, workflowSelectorId: "wsl_author" } as Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>));
    if (matchingScope) {
      await waitFor(() => expect(currentState()).toEqual(expect.objectContaining({ h3_workflow_selector_id: "wsl_author", h3_generation_model_id: "gmd_author" })));
      const saved = { ...currentState() };
      view.unmount(); state.mockClear();
      render(<H3Workspace {...props} creationArtifactSettings={saved} />);
      await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 I2VA workflow" })).toHaveValue("wsl_author"));
      expect(currentState()).toEqual(expect.objectContaining({ h3_workflow_selector_id: "wsl_author", h3_generation_model_id: "gmd_author" }));
    }
    else expect(currentState()).not.toHaveProperty("h3_workflow_selector_id");
  });

  it.each(["missing", "rejected", "unregistered", "delayed"])("saves an explicit selection after %s recovery", async (failure) => {
    const api = createFakeH3ApiClient();
    const artifactId = "pdr_failed_selector_restore";
    const seed = await api.createJob({ kind: "base", mode: "I2VA", naturalRequest: "Scene", assetBindings: [], providerId: "fake-h3-provider", modelId: "h3-planner", guideRevisionId: "h3g_fake_base_0001", workflowControls: { ...defaultH3WorkflowControls(), generation_model_id: "gmd_native" }, idempotencyKey: "failed-selector-restore", promptDraftId: artifactId });
    await api.getJob(seed.id); const completed = await api.getJob(seed.id);
    const linked = await api.getPlan(completed.planId!);
    api.listPlansForArtifact = vi.fn(async () => [linked]);
    const registry = (model: string): H3ControlRegistry => ({ supportedControls: ["model"], pipelinePresetIds: [], modelIds: [model], modelOptions: [{ id: model, label: model }], adapterIds: [], adapterOptions: [], stageControls: [] });
    api.getRuntime = vi.fn(async () => ({ workspaceId: linked.workspaceId, projectId: linked.projectId, providerId: "fake-h3-provider", modelId: "h3-planner", verification: "fake" as const, verifiedSelectors: [
      { workflowSelectorId: "wsl_native", label: "Native", supportedPurposes: ["h3_base"], controlRegistry: registry("gmd_native") },
      { workflowSelectorId: "wsl_author", label: "Author", supportedPurposes: ["h3_base"], supportedModes: ["I2VA"], controlRegistry: registry("gmd_author") },
    ] }));
    let resolveDelayed!: (value: Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>) => void;
    api.getApplicationForRun = vi.fn(async () => {
      if (failure === "rejected") throw new Error("unavailable");
      if (failure === "delayed") return new Promise<Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>>((resolve) => { resolveDelayed = resolve; });
      return failure === "unregistered" ? { workspaceId: linked.workspaceId, projectId: linked.projectId, workflowSelectorId: "wsl_unknown" } as Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>> : undefined;
    });
    const state = vi.fn();
    const stage = { id: artifactId, latestOutput: { runId: "run_saved" } } as NonNullable<React.ComponentProps<typeof H3Workspace>["stageArtifact"]>;
    const props = { apiClient: api, capabilityClient: { getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }, assets: [], prompt: "Scene", setPrompt: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), creationArtifactId: artifactId, stageArtifact: stage, onCurrentCreationStateChange: state, allowSimulation: true };
    const view = render(<H3Workspace {...props} creationArtifactSettings={{}} />);
    await waitFor(() => expect(api.getApplicationForRun).toHaveBeenCalled());
    const currentState = () => state.mock.lastCall?.[0].settings as Record<string, unknown>;
    expect(currentState()).not.toHaveProperty("h3_workflow_selector_id");
    const user = userEvent.setup();
    const select = await screen.findByRole("combobox", { name: "H3 I2VA workflow" });
    await user.selectOptions(select, "wsl_author");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 generation model" }), "gmd_author");
    if (failure === "delayed") await act(async () => resolveDelayed({ workspaceId: linked.workspaceId, projectId: linked.projectId, workflowSelectorId: "wsl_native" } as Awaited<ReturnType<NonNullable<H3ApiClient["getApplicationForRun"]>>>));
    await waitFor(() => expect(currentState()).toEqual(expect.objectContaining({ h3_workflow_selector_id: "wsl_author", h3_generation_model_id: "gmd_author" })));
    await user.selectOptions(select, "wsl_native");
    await user.selectOptions(screen.getByRole("combobox", { name: "H3 generation model" }), "gmd_native");
    await waitFor(() => expect(currentState()).toEqual(expect.objectContaining({ h3_workflow_selector_id: "wsl_native", h3_generation_model_id: "gmd_native" })));
    const saved = { ...currentState() };
    view.unmount(); state.mockClear();
    render(<H3Workspace {...props} creationArtifactSettings={saved} />);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 I2VA workflow" })).toHaveValue("wsl_native"));
    expect(currentState()).toEqual(expect.objectContaining({ h3_workflow_selector_id: "wsl_native", h3_generation_model_id: "gmd_native" }));
  });

  describe("Character Swap", () => {
    const characterSwapPresetId = "ppl_h3_character_swap_v1";
    const characterSwapRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "strength", "denoise", "seed", "reference_strength", "pipeline_preset", "model", "adapter"],
      pipelinePresetIds: ["ppl_h3_generic", characterSwapPresetId],
      modelIds: ["gmd_fake_h3_ref2va"],
      adapterIds: ["wad_fake_h3_character_swap"],
      adapterOptions: [{ id: "wad_fake_h3_character_swap", label: "h3_character_swap_pro4500_1000.safetensors" }],
      modelOptions: [{ id: "gmd_fake_h3_ref2va", label: "minimax_h3_ref2va_pruned_nvfp4.safetensors" }],
      semanticPresets: [{
        id: characterSwapPresetId,
        kind: "character_swap",
        label: "Character Swap",
        adapterId: "wad_fake_h3_character_swap",
        generationModelId: "gmd_fake_h3_ref2va",
        defaultStrength: 1.0,
        recommendedDurationSeconds: 5,
        sourceAudioPreserved: false,
      }],
      stageControls: [],
    };

    const baseRegistry: H3ControlRegistry = {
      supportedControls: ["variation", "strength", "denoise", "seed"],
      pipelinePresetIds: ["ppl_h3_basic"],
      modelIds: ["gmd_fake_h3_base"],
      adapterIds: [],
      adapterOptions: [],
      stageControls: [],
    };

    const characterSwapPicture: IdentityAssetInput = { label: "Character picture", role: "front", weight: 1, approved: true, traits: [], assetId: "ast_fake_cs_picture", mediaType: "picture", mimeType: "image/png", checksum: "a".repeat(64) };
    const characterSwapVideo: IdentityAssetInput = { label: "Source video", role: "profile", weight: 1, approved: true, traits: [], assetId: "ast_fake_cs_video", mediaType: "picture", mimeType: "video/mp4", checksum: "b".repeat(64) };

    function createCharacterSwapApi() {
      const api = createFakeH3ApiClient();
      api.getRuntime = vi.fn(async () => ({
        workspaceId: "wsp_fake_h3",
        projectId: "prj_fake_h3",
        providerId: "fake-h3-provider",
        modelId: "h3-planner",
        selectorId: "wsl_fake_h3_base",
        verifiedSelectors: [
          { workflowSelectorId: "wsl_fake_h3_base", supportedPurposes: ["h3_base"], controlRegistry: baseRegistry },
          { workflowSelectorId: "wsl_fake_h3_reference", supportedPurposes: ["h3_reference"], controlRegistry: characterSwapRegistry },
        ],
        verification: "verified" as const,
        controlRegistry: baseRegistry,
      }));
      return api;
    }

    function renderCharacterSwapWorkspace(assets: IdentityAssetInput[] = [characterSwapPicture, characterSwapVideo], extra?: { api?: ReturnType<typeof createFakeH3ApiClient>; assistantArtifact?: AssistantArtifact }) {
      const api = extra?.api ?? createCharacterSwapApi();
      render(<H3Workspace
        apiClient={api}
        capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }}
        assets={assets}
        prompt="Character swap test"
        setPrompt={vi.fn()}
        onManualGenerate={vi.fn(async () => undefined)}
        onOpenLibrary={vi.fn()}
        onOpenGallery={vi.fn()}
        assistantArtifact={extra?.assistantArtifact}
        allowSimulation
      />);
      return { api };
    }

    async function openCharacterSwap(user: ReturnType<typeof userEvent.setup>) {
      const tab = await screen.findByRole("tab", { name: "Character Swap" });
      await waitFor(() => expect(tab).toBeEnabled());
      await user.click(tab);
      await screen.findByLabelText("Character Swap Source Video");
    }

    function pipelinePresetValues() {
      const select = screen.getByRole("combobox", { name: "H3 pipeline preset" });
      return Array.from(select.querySelectorAll("option")).map((option) => (option as HTMLOptionElement).value);
    }

    it("shows Character Swap tab when verified selector has semantic preset", async () => {
      renderCharacterSwapWorkspace();
      await waitFor(() => expect(screen.getByRole("tab", { name: "Character Swap" })).toBeEnabled());
    });

    it("disables Character Swap tab when no semantic preset available", async () => {
      const api = createFakeH3ApiClient();
      render(<H3Workspace apiClient={api} capabilityClient={{ getAssistantCapabilities: () => api.getAssistantCapabilities!(), getRuntime: () => api.getRuntime!() }} assets={[]} prompt="test" setPrompt={vi.fn()} onManualGenerate={vi.fn(async () => undefined)} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} allowSimulation />);
      await waitFor(() => expect(screen.getByRole("tab", { name: "Character Swap" })).toBeDisabled());
    });

    it("shows Character Swap UI when Character Swap tab is clicked", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      expect(screen.getByLabelText("Character Swap Replacement Character")).toBeInTheDocument();
      expect(screen.getByLabelText("Character Swap target person / prompt")).toBeInTheDocument();
      expect(screen.queryByRole("combobox", { name: "H3 Reference workflow" })).not.toBeInTheDocument();
    });

    it("shows LoRA filename from adapter options", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      const loraLabel = screen.getByText((content, element) => {
        return element?.classList.contains("h3-mode-static") === true
          && content === "h3_character_swap_pro4500_1000.safetensors";
      });
      expect(loraLabel).toBeInTheDocument();
    });

    it("shows default LoRA strength of 1.0", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      expect(screen.getByLabelText("Character Swap LoRA strength")).toHaveValue(1);
    });

    it("disables Generate when required inputs missing", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace([characterSwapPicture]);
      await openCharacterSwap(user);
      const planButton = screen.getByRole("button", { name: /Plan H3/i });
      await waitFor(() => expect(planButton).toBeDisabled());
      expect(planButton).toHaveAttribute("aria-describedby", "h3-planning-blocked-reason");
      expect(document.getElementById("h3-planning-blocked-reason")).toHaveTextContent("必要な参照素材を選択してください。");
    });

    it("shows 4-5 second guidance text", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      expect(screen.getByText(/4〜5秒推奨/)).toBeInTheDocument();
    });

    it("shows source audio not guaranteed text", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      expect(screen.getByText(/元動画の音声をそのまま維持することは保証されません/)).toBeInTheDocument();
    });

    it("returns to normal controls when switching Character Swap to Base", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      expect(screen.getByRole("heading", { name: "Target person / Prompt" })).toBeInTheDocument();
      await user.click(screen.getByRole("tab", { name: /Base assistant/i }));
      expect(screen.getByRole("heading", { name: "Prompt" })).toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Target person / Prompt" })).not.toBeInTheDocument();
      expect(screen.queryByLabelText("Character Swap Source Video")).not.toBeInTheDocument();
    });

    it("returns to normal controls when switching Character Swap to Reference", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      await user.click(screen.getByRole("tab", { name: /Reference assistant/i }));
      expect(screen.getByRole("heading", { name: "Prompt" })).toBeInTheDocument();
      expect(screen.queryByRole("heading", { name: "Target person / Prompt" })).not.toBeInTheDocument();
      expect(screen.queryByLabelText("Character Swap Source Video")).not.toBeInTheDocument();
      expect(screen.getByText("References")).toBeInTheDocument();
      const advanced = document.querySelector<HTMLDetailsElement>(".h3-advanced")!;
      if (!advanced.open) await user.click(advanced.querySelector("summary")!);
      await waitFor(() => expect(screen.getByLabelText("H3 LoRA")).not.toBeDisabled());
      expect(screen.getByLabelText("H3 generation model")).not.toBeDisabled();
      await waitFor(() => expect(pipelinePresetValues()).toContain("ppl_h3_generic"));
      expect(pipelinePresetValues()).not.toContain("ppl_h3_character_swap_v1");
    });

    it("excludes semantic preset from generic pipeline preset dropdown", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await user.click(await screen.findByRole("tab", { name: /Reference assistant/i }));
      const advanced = document.querySelector<HTMLDetailsElement>(".h3-advanced")!;
      if (!advanced.open) await user.click(advanced.querySelector("summary")!);
      await waitFor(() => expect(pipelinePresetValues()).toContain("ppl_h3_generic"));
      expect(pipelinePresetValues()).not.toContain("ppl_h3_character_swap_v1");
    });

    it("disables H3 provider and H3 model selects while Character Swap is active", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      const advanced = document.querySelector<HTMLDetailsElement>(".h3-advanced")!;
      if (!advanced.open) await user.click(advanced.querySelector("summary")!);
      await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 provider" })).toBeDisabled());
      expect(screen.getByRole("combobox", { name: "H3 model" })).toBeDisabled();
    });

    it("posts Character Swap workflow pins when planning from Character Swap", async () => {
      const user = userEvent.setup();
      const { api } = renderCharacterSwapWorkspace();
      const createJob = vi.spyOn(api, "createJob");
      await openCharacterSwap(user);
      await waitFor(() => expect(screen.getByRole("button", { name: /Plan H3/i })).toBeEnabled());
      await user.click(screen.getByRole("button", { name: /Plan H3/i }));
      await waitFor(() => expect(createJob).toHaveBeenCalled());
      expect(createJob.mock.calls[0]?.[0].workflowControls).toEqual(expect.objectContaining({
        pipeline_preset_id: characterSwapPresetId,
        adapter_id: "wad_fake_h3_character_swap",
        generation_model_id: "gmd_fake_h3_ref2va",
        adapter_strength: 1.0,
      }));
    });

    it("does not expose continuation actions for confirmed Character Swap output", async () => {
      const user = userEvent.setup();
      renderCharacterSwapWorkspace();
      await openCharacterSwap(user);
      await user.click(screen.getByRole("button", { name: /Plan H3/i }));
      await screen.findByText("Plan ready");
      await user.click(screen.getByRole("button", { name: "Preview" }));
      await user.click(screen.getByRole("button", { name: "Validate" }));
      await screen.findByText("Validation passed");
      await user.click(screen.getByRole("button", { name: "Apply immutable revision" }));
      await screen.findByText(/Immutable revision - v1/i);
      await user.click(screen.getByRole("button", { name: /Prepare verified H3 workflow/i }));
      await user.click(await screen.findByRole("button", { name: /Confirm H3 workflow/i }));
      await waitFor(() => expect(screen.getByText(/queue action recorded/i)).toBeInTheDocument());

      expect(screen.queryByRole("button", { name: "Extend" })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: "Use as reference" })).not.toBeInTheDocument();
      expect(screen.getByText(/Character Swap output cannot be extended or used as a reference/)).toBeInTheDocument();
    });

    it("restores Character Swap UI when rehydrating plan with character swap preset", async () => {
      const api = createCharacterSwapApi();
      const seed = await api.createJob({
        kind: "reference",
        naturalRequest: "Character swap scene",
        assetBindings: [
          { label: "<Video 1>", role: "reference", mediaType: "video", sourceId: "ast_fake_cs_video", sourceChecksum: "b".repeat(64), sourceType: "asset" },
          { label: "<Picture 1>", role: "reference", mediaType: "picture", sourceId: "ast_fake_cs_picture", sourceChecksum: "a".repeat(64), sourceType: "asset" },
        ],
        providerId: "fake-h3-provider",
        modelId: "h3-planner",
        guideRevisionId: "h3g_fake_reference_001",
        workflowControls: { ...defaultH3WorkflowControls(), pipeline_preset_id: characterSwapPresetId },
        idempotencyKey: "character-swap-plan",
      });
      await api.getJob(seed.id);
      const completed = await api.getJob(seed.id);
      const plan = await api.getPlan(completed.planId!);
      const artifact: AssistantArtifact = {
        artifactId: plan.id,
        workspaceId: plan.workspaceId,
        projectId: plan.projectId,
        media: "h3",
        currentRevisionId: `h3r_${plan.id.slice(0, 12)}`,
        currentRevisionChecksum: "c".repeat(64),
        currentRevision: {
          revisionId: `h3r_${plan.id.slice(0, 12)}`,
          artifactId: plan.id,
          workspaceId: plan.workspaceId,
          projectId: plan.projectId,
          media: "h3",
          canonicalPrompt: plan.content as unknown as Record<string, unknown>,
          references: [],
          settings: {},
          revision: 1,
          parentRevisionId: null,
          source: "baseline",
          checksum: "c".repeat(64),
          createdAt: plan.createdAt,
        },
        revisions: [],
        references: [],
        settings: {},
        outputIds: [],
        createdAt: plan.createdAt,
      };

      renderCharacterSwapWorkspace([characterSwapPicture, characterSwapVideo], { api, assistantArtifact: artifact });
      await waitFor(() => expect(screen.getByLabelText("Character Swap Source Video")).toBeInTheDocument());
      expect(screen.getByLabelText("Character Swap target person / prompt")).toBeInTheDocument();
    });
  });
});

import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AssistantRevisionSheet } from "./AssistantRevisionSheet";
import { createFakeAssistantEditingApiClient } from "./api/assistantEditingClient";

describe("AssistantRevisionSheet", () => {
  beforeEach(() => { sessionStorage.clear(); localStorage.clear(); });

  it("updates the current revision directly and keeps generation separate", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    const createProposal = vi.spyOn(client, "createProposal");
    const applyProposal = vi.spyOn(client, "applyProposal");
    const onArtifactChange = vi.fn();
    render(<AssistantRevisionSheet client={client} artifactId="pdr_fake_artifact" media="image" onArtifactChange={onArtifactChange} />);

    expect(await screen.findByText(/Revision 1/)).toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "make the light warmer");
    await user.click(screen.getByRole("button", { name: "Update prompt" }));

    expect(await screen.findByText(/Prompt updated\. Generate remains a separate action\./)).toBeInTheDocument();
    expect(screen.getByText(/Revision 2/)).toBeInTheDocument();
    expect(createProposal).toHaveBeenCalledTimes(1);
    expect(applyProposal).toHaveBeenCalledTimes(1);
    expect(applyProposal).toHaveBeenCalledWith(
      expect.stringMatching(/^aps_fake_/),
      expect.objectContaining({
        expectedBaseRevisionId: expect.stringMatching(/^crv_fake_/),
        expectedBaseRevisionChecksum: expect.any(String),
      }),
    );
    expect(onArtifactChange.mock.lastCall?.[0]).toMatchObject({ currentRevision: { revision: 2 } });
    expect(screen.queryByRole("button", { name: "Propose revision" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Apply revision" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Discard" })).not.toBeInTheDocument();
    expect(screen.queryByText(/proposal|review|awaiting apply/i)).not.toBeInTheDocument();
  });

  it("keeps Start Over behind an explicit safety confirmation", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    render(<AssistantRevisionSheet client={client} artifactId="pdr_start_over_artifact" media="image" />);

    await screen.findByText(/Revision 1/);
    await user.click(screen.getByRole("button", { name: "Start Over" }));
    expect(screen.getByRole("alert")).toHaveTextContent(/keeps previous revisions in history/i);
    expect(screen.getByRole("button", { name: "Confirm Start Over" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Confirm Start Over" }));
    await waitFor(() => expect(screen.getByText(/Revision 2/)).toBeInTheDocument());
    expect(screen.getByText(/Started a new baseline/)).toBeInTheDocument();
  });

  it("keeps the revision CAS guard when the prompt changes during an update", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    const applyStarted = vi.fn();
    let releaseApply!: () => void;
    const applyRelease = new Promise<void>((resolve) => { releaseApply = resolve; });
    const apply = client.applyProposal.bind(client);
    vi.spyOn(client, "applyProposal").mockImplementation(async (proposalId, input) => {
      applyStarted();
      await applyRelease;
      return apply(proposalId, input);
    });
    render(<AssistantRevisionSheet client={client} artifactId="pdr_cas_artifact" media="image" />);

    await screen.findByText(/Revision 1/);
    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "change the lighting");
    await user.click(screen.getByRole("button", { name: "Update prompt" }));
    await waitFor(() => expect(applyStarted).toHaveBeenCalledTimes(1));

    const current = await client.getArtifact("pdr_cas_artifact");
    await client.startOver("pdr_cas_artifact", {
      canonicalPrompt: current.currentRevision.canonicalPrompt,
      expectedRevisionId: current.currentRevisionId,
      expectedRevisionChecksum: current.currentRevisionChecksum,
    });
    releaseApply();
    expect(await screen.findByRole("alert")).toHaveTextContent(/reload|changed/i);
  });

  it("rehydrates the active session after a remount without exposing proposal state", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    const view = render(<AssistantRevisionSheet client={client} artifactId="pdr_reload_artifact" media="image" />);

    await screen.findByText(/Revision 1/);
    await user.click(screen.getByRole("button", { name: "Start Chat" }));
    await waitFor(() => expect(screen.getByText("Active chat")).toBeInTheDocument());
    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "warm the light");
    await user.click(screen.getByRole("button", { name: "Update prompt" }));
    await screen.findByText(/Prompt updated/);

    view.unmount();
    render(<AssistantRevisionSheet client={client} artifactId="pdr_reload_artifact" media="image" />);
    expect(await screen.findByText(/Revision 2/)).toBeInTheDocument();
    expect(screen.getByText("Active chat")).toBeInTheDocument();
    expect(screen.queryByText(/proposal|review|awaiting apply|discard/i)).not.toBeInTheDocument();
  });
});


describe("保存済み会話の再接続", () => {
  beforeEach(() => { sessionStorage.clear(); localStorage.clear(); });

  it("ブラウザhintがなくても既存Sessionと発言を回収し新規作成しない", async () => {
    const client = createFakeAssistantEditingApiClient();
    const artifactId = "pdr_recovery_artifact";
    const session = await client.createSession({ artifactId });
    const artifact = await client.getArtifact(artifactId);
    await client.createProposal({ sessionId: session.sessionId, instruction: "Keep the synthetic adult smiling", baseRevisionId: artifact.currentRevisionId, baseRevisionChecksum: artifact.currentRevisionChecksum, idempotencyKey: "recovery-proposal" });
    client.getLatestSession = vi.fn(async () => client.getSession(session.sessionId));
    const create = vi.spyOn(client, "createSession");
    render(<AssistantRevisionSheet client={client} artifactId={artifactId} media="image" />);
    expect(await screen.findByText("Keep the synthetic adult smiling")).toBeInTheDocument();
    expect(client.getLatestSession).toHaveBeenCalledWith(artifactId);
    expect(create).not.toHaveBeenCalled();
    expect(localStorage.getItem(`generation-studio:assistant-session:${artifactId}`)).toBe(session.sessionId);
  });

  it("失敗したhydrateでも会話hintを保持しReconnectで回収する", async () => {
    const client = createFakeAssistantEditingApiClient();
    const artifactId = "pdr_reconnect_artifact";
    const session = await client.createSession({ artifactId });
    const key = `generation-studio:assistant-session:${artifactId}`;
    localStorage.setItem(key, session.sessionId);
    vi.spyOn(client, "getSession").mockRejectedValueOnce(new Error("Synthetic temporary disconnect"));
    render(<AssistantRevisionSheet client={client} artifactId={artifactId} media="image" />);
    await screen.findByText(/Reconnect to recover the saved history/);
    expect(localStorage.getItem(key)).toBe(session.sessionId);
    fireEvent.click(screen.getByRole("button", { name: "Reconnect" }));
    expect(await screen.findByText("Active chat")).toBeInTheDocument();
    expect(localStorage.getItem(key)).toBe(session.sessionId);
  });

  it("別作品へ移動後の遅い応答が元作品の会話hintを削除しない", async () => {
    const client = createFakeAssistantEditingApiClient();
    const artifactId = "pdr_delayed_history";
    const session = await client.createSession({ artifactId });
    const hydrated = await client.getSession(session.sessionId);
    const key = `generation-studio:assistant-session:${artifactId}`;
    localStorage.setItem(key, session.sessionId);
    let finish!: (value: typeof hydrated) => void;
    const pending = new Promise<typeof hydrated>(resolve => { finish = resolve; });
    const read = vi.spyOn(client, "getSession").mockImplementationOnce(() => pending);
    const view = render(<AssistantRevisionSheet client={client} artifactId={artifactId} media="image" />);
    await waitFor(() => expect(read).toHaveBeenCalledTimes(1));
    view.rerender(<AssistantRevisionSheet client={client} artifactId="pdr_other_history" media="image" />);
    await screen.findByText(/Revision 1/);
    finish(hydrated);
    await waitFor(() => expect(screen.queryByText("Active chat")).not.toBeInTheDocument());
    expect(localStorage.getItem(key)).toBe(session.sessionId);
    view.rerender(<AssistantRevisionSheet client={client} artifactId={artifactId} media="image" />);
    expect(await screen.findByText("Active chat")).toBeInTheDocument();
  });
});

describe("AssistantRevisionSheet Prompt LLM selection", () => {
  it("consumes remote consent before Stop and requires approval for a different instruction", async () => {
    const client = createFakeAssistantEditingApiClient();
    const create = vi.spyOn(client, "createProposal").mockImplementation(() => new Promise(() => {}));
    const capabilityClient = { getAssistantCapabilities: vi.fn().mockResolvedValue([{ key: "remote:model", label: "Synthetic model", enabled: true, verification: "configured", configured: true, available: true, providerId: "remote", modelId: "model", requiresExternalEgress: true, models: [{ id: "model", capabilities: ["image_prompt"] }] }]) };
    render(<AssistantRevisionSheet client={client} capabilityClient={capabilityClient} artifactId="pdr_stop_consent" media="image" />);
    await screen.findByText(/Revision 1/);
    await waitFor(() => expect(screen.getByRole("combobox", { name: "Assistant Prompt LLM" })).toHaveTextContent(/Synthetic model/));
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "First request" } });
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("checkbox")).not.toBeChecked();
    fireEvent.click(screen.getByRole("button", { name: "Stop" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "Different request" } });
    expect(screen.getByRole("button", { name: "Update prompt" })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    expect(create).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "Edited request" } });
    expect(screen.getByRole("checkbox")).not.toBeChecked();
  });
  it("uses a configured remote model only after per-turn approval and restores the durable selection", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    const createProposal = vi.spyOn(client, "createProposal");
    const capabilityClient = {
      async getAssistantCapabilities() {
        return [
          {
            key: "llp_deepinfra_cloud",
            label: "DeepInfra",
            enabled: true,
            verification: "configured" as const,
            configured: true,
            available: true,
            status: "configured" as const,
            providerId: "llp_deepinfra_cloud",
            requiresExternalEgress: true,
            supportsCostBudget: true,
            defaultMaxCostMicros: 10_000,
            models: [],
          },
          {
            key: "llp_deepinfra_cloud:lmd_deepseek_v4_flash_0731",
            label: "DeepSeek V4 Flash 0731",
            enabled: true,
            verification: "configured" as const,
            default: true,
            configured: true,
            available: true,
            status: "configured" as const,
            providerId: "llp_deepinfra_cloud",
            modelId: "lmd_deepseek_v4_flash_0731",
            requiresExternalEgress: true,
            supportsCostBudget: true,
            defaultMaxCostMicros: 10_000,
            models: [{
              id: "lmd_deepseek_v4_flash_0731",
              label: "DeepSeek V4 Flash 0731",
              enabled: true,
              verification: "configured" as const,
              configured: true,
              available: true,
              status: "configured" as const,
              capabilities: ["structured_output", "image_prompt"],
            }],
          },
        ];
      },
    };

    const view = render(<AssistantRevisionSheet client={client} capabilityClient={capabilityClient} artifactId="pdr_remote_selection" media="image" />);
    const selector = await screen.findByRole("combobox", { name: "Assistant Prompt LLM" });
    await waitFor(() => expect(selector).toHaveTextContent(/DeepSeek V4 Flash 0731 · DeepInfra/));

    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "make the lighting warmer");
    const update = screen.getByRole("button", { name: "Update prompt" });
    expect(update).toBeDisabled();

    await user.click(screen.getByRole("checkbox", { name: /configured remote Prompt LLM/i }));
    expect(update).toBeEnabled();
    await user.click(update);

    await screen.findByText(/Prompt updated/);
    expect(createProposal).toHaveBeenCalledWith(expect.objectContaining({
      providerId: "llp_deepinfra_cloud",
      modelId: "lmd_deepseek_v4_flash_0731",
      externalEgressApproved: true,
      maxCostMicros: 10_000,
    }), expect.objectContaining({ signal: expect.any(AbortSignal) }));

    view.unmount();
    render(<AssistantRevisionSheet client={client} capabilityClient={capabilityClient} artifactId="pdr_remote_selection" media="image" />);
    expect(await screen.findByRole("combobox", { name: "Assistant Prompt LLM" })).toHaveTextContent(/DeepSeek V4 Flash 0731 · DeepInfra/);
    expect(screen.getByRole("checkbox", { name: /configured remote Prompt LLM/i })).not.toBeChecked();
  });

  it("shows a dynamic unavailable reason for a missing Heretic profile without disabling sibling models", async () => {
    const client = createFakeAssistantEditingApiClient();
    const capabilityClient = {
      getAssistantCapabilities: vi.fn(async () => [
        {
          key: "llp_local_openai",
          label: "Local LLM",
          enabled: true,
          verification: "configured" as const,
          configured: true,
          available: true,
          providerId: "llp_local_openai",
          models: [{ id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, verification: "configured" as const, configured: true, available: true, capabilities: ["image_prompt"] }],
        },
        {
          key: "llp_local_openai:lmd_qwen3_8_27b",
          label: "Qwen3.8-27B",
          enabled: true,
          verification: "configured" as const,
          configured: true,
          available: true,
          default: true,
          status: "available" as const,
          providerId: "llp_local_openai",
          modelId: "lmd_qwen3_8_27b",
          models: [{ id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, verification: "configured" as const, configured: true, available: true, capabilities: ["image_prompt"] }],
        },
        {
          key: "llp_local_openai:lmd_qwen3_8_27b_heretic_uncensored",
          label: "Qwen3.8-27B Heretic",
          enabled: true,
          verification: "configured" as const,
          configured: true,
          available: false,
          status: "unavailable" as const,
          reason: "Heretic profile is not available in this runtime.",
          providerId: "llp_local_openai",
          modelId: "lmd_qwen3_8_27b_heretic_uncensored",
          models: [{ id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen3.8-27B Heretic", enabled: true, verification: "configured" as const, configured: true, available: false, status: "unavailable" as const, reason: "Heretic profile is not available in this runtime.", capabilities: ["image_prompt"] }],
        },
      ]),
    };
    render(<AssistantRevisionSheet client={client} capabilityClient={capabilityClient} artifactId="pdr_heretic_reason" media="image" />);

    const user = userEvent.setup();
    const selector = await screen.findByRole("combobox", { name: "Assistant Prompt LLM" });
    await user.click(selector);
    const heretic = await screen.findByRole("option", { name: /Qwen3\.8-27B Heretic/ });
    expect(heretic).toHaveAttribute("aria-disabled", "true");
    expect(heretic).toHaveTextContent("Heretic profile is not available in this runtime.");
    expect(screen.getByRole("option", { name: /Qwen3\.8-27B · Local LLM/ })).not.toHaveAttribute("aria-disabled", "true");
    expect(selector).toHaveTextContent(/Qwen3\.8-27B · Local LLM/);
  });

  it("does not auto-select a runnable Heretic sibling, but allows explicit Heretic selection", async () => {
    const user = userEvent.setup();
    const client = createFakeAssistantEditingApiClient();
    const createProposal = vi.spyOn(client, "createProposal");
    const modelCapabilities = [
      {
        key: "llp_local_openai",
        label: "Local LLM",
        enabled: true,
        verification: "configured" as const,
        configured: true,
        available: true,
        providerId: "llp_local_openai",
        providerKind: "local_openai",
        models: [{ id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, verification: "configured" as const, configured: true, available: false, capabilities: ["image_prompt"] }],
      },
      {
        key: "llp_local_openai:lmd_qwen3_8_27b",
        label: "Qwen3.8-27B",
        enabled: true,
        verification: "configured" as const,
        default: true,
        configured: true,
        available: false,
        status: "unavailable" as const,
        providerId: "llp_local_openai",
        modelId: "lmd_qwen3_8_27b",
        providerKind: "local_openai",
        models: [{ id: "lmd_qwen3_8_27b", label: "Qwen3.8-27B", enabled: true, verification: "configured" as const, configured: true, available: false, status: "unavailable" as const, capabilities: ["image_prompt"] }],
      },
      {
        key: "llp_local_openai:lmd_qwen3_8_27b_heretic_uncensored",
        label: "Qwen3.8-27B Heretic",
        enabled: true,
        verification: "configured" as const,
        configured: true,
        available: true,
        status: "available" as const,
        providerId: "llp_local_openai",
        modelId: "lmd_qwen3_8_27b_heretic_uncensored",
        providerKind: "local_openai",
        models: [{ id: "lmd_qwen3_8_27b_heretic_uncensored", label: "Qwen3.8-27B Heretic", enabled: true, verification: "configured" as const, configured: true, available: true, status: "available" as const, capabilities: ["image_prompt"] }],
      },
    ];
    render(<AssistantRevisionSheet client={client} capabilityClient={{ getAssistantCapabilities: vi.fn(async () => modelCapabilities) }} artifactId="pdr_heretic_manual" media="image" />);

    const selector = await screen.findByRole("combobox", { name: "Assistant Prompt LLM" });
    expect(selector).toHaveTextContent("Select a Prompt LLM");
    await user.click(selector);
    await user.click(await screen.findByRole("option", { name: /Qwen3\.8-27B Heretic/ }));
    expect(selector).toHaveTextContent(/Qwen3\.8-27B Heretic/);
    await user.type(screen.getByRole("textbox", { name: "Assistant instruction" }), "Keep the composition");
    await user.click(screen.getByRole("button", { name: "Update prompt" }));
    await screen.findByText(/Prompt updated/);
    expect(createProposal).toHaveBeenCalledWith(expect.objectContaining({ providerId: "llp_local_openai", modelId: "lmd_qwen3_8_27b_heretic_uncensored" }), expect.anything());
  });
});


describe("中央プレビューから既存Assistant/生成への接続", () => {
  it("画像参照保存後のrevisionで提案・CAS適用し、同じパネルから生成する", async () => {
    const client = createFakeAssistantEditingApiClient();
    const artifact = await client.getArtifact("pdr_preview");
    const prepare = vi.fn(async () => artifact);
    const generate = vi.fn(async () => undefined);
    const proposal = vi.spyOn(client, "createProposal");
    render(<AssistantRevisionSheet client={client} artifactId={artifact.artifactId} media="image" previewBinding={{ key: "source-a", label: "選択画像 · 512 × 512", prepare, generate, generateReady: true }} />);
    await screen.findByText(/Revision 1/);
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "表情を笑顔に変えて" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await screen.findByText(/Prompt updated/);
    expect(prepare).toHaveBeenCalledTimes(1);
    expect(proposal).toHaveBeenCalledWith(expect.objectContaining({ baseRevisionId: artifact.currentRevisionId, baseRevisionChecksum: artifact.currentRevisionChecksum }), expect.anything());
    fireEvent.click(screen.getByRole("button", { name: "現在の設定で生成" }));
    await waitFor(() => expect(generate).toHaveBeenCalledTimes(1));
  });
  it("選択変更中に届いた旧画像の提案を適用しない", async () => {
    const client = createFakeAssistantEditingApiClient();
    const artifact = await client.getArtifact("pdr_preview_stale");
    let release!: () => void;
    const original = client.createProposal.bind(client);
    vi.spyOn(client, "createProposal").mockImplementation(async input => { const proposal = await original(input); return new Promise(resolve => { release = () => resolve(proposal); }); });
    const apply = vi.spyOn(client, "applyProposal");
    const binding = { key: "source-a", label: "画像A", prepare: async () => artifact, generate: vi.fn(), generateReady: true };
    const view = render(<AssistantRevisionSheet client={client} artifactId={artifact.artifactId} previewBinding={binding} />);
    await screen.findByText(/Revision 1/);
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "笑顔に変えて" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await waitFor(() => expect(release).toBeDefined());
    view.rerender(<AssistantRevisionSheet client={client} artifactId={artifact.artifactId} previewBinding={{ ...binding, key: "source-b", label: "画像B" }} />);
    release();
    await waitFor(() => expect(screen.getByRole("button", { name: "Update prompt" })).toBeEnabled());
    expect(apply).not.toHaveBeenCalled();
  });
  it("unsupportedと参照保存409ではLLM・生成を開始しない", async () => {
    const client = createFakeAssistantEditingApiClient();
    const proposal = vi.spyOn(client, "createProposal");
    render(<AssistantRevisionSheet client={client} artifactId="pdr_blocked_preview" previewBinding={{ key: "source", label: "選択画像", prepare: async () => { throw new Error("revision conflict"); }, generate: vi.fn(), generateReady: false }} />);
    await screen.findByText(/Revision 1/);
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "修正して" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await screen.findByText("revision conflict");
    expect(proposal).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "現在の設定で生成" })).toBeDisabled();
  });
  it("参照保存後の不確かなproposal応答を同じkeyで再取得し二重適用しない", async () => {
    const client = createFakeAssistantEditingApiClient();
    const initial = await client.getArtifact("pdr_preview_retry");
    const baselineSession = await client.createSession({ artifactId: initial.artifactId });
    const baseline = await client.createProposal({ sessionId: baselineSession.sessionId, instruction: "参照を準備", baseRevisionId: initial.currentRevisionId, baseRevisionChecksum: initial.currentRevisionChecksum, idempotencyKey: "prepare" });
    await client.applyProposal(baseline.proposalId, { expectedBaseRevisionId: initial.currentRevisionId, expectedBaseRevisionChecksum: initial.currentRevisionChecksum, idempotencyKey: "prepare-apply" });
    const prepared = await client.getArtifact(initial.artifactId);
    vi.spyOn(client, "getArtifact").mockResolvedValueOnce(initial);
    const original = client.createProposal.bind(client);
    const proposals = vi.spyOn(client, "createProposal").mockImplementationOnce(async input => { await original(input); throw new Error("uncertain response"); });
    render(<AssistantRevisionSheet client={client} artifactId={initial.artifactId} previewBinding={{ key: "source", label: "選択画像", prepare: async () => prepared, generate: vi.fn(), generateReady: true }} />);
    await screen.findByText(/Revision 1/);
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "笑顔を保って" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await screen.findByText("uncertain response");
    await screen.findByText(/Revision 2/);
    fireEvent.click(screen.getByRole("button", { name: "Retry instruction" }));
    await screen.findByText(/Prompt updated/);
    expect(proposals).toHaveBeenCalledTimes(2);
    expect(proposals.mock.calls[0][0].idempotencyKey).toBe(proposals.mock.calls[1][0].idempotencyKey);
    expect(screen.getByText(/Revision 3/)).toBeInTheDocument();
  });
});

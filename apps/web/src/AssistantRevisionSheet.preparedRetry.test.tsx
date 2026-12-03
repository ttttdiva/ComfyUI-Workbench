import { useState } from "react";
import { env } from "node:process";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AssistantRevisionSheet } from "./AssistantRevisionSheet";
import { LLMWorkspace, type LLMWorkspaceProps } from "./LLMWorkspace";
import { createHttpAssistantEditingApiClient } from "./api/assistantEditingClient";
import { createHttpCreationArtifactsApiClient, type CreationArtifact, type CreationArtifactDraftState } from "./api/creationArtifactsClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeLLMApiClient } from "./api/llmClient";
import type { PreviewConversationBinding } from "./conversation/previewAdapter";

// 合成 HTTP server の起動を明示した時だけ、実 CAS と実 Composer を結合する。
describe.runIf(Boolean(env.WORKBENCH_RETRY_HTTP_URL))("準備済み request の回収と新しい送信", () => {
  it("課金同意の hydrate reset 後も同じ request を回収し、新しい設定は別 key で保存する", async () => {
    localStorage.clear(); sessionStorage.clear();
    const baseUrl = env.WORKBENCH_RETRY_HTTP_URL!;
    // JSDOM の AbortSignal は Node fetch と別 realm。停止は既存回帰で確認する。
    const serverFetch: typeof fetch = (url, init) => fetch(url, { ...init, signal: undefined });
    const creations = createHttpCreationArtifactsApiClient({ baseUrl, fetchImpl: serverFetch });
    const editing = createHttpAssistantEditingApiClient({ baseUrl, fetchImpl: serverFetch });
    editing.getCapabilities = undefined;
    const image = createFakeImageGenerationApiClient();
    const generate = vi.spyOn(image, "createGeneration");
    const initial = await creations.create({ media: "image", label: "Retry synthetic fixture", prompt: "A geometric room",
      settings: { image_model_selection_id: "ims_fake_novelai_v5_full", size_preset_id: "custom", width: 1280, height: 1280, accept_metered_generation: false }, idempotencyKey: `retry-fixture-${crypto.randomUUID()}` });
    const reloadCreation = async () => (await creations.list()).find(row => row.id === initial.id)!;
    const statsBefore = await fetch(`${baseUrl}/fixture/stats`).then(response => response.json());
    const originalProposal = editing.createProposal;
    const requests = vi.spyOn(editing, "createProposal").mockImplementationOnce(async (input, options) => {
      await originalProposal(input, options);
      throw new Error("uncertain response");
    });
    const saves = vi.fn(async (artifact: CreationArtifact, prompt: string, state?: CreationArtifactDraftState) => {
      const saved = await creations.save(artifact.id, { ...state, prompt, expectedRevisionId: artifact.revisionId,
        expectedRevisionChecksum: artifact.revisionChecksum, idempotencyKey: `retry-save-${crypto.randomUUID()}` });
      update(saved); return saved;
    });
    let update: (artifact: CreationArtifact) => void = () => undefined;
    const p: LLMWorkspaceProps = { apiClient: createFakeLLMApiClient(), imageGenerationApiClient: image,
      projectScopeKey: "retry-fixture", prompt: initial.prompt!, setPrompt: vi.fn(), onManualGenerate: vi.fn(), onOpenLibrary: vi.fn(),
      onOpenGallery: vi.fn(), patterns: [], renderProfiles: [], createSurface: "image-generate", subtab: "compose", allowSimulation: true };
    function Harness() {
      const [artifact, setArtifact] = useState(initial);
      const [binding, setBinding] = useState<PreviewConversationBinding>();
      update = setArtifact;
      return <><LLMWorkspace {...p} activeCreationArtifact={artifact} assistantEditingApiClient={editing}
        onCreationArtifactSave={saves} onPreviewConversationChange={setBinding} />
        <AssistantRevisionSheet client={editing} artifactId={artifact.id} previewBinding={binding}
          onArtifactChange={next => setArtifact(current => ({ ...current,
            prompt: String((next.currentRevision.canonicalPrompt as Record<string, unknown>).positive ?? current.prompt),
            revisionId: next.currentRevisionId, revisionChecksum: next.currentRevisionChecksum,
            revision: next.currentRevision.revision, settings: next.settings, references: next.references }))} /></>;
    }
    render(<Harness />);
    await screen.findByText(/Revision 1/);
    const consent = await screen.findByRole("checkbox", { name: /may consume Anlas/i });
    fireEvent.click(consent);
    expect(consent).toBeChecked();
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "Warm the light" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await waitFor(() => expect(screen.getByRole("alert").textContent).toBe("uncertain response"), { timeout: 10_000 });
    await waitFor(() => expect(consent).not.toBeChecked());
    expect(saves).toHaveBeenCalledTimes(1);
    expect(saves.mock.calls[0][2]?.settings?.accept_metered_generation).toBe(true);
    // 現在の controls を変えても Retry は以前の request を回収する。
    fireEvent.change(screen.getByRole("spinbutton", { name: "Custom width", hidden: true }), { target: { value: "1344" } });
    fireEvent.click(await screen.findByRole("button", { name: "Retry instruction" }));
    await screen.findByText(/Prompt updated/);
    expect(requests).toHaveBeenCalledTimes(2);
    expect(requests.mock.calls[1][0]).toEqual(requests.mock.calls[0][0]);
    expect(saves).toHaveBeenCalledTimes(1);
    expect(consent).not.toBeChecked();
    expect((await reloadCreation()).revision).toBe(3);
    const stats = await fetch(`${baseUrl}/fixture/stats`).then(response => response.json());
    expect(stats).toMatchObject({ save: statsBefore.save + 1, proposal: statsBefore.proposal + 2,
      apply: statsBefore.apply + 1, stored_proposals: statsBefore.stored_proposals + 1 });
    expect(generate).not.toHaveBeenCalled();
    // 新しい送信だけが現在の controls を保存し、新しい proposal key を発行する。
    await act(async () => { fireEvent.change(screen.getByRole("textbox", { name: /^Negative prompt$/i, hidden: true }), { target: { value: "synthetic negative change" } }); });
    fireEvent.change(screen.getByRole("textbox", { name: "Assistant instruction" }), { target: { value: "Warm the light" } });
    fireEvent.click(screen.getByRole("button", { name: "Update prompt" }));
    await waitFor(() => expect(requests).toHaveBeenCalledTimes(3));
    await screen.findByText(/Prompt updated/);
    expect(requests.mock.calls[2][0].idempotencyKey).not.toBe(requests.mock.calls[0][0].idempotencyKey);
    expect(requests.mock.calls[2][0].baseRevisionId).not.toBe(requests.mock.calls[0][0].baseRevisionId);
    expect(saves).toHaveBeenCalledTimes(2);
    expect(saves.mock.calls[1][2]?.negative).toBe("synthetic negative change");
    expect(saves.mock.calls[1][2]?.settings).toMatchObject({ accept_metered_generation: false });
    expect(generate).not.toHaveBeenCalled();
  }, 20_000);
});

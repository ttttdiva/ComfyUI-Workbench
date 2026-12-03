import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { LLMWorkspace } from "./LLMWorkspace";
import { createFakeAssistantEditingApiClient } from "./api/assistantEditingClient";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeH3ApiClient } from "./api/h3Client";
import { createFakeVideoApiClient } from "./api/videoClient";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import { createH3ProductionClient } from "./api/h3ProductionClient";
import { defaultPatterns } from "./CoreImage";
import type { AssistantCapability } from "./api/llmTypes";

describe("LLMWorkspace canonical boundaries", () => {
  it("exposes H3 Production from canonical Project Video and retains Single shot", async () => {
    const h3 = createFakeH3ApiClient();
    h3.production = createH3ProductionClient({ fetchImpl: vi.fn(async (url) => new Response(JSON.stringify(String(url).endsWith("/profiles") ? { ready: false, profiles: [], issues: [] } : []))) });
    const props = { apiClient: createFakeLLMApiClient(), h3ApiClient: h3, videoApiClient: createFakeVideoApiClient(), creationArtifactsApiClient: createFakeCreationArtifactsApiClient(), subtab: "video" as const, prompt: "", setPrompt: vi.fn(), onManualGenerate: vi.fn(), onOpenLibrary: vi.fn(), onOpenGallery: vi.fn(), patterns: defaultPatterns(), renderProfiles: [], onVideoSubtabChange: vi.fn() };
    const { rerender } = render(<LLMWorkspace {...props} createSurface="video-generate" />);
    fireEvent.click(screen.getByRole("tab", { name: "MiniMax H3" }));
    expect(props.onVideoSubtabChange).toHaveBeenCalledWith("h3");
    rerender(<LLMWorkspace {...props} createSurface="video-director" />);
    expect(screen.getByRole("tab", { name: "MiniMax H3" })).toHaveAttribute("aria-selected", "true");
    fireEvent.click(screen.getByRole("tab", { name: "Production / Context Loop" }));
    expect(await screen.findByRole("region", { name: "MiniMax H3 Production" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Current Creation" })).not.toBeInTheDocument();
  });
  it("keeps Prompt LLM available on Image Create before an image draft is selected", async () => {
    const llm = createFakeLLMApiClient();
    vi.spyOn(llm, "getAssistantCapabilities").mockResolvedValue([{
      key: "llp_test_remote:lmd_test_image",
      label: "Image prompt model",
      enabled: true,
      verification: "configured",
      default: true,
      configured: true,
      available: true,
      status: "configured",
      providerId: "llp_test_remote",
      modelId: "lmd_test_image",
      providerKind: "remote_api",
      requiresExternalEgress: false,
      models: [{ id: "lmd_test_image", label: "Image prompt model", enabled: true, verification: "configured", configured: true, available: true, status: "configured", capabilities: ["image_prompt"] }],
    }]);
    const creation = createFakeCreationArtifactsApiClient();
    const create = vi.spyOn(creation, "create");
    render(<LLMWorkspace
      apiClient={llm}
      imageGenerationApiClient={createFakeImageGenerationApiClient()}
      assistantEditingApiClient={createFakeAssistantEditingApiClient()}
      creationArtifactsApiClient={creation}
      onCreationArtifactSelect={vi.fn()}
      subtab="compose"
      createSurface="image-generate"
      prompt="A quiet room"
      setPrompt={() => undefined}
      onManualGenerate={async () => undefined}
      onOpenLibrary={() => undefined}
      onOpenGallery={() => undefined}
      patterns={defaultPatterns()}
      renderProfiles={[]}
    />);

    fireEvent.click(screen.getByRole("button", { name: "Creation / Save / Rename" }));
    expect(screen.getByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(screen.queryByTestId("prompt-assistant-panel")).not.toBeInTheDocument();
    expect(screen.queryByText(/Structured plan preview|Reusable plan revisions|Workflow draft/)).not.toBeInTheDocument();
    const selector = await screen.findByRole("combobox", { name: "Image Prompt LLM" });
    expect(selector).toHaveTextContent("Image prompt model");
    const optimize = screen.getAllByRole("button", { name: /Optimize prompt/i })[0];
    expect(optimize).toBeEnabled();
    fireEvent.click(optimize);
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    expect(create.mock.calls[0][0]).toEqual(expect.objectContaining({ media: "image", prompt: "A quiet room" }));
  });

  it("選択済み下書きが未取得の間も Optimize で新規作成しない", async () => {
    const llm = createFakeLLMApiClient();
    vi.spyOn(llm, "getAssistantCapabilities").mockResolvedValue([{
      key: "llp_test_remote:lmd_test_image",
      label: "Image prompt model",
      enabled: true,
      verification: "configured",
      default: true,
      configured: true,
      available: true,
      status: "configured",
      providerId: "llp_test_remote",
      modelId: "lmd_test_image",
      providerKind: "remote_api",
      requiresExternalEgress: false,
      models: [{ id: "lmd_test_image", label: "Image prompt model", enabled: true, verification: "configured", configured: true, available: true, status: "configured", capabilities: ["image_prompt"] }],
    }]);
    const creation = createFakeCreationArtifactsApiClient();
    const selected = await creation.create({ media: "image", prompt: "A quiet room", idempotencyKey: "fixture" });
    const create = vi.spyOn(creation, "create");
    const get = vi.spyOn(creation, "get");
    render(<LLMWorkspace
      apiClient={llm}
      imageGenerationApiClient={createFakeImageGenerationApiClient()}
      assistantEditingApiClient={createFakeAssistantEditingApiClient()}
      creationArtifactsApiClient={creation}
      selectedCreationArtifactId={selected.id}
      onCreationArtifactSelect={vi.fn()}
      subtab="compose"
      createSurface="image-generate"
      prompt="A quiet room"
      setPrompt={() => undefined}
      onManualGenerate={async () => undefined}
      onOpenLibrary={() => undefined}
      onOpenGallery={() => undefined}
      patterns={defaultPatterns()}
      renderProfiles={[]}
    />);

    fireEvent.click(screen.getByRole("button", { name: "Creation / Save / Rename" }));
    expect(screen.getByRole("region", { name: "Current Creation" })).toBeInTheDocument();
    expect(screen.queryByTestId("prompt-assistant-panel")).not.toBeInTheDocument();
    expect(screen.queryByText(/Structured plan preview|Reusable plan revisions|Workflow draft/)).not.toBeInTheDocument();
    const selector = await screen.findByRole("combobox", { name: "Image Prompt LLM" });
    expect(selector).toHaveTextContent("Image prompt model");
    const optimize = screen.getAllByRole("button", { name: /Optimize prompt/i })[0];
    expect(optimize).toBeEnabled();
    fireEvent.click(optimize);
    await waitFor(() => expect(get).toHaveBeenCalledWith(selected.id));
    expect(create).not.toHaveBeenCalled();
  });


  it("passes the default image model's prompt profile (NovelAI) to the Prompt LLM proposal when the Project rule is on", async () => {
    const llm = createFakeLLMApiClient();
    vi.spyOn(llm, "getAssistantCapabilities").mockResolvedValue([{
      key: "llp_test_remote:lmd_test_image",
      label: "Image prompt model",
      enabled: true,
      verification: "configured",
      default: true,
      configured: true,
      available: true,
      status: "configured",
      providerId: "llp_test_remote",
      modelId: "lmd_test_image",
      providerKind: "remote_api",
      requiresExternalEgress: false,
      models: [{ id: "lmd_test_image", label: "Image prompt model", enabled: true, verification: "configured", configured: true, available: true, status: "configured", capabilities: ["image_prompt"] }],
    }]);
    const assistant = createFakeAssistantEditingApiClient();
    const createProposal = vi.spyOn(assistant, "createProposal");
    const variation = createFakeVariationProgramApiClient();
    variation.getProjectSettings = vi.fn().mockResolvedValue({ promptProfileRulesEnabled: true });
    variation.putProjectSettings = vi.fn();
    render(<LLMWorkspace
      apiClient={llm}
      imageGenerationApiClient={createFakeImageGenerationApiClient()}
      assistantEditingApiClient={assistant}
      creationArtifactsApiClient={createFakeCreationArtifactsApiClient()}
      variationProgramApiClient={variation}
      onCreationArtifactSelect={vi.fn()}
      subtab="compose"
      createSurface="image-generate"
      prompt="A quiet room"
      setPrompt={() => undefined}
      onManualGenerate={async () => undefined}
      onOpenLibrary={() => undefined}
      onOpenGallery={() => undefined}
      patterns={defaultPatterns()}
      renderProfiles={[]}
    />);
    await waitFor(() => expect(screen.getByRole("checkbox", { name: "モデル系統別のプロンプト規則を適用" })).toBeChecked());
    await screen.findByRole("combobox", { name: "Image Prompt LLM" });
    const summary = await screen.findByText("Prompt assistant", { selector: "summary" });
    const details = summary.closest("details");
    expect(details).not.toBeNull();
    if (!details) {
      throw new Error("expected the Prompt assistant details element");
    }
    if (!details.open) {
      fireEvent.click(summary);
      await waitFor(() => expect(details.open).toBe(true));
    }
    const optimize = within(details).getByRole("button", { name: /^Optimize prompt$/i });
    fireEvent.click(optimize);
    await waitFor(() => expect(createProposal).toHaveBeenCalledTimes(1));
    expect(createProposal.mock.calls[0][0]).toEqual(expect.objectContaining({ targetPromptProfileId: "novelai" }));
  });

  it("refreshes the DeepInfra model catalog while retaining a deprecated selected public ID", async () => {
    const llm = createFakeLLMApiClient();
    const oldModel = {
      id: "lmd_deepseek_v4_flash_0731",
      label: "DeepSeek V4 Flash",
      enabled: true,
      verification: "configured" as const,
      configured: true,
      available: true,
      status: "configured" as const,
      capabilities: ["image_prompt"],
    };
    const provider = (models: typeof oldModel[], catalog?: { source: string; status: "fresh" | "stale"; fetchedAt?: string }) => ({
      key: "llp_deepinfra_cloud",
      label: "DeepInfra",
      enabled: true,
      verification: "configured" as const,
      configured: true,
      available: true,
      status: "configured" as const,
      providerId: "llp_deepinfra_cloud",
      providerKind: "remote_api" as const,
      requiresExternalEgress: true,
      catalog,
      models,
    });
    const oldCapability = { ...oldModel, key: "llp_deepinfra_cloud:lmd_deepseek_v4_flash_0731", providerId: "llp_deepinfra_cloud", modelId: oldModel.id, providerKind: "remote_api" as const, requiresExternalEgress: true, catalog: { source: "deepinfra_api", status: "fresh" as const }, models: [oldModel] };
    const initial = [provider([oldModel], { source: "deepinfra_api", status: "fresh" }), oldCapability];
    const nextModel = { ...oldModel, id: "lmd_deepseek_v41_flash_1017", label: "DeepSeek V4.1 Flash 1017" };
    const nextOldModel = { ...oldModel, deprecated: true, replacedBy: nextModel.id };
    const refreshed = [provider([nextOldModel, nextModel], { source: "deepinfra_api", status: "fresh", fetchedAt: "2026-10-18T03:00:00Z" }),
      { ...oldCapability, deprecated: true, replacedBy: nextModel.id, catalog: { source: "deepinfra_api", status: "fresh" as const } },
      { ...oldCapability, key: `llp_deepinfra_cloud:${nextModel.id}`, modelId: nextModel.id, label: nextModel.label, id: nextModel.id, deprecated: undefined, replacedBy: undefined, models: [nextModel] }];
    vi.spyOn(llm, "getAssistantCapabilities").mockResolvedValue(initial);
    const refresh = vi.fn<() => Promise<AssistantCapability[]>>();
    refresh.mockResolvedValue(refreshed);
    llm.refreshAssistantCapabilities = refresh;
    const creation = createFakeCreationArtifactsApiClient();

    render(<LLMWorkspace
      apiClient={llm}
      imageGenerationApiClient={createFakeImageGenerationApiClient()}
      assistantEditingApiClient={createFakeAssistantEditingApiClient()}
      creationArtifactsApiClient={creation}
      onCreationArtifactSelect={vi.fn()}
      subtab="compose"
      createSurface="image-generate"
      prompt="A quiet room"
      setPrompt={() => undefined}
      onManualGenerate={async () => undefined}
      onOpenLibrary={() => undefined}
      onOpenGallery={() => undefined}
      patterns={defaultPatterns()}
      renderProfiles={[]}
    />);

    const promptLlmControls = screen.getByRole("group", { name: "Image Prompt LLM controls" });
    const promptLlmSummary = promptLlmControls.querySelector("summary");
    if (promptLlmSummary) fireEvent.click(promptLlmSummary);
    const selector = await screen.findByRole("combobox", { name: "Image Prompt LLM" });
    expect(selector).toHaveTextContent("DeepSeek V4 Flash");
    const refreshButton = screen.getByRole("button", { name: "Refresh Prompt LLM models" });
    fireEvent.click(refreshButton);
    await waitFor(() => expect(refresh).toHaveBeenCalledTimes(1));
    expect(selector).toHaveTextContent("DeepSeek V4 Flash");
    fireEvent.click(selector);
    expect(await screen.findByRole("option", { name: /DeepSeek V4\.1 Flash 1017/ })).toBeInTheDocument();
    const deprecatedOption = screen.getByRole("option", { name: /DeepSeek V4 Flash.*deprecated/ });
    expect(deprecatedOption).toBeInTheDocument();
    expect(deprecatedOption).toHaveAttribute("data-state", "checked");
    expect(deprecatedOption).toHaveAttribute("aria-disabled", "true");

    refresh.mockRejectedValueOnce(new Error("temporary catalog failure"));
    fireEvent.click(refreshButton);
    expect(await screen.findByText(/last known DeepInfra model list/)).toBeInTheDocument();
    expect(selector).toHaveTextContent("DeepSeek V4 Flash");
  });
});

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { ImageGenerationComposer } from "./ImageGenerationComposer";
import { createFakeImageGenerationApiClient } from "./api/imageGenerationClient";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";
import type { CreationArtifact } from "./api/creationArtifactsClient";

it("プロジェクト保存と復元を経た Generate で編集文面と素材 binding を送る", async () => {
  const user = userEvent.setup();
  const imageClient = createFakeImageGenerationApiClient();
  const createGeneration = vi.spyOn(imageClient, "createGeneration");
  const variationClient = createFakeVariationProgramApiClient();
  const component = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/mina", label: "ミナ", templateSource: "blue jacket, 1girl", defaultCategory: "positive" });
  variationClient.searchMentions = vi.fn().mockResolvedValue([{ componentId: component.componentId, latestRevisionId: component.latestRevisionId, checksum: component.latestRevision!.checksum, handle: "ミナ", label: "ミナ（青ジャケット）", materialCategory: "character" }]);
  const initial: CreationArtifact = { id: "pdr_mention_test", media: "image", label: "draft", prompt: "旧文", status: "draft", revisionId: "prv_mention_1", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z" };
  const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
  let view: ReturnType<typeof render>;
  const common = { apiClient: imageClient, variationProgramApiClient: variationClient, assets: [], setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), primaryGenerateRef, mediaFirst: true };
  const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
    const updated = { ...current, prompt, revisionId: "prv_mention_2", revisionChecksum: "b".repeat(64), revision: 2, settings: state?.settings ?? {} };
    const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
    view.rerender(<ImageGenerationComposer {...common} activeCreationArtifact={updated} prompt={prompt} onCreationArtifactSave={save} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} />);
    return updated;
  });
  view = render(<ImageGenerationComposer {...common} activeCreationArtifact={initial} prompt="旧文" onCreationArtifactSave={save} creationArtifactRestoreEpoch={1} />);
  const positive = await screen.findByRole("textbox", { name: "Positive Prompt" });
  await user.clear(positive);
  await user.type(positive, "@ミ");
  await screen.findByRole("option", { name: /ミナ/ });
  await user.keyboard("{Enter}");
  await user.type(positive, "がメイド喫茶で踊っている");
  await waitFor(() => expect(screen.getByText(/Character 1: ミナ/)).toBeInTheDocument());
  await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
  await primaryGenerateRef.current?.();
  await waitFor(() => expect(createGeneration).toHaveBeenCalledTimes(1));
  expect(createGeneration.mock.calls[0][0].prompt).toContain("@ミナ");
  expect(createGeneration.mock.calls[0][0].materialBindings).toEqual([expect.objectContaining({ handle: "ミナ", component_id: component.componentId, component_revision_id: component.latestRevisionId, checksum: component.latestRevision!.checksum })]);
}, 15000);


it("Library の Use で置いたキャラ部品をプロジェクト保存後の Generate でも送る", async () => {
  const imageClient = createFakeImageGenerationApiClient();
  const createGeneration = vi.spyOn(imageClient, "createGeneration");
  const variationClient = createFakeVariationProgramApiClient();
  const createPreview = vi.spyOn(variationClient, "createPreview");
  const component = await variationClient.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/test/kiri", label: "キリ", templateSource: "red eyes, 1girl", defaultCategory: "positive" });
  const initial: CreationArtifact = { id: "pdr_direct_test", media: "image", label: "draft", prompt: "朝の部屋", status: "draft", revisionId: "prv_direct_1", revisionChecksum: "c".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-01-01T00:00:00Z", updatedAt: "2026-01-01T00:00:00Z" };
  const primaryGenerateRef: { current?: () => void | Promise<void> } = {};
  let view: ReturnType<typeof render>;
  const common = { apiClient: imageClient, variationProgramApiClient: variationClient, assets: [], setPrompt: vi.fn(), onJobCreated: vi.fn(), onOpenLibrary: vi.fn(), onPromptComponentConsumed: vi.fn(), primaryGenerateRef, mediaFirst: true };
  const save = vi.fn(async (current: CreationArtifact, prompt: string, state?: { settings?: Record<string, unknown> }) => {
    const updated = { ...current, prompt, revisionId: "prv_direct_2", revisionChecksum: "d".repeat(64), revision: 2, settings: state?.settings ?? {} };
    const receipt = { artifactId: updated.id, previousRevisionId: current.revisionId, previousRevisionChecksum: current.revisionChecksum, nextRevisionId: updated.revisionId, nextRevisionChecksum: updated.revisionChecksum, expectedRestoreEpoch: 2, expectedRestoreKey: `${updated.id}:${updated.revisionId}:${updated.revisionChecksum}:2` };
    view.rerender(<ImageGenerationComposer {...common} activeCreationArtifact={updated} prompt={prompt} onCreationArtifactSave={save} creationArtifactRestoreEpoch={2} creationArtifactSaveTransition={receipt} />);
    return updated;
  });
  view = render(<ImageGenerationComposer {...common} activeCreationArtifact={initial} prompt="朝の部屋" onCreationArtifactSave={save} creationArtifactRestoreEpoch={1} pendingPromptComponent={component} />);
  await waitFor(() => expect(document.querySelector(`[data-component-id="${component.componentId}"]`)).not.toBeNull());
  await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
  await primaryGenerateRef.current?.();
  await waitFor(() => expect(createPreview).toHaveBeenCalledTimes(1));
  expect(createGeneration).not.toHaveBeenCalled();
  expect(createPreview.mock.calls[0][0].stageOverrides).toContainEqual(expect.objectContaining({ stageId: "character", slotIndex: 0, mode: "fixed", fixedComponentRevisionId: component.latestRevisionId }));
  expect(document.querySelector(`[data-component-id="${component.componentId}"]`)).not.toBeNull();
}, 15000);

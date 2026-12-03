import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { LLMWorkspace } from "./LLMWorkspace";
import { createFakeLLMApiClient } from "./api/llmClient";
import { createFakeVideoApiClient } from "./api/videoClient";
import { createFakeCreationArtifactsApiClient } from "./api/creationArtifactsClient";
import { defaultPatterns } from "./CoreImage";
import type { CreationArtifact, CreationArtifactOutput } from "./api/creationArtifactsClient";

it("opens a same-Run preview from the media-first History selection without generating", async () => {
  localStorage.setItem("generation-studio:history-collapsed", "false");
  const output: CreationArtifactOutput = { media: "video", status: "succeeded", createdAt: "2026-01-01", updatedAt: "2026-01-01", runId: "run_history", outputVersionId: "outv_final", assetId: "ast_final", checksum: "a".repeat(64), assetRoute: "/api/v1/assets/ast_final/content", mimeType: "video/mp4", label: "Public final" };
  const artifact: CreationArtifact = { id: "pdr_history", media: "video", label: "Public History", status: "succeeded", revisionId: "prv_history", revisionChecksum: "c".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 1, latestOutput: output, createdAt: "2026-01-01", updatedAt: "2026-01-01" };
  const video = createFakeVideoApiClient();
  video.getRelatedPreview = vi.fn(async () => ({ runId: "run_history", outputVersionId: "outv_preview", assetId: "ast_preview", checksum: "b".repeat(64), assetRoute: "/api/v1/assets/ast_preview/content", mimeType: "video/mp4", immutable: true as const, manifestId: "man_dgFWllQ41Kv5ZwRARVfOesPD", label: "Preview" }));
  const create = vi.spyOn(video, "createManualPlan"); const generate = vi.fn(async () => undefined);
  render(<LLMWorkspace apiClient={createFakeLLMApiClient()} videoApiClient={video} creationArtifactsApiClient={createFakeCreationArtifactsApiClient()} activeCreationArtifact={artifact} creationArtifacts={[artifact]} historyOutputs={[output]} projectScopeKey="scope-history" subtab="video" createSurface="video-generate" prompt="Public robot test" setPrompt={vi.fn()} onManualGenerate={generate} onOpenLibrary={vi.fn()} onOpenGallery={vi.fn()} patterns={defaultPatterns()} renderProfiles={[]} allowSimulation />);
  fireEvent.click(await screen.findByRole("button", { name: "Select Public History" }));
  await screen.findByRole("button", { name: "低解像度プレビュー" });
  expect(screen.getByLabelText("Public final")).toHaveAttribute("src", output.assetRoute);
  fireEvent.click(screen.getByRole("button", { name: "低解像度プレビュー" }));
  expect(screen.getByLabelText("低解像度プレビュー")).toHaveAttribute("src", "/api/v1/assets/ast_preview/content");
  expect(create).not.toHaveBeenCalled(); expect(generate).not.toHaveBeenCalled();
});

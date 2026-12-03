import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { MediaCreateWorkspace } from "./MediaCreateWorkspace";
import type { CreationArtifact, CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { VideoApiClient, VideoOutput } from "./api/videoTypes";

const final = (tag: string): CreationArtifactOutput => ({ media: "video", status: "succeeded", createdAt: "", updatedAt: "", runId: `run_${tag}`, outputVersionId: `outv_${tag}final`, assetId: `ast_${tag}final`, checksum: "a".repeat(64), assetRoute: `/api/v1/assets/ast_${tag}final/content`, label: `Final ${tag}`, mimeType: "video/mp4" });
const preview = (tag: string): VideoOutput => ({ runId: `run_${tag}`, outputVersionId: `outv_${tag}preview`, assetId: `ast_${tag}preview`, checksum: "b".repeat(64), assetRoute: `/api/v1/assets/ast_${tag}preview/content`, label: "Preview", immutable: true, manifestId: "man_dgFWllQ41Kv5ZwRARVfOesPD", mimeType: "video/mp4" });
const artifact = (output: CreationArtifactOutput): CreationArtifact => ({ id: "pdr_history", media: "video", label: "History", status: "succeeded", revisionId: "prv_history", revisionChecksum: "c".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 1, latestOutput: output, createdAt: "", updatedAt: "" });
const api = (getRelatedPreview: NonNullable<VideoApiClient["getRelatedPreview"]>) => ({ getRelatedPreview } as VideoApiClient);

it("restores History final first and switches the same Run preview without generating", async () => {
  const output = final("one"); const lookup = vi.fn(async () => preview("one")); const action = vi.fn();
  const { unmount } = render(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="scope-one" videoApiClient={api(lookup)} onOutputAction={action} />);
  await screen.findByRole("button", { name: "低解像度プレビュー" });
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", output.assetRoute);
  fireEvent.click(screen.getByRole("button", { name: "低解像度プレビュー" }));
  expect(screen.getByLabelText("低解像度プレビュー")).toHaveAttribute("src", preview("one").assetRoute);
  expect(screen.getByRole("button", { name: "このフレームを会話で編集" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "最終動画" }));
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", output.assetRoute);
  expect(action).not.toHaveBeenCalled();
  unmount();
  render(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="scope-one" videoApiClient={api(lookup)} />);
  await screen.findByRole("button", { name: "低解像度プレビュー" });
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", output.assetRoute);
});

it("does not attach a delayed old Run or cross-scope preview", async () => {
  let finish!: (value: VideoOutput | undefined) => void;
  const pending = new Promise<VideoOutput | undefined>((resolve) => { finish = resolve; });
  const lookup = vi.fn().mockReturnValueOnce(pending).mockResolvedValue(undefined);
  const client = api(lookup); const first = final("old"); const second = final("new");
  const { rerender } = render(<MediaCreateWorkspace media="video" artifact={artifact(first)} projectScopeKey="scope-one" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(1));
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(second)} projectScopeKey="scope-two" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(2));
  await act(async () => { finish(preview("old")); await pending; });
  expect(screen.queryByRole("button", { name: "低解像度プレビュー" })).not.toBeInTheDocument();
  expect(screen.getByLabelText("Final new")).toHaveAttribute("src", second.assetRoute);
});

it("restores the final after navigating away and back while another lookup is pending", async () => {
  let finish!: (value: VideoOutput | undefined) => void;
  const pending = new Promise<VideoOutput | undefined>((resolve) => { finish = resolve; });
  const lookup = vi.fn().mockResolvedValueOnce(preview("one")).mockReturnValueOnce(pending).mockResolvedValueOnce(preview("one"));
  const client = api(lookup); const first = final("one"); const second = final("two");
  const { rerender } = render(<MediaCreateWorkspace media="video" artifact={artifact(first)} projectScopeKey="scope-one" videoApiClient={client} />);
  fireEvent.click(await screen.findByRole("button", { name: "低解像度プレビュー" }));
  expect(screen.getByLabelText("低解像度プレビュー")).toHaveAttribute("src", preview("one").assetRoute);
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(second)} projectScopeKey="scope-one" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(2));
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(first)} projectScopeKey="scope-one" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(3));
  await screen.findByRole("button", { name: "低解像度プレビュー" });
  await act(async () => { finish(preview("two")); await pending; });
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", first.assetRoute);
  expect(screen.getByRole("button", { name: "最終動画" })).toHaveAttribute("aria-pressed", "true");
});

it("restores the final when the client changes for the same output", async () => {
  const output = final("one");
  const firstClient = api(vi.fn().mockResolvedValue(preview("one")));
  const secondClient = api(vi.fn().mockResolvedValue(preview("one")));
  const { rerender } = render(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="scope-one" videoApiClient={firstClient} />);
  fireEvent.click(await screen.findByRole("button", { name: "低解像度プレビュー" }));
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="scope-one" videoApiClient={secondClient} />);
  await screen.findByRole("button", { name: "低解像度プレビュー" });
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", output.assetRoute);
});

it("keeps final on a foreign preview, absent preview, or lookup error", async () => {
  const output = final("one"); const lookup = vi.fn().mockResolvedValueOnce(preview("other")).mockResolvedValueOnce(undefined).mockRejectedValueOnce(new Error("unavailable"));
  const client = api(lookup);
  const { rerender } = render(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="one" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(1));
  expect(screen.queryByRole("button", { name: "低解像度プレビュー" })).not.toBeInTheDocument();
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="two" videoApiClient={client} />);
  await waitFor(() => expect(lookup).toHaveBeenCalledTimes(2));
  rerender(<MediaCreateWorkspace media="video" artifact={artifact(output)} projectScopeKey="three" videoApiClient={client} />);
  await screen.findByText(/プレビューを確認できません/);
  expect(screen.getByLabelText("Final one")).toHaveAttribute("src", output.assetRoute);
});

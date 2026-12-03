import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { createFakeCoreApiClient } from "./api/coreClient";
import { createSimulationAppProps } from "./test/createSimulationAppProps";
import { createFakeImageGenerationApiClient, normalizeImageGenerationJob } from "./api/imageGenerationClient";
import type { Job } from "./api/types";
import type { ImageTransformApiClient } from "./api/imageTransformTypes";
import type { LibraryAsset } from "./api/coreTypes";

function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }
afterEach(() => { localStorage.clear(); sessionStorage.clear(); });

const transformAsset: LibraryAsset = {
  assetId: "ast_app_transform",
  label: "transform-source.png",
  mediaType: "picture",
  mimeType: "image/png",
  state: "ready",
  checksum: "a".repeat(64),
  contentUrl: "/api/v1/assets/ast_app_transform/content",
};

function transformClient(): ImageTransformApiClient {
  return {
    capability: vi.fn(),
    preview: vi.fn(),
    submit: vi.fn(async () => ({
      runId: "run_app_transform",
      status: "succeeded" as const,
      requestDigest: "b".repeat(64),
      sourceAssetId: transformAsset.assetId,
      specDigest: "c".repeat(64),
    })),
  };
}

async function openTransformDialog(core = createFakeCoreApiClient(), imageTransformApiClient = transformClient()) {
  core.listAssetsPage = vi.fn(async () => ({ items: [transformAsset], hasMore: false }));
  render(<App {...createSimulationAppProps({ coreApiClient: core, imageTransformApiClient })} />);
  const user = userEvent.setup();
  await user.click(screen.getAllByRole("button", { name: "素材" })[0]);
  await waitFor(() => expect(document.querySelector("[data-library-workspace]")).not.toBeNull(), { timeout: 5000 });
  await user.click(await screen.findByRole("tab", { name: /^Assets/ }));
  await user.click(await screen.findByRole("button", { name: "Transform" }));
  expect(await screen.findByRole("heading", { name: "画像を変換" })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: /変換を開始|Start transform/ }));
  return { imageTransformApiClient, user };
}

describe("Appの画像生成通知とStage", () => {
  it("実pollで成功画像を表示し、完了後にqueue追加通知を残さない", async () => {
    const api = createFakeImageGenerationApiClient();
    const pending = deferred<Job>();
    vi.spyOn(api, "createGeneration").mockResolvedValue({ id: "run_app_image", status: "queued", progress: 0, prompt: "Park", profile: "Image generation", createdAt: "2026-10-04T00:00:00Z" });
    const poll = vi.fn(async () => pending.promise); api.getGeneration = poll;
    render(<App {...createSimulationAppProps({ imageGenerationApiClient: api })} />);
    await waitFor(() => expect(document.querySelector("#image-positive-prompt")).not.toBeNull());
    fireEvent.change(document.querySelector("#image-positive-prompt")!, { target: { value: "A quiet park" } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Generate" })).toBeEnabled());
    fireEvent.click(screen.getByRole("button", { name: "Generate" }));
    await waitFor(() => expect(document.querySelector(".toast")).toHaveTextContent("Image generation added to the queue"));
    await waitFor(() => expect(poll).toHaveBeenCalled());
    await act(async () => pending.resolve(normalizeImageGenerationJob({ job_id: "run_app_image", status: "succeeded", output_asset_ids: ["ast_app_image"], output_version_ids: ["outv_app_image"] })));
    const stage = screen.getByRole("region", { name: "Generated media stage" });
    await waitFor(() => expect(stage).toHaveAttribute("data-output-version-id", "outv_app_image"));
    expect(within(stage).getByRole("img")).toHaveAttribute("src", "/api/v1/assets/ast_app_image/content");
    expect(document.querySelector(".toast")).not.toBeInTheDocument();
  }, 15000);

  it("実Transform完了経路だけが完了通知を表示する", async () => {
    const { imageTransformApiClient } = await openTransformDialog();
    await waitFor(() => expect(imageTransformApiClient.submit).toHaveBeenCalledWith(transformAsset.assetId, expect.any(Object), expect.any(String)));
    expect(await screen.findByText("Image transform completed")).toBeInTheDocument();
  });

  it("Transform完了後のAssets成功・Gallery失敗を部分refresh警告として表示する", async () => {
    const core = createFakeCoreApiClient();
    core.listGallery = vi.fn(async () => { throw new Error("gallery unavailable"); });
    const { imageTransformApiClient } = await openTransformDialog(core);
    await waitFor(() => expect(imageTransformApiClient.submit).toHaveBeenCalledWith(transformAsset.assetId, expect.any(Object), expect.any(String)));
    expect(await screen.findByText("Image transform completed, but Library refresh is temporarily unavailable.")).toBeInTheDocument();
  });
});

it("設定メニューの歯車を開き、Escapeで閉じてフォーカスを戻す", async () => {
  render(<App {...createSimulationAppProps()} />);
  const user = userEvent.setup();
  const summary = screen.getByLabelText("設定メニュー");
  const details = summary.closest("details")!;
  expect(summary.querySelector("svg")).toBeInTheDocument();
  await user.click(summary);
  expect(details).toHaveAttribute("open");
  expect(within(details).getByRole("button", { name: "設定" })).toBeInTheDocument();
  summary.focus();
  await user.keyboard("{Escape}");
  expect(details).not.toHaveAttribute("open");
  expect(summary).toHaveFocus();
  await user.click(summary);
  expect(details).toHaveAttribute("open");
  await user.click(summary);
  expect(details).not.toHaveAttribute("open");
});

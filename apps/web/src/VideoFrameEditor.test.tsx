import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VideoFrameEditor } from "./VideoFrameEditor";
import type { CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { VideoFrameEditHandler } from "./VideoFrameEditor";

const output: CreationArtifactOutput = { media: "video", status: "succeeded", assetId: "ast_video", outputVersionId: "outv_video", checksum: "a".repeat(64), assetRoute: "/api/v1/assets/ast_video/content", label: "Synthetic video", durationMs: 1625, createdAt: "", updatedAt: "" };
function loaded() { const video = screen.getByLabelText("Synthetic video") as HTMLVideoElement; Object.defineProperties(video, { readyState: { value: 2, configurable: true }, videoWidth: { value: 768 }, videoHeight: { value: 768 }, duration: { value: 1.625 } }); vi.spyOn(video, "pause").mockImplementation(() => undefined); fireEvent.loadedData(video); return video; }
afterEach(() => vi.restoreAllMocks());
it("アップロード中に時刻が変わると渡した参照ガードも無効になる", async () => {
  let finish!: () => void; let isCurrent!: () => boolean;
  const onEdit = vi.fn<VideoFrameEditHandler>(async (_capture, guard) => { isCurrent = guard; await new Promise<void>(resolve => { finish = resolve; }); });
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(callback => callback(new Blob(["fixture"], { type: "image/png" })));
  render(<VideoFrameEditor output={output} onEdit={onEdit} />);
  const video = loaded(); fireEvent.click(screen.getByRole("button"));
  await waitFor(() => expect(onEdit).toHaveBeenCalledTimes(1)); expect(isCurrent()).toBe(true);
  fireEvent.change(screen.getByRole("spinbutton"), { target: { value: "0.75" } }); fireEvent.seeked(video);
  expect(isCurrent()).toBe(false);
  await act(async () => finish());
  expect(screen.getByRole("button")).toBeEnabled();
});
it("同じ動画で保存中に時刻を変えた場合も古いフレームを適用せず再選択できる", async () => {
  let resolve!: BlobCallback; const onEdit = vi.fn(async () => undefined);
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
  vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(callback => { resolve = callback; });
  render(<VideoFrameEditor output={output} onEdit={onEdit} />);
  const video = loaded(); const time = screen.getByRole("spinbutton");
  fireEvent.change(time, { target: { value: "0.5" } }); fireEvent.seeked(video);
  fireEvent.click(screen.getByRole("button"));
  fireEvent.change(time, { target: { value: "0.75" } }); fireEvent.seeked(video);
  await act(async () => { resolve(new Blob(["fixture"], { type: "image/png" })); });
  expect(onEdit).not.toHaveBeenCalled();
  expect(screen.getByRole("button")).toBeEnabled();
  expect(screen.getByRole("alert")).toHaveTextContent("選択フレームが変わりました");
});
describe("プレイヤーから選択時刻を会話へ渡す", () => {
  it("停止位置をPNGとして1回渡し、保存中を表示する", async () => {
    const onEdit = vi.fn<VideoFrameEditHandler>(async () => undefined);
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(callback => callback(new Blob(["fixture"], { type: "image/png" })));
    render(<VideoFrameEditor output={output} onEdit={onEdit} />);
    const button = screen.getByRole("button", { name: "このフレームを会話で編集" }); expect(button).toBeDisabled();
    const video = loaded(); fireEvent.change(screen.getByRole("spinbutton", { name: "動画フレーム時刻（秒）" }), { target: { value: "0.5" } }); expect(video.currentTime).toBe(0.5); expect(button).toBeDisabled(); fireEvent.seeked(video);
    fireEvent.click(button); fireEvent.click(button);
    await waitFor(() => expect(onEdit).toHaveBeenCalledTimes(1));
    expect(onEdit.mock.calls[0][0]).toMatchObject({ timestampMs: 500, width: 768, height: 768, source: output, file: expect.any(File) });
  });
  it("PNG変換中に動画を切替した場合、遅れて返ったフレームを適用しない", async () => {
    let resolve!: BlobCallback; const onEdit = vi.fn(async () => undefined);
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ drawImage: vi.fn() } as unknown as CanvasRenderingContext2D);
    vi.spyOn(HTMLCanvasElement.prototype, "toBlob").mockImplementation(callback => { resolve = callback; });
    const { rerender } = render(<VideoFrameEditor key="first" output={output} onEdit={onEdit} />); loaded(); fireEvent.click(screen.getByRole("button", { name: "このフレームを会話で編集" }));
    expect(screen.getByRole("button", { name: "フレームを保存中…" })).toBeDisabled();
    rerender(<VideoFrameEditor key="second" output={{ ...output, assetId: "ast_other" }} onEdit={onEdit} />);
    await act(async () => { resolve(new Blob(["fixture"], { type: "image/png" })); });
    expect(onEdit).not.toHaveBeenCalled();
  });
});

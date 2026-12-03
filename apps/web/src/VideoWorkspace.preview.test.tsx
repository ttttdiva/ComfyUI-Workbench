import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { VideoOutputSwitcher } from "./VideoWorkspace";
import type { VideoJob, VideoOutput } from "./api/videoTypes";

const output = (run: string, id: string): VideoOutput => ({ assetRoute: `/api/v1/assets/ast_${id}/content`, assetId: `ast_${id}`, outputVersionId: `outv_${id}`, runId: run, immutable: true, label: id });
const job = (id: string, run: string): VideoJob => ({ id, status: "succeeded", progress: 100, label: id, createdAt: "", updatedAt: "", output: output(run, `${id}final`), previewOutput: output(run, `${id}preview`) });

it("switches preview and final, and resets when the Run changes", () => {
  const first = job("one", "run_one");
  const second = { ...job("two", "run_two"), id: first.id };
  const { rerender, unmount } = render(<VideoOutputSwitcher job={first} label="Video" />);
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", first.output!.assetRoute);
  fireEvent.click(screen.getByRole("button", { name: "低解像度プレビュー" }));
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", first.previewOutput!.assetRoute);
  rerender(<VideoOutputSwitcher job={second} label="Video" />);
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", second.output!.assetRoute);
  unmount();
  render(<VideoOutputSwitcher job={first} label="Video" />);
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", first.output!.assetRoute);
});

it("keeps legacy final and rejects a preview from a different Run", () => {
  const value = job("one", "run_one");
  value.previewOutput = output("run_other", "foreign");
  const { rerender } = render(<VideoOutputSwitcher job={value} label="Video" />);
  expect(screen.queryByRole("button", { name: "低解像度プレビュー" })).not.toBeInTheDocument();
  rerender(<VideoOutputSwitcher job={{ ...value, previewOutput: undefined }} label="Video" />);
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", value.output!.assetRoute);
});


it("ignores a late preview response after switching back to final", async () => {
  const value = job("race", "run_race");
  let resolvePreview!: (value: Blob) => void;
  const pending = new Promise<Blob>((resolve) => { resolvePreview = resolve; });
  const loader = vi.fn((route: string) => route === value.previewOutput!.assetRoute ? pending : Promise.resolve(new Blob(["final"])));
  const create = vi.fn(() => "blob:current-final");
  const NativeURL = URL;
  vi.stubGlobal("URL", class extends NativeURL { static createObjectURL = create; static revokeObjectURL = vi.fn(); });
  const { unmount } = render(<VideoOutputSwitcher job={value} label="Video" loadAssetMedia={loader} />);
  await screen.findByLabelText("Video");
  fireEvent.click(screen.getByRole("button", { name: "低解像度プレビュー" }));
  expect(screen.getByRole("status")).toHaveTextContent("Loading");
  fireEvent.click(screen.getByRole("button", { name: "最終動画" }));
  await screen.findByLabelText("Video");
  const callsBefore = create.mock.calls.length;
  await act(async () => { resolvePreview(new Blob(["preview"])); await pending; });
  expect(screen.getByLabelText("Video")).toHaveAttribute("src", "blob:current-final");
  expect(create).toHaveBeenCalledTimes(callsBefore);
  unmount(); vi.unstubAllGlobals();
});

it("shows a preview loading error and allows returning to final", async () => {
  const value = job("error", "run_error");
  const loader = vi.fn((route: string) => route === value.previewOutput!.assetRoute ? Promise.reject(new Error("unavailable")) : Promise.resolve(new Blob(["final"])));
  const NativeURL = URL;
  vi.stubGlobal("URL", class extends NativeURL { static createObjectURL = vi.fn(() => "blob:final"); static revokeObjectURL = vi.fn(); });
  const { unmount } = render(<VideoOutputSwitcher job={value} label="Video" loadAssetMedia={loader} />);
  await screen.findByLabelText("Video");
  fireEvent.click(screen.getByRole("button", { name: "低解像度プレビュー" }));
  await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("temporarily unavailable"));
  fireEvent.click(screen.getByRole("button", { name: "最終動画" }));
  await screen.findByLabelText("Video");
  unmount(); vi.unstubAllGlobals();
});

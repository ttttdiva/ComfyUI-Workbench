import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import {
  DEFAULT_VIDEO_POSTPROCESS,
  VideoPostProcessControls,
  parseVideoPostProcessValue,
  validateVideoPostProcessValue,
  type VideoPostProcessValue,
} from "./VideoPostProcessControls";

describe("VideoPostProcessControls", () => {
  it("strictly parses the app field without coercing strings or booleans", () => {
    expect(parseVideoPostProcessValue({ frame_interpolation: true, target_fps: "48", upscale: true, scale: false })).toEqual({
      frame_interpolation: true,
      target_fps: null,
      upscale: true,
      scale: null,
    });
    expect(parseVideoPostProcessValue(undefined)).toEqual(DEFAULT_VIDEO_POSTPROCESS);
  });

  it("shows independent toggle help and field errors", () => {
    const postprocess: VideoPostProcessValue = { frame_interpolation: true, target_fps: 0, upscale: true, scale: 5 };
    render(<VideoPostProcessControls postprocess={postprocess} onChange={vi.fn()} />);
    expect(screen.getByRole("checkbox", { name: "フレーム補間" })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: "Lanczos拡大" })).toBeChecked();
    expect(screen.getByText("FPSは0より大きく120以下の有限数にしてください。")).toBeInTheDocument();
    expect(screen.getByText("倍率は1より大きく4以下の有限数にしてください。")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "フレーム補間の説明" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Lanczos拡大の説明" })).toBeInTheDocument();
  });

  it("keeps enabled settings visible and reports an unsupported profile", () => {
    const postprocess: VideoPostProcessValue = { frame_interpolation: false, target_fps: null, upscale: true, scale: 2 };
    render(<VideoPostProcessControls postprocess={postprocess} onChange={vi.fn()} available={false} unavailableReason="このprofileでは利用できません。" />);
    expect(screen.getByRole("alert")).toHaveTextContent("このprofileでは利用できません。");
    expect(screen.getByRole("checkbox", { name: "Lanczos拡大" })).toBeChecked();
  });

  it("emits typed values while keeping the two switches independent", () => {
    const onChange = vi.fn();
    const postprocess: VideoPostProcessValue = { ...DEFAULT_VIDEO_POSTPROCESS };
    render(<VideoPostProcessControls postprocess={postprocess} onChange={onChange} />);
    fireEvent.click(screen.getByRole("checkbox", { name: "フレーム補間" }));
    expect(onChange).toHaveBeenLastCalledWith({ ...postprocess, frame_interpolation: true });
    fireEvent.change(screen.getByRole("spinbutton", { name: "目標FPS" }), { target: { value: "16" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...postprocess, target_fps: 16 });
    fireEvent.click(screen.getByRole("checkbox", { name: "Lanczos拡大" }));
    expect(onChange).toHaveBeenLastCalledWith({ ...postprocess, upscale: true });
  });

  it("validates required numbers only when a toggle is enabled", () => {
    expect(validateVideoPostProcessValue(DEFAULT_VIDEO_POSTPROCESS)).toEqual({});
    expect(validateVideoPostProcessValue({ ...DEFAULT_VIDEO_POSTPROCESS, frame_interpolation: true })).toEqual({ target_fps: expect.any(String) });
    expect(validateVideoPostProcessValue({ ...DEFAULT_VIDEO_POSTPROCESS, upscale: true })).toEqual({ scale: expect.any(String) });
  });
});

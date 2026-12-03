import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { CanvasNode } from "../api/canvasTypes";
import type { VideoCapabilities, VideoProfile } from "../api/videoTypes";
import { CanvasVideoBranchPanel, unavailableCanvasVideoReasons, verifiedCanvasI2VAProfiles } from "./CanvasVideoBranchPanel";

const checksum = "a".repeat(64);

function capabilities(): VideoCapabilities {
  return {
    capabilities: [{ key: "vcap_h3_i2va_20260906_01", name: "image_to_video", label: "MiniMax H3 I2VA", enabled: true, verification: "verified", mode: "I2VA", nativeH3: true, supportedBindingRoles: ["first_frame"], capabilities: ["image_to_video"] }],
    workflows: [{ value: "wsl_h3_i2va_20260906", label: "MiniMax H3 I2VA", enabled: true, verification: "verified" }],
    models: [],
    adapters: [],
    presets: [],
    stages: [],
    refreshedAt: "2026-09-06T00:00:00Z",
  };
}

function profile(overrides: Partial<VideoProfile> = {}): VideoProfile {
  return {
    value: "vpf_h3_i2va_20260906",
    label: "MiniMax H3 I2VA (formal local)",
    purpose: "image_to_video",
    mode: "I2VA",
    nativeH3: true,
    runtimeKind: "local_comfy",
    verification: "verified",
    enabled: true,
    workflowSelectorId: "wsl_h3_i2va_20260906",
    workflowVersionId: "wfv_FZo_Q14eFtbCXL8K9qwy8aYv",
    renderProfileId: "rpf_Q-eMGRuoDDhTMGWj7jyglO2_",
    modelId: "gmd_h3_t2va_20260906",
    adapterId: "wad_h3_native_20260906",
    capabilityIds: ["vcap_h3_i2va_20260906_01"],
    supportedBindingRoles: ["first_frame"],
    defaults: { denoise: 1, frame_count: 121, duration_ms: 5000, fps: 24, width: 1024, height: 1024, codec: "h264", audio: true, poster_enabled: true },
    durationMs: 5000,
    fps: 24,
    codec: "h264",
    audio: true,
    stages: [],
    ...overrides,
  };
}

function parent(): CanvasNode {
  return {
    nodeId: "cvn_video_source",
    kind: "image",
    title: "Adopted image",
    instruction: "A slow camera move",
    status: "accepted",
    execution: null,
    currentOutput: { bindingId: "cvb_video_source", sourceType: "output_version", sourceId: "outv_video_source", sourceChecksum: checksum, previewUrl: "blob:video-source", mimeType: "image/png" },
    candidates: [],
    staleInputs: [],
  };
}

describe("CanvasVideoBranchPanel", () => {
  it("keeps only verified local I2VA profile evidence and explains unavailable modes", () => {
    const fl2va = profile({ value: "vpf_h3_fl2va", label: "MiniMax H3 FL2VA", mode: "FL2VA", nativeH3: false, runtimeKind: "local_comfy", verification: "unverified", enabled: false, capabilityIds: ["vcap_h3_fl2va"] });
    const remote = profile({ value: "vpf_minimax_v2", label: "MiniMax V2 (remote)", mode: "I2VA", nativeH3: false, runtimeKind: "minimax_api_v2", adapterId: "wad_remote_v2", verification: "unverified", enabled: false, capabilityIds: ["vcap_remote_v2"] });
    const wrongCapability = profile({ value: "vpf_h3_i2va_wrong_capability", capabilityIds: ["vcap_h3_t2va_20260906_02"] });
    expect(verifiedCanvasI2VAProfiles(capabilities(), [profile(), fl2va, remote, wrongCapability]).map((item) => item.selectorId)).toEqual(["wsl_h3_i2va_20260906"]);
    expect(unavailableCanvasVideoReasons(capabilities(), [fl2va, remote])).toEqual([
      "FL2VA is unavailable because its workflow evidence is not verified.",
      "Remote MiniMax V2 is unavailable for this Project; local H3 I2VA remains available when verified.",
    ]);
  });

  it("submits the semantic I2VA operation without changing the source", async () => {
    class TestImage {
      naturalWidth = 640;
      naturalHeight = 480;
      onload?: () => void;
      set src(_value: string) { queueMicrotask(() => this.onload?.()); }
    }
    vi.stubGlobal("Image", TestImage);
    const onSubmit = vi.fn(async () => undefined);
    render(<CanvasVideoBranchPanel parent={parent()} capabilities={capabilities()} profiles={[profile()]} onSubmit={onSubmit} onClose={vi.fn()} />);
    expect(await screen.findByRole("dialog", { name: "Create video from Adopted image" })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Instruction" }), { target: { value: "Animate a gentle push in" } });
    fireEvent.click(screen.getByRole("button", { name: "Generate video" }));
    await waitFor(() => expect(onSubmit).toHaveBeenCalledWith({ operation: "video_i2va", instruction: "Animate a gentle push in", workflowSelectorId: "wsl_h3_i2va_20260906", generationSettings: { frame_count: 121, duration_ms: 5000, fps: 24, width: 1024, height: 1024, codec: "h264", audio: true, poster_enabled: true } }));
  });
});

import { useImperativeHandle } from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MediaCreateWorkspace } from "./MediaCreateWorkspace";
import type { CreationArtifact } from "./api/creationArtifactsClient";

vi.mock("./MediaStage", async (importOriginal) => ({ ...await importOriginal<typeof import("./MediaStage")>(), MediaStage: (props: { inpaintOpen?: boolean; maskEditorRef: React.Ref<{ exportPNG: () => Promise<File>; clear: () => void }>; onMaskDirtyChange: (dirty: boolean) => void }) => {
  useImperativeHandle(props.maskEditorRef, () => ({ exportPNG: async () => new File(["mask"], "mask.png"), clear: () => {} }));
  return props.inpaintOpen ? <button onClick={(event) => { event.currentTarget.setAttribute("aria-pressed", "true"); props.onMaskDirtyChange(true); }} aria-pressed="false">Rectangle</button> : null;
} }));

const output = { media: "image" as const, status: "succeeded", createdAt: "2026-01-01", updatedAt: "2026-01-01", assetRoute: "/api/v1/assets/ast_source/content", assetId: "ast_source", outputVersionId: "outv_source", checksum: "b".repeat(64), width: 100, height: 100 };
const artifact = { id: "pdr_test", media: "image", settings: {}, latestOutput: output } as CreationArtifact;

describe("partial detail action", () => {
  it("opens the same editor in rectangle Focus mode and forwards its settings", async () => {
    const user = userEvent.setup();
    const applyFocusMask = vi.fn().mockResolvedValue(undefined);
    render(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={{ supported: true, applyMask: vi.fn(), applyFocusMask, focusStrengthSupported: true }} />);
    await user.click(screen.getByRole("button", { name: "部分を高精細化" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Rectangle" })).toHaveAttribute("aria-pressed", "true"));
    expect(screen.getByRole("checkbox", { name: "Focus" })).toBeChecked();
    await user.type(screen.getByLabelText("Strength (denoise)"), "0.45");
    await user.selectOptions(screen.getByLabelText("Processing scale"), "3");
    expect(screen.getByLabelText("Resolution")).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Apply mask" }));
    expect(applyFocusMask).toHaveBeenCalledWith(expect.any(File), "ast_source", expect.objectContaining({ scaleFactor: 3, targetMegapixels: 1, contextMargin: 0.25, maskExpand: 8, feather: 12, strength: 0.45 }));
  });
  it("blocks editor entry points while preparation is pending, including after a source change", async () => {
    const user = userEvent.setup();
    let finish!: () => void;
    const applyFocusMask = vi.fn(() => new Promise<void>((resolve) => { finish = resolve; }));
    const openInpaintRef: { current?: () => void } = {};
    const bridge = { supported: true, applyMask: vi.fn(), applyFocusMask };
    const view = render(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={bridge} openInpaintRef={openInpaintRef} />);
    await user.click(screen.getByRole("button", { name: "部分を高精細化" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Apply mask" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Apply mask" }));
    expect(screen.getByRole("button", { name: "Inpaint" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    openInpaintRef.current?.();
    expect(applyFocusMask).toHaveBeenCalledTimes(1);
    const next = { ...artifact, latestOutput: { ...output, assetId: "ast_next", outputVersionId: "outv_next" } };
    view.rerender(<MediaCreateWorkspace media="image" artifact={next} inpaintBridge={bridge} openInpaintRef={openInpaintRef} />);
    openInpaintRef.current?.();
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
    finish();
    await waitFor(() => expect(screen.getByRole("button", { name: "Inpaint" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Inpaint" }));
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
  });
  it("disables strength for an unsupported provider", async () => {
    const user = userEvent.setup();
    render(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={{ supported: true, applyMask: vi.fn(), applyFocusMask: vi.fn() }} />);
    await user.click(screen.getByRole("button", { name: "部分を高精細化" }));
    expect(screen.getByLabelText("Strength (denoise)")).toBeDisabled();
    expect(screen.getByText(/このモデルの Inpaint 経路では strength/)).toBeVisible();
  });
  it("disables the action when Focus is unavailable", () => {
    render(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={{ supported: true, applyMask: vi.fn(), focusReason: "Focus unavailable" }} />);
    expect(screen.getByRole("button", { name: "部分を高精細化" })).toBeDisabled();
  });
});


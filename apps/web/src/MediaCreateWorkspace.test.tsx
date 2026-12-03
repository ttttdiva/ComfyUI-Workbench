import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { MediaCreateWorkspace } from "./MediaCreateWorkspace";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import type { Job } from "./api/types";

const artifact: CreationArtifact = {
  id: "pdr_media_stage",
  media: "image",
  label: "Stage draft",
  prompt: "A quiet room",
  status: "succeeded",
  revisionId: "prv_media_stage",
  revisionChecksum: "a".repeat(64),
  revision: 1,
  references: [],
  settings: {},
  outputIds: ["out_1"],
  outputCount: 1,
  latestOutput: {
    media: "image",
    status: "succeeded",
    createdAt: "2026-09-01T00:00:00Z",
    updatedAt: "2026-09-01T00:00:00Z",
    assetRoute: "/api/v1/assets/ast_stage/content",
    assetId: "ast_stage",
    outputVersionId: "ov_stage",
    checksum: "b".repeat(64),
    mimeType: "image/png",
    width: 1024,
    height: 1024,
    label: "Quiet room",
  },
  createdAt: "2026-09-01T00:00:00Z",
  updatedAt: "2026-09-01T00:00:00Z",
};

const succeededImageJob = (id = "run_current", assetId = "ast_current", outputVersionId = "outv_current"): Job => ({
  id,
  status: "succeeded",
  progress: 100,
  prompt: "A current image",
  profile: "Image",
  createdAt: "2026-09-02T00:00:00Z",
  outputKind: "image",
  assetId,
  outputVersionId,
  output: {
    assetRoute: `/api/v1/assets/${assetId}/content`,
    width: 1536,
    height: 1280,
    label: "Current Run output",
  },
});

describe("MediaCreateWorkspace", () => {
  beforeEach(() => {
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:stage-test") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  });
  it.each([
    { media: "image" as const, mobile: false },
    { media: "image" as const, mobile: true },
    { media: "video" as const, mobile: false },
    { media: "video" as const, mobile: true },
  ])("keeps $media document actions outside the clipped stage (mobile=$mobile)", async ({ media, mobile }) => {
    const originalMatchMedia = window.matchMedia;
    window.matchMedia = vi.fn().mockReturnValue({ matches: mobile, addEventListener: vi.fn(), removeEventListener: vi.fn() });
    try {
      const user = userEvent.setup();
      const onSave = vi.fn();
      const view = render(<div style={{ overflow: "hidden" }}><MediaCreateWorkspace media={media} artifact={{ ...artifact, media }} toolstrip={<button type="button" onClick={onSave}>Save draft</button>} /></div>);
      const trigger = screen.getByRole("button", { name: "Creation / Save / Rename" });
      expect(screen.queryByRole("button", { name: "Save draft" })).not.toBeInTheDocument();

      await user.click(trigger);
      const dialog = await screen.findByRole("dialog", { name: "Creation / Save / Rename" });
      expect(view.container).not.toContainElement(dialog);
      expect(document.body).toContainElement(dialog);
      expect(trigger).toHaveAttribute("aria-controls", dialog.id);
      expect(trigger).toHaveAttribute("aria-expanded", "true");
      await user.click(within(dialog).getByRole("button", { name: "Save draft" }));
      expect(onSave).toHaveBeenCalledTimes(1);

      await user.keyboard("{Escape}");
      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      expect(trigger).toHaveFocus();
      expect(trigger).toHaveAttribute("aria-expanded", "false");
      view.unmount();
    } finally {
      window.matchMedia = originalMatchMedia;
    }
  });
  it("notifies inspected dimensions for the same immutable selection without adopting another source", async () => {
    const onPreviewChange = vi.fn();
    const unresolved = { ...artifact, latestOutput: { ...artifact.latestOutput!, width: undefined, height: undefined } };
    const { rerender } = render(<MediaCreateWorkspace media="image" artifact={unresolved} onPreviewChange={onPreviewChange} />);
    await waitFor(() => expect(onPreviewChange).toHaveBeenCalledWith(expect.objectContaining({ assetId: "ast_stage", width: undefined })));
    rerender(<MediaCreateWorkspace media="image" artifact={unresolved} onPreviewChange={onPreviewChange} inpaintBridge={{ supported: true, applyMask: vi.fn(), sourceOutput: artifact.latestOutput }} />);
    await waitFor(() => expect(onPreviewChange).toHaveBeenLastCalledWith(expect.objectContaining({ assetId: "ast_stage", width: 1024, height: 1024 })));
    rerender(<MediaCreateWorkspace media="image" artifact={unresolved} onPreviewChange={onPreviewChange} inpaintBridge={{ supported: true, applyMask: vi.fn(), sourceOutput: { ...artifact.latestOutput!, assetId: "ast_other" } }} />);
    await waitFor(() => expect(onPreviewChange).toHaveBeenLastCalledWith(expect.objectContaining({ assetId: "ast_stage", width: undefined })));
  });
  it("exposes stage rail actions with accessible names and keeps a failed later run from blanking the last success", async () => {
    const loadAssetMedia = vi.fn(async () => new Blob(["ok"], { type: "image/png" }));
    const onOutputAction = vi.fn();
    const { rerender } = render(
      <MediaCreateWorkspace media="image" artifact={artifact} loadAssetMedia={loadAssetMedia} onOutputAction={onOutputAction} variationAvailable>
        <div className="media-first-dock">Dock</div>
        <div className="media-first-inspector">Inspector</div>
      </MediaCreateWorkspace>,
    );

    const rail = screen.getByLabelText("Stage actions");
    for (const name of ["Body Repair", "Variation", "Use as reference", "Open Canvas", "Create Video", "Add to Storyboard", "Download", "History"]) {
      expect(within(rail).getByRole("button", { name })).toBeInTheDocument();
    }
    for (const name of ["Fit", "100%", "Zoom in", "Zoom out"]) expect(within(screen.getByLabelText("Preview controls")).getByRole("button", { name })).toBeInTheDocument();
    expect(screen.queryByRole("navigation", { name: "Global" })).not.toBeInTheDocument();
    expect(within(rail).queryByRole("button", { name: "Projects" })).not.toBeInTheDocument();
    expect(within(rail).queryByRole("button", { name: "Create" })).not.toBeInTheDocument();

    expect(await screen.findByRole("img", { name: "Quiet room" })).toBeInTheDocument();

    rerender(
      <MediaCreateWorkspace
        media="image"
        artifact={{
          ...artifact,
          status: "failed",
          latestOutput: { ...artifact.latestOutput!, status: "failed", label: "Failed run" },
        }}
        loadAssetMedia={loadAssetMedia}
        onOutputAction={onOutputAction}
        variationAvailable
      >
        <div className="media-first-dock">Dock</div>
      </MediaCreateWorkspace>,
    );

    expect(screen.getByRole("img", { name: "Quiet room" })).toBeInTheDocument();
    expect(screen.getByText(/last successful output stays on the stage/i)).toBeInTheDocument();
  });

  it("exposes Body Repair through the stage rail only when App-owned eligibility is ready", async () => {
    const user = userEvent.setup();
    const onBodyRepair = vi.fn();
    const { rerender } = render(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        bodyRepairAvailable
        onBodyRepair={onBodyRepair}
      />,
    );
    const button = screen.getByRole("button", { name: "Body Repair" });
    expect(button).not.toBeDisabled();
    expect(button).toHaveAttribute("title", "Body Repair");
    expect(document.getElementById(button.getAttribute("aria-describedby") ?? "")).toHaveTextContent("Body Repair");
    await user.click(button);
    expect(onBodyRepair).toHaveBeenCalledTimes(1);

    rerender(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        bodyRepairReason="The canonical Run is not an eligible succeeded image output."
        bodyRepairAvailable={false}
        onBodyRepair={onBodyRepair}
      />,
    );
    const disabled = screen.getByRole("button", { name: "Body Repair" });
    expect(disabled).toBeDisabled();
    expect(disabled).toHaveAttribute("aria-label", "Body Repair");
    expect(disabled).toHaveAttribute("title", expect.stringContaining("not an eligible"));
    expect(document.getElementById(disabled.getAttribute("aria-describedby") ?? "")).toHaveTextContent("not an eligible");
  });

  it("shows the live image Run progress directly on the center stage", () => {
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        generationJob={{
          id: "run_qwen_live_progress",
          status: "running",
          progress: 62,
          prompt: "Outfit transfer",
          profile: "Qwen-Image-2.1",
          seed: 42,
          createdAt: "2026-09-21T00:00:00Z",
          outputKind: "image",
        }}
      />,
    );

    const progress = screen.getByLabelText("Current generation progress");
    expect(progress).toHaveTextContent("Generating image");
    expect(progress).toHaveTextContent("62%");
    expect(within(progress).getByLabelText("Current generation progress: 62%")).toBeInTheDocument();
    expect(progress).toHaveTextContent("Live Qwen inference progress");
  });

  it("pin付き成功Runを遅れているProject投影より先に中央previewへ接続する", async () => {
    const loadAssetMedia = vi.fn(async () => new Blob(["ok"], { type: "image/png" }));
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        generationJob={succeededImageJob()}
        loadAssetMedia={loadAssetMedia}
      />,
    );

    const stage = screen.getByLabelText("Generated media stage");
    expect(stage).toHaveAttribute("data-output-version-id", "outv_current");
    expect(stage).toHaveAttribute("data-asset-id", "ast_current");
    expect(await screen.findByRole("img", { name: "Current Run output" })).toBeInTheDocument();
  });

  it("Jobより新しいProject outputが届いた後は古いactiveJobで上書きしない", async () => {
    const loadAssetMedia = vi.fn(async () => new Blob(["ok"], { type: "image/png" }));
    const newerProjectOutput = {
      ...artifact.latestOutput!,
      assetId: "ast_project_newer",
      outputVersionId: "outv_project_newer",
      assetRoute: "/api/v1/assets/ast_project_newer/content",
      label: "Newer Project output",
      createdAt: "2026-09-03T00:00:00Z",
      updatedAt: "2026-09-03T00:00:01Z",
    };
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={{ ...artifact, latestOutput: newerProjectOutput }}
        generationJob={succeededImageJob("run_old", "ast_old", "outv_old")}
        loadAssetMedia={loadAssetMedia}
      />,
    );

    const stage = screen.getByLabelText("Generated media stage");
    expect(stage).toHaveAttribute("data-output-version-id", "outv_project_newer");
    expect(await screen.findByRole("img", { name: "Newer Project output" })).toBeInTheDocument();
  });

  it("明示History previewを成功Runの自動選択で上書きしない", async () => {
    const loadAssetMedia = vi.fn(async () => new Blob(["ok"], { type: "image/png" }));
    const historyOutput = {
      ...artifact.latestOutput!,
      assetId: "ast_history",
      outputVersionId: "outv_history",
      assetRoute: "/api/v1/assets/ast_history/content",
      label: "Explicit History output",
    };
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        previewOutput={historyOutput}
        generationJob={succeededImageJob()}
        loadAssetMedia={loadAssetMedia}
      />,
    );

    const stage = screen.getByLabelText("Generated media stage");
    expect(stage).toHaveAttribute("data-output-version-id", "outv_history");
    expect(await screen.findByRole("img", { name: "Explicit History output" })).toBeInTheDocument();
  });

  it("same-Asset Body Repair source does not replace a selected immutable OutputVersion", () => {
    const current = { ...artifact.latestOutput!, assetId: "ast_shared_history", outputVersionId: "outv_current_shared", checksum: "c".repeat(64), assetRoute: "/api/v1/assets/ast_shared_history/content" };
    const history = { ...current, outputVersionId: "outv_history_shared", label: "Older immutable output" };
    render(<MediaCreateWorkspace media="image" artifact={{ ...artifact, latestOutput: current }} previewOutput={history} inpaintBridge={{ supported: true, sourceOutput: current, applyMask: vi.fn() }} />);
    expect(screen.getByLabelText("Generated media stage")).toHaveAttribute("data-output-version-id", "outv_history_shared");
  });

  it("keeps a known History OutputVersion when the Body Repair bridge is legacy asset-only", () => {
    const current = { ...artifact.latestOutput!, assetId: "ast_shared_legacy", outputVersionId: "outv_current_legacy", checksum: "d".repeat(64), assetRoute: "/api/v1/assets/ast_shared_legacy/content" };
    const selected = { ...current, outputVersionId: "outv_history_legacy", label: "Known History output" };
    const legacyBridge = { ...current, outputVersionId: undefined, runId: undefined };
    render(<MediaCreateWorkspace media="image" artifact={{ ...artifact, latestOutput: current }} previewOutput={selected} inpaintBridge={{ supported: true, sourceOutput: legacyBridge, applyMask: vi.fn() }} />);
    expect(screen.getByLabelText("Generated media stage")).toHaveAttribute("data-output-version-id", "outv_history_legacy");
  });

  it("does not replace a selected legacy History output with a known Body Repair bridge", () => {
    const current = { ...artifact.latestOutput!, assetId: "ast_shared_legacy_reverse", outputVersionId: "outv_current_legacy_reverse", runId: "run_current_legacy_reverse", checksum: "e".repeat(64), assetRoute: "/api/v1/assets/ast_shared_legacy_reverse/content" };
    const selectedLegacy = { ...current, outputVersionId: undefined, runId: undefined, label: "Legacy History output" };
    render(<MediaCreateWorkspace media="image" artifact={{ ...artifact, latestOutput: current }} previewOutput={selectedLegacy} inpaintBridge={{ supported: true, sourceOutput: current, applyMask: vi.fn() }} />);
    expect(screen.getByLabelText("Generated media stage")).not.toHaveAttribute("data-output-version-id");
  });

  it("RunのAsset content routeが不一致なら自動previewを表示しない", () => {
    const invalidJob = {
      ...succeededImageJob(),
      output: { ...succeededImageJob().output!, assetRoute: "https://example.invalid/image.png" },
    };
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={{ ...artifact, latestOutput: undefined, outputIds: [], outputCount: 0 }}
        generationJob={invalidJob}
      />,
    );

    const stage = screen.getByLabelText("Generated media stage");
    expect(stage).not.toHaveAttribute("data-asset-id");
    expect(stage).not.toHaveAttribute("data-output-version-id");
    expect(within(stage).queryByRole("img")).not.toBeInTheDocument();
  });

  it("shows the bounded server image failure while preserving terminal progress", () => {
    render(<MediaCreateWorkspace media="image" generationJob={{ ...succeededImageJob("run_mosaic_failure"), status: "failed", progress: 42, errorCode: "auto_mosaic_detection_failed" }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Automatic mosaic detection failed");
    expect(screen.getByLabelText("Current generation progress: 42%")).toBeInTheDocument();
  });

  it("hides Image-only Body Repair on Video even when an Image artifact remains selected", () => {
    const onBodyRepair = vi.fn();
    render(
      <MediaCreateWorkspace
        media="video"
        artifact={artifact}
        bodyRepairAvailable
        onBodyRepair={onBodyRepair}
      />,
    );

    expect(screen.queryByRole("button", { name: "Body Repair" })).not.toBeInTheDocument();
    expect(onBodyRepair).not.toHaveBeenCalled();
  });

  it("resets stage actions when switching from a successful draft to another empty draft", async () => {
    const loadAssetMedia = vi.fn(async () => new Blob(["ok"], { type: "image/png" }));
    const { rerender } = render(<MediaCreateWorkspace media="image" artifact={artifact} loadAssetMedia={loadAssetMedia} variationAvailable />);
    await waitFor(() => expect(screen.getByRole("img", { name: "Quiet room" })).toBeInTheDocument());
    rerender(<MediaCreateWorkspace media="image" artifact={{ ...artifact, id: "pdr_other_draft", latestOutput: undefined, outputIds: [], outputCount: 0 }} loadAssetMedia={loadAssetMedia} variationAvailable />);
    expect(screen.queryByRole("img", { name: "Quiet room" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Download" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Use as reference" })).toBeDisabled();
  });

  it("keeps Inpaint fail-closed when the composer bridge is unsupported", () => {
    render(
      <MediaCreateWorkspace
        media="image"
        artifact={artifact}
        inpaintBridge={{ supported: false, reason: "The selected model does not support inpaint.", applyMask: vi.fn() }}
      />,
    );
    expect(screen.queryByRole("button", { name: "Inpaint" })).not.toBeInTheDocument();
  });

  it("offers Focus Inpaint settings only when the composer bridge supports it", async () => {
    const user = userEvent.setup();
    const bridge = { supported: true, applyMask: vi.fn(), applyFocusMask: vi.fn() };
    const { rerender } = render(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={bridge} />);
    await user.click(within(screen.getByLabelText("Stage actions")).getByRole("button", { name: "Inpaint" }));
    const focus = screen.getByRole("checkbox", { name: "Focus" });
    expect(focus).toBeEnabled();
    expect(screen.queryByRole("group", { name: "Focus Inpaint settings" })).not.toBeInTheDocument();
    await user.click(focus);
    const settings = screen.getByRole("group", { name: "Focus Inpaint settings" });
    expect(within(settings).getByLabelText("Context")).toHaveValue("0.25");
    expect(within(settings).getByLabelText("Resolution")).toHaveValue("1");
    await user.selectOptions(within(settings).getByLabelText("Resolution"), "2");
    expect(within(settings).getByLabelText("Resolution")).toHaveValue("2");
    rerender(<MediaCreateWorkspace media="image" artifact={artifact} inpaintBridge={{ supported: true, applyMask: vi.fn(), focusReason: "Focus Inpaint needs the Image Tools service." }} />);
    expect(screen.getByRole("checkbox", { name: "Focus" })).toBeDisabled();
    expect(screen.queryByRole("group", { name: "Focus Inpaint settings" })).not.toBeInTheDocument();
  });

  it("downloads through the protected helper instead of a raw route", async () => {
    const click = vi.fn();
    const createElement = document.createElement.bind(document);
    vi.spyOn(document, "createElement").mockImplementation((tag: string) => {
      if (tag === "a") {
        const anchor = createElement("a");
        Object.defineProperty(anchor, "click", { value: click });
        return anchor;
      }
      return createElement(tag);
    });
    const objectUrl = vi.fn(() => "blob:media-first-download");
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: objectUrl });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    const loadAssetMedia = vi.fn(async () => new Blob(["bytes"], { type: "image/png" }));
    render(<MediaCreateWorkspace media="image" artifact={artifact} loadAssetMedia={loadAssetMedia} />);
    fireEvent.click(within(screen.getByLabelText("Stage actions")).getByRole("button", { name: "Download" }));
    expect(loadAssetMedia).toHaveBeenCalledWith("/api/v1/assets/ast_stage/content");
    await vi.waitFor(() => expect(click).toHaveBeenCalled());
    expect(objectUrl).toHaveBeenCalled();
  });
});


it("Mobileは空Stageを置かず、結果表示を往復しても入力を保持する", () => {
  const original = window.matchMedia;
  window.matchMedia = vi.fn().mockReturnValue({ matches: true, addEventListener: vi.fn(), removeEventListener: vi.fn() });
  try {
    const { rerender } = render(<MediaCreateWorkspace media="image"><input aria-label="Draft" defaultValue="original" /></MediaCreateWorkspace>);
    expect(screen.queryByLabelText("Preview controls")).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Draft" }), { target: { value: "keep this draft" } });
    rerender(<MediaCreateWorkspace media="image" artifact={artifact}><input aria-label="Draft" defaultValue="original" /></MediaCreateWorkspace>);
    expect(screen.queryByRole("textbox", { name: "Draft" })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Create" }));
    expect(screen.getByRole("textbox", { name: "Draft" })).toHaveValue("keep this draft");
  } finally { window.matchMedia = original; }
});

import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { WorkbenchShelf } from "./WorkbenchShelf";
import type { CreationArtifact } from "./api/creationArtifactsClient";
import shelfStyles from "./Workbench.css?raw";
import mediaStyles from "./MediaCreateWorkspace.css?raw";
import globalStyles from "./styles.css?raw";

const artifact: CreationArtifact = { id: "pdr_history", media: "image", label: "Saved image", status: "succeeded", revisionId: "prv_saved", revisionChecksum: "a".repeat(64), revision: 1, references: [], settings: {}, outputCount: 1, outputIds: ["outv_saved"], createdAt: "2026-09-19", updatedAt: "2026-09-19", latestOutput: { media: "image", status: "succeeded", assetId: "ast_saved", outputVersionId: "outv_saved", checksum: "b".repeat(64), createdAt: "2026-09-19", updatedAt: "2026-09-19" } };
const videoArtifact: CreationArtifact = { id: "pdr_video_history", media: "video", label: "Saved video", status: "succeeded", revisionId: "prv_video_saved", revisionChecksum: "d".repeat(64), revision: 1, references: [], settings: {}, outputCount: 1, outputIds: ["outv_video_saved"], createdAt: "2026-09-19", updatedAt: "2026-09-19", latestOutput: { media: "video", status: "succeeded", assetId: "ast_video_saved", outputVersionId: "outv_video_saved", runId: "run_video_saved", checksum: "e".repeat(64), createdAt: "2026-09-19", updatedAt: "2026-09-19" } };

describe("WorkbenchShelf", () => {
  it("失敗したサムネイルを既存ボタンの再選択で復旧する", async () => {
    const revoke = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:recovered-thumb"), revokeObjectURL: revoke }));
    const loader = vi.fn().mockRejectedValueOnce(new Error("502")).mockResolvedValueOnce(new Blob(["image"], { type: "image/png" }));
    const output = { ...artifact.latestOutput!, assetRoute: "/api/v1/assets/ast_saved/content" };
    const { unmount } = render(<WorkbenchShelf artifacts={[]} outputs={[output]} loadAssetMedia={loader} />);
    const button = screen.getByRole("button", { name: "Preview output 1" });
    await screen.findByText("プレビュー取得失敗・選択で再試行");
    expect(loader).toHaveBeenCalledTimes(1);
    fireEvent.click(button);
    await waitFor(() => expect(within(button).getByRole("presentation")).toHaveAttribute("src", "blob:recovered-thumb"));
    expect(loader).toHaveBeenCalledTimes(2);
    unmount();
    expect(revoke).toHaveBeenCalledWith("blob:recovered-thumb");
    vi.unstubAllGlobals();
  });
  it("出力切替後に旧サムネイルの遅い応答を表示しない", async () => {
    const revoke = vi.fn();
    vi.stubGlobal("URL", Object.assign(URL, { createObjectURL: vi.fn(() => "blob:new-output"), revokeObjectURL: revoke }));
    let resolveOld!: (blob: Blob) => void;
    const loader = vi.fn().mockImplementationOnce(() => new Promise<Blob>(resolve => { resolveOld = resolve; })).mockResolvedValueOnce(new Blob(["new"]));
    const old = { ...artifact.latestOutput!, assetRoute: "/api/v1/assets/ast_old/content" };
    const next = { ...old, assetId: "ast_new", outputVersionId: "outv_new", assetRoute: "/api/v1/assets/ast_new/content" };
    const { rerender, unmount } = render(<WorkbenchShelf artifacts={[{ ...artifact, latestOutput: old }]} loadAssetMedia={loader} />);
    await waitFor(() => expect(loader).toHaveBeenCalledTimes(1));
    rerender(<WorkbenchShelf artifacts={[{ ...artifact, latestOutput: next }]} loadAssetMedia={loader} />);
    await waitFor(() => expect(screen.getByRole("presentation")).toHaveAttribute("src", "blob:new-output"));
    resolveOld(new Blob(["old"]));
    await waitFor(() => expect(URL.createObjectURL).toHaveBeenCalledTimes(1));
    unmount(); expect(revoke).toHaveBeenCalledWith("blob:new-output"); vi.unstubAllGlobals();
  });
  it.each([186, 140])("keeps shelf controls compact at %ipx width", async (width) => {
    const style = document.createElement("style");
    style.textContent = `${mediaStyles}\n${globalStyles}\n${shelfStyles}`;
    document.head.appendChild(style);
    try {
      const user = userEvent.setup();
      const { container } = render(<div className="studio-shell llm-controls" style={{ width }}><WorkbenchShelf artifacts={[]} onAssetSelect={() => undefined} /></div>);
      const shelf = container.querySelector(".workbench-shelf")!;
      const tabs = within(screen.getByRole("group", { name: "History sources" })).getAllByRole("button");
      const controls = [...tabs, screen.getByRole("button", { name: "Collapse History" }), screen.getByRole("button", { name: "Search history and assets" }), screen.getByRole("combobox", { name: "Filter history media" })];
      for (const control of controls) {
        expect(getComputedStyle(control).height).toBe("36px");
        expect(getComputedStyle(control).minHeight).toBe("36px");
      }
      await user.click(controls[3]);
      expect(screen.getByRole("searchbox", { name: "Search history and assets" })).toHaveFocus();
      expect(getComputedStyle(screen.getByRole("searchbox")).height).toBe("36px");
      await user.click(controls[1]);
      expect(controls[1]).toHaveAttribute("aria-pressed", "true");
      expect(shelf).toBeInTheDocument();
    } finally {
      style.remove();
    }
  });
  it("orders Creation and historical outputs together with the newest result first", () => {
    render(<WorkbenchShelf artifacts={[artifact]} outputs={[{ ...artifact.latestOutput!, assetId: "ast_new", outputVersionId: "outv_new", createdAt: "2026-09-20T04:00:00Z" }]} />);
    expect(Array.from(document.querySelectorAll('.workbench-thumbnail')).map(item => item.getAttribute('data-asset-id'))).toEqual(["ast_new", "ast_saved"]);
  });
  it("keeps distinct immutable outputs that share one backing Asset", () => {
    const oldRun = { ...artifact.latestOutput!, label: "Older run", outputVersionId: "outv_old_run", createdAt: "2026-09-18T04:00:00Z" };
    const newRun = { ...artifact.latestOutput!, label: "Newer run", outputVersionId: "outv_new_run", createdAt: "2026-09-20T04:00:00Z" };
    render(<WorkbenchShelf artifacts={[artifact]} outputs={[oldRun, newRun]} />);
    expect(document.querySelector('[title="Newer run"]')).toBeInTheDocument();
    expect(document.querySelector('[title="Older run"]')).toBeInTheDocument();
    expect(document.querySelector('[title="Saved image"]')).toBeInTheDocument();
  });
  it("does not join contradictory Run identity onto an image Creation", () => {
    const rawOutput = { ...artifact.latestOutput!, label: "Contradictory raw output", runId: "run_other", assetId: "ast_other" };
    render(<WorkbenchShelf artifacts={[{ ...artifact, latestOutput: { ...artifact.latestOutput!, runId: "run_saved" } }]} outputs={[rawOutput]} />);
    expect(document.querySelector('[title="Saved image"]')).toBeInTheDocument();
    expect(document.querySelector('[title="Contradictory raw output"]')).toBeInTheDocument();
  });
  it("marks only the selected OutputVersion when same-asset history entries are previewed", async () => {
    const user = userEvent.setup();
    const oldRun = { ...artifact.latestOutput!, label: "Older run", outputVersionId: "outv_old_run", createdAt: "2026-09-18T04:00:00Z" };
    const newRun = { ...artifact.latestOutput!, label: "Newer run", outputVersionId: "outv_new_run", createdAt: "2026-09-20T04:00:00Z" };
    const preview = vi.fn();
    render(<WorkbenchShelf artifacts={[]} outputs={[oldRun, newRun]} onPreview={preview} />);
    await user.click(screen.getByRole("button", { name: "Preview output 1" }));
    const buttons = screen.getAllByRole("button", { name: /Preview output/ });
    expect(buttons.filter((button) => button.getAttribute("aria-pressed") === "true")).toHaveLength(1);
    expect(preview).toHaveBeenCalledWith(newRun);
  });
  it("offers immutable settings loading for a raw image Run", async () => {
    const user = userEvent.setup();
    const output = { ...artifact.latestOutput!, runId: "run_raw_history", outputVersionId: "outv_raw_history", assetId: "ast_raw_history", checksum: "c".repeat(64), createdAt: "2026-09-20T04:00:00Z" };
    const load = vi.fn();
    render(<WorkbenchShelf artifacts={[]} outputs={[output]} onLoadOutputSettings={load} />);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Preview output 1" }));
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(load).toHaveBeenCalledWith(output);
  });
  it("uses a matching raw video plan for settings while preview remains read-only", async () => {
    const user = userEvent.setup(); const select = vi.fn(); const load = vi.fn(); const preview = vi.fn();
    const rawVideoOutput = { ...videoArtifact.latestOutput!, label: "Raw video output", videoPlanId: "vpl_video_post" };
    render(<WorkbenchShelf artifacts={[videoArtifact]} outputs={[rawVideoOutput]} onSelect={select} onLoadOutputSettings={load} onPreview={preview} />);
    const thumb = screen.getByRole("button", { name: "Select Saved video" });
    await user.click(thumb);
    expect(preview).toHaveBeenCalledWith(rawVideoOutput);
    expect(load).not.toHaveBeenCalled();
    expect(select).not.toHaveBeenCalled();
    fireEvent.contextMenu(thumb);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(rawVideoOutput);
    expect(select).not.toHaveBeenCalled();
  });
  it.each([
    ["vpl_video_a", "vpl_video_b"],
    ["vpl_video_b", "vpl_video_a"],
  ])("does not pick an actual plan from contradictory raw rows (%s first)", async (firstPlan, secondPlan) => {
    const user = userEvent.setup(); const select = vi.fn(); const load = vi.fn();
    const first = { ...videoArtifact.latestOutput!, videoPlanId: firstPlan };
    const second = { ...videoArtifact.latestOutput!, videoPlanId: secondPlan };
    render(<WorkbenchShelf artifacts={[videoArtifact]} outputs={[first, second]} onSelect={select} onLoadOutputSettings={load} />);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved video" }));
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(load).not.toHaveBeenCalled();
    expect(select).toHaveBeenCalledWith(videoArtifact, { restoreOutputSettings: true });
  });
  it("keeps latest preview and reference metadata when the raw plan row is sparse", async () => {
    const user = userEvent.setup(); const load = vi.fn(); const apply = vi.fn(); const preview = vi.fn();
    const latest = { ...videoArtifact.latestOutput!, posterRoute: "/api/v1/assets/ast_video_saved/poster", checksum: "e".repeat(64) };
    const sparseArtifact = { ...videoArtifact, latestOutput: latest };
    const sparseRaw = { media: "video" as const, status: "succeeded" as const, outputVersionId: latest.outputVersionId, runId: latest.runId, assetId: latest.assetId, createdAt: latest.createdAt, updatedAt: latest.updatedAt, videoPlanId: "vpl_video_sparse" };
    render(<WorkbenchShelf artifacts={[sparseArtifact]} outputs={[sparseRaw]} onLoadOutputSettings={load} onPreview={preview} referenceActions={[{ label: "Video reference", apply }]} />);
    const thumb = screen.getByRole("button", { name: "Select Saved video" });
    await user.click(thumb);
    expect(preview).toHaveBeenCalledWith(expect.objectContaining({ posterRoute: latest.posterRoute, checksum: latest.checksum, videoPlanId: sparseRaw.videoPlanId }));
    fireEvent.contextMenu(thumb);
    await user.click(screen.getByRole("menuitem", { name: /参照として追加/ }));
    await user.click(screen.getByRole("menuitem", { name: "Video reference" }));
    expect(apply).toHaveBeenCalledWith(expect.objectContaining({ posterRoute: latest.posterRoute, checksum: latest.checksum, videoPlanId: sparseRaw.videoPlanId }));
    fireEvent.contextMenu(thumb);
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(load).toHaveBeenCalledTimes(1);
    expect(load).toHaveBeenCalledWith(expect.objectContaining({ posterRoute: latest.posterRoute, checksum: latest.checksum, videoPlanId: sparseRaw.videoPlanId }));
  });
  it("keeps the legacy Creation restore when a video raw row has no plan", async () => {
    const user = userEvent.setup(); const select = vi.fn(); const load = vi.fn();
    const rawVideoOutput = { ...videoArtifact.latestOutput!, label: "Legacy video output", videoPlanId: undefined };
    render(<WorkbenchShelf artifacts={[videoArtifact]} outputs={[rawVideoOutput]} onSelect={select} onLoadOutputSettings={load} />);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved video" }));
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(select).toHaveBeenCalledWith(videoArtifact, { restoreOutputSettings: true });
    expect(load).not.toHaveBeenCalled();
  });
  it("falls back to Creation restore when the actual-plan callback is unavailable", async () => {
    const user = userEvent.setup(); const select = vi.fn();
    const rawVideoOutput = { ...videoArtifact.latestOutput!, videoPlanId: "vpl_video_saved" };
    render(<WorkbenchShelf artifacts={[videoArtifact]} outputs={[rawVideoOutput]} onSelect={select} />);
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved video" }));
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
    expect(select).toHaveBeenCalledWith(videoArtifact, { restoreOutputSettings: true });
  });
  it("does not infer a video output match from a shared Asset alone", () => {
    const legacyArtifact = { ...videoArtifact, latestOutput: { ...videoArtifact.latestOutput!, outputVersionId: undefined, runId: undefined } };
    const assetOnlyOutput = { ...legacyArtifact.latestOutput!, label: "Asset-only video" };
    render(<WorkbenchShelf artifacts={[legacyArtifact]} outputs={[assetOnlyOutput]} />);
    expect(screen.getByRole("button", { name: "Select Saved video" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Preview output 2" })).toBeInTheDocument();
  });
  it("keeps the legacy asset fallback only when both outputs lack an OutputVersion", () => {
    const legacyArtifact = { ...artifact, latestOutput: { ...artifact.latestOutput!, outputVersionId: undefined } };
    const legacyOutput = { ...artifact.latestOutput!, outputVersionId: undefined, label: "Legacy duplicate" };
    render(<WorkbenchShelf artifacts={[legacyArtifact]} outputs={[legacyOutput]} />);
    expect(document.querySelector('[title="Legacy duplicate"]')).not.toBeInTheDocument();
    expect(document.querySelector('[title="Saved image"]')).toBeInTheDocument();
  });
  it("filters the existing projection without selecting or mutating a source", async () => {
    const user = userEvent.setup(); const preview = vi.fn();
    render(<WorkbenchShelf artifacts={[artifact]} outputs={[{ media: "video", status: "succeeded", label: "Video take", assetId: "ast_video", createdAt: "", updatedAt: "" }]} onPreview={preview} />);
    await user.selectOptions(screen.getByRole("combobox", { name: "Filter history media" }), "video");
    expect(screen.queryByRole("button", { name: "Select Saved image" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Preview output 1" })).toBeInTheDocument();
    await user.selectOptions(screen.getByRole("combobox", { name: "Filter history media" }), "all");
    await user.click(screen.getByRole("button", { name: "Search history and assets" }));
    await user.type(screen.getByRole("searchbox", { name: "Search history and assets" }), "Saved image");
    expect(screen.getByRole("button", { name: "Select Saved image" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Preview output 1" })).not.toBeInTheDocument();
    expect(preview).not.toHaveBeenCalled();
  });
  it("previews without restoring settings and keeps explicit restore/reference actions separate", async () => {
    const user = userEvent.setup(); const onSelect = vi.fn(); const onReference = vi.fn(); const onPreview = vi.fn();
    render(<WorkbenchShelf artifacts={[artifact]} onSelect={onSelect} onReference={onReference} onPreview={onPreview} />);
    expect(screen.queryByRole("button", { name: "設定を読み込む" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Select Saved image" }));
    expect(onPreview).toHaveBeenCalledWith(artifact.latestOutput); expect(onSelect).not.toHaveBeenCalled();
    expect(screen.queryByRole("menu")).not.toBeInTheDocument();
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved image" }));
    await user.click(screen.getByRole("menuitem", { name: "参照として追加" }));
    expect(onReference).toHaveBeenCalledWith(artifact.latestOutput); expect(onSelect).not.toHaveBeenCalled();
    fireEvent.contextMenu(screen.getByRole("button", { name: "Select Saved image" }));
    await user.click(screen.getByRole("menuitem", { name: "設定を読み込む" })); expect(onSelect).toHaveBeenCalledWith(artifact, { restoreOutputSettings: true });
    await user.click(screen.getByRole("button", { name: "Collapse History" }));
    expect(screen.queryByRole("button", { name: "Select Saved image" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Expand History" })); expect(screen.getByRole("button", { name: "Select Saved image" })).toBeInTheDocument();
  });
  it("offers capability reference purposes without fabricating a historical Creation", async () => {
    const user = userEvent.setup(); const apply = vi.fn(); const restore = vi.fn();
    render(<WorkbenchShelf artifacts={[]} outputs={[artifact.latestOutput!]} onSelect={restore} referenceActions={[{ label: "Image to Image", apply }, { label: "Vibe", apply, available: () => false }]} />);
    const thumb = screen.getByRole("button", { name: "Preview output 1" });
    thumb.focus(); await user.keyboard("{Shift>}{F10}{/Shift}");
    expect(screen.queryByRole("menuitem", { name: "設定を読み込む" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("menuitem", { name: /参照として追加/ }));
    const submenu = screen.getByRole("menu", { name: "Reference purposes" });
    expect(within(submenu).queryByText("Vibe")).not.toBeInTheDocument();
    await user.click(within(submenu).getByRole("menuitem", { name: "Image to Image" }));
    expect(apply).toHaveBeenCalledWith(artifact.latestOutput); expect(restore).not.toHaveBeenCalled();
    expect(thumb).toHaveFocus(); expect(screen.queryByRole("menu")).not.toBeInTheDocument();
  });
  it("binds an existing Asset without leaving the creation workspace", async () => {
    const user = userEvent.setup(); const pick = vi.fn();
    render(<WorkbenchShelf artifacts={[]} assets={[{ assetId: "ast_ref", checksum: "c".repeat(64), state: "ready", mediaType: "picture", mimeType: "image/png", label: "Source", contentUrl: "" }]} onAssetSelect={pick} />);
    await user.click(within(screen.getByRole("group", { name: "History sources" })).getAllByRole("button")[1]); await user.click(screen.getByRole("button", { name: "参照を選択 Source" })); expect(pick).toHaveBeenCalledWith("ast_ref");
  });
});

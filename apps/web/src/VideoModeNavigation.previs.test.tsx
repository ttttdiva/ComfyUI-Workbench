import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { VideoModeNavigation } from "./VideoModeNavigation";

afterEach(cleanup);

describe("通常Video内のプレビズnavigation", () => {
  it("adapterが無い既存hostのタブを変えない", () => {
    render(<VideoModeNavigation value="general" onChange={vi.fn()} productionAvailable />);
    expect(screen.getAllByRole("tab")).toHaveLength(3);
    expect(screen.queryByRole("tab", { name: "プレビズからアニメ化" })).not.toBeInTheDocument();
  });

  it("追加modeを既存Videoのtabとして選択する", () => {
    const change = vi.fn();
    render(<VideoModeNavigation value="previs" onChange={change} previsAvailable productionAvailable />);
    const tab = screen.getByRole("tab", { name: "プレビズからアニメ化" });
    expect(tab).toHaveAttribute("aria-selected", "true"); expect(tab).toHaveAttribute("aria-controls", "video-panel-previs");
    fireEvent.click(tab); expect(change).toHaveBeenCalledWith("previs");
  });

  it("既存の矢印keyboard操作から新modeへ到達する", () => {
    const change = vi.fn();
    render(<VideoModeNavigation value="general" onChange={change} previsAvailable />);
    const general = screen.getByRole("tab", { name: "General Video" }); general.focus();
    fireEvent.keyDown(general, { key: "ArrowRight" });
    expect(change).toHaveBeenCalledWith("previs"); expect(screen.getByRole("tab", { name: "プレビズからアニメ化" })).toHaveFocus();
  });
});

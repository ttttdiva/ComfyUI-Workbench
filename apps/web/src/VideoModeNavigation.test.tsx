import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { useState } from "react";
import { VideoModeNavigation } from "./VideoModeNavigation";

describe("Video navigation", () => {
  it("keeps General, H3 Single and Production in one keyboard accessible switch", () => {
    const change = vi.fn();
    render(<VideoModeNavigation value="single" onChange={change} productionAvailable />);
    expect(screen.getAllByRole("tablist")).toHaveLength(1);
    const single = screen.getByRole("tab", { name: "MiniMax H3" });
    expect(single).toHaveAttribute("aria-selected", "true");
    fireEvent.click(screen.getByRole("tab", { name: "Production / Context Loop" }));
    expect(change).toHaveBeenCalledWith("production");
    single.focus(); fireEvent.keyDown(single, { key: "Home", code: "Home" });
    expect(screen.getByRole("tab", { name: "General Video" })).toHaveFocus();
  });
  it("does not offer an unconnected Production service", () => {
    render(<VideoModeNavigation value="general" onChange={vi.fn()} />);
    expect(screen.queryByRole("tab", { name: "Production / Context Loop" })).not.toBeInTheDocument();
  });

  it("scrolls the focused tab into the bounded navigation viewport", () => {
    const { container } = render(<VideoModeNavigation value="single" onChange={vi.fn()} productionAvailable />);
    const navigation = container.querySelector<HTMLElement>('[role="tablist"]');
    const single = screen.getByRole("tab", { name: "MiniMax H3" });
    const production = screen.getByRole("tab", { name: "Production / Context Loop" });
    if (!navigation) throw new Error("navigation not rendered");
    Object.defineProperty(navigation, "scrollLeft", { configurable: true, writable: true, value: 0 });
    vi.spyOn(navigation, "getBoundingClientRect").mockReturnValue({ left: 0, right: 320, top: 0, bottom: 38, width: 320, height: 38, x: 0, y: 0, toJSON: () => ({}) } as DOMRect);
    vi.spyOn(production, "getBoundingClientRect").mockReturnValue({ left: 300, right: 430, top: 0, bottom: 38, width: 130, height: 38, x: 300, y: 0, toJSON: () => ({}) } as DOMRect);
    production.focus();
    expect(navigation.scrollLeft).toBe(110);
    navigation.scrollLeft = 40;
    vi.spyOn(single, "getBoundingClientRect").mockReturnValue({ left: -40, right: 80, top: 0, bottom: 38, width: 120, height: 38, x: -40, y: 0, toJSON: () => ({}) } as DOMRect);
    single.focus();
    expect(navigation.scrollLeft).toBe(0);
  });

  it("restores focus to the replacement tab after mode switching remounts navigation", async () => {
    function RemountingNavigation() {
      const [mode, setMode] = useState<"general" | "production">("general");
      return <VideoModeNavigation key={mode} value={mode} onChange={(next) => setMode(next as "general" | "production")} productionAvailable />;
    }
    render(<RemountingNavigation />);
    const general = screen.getByRole("tab", { name: "General Video" });
    general.focus();
    fireEvent.keyDown(general, { key: "End", code: "End" });
    await waitFor(() => expect(screen.getByRole("tab", { name: "Production / Context Loop" })).toHaveFocus());
    expect(screen.getByRole("tab", { name: "Production / Context Loop" })).toHaveAttribute("aria-selected", "true");
  });

  it("drops a stale focus frame when its target is no longer selected", () => {
    const frames: FrameRequestCallback[] = [];
    const raf = vi.spyOn(window, "requestAnimationFrame").mockImplementation((callback) => { frames.push(callback); return frames.length; });
    const onChange = vi.fn();
    try {
      const { rerender } = render(<VideoModeNavigation value="general" onChange={onChange} productionAvailable />);
      const general = screen.getByRole("tab", { name: "General Video" });
      general.focus();
      fireEvent.keyDown(general, { key: "End", code: "End" });
      rerender(<VideoModeNavigation value="production" onChange={onChange} productionAvailable />);
      rerender(<VideoModeNavigation value="general" onChange={onChange} productionAvailable />);
      const currentGeneral = screen.getByRole("tab", { name: "General Video" });
      currentGeneral.focus();
      frames.forEach((callback) => callback(0));
      expect(currentGeneral).toHaveFocus();
      expect(screen.getByRole("tab", { name: "Production / Context Loop" })).toHaveAttribute("aria-selected", "false");
    } finally {
      raf.mockRestore();
    }
  });
});

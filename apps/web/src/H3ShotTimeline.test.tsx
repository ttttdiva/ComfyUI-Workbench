import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { H3ShotTimeline } from "./H3ShotTimeline";
import { createDefaultDirectorDraft } from "./api/h3Draft";

describe("Shot timing", () => {
  it("projects only explicit timing and keeps automatic timing unestimated", () => {
    const draft = createDefaultDirectorDraft("Camera follows the subject");
    draft.mode = "directed"; draft.durationMs = 5000;
    draft.shots = [{ ...draft.shots[0], shotId: "shot-first", startTimeMs: 0 }, { ...draft.shots[0], shotId: "shot-auto", startTimeMs: null }];
    const { rerender } = render(<H3ShotTimeline draft={draft} />);
    expect(screen.getByRole("button", { name: "Shot 1 0.0s · start" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Shot 2 · Auto timing" })).toBeInTheDocument();
    expect(screen.queryByText("0.0s – 5.0s")).not.toBeInTheDocument();
    rerender(<H3ShotTimeline draft={{ ...draft, shots: [draft.shots[0], { ...draft.shots[1], startTimeMs: 2000 }] }} />);
    expect(screen.getByText("0.0s – 2.0s")).toBeInTheDocument(); expect(screen.getByText("2.0s – 5.0s")).toBeInTheDocument();
  });
  it("focuses the existing shot editor without changing timing", async () => {
    const draft = createDefaultDirectorDraft("One shot"); draft.mode = "directed";
    render(<><textarea aria-label="Shot 1 scene" /><H3ShotTimeline draft={draft} /></>);
    const editor = screen.getByRole("textbox"); editor.scrollIntoView = vi.fn();
    fireEvent.click(screen.getByRole("button", { name: /Shot 1/ })); await waitFor(() => expect(editor).toHaveFocus());
    expect(draft.shots[0].startTimeMs).toBe(0);
  });
});

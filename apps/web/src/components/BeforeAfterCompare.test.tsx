import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { BeforeAfterCompare } from "./BeforeAfterCompare";

describe("BeforeAfterCompare", () => {
  it("supports split, toggle and hold-to-original without swapping sources", async () => {
    const user = userEvent.setup();
    render(<BeforeAfterCompare beforeUrl="blob:before" afterUrl="blob:after" beforeLabel="Source" afterLabel="Result" />);
    const after = screen.getByRole("img", { name: "Result" });
    expect(screen.getByRole("img", { name: "Source" })).toHaveAttribute("src", "blob:before");
    expect(after).toHaveAttribute("src", "blob:after");
    fireEvent.change(screen.getByLabelText("Before / After split"), { target: { value: "30" } });
    expect(after.style.clipPath).toBe("inset(0 0 0 30%)");

    const hold = screen.getByRole("button", { name: "Hold for Source" });
    fireEvent.pointerDown(hold, { pointerId: 1 });
    expect(after.style.clipPath).toBe("inset(0 0 0 100%)");
    fireEvent.pointerUp(hold, { pointerId: 1 });
    expect(after.style.clipPath).toBe("inset(0 0 0 30%)");
    fireEvent.keyDown(hold, { key: " " });
    expect(after.style.clipPath).toBe("inset(0 0 0 100%)");
    fireEvent.keyUp(hold, { key: " " });

    await user.click(screen.getByRole("button", { name: "Toggle" }));
    expect(screen.queryByLabelText("Before / After split")).not.toBeInTheDocument();
    expect(after.style.clipPath).toBe("none");
    await user.click(screen.getByRole("button", { name: "Showing Result" }));
    expect(after.style.clipPath).toBe("inset(0 0 0 100%)");
    expect(screen.getByRole("button", { name: "Showing Source" })).toHaveAttribute("aria-pressed", "true");
  });
});

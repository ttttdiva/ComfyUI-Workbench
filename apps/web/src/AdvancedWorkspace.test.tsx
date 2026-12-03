import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import AdvancedWorkspace from "./AdvancedWorkspace";

describe("Advanced grouped workspace", () => {
  it("keeps production surfaces grouped and switchable", () => {
    const onSurfaceChange = vi.fn();
    render(<AdvancedWorkspace onSurfaceChange={onSurfaceChange} />);
    expect(screen.getByRole("tab", { name: /Production Graph/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /^Pipeline/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /^Identity/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /^Retrieval/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /^Diagnostics/i })).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Advancedの説明" }));
    expect(screen.getByRole("dialog", { name: "Advancedの説明" })).toHaveTextContent(/Create, Canvas, and Library remain focused/i);
    fireEvent.click(screen.getByRole("tab", { name: /^Diagnostics/i }));
    expect(onSurfaceChange).toHaveBeenCalledWith("diagnostics");
    expect(screen.getByRole("tabpanel")).toHaveTextContent(/Diagnostics/i);
  });
});

import { fireEvent, render, screen } from "@testing-library/react";
import type { FormEvent } from "react";
import { describe, expect, it, vi } from "vitest";

import { InlineHelp } from "./InlineHelp";

describe("InlineHelp", () => {
  it("keeps the explanation behind one small question trigger", () => {
    render(<InlineHelp label="Prompt">Prompt is sent to the selected model.</InlineHelp>);

    const trigger = screen.getByRole("button", { name: "Promptの説明" });
    expect(trigger).toHaveAttribute("type", "button");
    expect(trigger).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByRole("dialog", { name: "Promptの説明" })).not.toBeInTheDocument();

    fireEvent.click(trigger);

    expect(trigger).toHaveAttribute("aria-expanded", "true");
    const popover = screen.getByRole("dialog", { name: "Promptの説明" });
    expect(trigger).toHaveAttribute("aria-controls", popover.id);
    expect(popover).toHaveTextContent("Prompt is sent to the selected model.");
  });

  it("opens from Enter and Space, and closes from Escape", () => {
    render(<InlineHelp label="Model"><button type="button">Model guide</button></InlineHelp>);
    const trigger = screen.getByRole("button", { name: "Modelの説明" });

    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter", code: "Enter" });
    fireEvent.keyUp(trigger, { key: "Enter", code: "Enter" });
    expect(screen.getByRole("dialog", { name: "Modelの説明" })).toBeInTheDocument();

    fireEvent.keyDown(trigger, { key: "Escape", code: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Modelの説明" })).not.toBeInTheDocument();
    expect(document.activeElement).toBe(trigger);

    fireEvent.keyDown(trigger, { key: " ", code: "Space" });
    fireEvent.keyUp(trigger, { key: " ", code: "Space" });
    const popover = screen.getByRole("dialog", { name: "Modelの説明" });
    expect(popover).toBeInTheDocument();
    const guide = screen.getByRole("button", { name: "Model guide" });
    guide.focus();
    fireEvent.keyDown(guide, { key: "Escape", code: "Escape" });
    expect(screen.queryByRole("dialog", { name: "Modelの説明" })).not.toBeInTheDocument();
    expect(document.activeElement).toBe(trigger);
  });

  it("captures Escape after Tab moved focus to another form control", () => {
    const parentEscape = vi.fn();
    render(
      <div onKeyDown={(event) => { if (event.key === "Escape") parentEscape(); }}>
        <InlineHelp label="Prompt">The prompt is sent to the selected model.</InlineHelp>
        <label>Next field<input aria-label="Next field" /></label>
      </div>,
    );
    const trigger = screen.getByRole("button", { name: "Promptの説明" });
    fireEvent.click(trigger);
    const nextField = screen.getByRole("textbox", { name: "Next field" });
    nextField.focus();

    fireEvent.keyDown(nextField, { key: "Escape", code: "Escape" });

    expect(parentEscape).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog", { name: "Promptの説明" })).not.toBeInTheDocument();
    expect(document.activeElement).toBe(trigger);
  });

  it("closes an open help before keyboard-opening the next help", () => {
    render(
      <div>
        <InlineHelp label="First">First explanation.</InlineHelp>
        <InlineHelp label="Second">Second explanation.</InlineHelp>
      </div>,
    );
    const first = screen.getByRole("button", { name: "Firstの説明" });
    const second = screen.getByRole("button", { name: "Secondの説明" });

    first.focus();
    fireEvent.keyDown(first, { key: "Enter", code: "Enter" });
    expect(screen.getByRole("dialog", { name: "Firstの説明" })).toBeInTheDocument();

    second.focus();
    fireEvent.keyDown(second, { key: "Enter", code: "Enter" });

    expect(screen.queryByRole("dialog", { name: "Firstの説明" })).not.toBeInTheDocument();
    expect(screen.getByRole("dialog", { name: "Secondの説明" })).toBeInTheDocument();
    expect(screen.getAllByRole("dialog")).toHaveLength(1);
    expect(document.activeElement).toBe(second);
  });

  it("closes on outside interaction, preserving another control's focus", () => {
    render(
      <div>
        <InlineHelp label="Seed">A seed controls deterministic variation.</InlineHelp>
        <button type="button">Outside</button>
      </div>,
    );
    const trigger = screen.getByRole("button", { name: "Seedの説明" });
    fireEvent.click(trigger);
    const outside = screen.getByRole("button", { name: "Outside" });
    outside.focus();

    fireEvent.click(outside);

    expect(screen.queryByRole("dialog", { name: "Seedの説明" })).not.toBeInTheDocument();
    expect(document.activeElement).toBe(outside);

    fireEvent.click(trigger);
    fireEvent.click(document.body);
    expect(screen.queryByRole("dialog", { name: "Seedの説明" })).not.toBeInTheDocument();
    expect(document.activeElement).toBe(trigger);
  });

  it("does not activate a clickable parent row or submit its form", () => {
    const onRowClick = vi.fn();
    const onSubmit = vi.fn((event: FormEvent) => event.preventDefault());
    render(
      <form onSubmit={onSubmit}>
        <div role="row" onClick={onRowClick}>
          <InlineHelp label="Reference">Reference images guide the result.</InlineHelp>
        </div>
      </form>,
    );
    const trigger = screen.getByRole("button", { name: "Referenceの説明" });

    fireEvent.click(trigger);

    expect(onRowClick).not.toHaveBeenCalled();
    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByRole("dialog", { name: "Referenceの説明" })).toBeInTheDocument();
  });

});

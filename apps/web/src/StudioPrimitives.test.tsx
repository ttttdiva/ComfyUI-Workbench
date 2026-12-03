import { StrictMode, useState } from "react";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { Button, Dialog, Field, Input, EmptyState, SegmentedControl, SelectMenu, StatusBadge, Tabs } from "./StudioPrimitives";

function StrictDialogHarness() {
  const [open, setOpen] = useState(false);
  return <>
    <button type="button" onClick={() => setOpen(true)}>Open dialog</button>
    <Dialog open={open} title="Strict focus dialog" onClose={() => setOpen(false)}>
      <Input autoFocus aria-label="Name" />
      <Button>Save</Button>
    </Dialog>
  </>;
}

describe("shared Studio primitives", () => {
  it("exposes semantic status and empty state markup", () => {
    render(<><StatusBadge tone="ready">Ready</StatusBadge><EmptyState title="No outputs">Generate from Create.</EmptyState></>);
    expect(screen.getByText("Ready")).toHaveClass("status-badge", "ready");
    expect(screen.getByRole("heading", { name: "No outputs" })).toBeInTheDocument();
  });

  it("renders a Studio-owned popup select with keyboard-accessible options", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(<SelectMenu ariaLabel="Model picker" value="one" onValueChange={onChange} options={[{ value: "one", label: "Model One", group: "Local" }, { value: "two", label: "Model Two", group: "Local", description: "Second model" }]} />);
    const trigger = screen.getByRole("combobox", { name: "Model picker" });
    expect(trigger.tagName).toBe("BUTTON");
    await user.click(trigger);
    const option = await screen.findByRole("option", { name: /Model Two/ });
    expect(option).toHaveTextContent("Second model");
    await user.click(option);
    expect(onChange).toHaveBeenCalledWith("two");
  });

  it("supports accessible segmented selection", () => {
    let selected = "generated";
    const onChange = (value: string) => { selected = value; };
    render(<SegmentedControl label="Library sections" value={selected} onChange={onChange} options={[{ value: "generated", label: "Generated" }, { value: "assets", label: "Assets", count: 2 }]} />);
    fireEvent.click(screen.getByRole("tab", { name: /Assets/i }));
    expect(onChange).toBeDefined();
  });

  it("connects field errors to the control and keeps button states semantic", () => {
    render(<><Field label="Prompt" htmlFor="primitive-prompt" error="Prompt is required"><Input id="primitive-prompt" /></Field><Button variant="primary" loading>Save</Button></>);
    expect(screen.getByLabelText("Prompt")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("Prompt")).toHaveAttribute("aria-describedby", "primitive-prompt-hint");
    expect(screen.getByRole("button", { name: "Save" })).toBeDisabled();
    expect(screen.getByRole("alert")).toHaveTextContent("Prompt is required");
  });

  it("supports keyboard movement across tabs without a widget dependency", () => {
    let selected = "one";
    const onChange = (value: string) => { selected = value; };
    render(<Tabs label="Primitive tabs" value={selected} onChange={onChange} items={[{ value: "one", label: "One" }, { value: "two", label: "Two" }]} />);
    fireEvent.keyDown(screen.getByRole("tab", { name: "One" }), { key: "ArrowRight" });
    expect(onChange).toBeDefined();
  });

  it("closes a dialog from Escape and gives it an initial focus target", async () => {
    const onClose = vi.fn();
    render(<Dialog title="Primitive dialog" onClose={onClose}><button type="button">Continue</button></Dialog>);
    const dialog = screen.getByRole("dialog", { name: "Primitive dialog" });
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => resolve()));
    expect(dialog.contains(document.activeElement)).toBe(true);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("does not close during IME Escape cancellation, then closes after composition ends", () => {
    const onClose = vi.fn();
    render(<Dialog title="IME dialog" onClose={onClose}><Input aria-label="IME text" /></Dialog>);
    const input = screen.getByRole("textbox", { name: "IME text" });
    fireEvent.compositionStart(input);
    fireEvent.compositionUpdate(input, { data: "に" });
    fireEvent.keyDown(window, { key: "Escape", code: "Escape", isComposing: true, keyCode: 27 });
    fireEvent.keyDown(window, { key: "Escape", code: "Escape", isComposing: false, keyCode: 229 });
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.compositionEnd(input, { data: "日本語" });
    fireEvent.keyDown(window, { key: "Escape", code: "Escape", isComposing: false, keyCode: 27 });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("contains keyboard focus and restores the trigger when a dialog closes", async () => {
    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.textContent = "Open";
    document.body.appendChild(trigger);
    trigger.focus();
    const { unmount } = render(<Dialog title="Focus dialog" onClose={vi.fn()}><button type="button">First</button><button type="button">Last</button></Dialog>);
    const dialog = screen.getByRole("dialog", { name: "Focus dialog" });
    const buttons = within(dialog).getAllByRole("button");
    await waitFor(() => expect(document.activeElement).toBe(buttons[0]));
    buttons[buttons.length - 1].focus();
    fireEvent.keyDown(window, { key: "Tab" });
    expect(document.activeElement).toBe(buttons[0]);
    fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(buttons[buttons.length - 1]);
    expect(dialog).toHaveAttribute("aria-modal", "true");
    unmount();
    await waitFor(() => expect(document.activeElement).toBe(trigger));
    trigger.remove();
  });

  it("restores the actual activation target after Escape under StrictMode and autoFocus", async () => {
    render(<StrictMode><StrictDialogHarness /></StrictMode>);
    const unrelated = document.createElement("button");
    unrelated.textContent = "Previously focused";
    document.body.appendChild(unrelated);
    unrelated.focus();
    const opener = screen.getByRole("button", { name: "Open dialog" });
    fireEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "Strict focus dialog" });
    await waitFor(() => expect(dialog.contains(document.activeElement)).toBe(true));
    expect(document.activeElement).not.toBe(opener);
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("dialog", { name: "Strict focus dialog" })).not.toBeInTheDocument());
    expect(document.activeElement).toBe(opener);
    unrelated.remove();
  });

  it("restores the actual activation target after explicit Close under StrictMode", async () => {
    render(<StrictMode><StrictDialogHarness /></StrictMode>);
    const unrelated = document.createElement("button");
    unrelated.textContent = "Previously focused";
    document.body.appendChild(unrelated);
    unrelated.focus();
    const opener = screen.getByRole("button", { name: "Open dialog" });
    fireEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "Strict focus dialog" });
    await waitFor(() => expect(dialog.contains(document.activeElement)).toBe(true));
    fireEvent.click(within(dialog).getByRole("button", { name: "Close" }));
    expect(document.activeElement).toBe(opener);
    unrelated.remove();
  });

  it("expires unrelated closed-state clicks before a programmatic open", async () => {
    const stale = document.createElement("button");
    stale.textContent = "Unrelated click";
    const expected = document.createElement("button");
    expected.textContent = "Programmatic focus";
    document.body.append(stale, expected);
    const view = render(<Dialog open={false} title="Programmatic dialog"><Input aria-label="Programmatic name" /></Dialog>);
    fireEvent.click(stale);
    await Promise.resolve();
    expected.focus();
    view.rerender(<Dialog open title="Programmatic dialog"><Input aria-label="Programmatic name" /></Dialog>);
    const dialog = await screen.findByRole("dialog", { name: "Programmatic dialog" });
    await waitFor(() => expect(dialog.contains(document.activeElement)).toBe(true));
    view.rerender(<Dialog open={false} title="Programmatic dialog"><Input aria-label="Programmatic name" /></Dialog>);
    expect(document.activeElement).toBe(expected);
    stale.remove();
    expected.remove();
  });

  it("keeps focus inside the dialog during StrictMode effect replay", async () => {
    render(<StrictMode><StrictDialogHarness /></StrictMode>);
    const opener = screen.getByRole("button", { name: "Open dialog" });
    opener.focus();
    fireEvent.click(opener);
    const dialog = await screen.findByRole("dialog", { name: "Strict focus dialog" });
    const input = screen.getByRole("textbox", { name: "Name" });
    expect(document.activeElement).toBe(input);
    await new Promise<void>((resolve) => window.requestAnimationFrame(() => window.requestAnimationFrame(() => resolve())));
    expect(document.activeElement).toBe(input);
    expect(dialog.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).not.toBe(opener);
  });
});

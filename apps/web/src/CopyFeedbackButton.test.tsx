import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CopyFeedbackButton } from "./CopyFeedbackButton";

const original = Object.getOwnPropertyDescriptor(navigator, "clipboard");
function setClipboard(writeText: (text: string) => Promise<void>) {
  Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
}
afterEach(() => {
  if (original) Object.defineProperty(navigator, "clipboard", original);
  else Reflect.deleteProperty(navigator, "clipboard");
  vi.useRealTimers();
});

describe("copy feedback", () => {
  it("only reports success after the clipboard write resolves", async () => {
    let resolve!: () => void;
    const write = vi.fn(() => new Promise<void>(done => { resolve = done; }));
    setClipboard(write);
    render(<CopyFeedbackButton text="prompt" label="Copy" />);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    expect(write).toHaveBeenCalledWith("prompt");
    expect(screen.getByRole("button", { name: "Copy" })).toBeDisabled();
    await act(async () => resolve());
    expect(screen.getByRole("button", { name: /Copied|コピー済み/ })).toBeEnabled();
  });

  it("leaves the failure visible and permits retry", async () => {
    setClipboard(vi.fn().mockRejectedValue(new Error("denied")));
    render(<CopyFeedbackButton text="prompt" label="Copy" />);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/Copy failed|コピーできませんでした/));
    expect(screen.getByRole("button", { name: "Copy" })).toBeEnabled();
  });

  it("does not show stale success for a newly selected prompt", async () => {
    let resolve!: () => void;
    setClipboard(() => new Promise<void>(done => { resolve = done; }));
    const view = render(<CopyFeedbackButton text="one" label="Copy" />);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    view.rerender(<CopyFeedbackButton text="two" label="Copy" />);
    await act(async () => resolve());
    expect(screen.getByRole("button", { name: "Copy" })).toBeEnabled();
    expect(screen.getByRole("status")).toBeEmptyDOMElement();
  });
});

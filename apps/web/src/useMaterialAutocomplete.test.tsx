import { useRef, useState } from "react";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { useMaterialAutocomplete } from "./useMaterialAutocomplete";
import type { ProtectedMediaLoader } from "./Gallery";

const searchMentions = async () => [{ componentId: "c", latestRevisionId: "r", checksum: "checksum", handle: "hana", label: "Hana", materialCategory: "character" as const, primaryAssetId: "ast_portrait" }];
function Harness({ loader }: { loader?: ProtectedMediaLoader }) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);
  const autocomplete = useMaterialAutocomplete({ value, onChange: setValue, textareaRef: ref, searchMentions, loadAssetMedia: loader });
  return <><textarea aria-label="Prompt" ref={ref} value={value} onChange={event => { setValue(event.target.value); autocomplete.refresh(event.target.value, event.target.selectionStart); }} />{autocomplete.popup}</>;
}
describe("material autocomplete thumbnails", () => {
  it("uses a blob URL from the protected loader and revokes it", async () => {
    const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
    const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
    const revoke = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:autocomplete") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revoke });
    const loader = vi.fn(async () => new Blob(["image"]));
    const view = render(<Harness loader={loader} />);
    await userEvent.setup().type(screen.getByRole("textbox"), "@h");
    await screen.findByRole("option");
    await waitFor(() => expect(screen.getByRole("option").querySelector("img")).toHaveAttribute("src", "blob:autocomplete"));
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_portrait/thumbnail");
    view.unmount();
    expect(revoke).toHaveBeenCalledWith("blob:autocomplete");
    if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate); else Reflect.deleteProperty(URL, "createObjectURL");
    if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke); else Reflect.deleteProperty(URL, "revokeObjectURL");
  });
  it("shows a placeholder when no loader is available", async () => {
    render(<Harness />);
    await userEvent.setup().type(screen.getByRole("textbox"), "@h");
    const option = await screen.findByRole("option");
    expect(option.querySelector("img")).toBeNull();
    expect(option.querySelector(".material-suggestion-placeholder")).toHaveAttribute("aria-hidden", "true");
  });
});


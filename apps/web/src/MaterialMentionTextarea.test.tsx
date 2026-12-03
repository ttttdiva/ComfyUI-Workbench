import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { MaterialMentionTextarea, retainMaterialBindings, type MaterialBinding } from "./MaterialMentionTextarea";
import type { MaterialMention } from "./api/variationProgramTypes";

const item: MaterialMention = { componentId: "vpc_test", latestRevisionId: "vpcr_test", checksum: "a".repeat(64), handle: "花子", label: "花子", materialCategory: "character", primaryAssetId: null };
function Harness({ search = vi.fn(async () => [item]), loadAssetMedia }: { search?: typeof searchDefault; loadAssetMedia?: (route: string) => Promise<Blob> }) {
  const [value, setValue] = useState("");
  const [bindings, setBindings] = useState<MaterialBinding[]>([]);
  return <><MaterialMentionTextarea loadAssetMedia={loadAssetMedia} aria-label="Prompt" value={value} onValueChange={setValue} bindings={bindings} onBindingsChange={setBindings} searchMentions={search} /><output data-testid="pins">{JSON.stringify(bindings)}</output></>;
}
const searchDefault = async (_query: string) => [item];
describe("material mentions", () => {
  it("inserts and pins a selected mention, removing the pin when deleted", async () => {
    const user = userEvent.setup(); render(<Harness />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    await user.type(input, "@花");
    await screen.findByRole("option", { name: /花子/ });
    await user.keyboard("{Enter}");
    expect(input).toHaveValue("@花子 ");
    expect(screen.getByTestId("pins")).toHaveTextContent('"component_id":"vpc_test"');
    await user.clear(input);
    expect(screen.getByTestId("pins")).toHaveTextContent("[]");
  });
  it("does not emit a new bindings array on keystrokes that keep the same pins", async () => {
    const user = userEvent.setup();
    const onBindingsChange = vi.fn();
    function Spy() {
      const [value, setValue] = useState("");
      const [bindings, setBindings] = useState<MaterialBinding[]>([]);
      return <MaterialMentionTextarea aria-label="Prompt" value={value} onValueChange={setValue} bindings={bindings} onBindingsChange={(next) => { onBindingsChange(next); setBindings(next); }} searchMentions={searchDefault} />;
    }
    render(<Spy />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    await user.type(input, "@花");
    await screen.findByRole("option", { name: /花子/ });
    await user.keyboard("{Enter}");
    const afterSelect = onBindingsChange.mock.calls.length;
    await user.type(input, "がカフェで踊る");
    // 打鍵ごとに同内容の配列を渡すと、親の binding 依存 effect（素材の再取得）が毎回走る。
    expect(onBindingsChange.mock.calls.length).toBe(afterSelect);
  });
  it("does not search or consume Enter during IME composition", async () => {
    const search = vi.fn(searchDefault); render(<Harness search={search} />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    fireEvent.compositionStart(input);
    fireEvent.change(input, { target: { value: "@花", selectionStart: 2 } });
    fireEvent.keyDown(input, { key: "Enter", isComposing: true, keyCode: 229 });
    expect(search).not.toHaveBeenCalled();
    fireEvent.compositionEnd(input);
    expect(search).toHaveBeenCalledWith("花");
    await screen.findByRole("option", { name: /花子/ });
  });
  it("loads the primary asset thumbnail through the protected loader", async () => {
    const originalCreate = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
    const originalRevoke = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
    const revoke = vi.fn();
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:material") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: revoke });
    const loader = vi.fn(async () => new Blob(["image"]));
    const search = vi.fn(async (_query: string) => [{ ...item, primaryAssetId: "ast_portrait" }]);
    const view = render(<Harness search={search} loadAssetMedia={loader} />);
    await userEvent.setup().type(screen.getByRole("textbox", { name: "Prompt" }), "@花");
    const option = await screen.findByRole("option", { name: /花子/ });
    await waitFor(() => expect(option.querySelector("img")).toHaveAttribute("src", "blob:material"));
    expect(loader).toHaveBeenCalledWith("/api/v1/assets/ast_portrait/thumbnail");
    view.unmount();
    expect(revoke).toHaveBeenCalledWith("blob:material");
    if (originalCreate) Object.defineProperty(URL, "createObjectURL", originalCreate); else Reflect.deleteProperty(URL, "createObjectURL");
    if (originalRevoke) Object.defineProperty(URL, "revokeObjectURL", originalRevoke); else Reflect.deleteProperty(URL, "revokeObjectURL");
  });
  it("shows a placeholder without a loader", async () => {
    const search = vi.fn(async (_query: string) => [{ ...item, primaryAssetId: "ast_portrait" }]);
    render(<Harness search={search} />);
    await userEvent.setup().type(screen.getByRole("textbox", { name: "Prompt" }), "@花");
    const option = await screen.findByRole("option", { name: /花子/ });
    expect(option.querySelector("img")).toBeNull();
    expect(option.querySelector(".material-suggestion-placeholder")).toHaveAttribute("aria-hidden", "true");
  });
  it("shows an empty state and ignores candidates without handles", async () => {
    const search = vi.fn(async (_query: string) => [{ ...item, handle: "" }]);
    render(<Harness search={search} />);
    const input = screen.getByRole("textbox", { name: "Prompt" });
    const user = userEvent.setup();
    await user.type(input, "@");
    expect(await screen.findByText("登録済みの素材がありません。Library の「素材」から登録できます。")).toHaveAttribute("role", "status");
    expect(screen.queryByRole("option")).not.toBeInTheDocument();
    expect(input).not.toHaveAttribute("aria-activedescendant");
    await user.keyboard("{ArrowDown}{Enter}");
    expect(input).toHaveValue("@\n");
    expect(screen.getByTestId("pins")).toHaveTextContent("[]");
  });
  it("keeps only whole normalized handles", () => {
    const pin = { handle: "Alice", component_id: "a", component_revision_id: "r", checksum: "c" };
    expect(retainMaterialBindings("@ａｌｉｃｅ ", [pin])).toEqual([pin]);
    expect(retainMaterialBindings("@alice-other", [pin])).toEqual([]);
  });
  it("re-pins a restored @handle only when exactly one registered material matches", async () => {
    function Restored({ initial, search }: { initial: string; search: (query: string) => Promise<MaterialMention[]> }) {
      const [value, setValue] = useState(initial);
      const [bindings, setBindings] = useState<MaterialBinding[]>([]);
      return <><MaterialMentionTextarea aria-label="Prompt" value={value} onValueChange={setValue} bindings={bindings} onBindingsChange={setBindings} searchMentions={search} /><output data-testid="pins">{JSON.stringify(bindings)}</output></>;
    }
    const exact = vi.fn(async () => [item, { ...item, componentId: "vpc_other", handle: "花子さん" }]);
    const { unmount } = render(<Restored initial="@花子 walks, @unknown waves" search={exact} />);
    await waitFor(() => expect(screen.getByTestId("pins")).toHaveTextContent('"component_id":"vpc_test"'));
    expect(screen.getByTestId("pins")).not.toHaveTextContent("vpc_other");
    expect(exact).toHaveBeenCalledWith("花子");
    unmount();
    const ambiguous = vi.fn(async () => [item, { ...item, componentId: "vpc_dupe" }]);
    render(<Restored initial="@花子 walks" search={ambiguous} />);
    await waitFor(() => expect(ambiguous).toHaveBeenCalled());
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(screen.getByTestId("pins")).toHaveTextContent("[]");
  });
});

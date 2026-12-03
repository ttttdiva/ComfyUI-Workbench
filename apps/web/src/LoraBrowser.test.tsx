import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { LoraBrowser } from "./LoraBrowser";

it("実previewをBlobで表示し、非対応モデルからの追加を防ぐ", async () => {
  const revoke = vi.fn();
  const NativeURL = URL;
  vi.stubGlobal("URL", class extends NativeURL { static createObjectURL = vi.fn(() => "blob:lora-preview"); static revokeObjectURL = revoke; });
  const loadLoraPreview = vi.fn(async () => new Blob(["preview"], { type: "image/webp" }));
  const apiClient = { listLoras: vi.fn(async () => [{ adapterId: "wad_example123", label: "style/ink.safetensors", displayName: "Ink", category: "style", previewUrl: "/api/v1/image-generation/loras/wad_example123/preview" }]), loadLoraPreview };
  const add = vi.fn();
  const view = render(<LoraBrowser open onClose={vi.fn()} options={[]} selected={new Set()} limit={0} onAdd={add} apiClient={apiClient} />);
  expect(await screen.findByRole("img", { name: "Ink preview" })).toHaveAttribute("src", "blob:lora-preview");
  const tile = screen.getByRole("button", { name: "Add style/ink.safetensors" });
  expect(tile).toBeDisabled();
  expect(loadLoraPreview).toHaveBeenCalledWith("wad_example123");
  fireEvent.click(tile);
  expect(add).not.toHaveBeenCalled();
  view.unmount();
  await waitFor(() => expect(revoke).toHaveBeenCalledWith("blob:lora-preview"));
  vi.unstubAllGlobals();
});

it("実カテゴリと検索で絞り、capabilityにあるadapterだけを追加する", async () => {
  const options = [{ adapterId: "wad_ink123456", label: "style/ink.safetensors", displayName: "Ink", category: "style" }, { adapterId: "wad_hero12345", label: "character/hero.safetensors", displayName: "Hero", category: "character" }];
  const add = vi.fn();
  render(<LoraBrowser open onClose={vi.fn()} options={options} selected={new Set()} limit={4} onAdd={add} />);
  fireEvent.change(screen.getByRole("combobox", { name: "LoRA category" }), { target: { value: "style" } });
  expect(screen.queryByText("Hero")).not.toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Add style/ink.safetensors" }));
  expect(add).toHaveBeenCalledWith("wad_ink123456");
  fireEvent.change(screen.getByRole("searchbox"), { target: { value: "no match" } });
  expect(screen.getByText("一致するLoRAはありません。")).toBeInTheDocument();
});

it("サーバーsidecarのbase model labelだけをサムネイルへ重ねる", async () => {
  const options = [{ adapterId: "wad_sdxl123456", label: "style/sdxl.safetensors", displayName: "SDXL style", baseModelLabel: "SDXL" } as never];
  render(<LoraBrowser open onClose={vi.fn()} options={options} selected={new Set()} limit={4} onAdd={vi.fn()} />);
  expect(await screen.findByLabelText("Base model SDXL")).toBeInTheDocument();
  expect(screen.queryByText(/Anima|Flux|SD1\.5/)).not.toBeInTheDocument();
});

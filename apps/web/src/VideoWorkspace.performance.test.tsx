import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { VideoWorkspace } from "./VideoWorkspace";
import { createFakeVideoApiClient } from "./api/videoClient";

const counts = vi.hoisted(() => ({ presets: 0, lora: 0 }));
vi.mock("./H3LoraPresets", () => ({ H3LoraPresets: () => { counts.presets++; return null; } }));
vi.mock("./StudioPrimitives", async (importOriginal) => {
  const original = await importOriginal<typeof import("./StudioPrimitives")>();
  return { ...original, SelectMenu: (props: Parameters<typeof original.SelectMenu>[0]) => {
    if (props.ariaLabel === "H3 LoRA" || props.ariaLabel === "Add H3 LoRA") counts.lora++;
    return <original.SelectMenu {...props} />;
  } };
});

it("prompt入力ではLoRA候補とプリセットを再描画しない", async () => {
  const client = createFakeVideoApiClient();
  client.listProfiles = vi.fn(async () => [{ value: "h3", label: "H3", verification: "verified" as const, enabled: true, nativeH3: true, mode: "T2VA" as const, workflowSelectorId: "workflow", renderProfileId: "h3", modelId: "model", h3LoraOptions: Array.from({ length: 100 }, (_, i) => ({ id: `lora-${i}`, label: `LoRA ${i}` })), stages: [] }]);
  client.h3LoraPresets = {} as NonNullable<typeof client.h3LoraPresets>;
  render(<VideoWorkspace apiClient={client} />);
  await waitFor(() => expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toBeInTheDocument());
  fireEvent.change(screen.getByLabelText("Final video prompt"), { target: { value: "入" } });
  const before = { ...counts };
  fireEvent.change(screen.getByLabelText("Final video prompt"), { target: { value: "入力" } });
  expect(screen.getByLabelText("Final video prompt")).toHaveValue("入力");
  expect(counts).toEqual(before);
});

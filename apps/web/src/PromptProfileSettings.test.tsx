import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { PromptProfileSettings } from "./PromptProfileSettings";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";

it("Project設定を読み込み、変更を保存し、失敗時に元へ戻す", async () => {
  const client = createFakeVariationProgramApiClient();
  client.getProjectSettings = vi.fn().mockResolvedValue({ promptProfileRulesEnabled: true });
  client.putProjectSettings = vi.fn().mockResolvedValueOnce({ promptProfileRulesEnabled: false }).mockRejectedValueOnce(new Error("failed"));
  const user = userEvent.setup();
  render(<PromptProfileSettings apiClient={client} />);
  const checkbox = screen.getByRole("checkbox", { name: "モデル系統別のプロンプト規則を適用" });
  await waitFor(() => expect(checkbox).toBeChecked());
  await user.click(checkbox);
  await waitFor(() => expect(client.putProjectSettings).toHaveBeenCalledWith(false));
  await waitFor(() => expect(checkbox).not.toBeDisabled());
  expect(checkbox).not.toBeChecked();
  await user.click(checkbox);
  expect(await screen.findByRole("alert")).toHaveTextContent("保存できませんでした");
  expect(checkbox).not.toBeChecked();
});

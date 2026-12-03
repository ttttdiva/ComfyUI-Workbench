import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { LLMProviderSettings } from "./LLMProviderSettings";
import type { LLMProviderCredentialUpdate, LLMProviderSettingStatus, LLMProviderSettingsApiClient } from "./api/llmSettingsTypes";

const statuses: LLMProviderSettingStatus[] = [
  { providerId: "fal", label: "fal H3 Max Turbo", configured: false, requiresCredential: true },
  { providerId: "comfy", label: "Comfy Seedance 2.0", configured: true, requiresCredential: true },
  { providerId: "openai", label: "OpenAI", configured: true, requiresCredential: true },
];

function makeClient(): LLMProviderSettingsApiClient {
  const fallback = {
    enabled: true,
    order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
    availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
  };
  return {
    getProviderStatuses: vi.fn(async () => statuses),
    saveProviderCredential: vi.fn(async ({ providerId }: LLMProviderCredentialUpdate) => statuses.map((provider) => (
      provider.providerId === providerId ? { ...provider, configured: true } : provider
    ))),
    getRefusalFallback: vi.fn(async () => fallback),
    saveRefusalFallback: vi.fn(async () => fallback),
  };
}

afterEach(cleanup);

describe("動画providerの既存write-only設定", () => {
  it("APIの動的リストでfalとComfyを表示し、認証・課金の違いを説明する", async () => {
    const api = makeClient();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} />);
    const fal = await screen.findByRole("region", { name: "fal H3 Max Turbo 接続設定" });
    const comfy = screen.getByRole("region", { name: "Comfy Seedance 2.0 接続設定" });
    expect(screen.queryByText(/FAL_KEY|COMFY_API_KEY/)).not.toBeInTheDocument();
    await user.click(within(fal).getByRole("button", { name: "fal H3 Max Turbo 接続設定の説明" }));
    const falHelp = screen.getByRole("dialog", { name: "fal H3 Max Turbo 接続設定の説明" });
    expect(falHelp).toHaveTextContent(/FAL_KEY/);
    expect(falHelp).toHaveTextContent("Comfyの認証・クレジットとは別");
    await user.click(within(comfy).getByRole("button", { name: "Comfy Seedance 2.0 接続設定の説明" }));
    const comfyHelp = screen.getByRole("dialog", { name: "Comfy Seedance 2.0 接続設定の説明" });
    expect(comfyHelp).toHaveTextContent(/COMFY_API_KEY/);
    expect(comfyHelp).toHaveTextContent("ワークスペース");
    expect(comfyHelp).toHaveTextContent("生成成功は確認できません");
    expect(within(fal).getByLabelText("APIキー / トークン")).toHaveAttribute("type", "password");
    expect(within(comfy).getByLabelText("APIキー / トークン")).toHaveValue("");
    expect(api.saveProviderCredential).not.toHaveBeenCalled();
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  });

  it.each([
    ["fal", "fal H3 Max Turbo"],
    ["comfy", "Comfy Seedance 2.0"],
  ])("%sの保存後に入力を消去し、presenceだけを再表示する", async (providerId, label) => {
    const api = makeClient();
    const changed = vi.fn();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} onProviderSettingsChanged={changed} />);
    const card = await screen.findByRole("region", { name: `${label} 接続設定` });
    const input = within(card).getByLabelText("APIキー / トークン");
    const testOnlyKey = `test-only-${providerId}-credential`;
    await user.type(input, testOnlyKey);
    await user.click(within(card).getByRole("button", { name: "保存" }));
    await waitFor(() => expect(api.saveProviderCredential).toHaveBeenCalledWith({ providerId, credential: testOnlyKey }));
    await waitFor(() => expect(input).toHaveValue(""));
    expect(within(card).getByRole("status", { name: `${label} 設定状況` })).toHaveTextContent("設定済み");
    expect(changed).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "設定状況を更新" }));
    await waitFor(() => expect(api.getProviderStatuses).toHaveBeenCalledTimes(2));
    expect(input).toHaveValue("");
    expect(screen.queryByText(testOnlyKey)).not.toBeInTheDocument();
  });

  it("serverから返らないproviderカードやLLM選択肢を追加しない", async () => {
    const api: LLMProviderSettingsApiClient = {
      getProviderStatuses: vi.fn(async () => [statuses[2]]),
      saveProviderCredential: vi.fn(async () => [statuses[2]]),
      getRefusalFallback: vi.fn(async () => ({
        enabled: true,
        order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
        availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
      })),
      saveRefusalFallback: vi.fn(async () => ({
        enabled: true,
        order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
        availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
      })),
    };
    render(<LLMProviderSettings apiClient={api} />);
    await screen.findByRole("region", { name: "OpenAI 接続設定" });
    expect(screen.queryByText(/FAL_KEY|COMFY_API_KEY/)).not.toBeInTheDocument();
    expect(screen.queryByRole("combobox")).not.toBeInTheDocument();
  });
});

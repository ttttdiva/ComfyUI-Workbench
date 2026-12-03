import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { LocaleProvider, useLocale } from "./i18n";
import { LLMProviderSettings } from "./LLMProviderSettings";
import type { LLMProviderSettingsApiClient } from "./api/llmSettingsTypes";

function client(configured = false): LLMProviderSettingsApiClient {
  const statuses = [
    { providerId: "novelai", label: "NovelAI", configured, requiresCredential: true },
    { providerId: "openai", label: "OpenAI image API", configured: false, requiresCredential: true },
    { providerId: "google", label: "Google Gemini image API", configured: false, requiresCredential: true },
  ];
  const fallback = {
    enabled: true,
    order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
    availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
  };
  return {
    getProviderStatuses: vi.fn(async () => statuses),
    saveProviderCredential: vi.fn(async ({ providerId }) => statuses.map((row) => row.providerId === providerId ? { ...row, configured: true } : row)),
    getRefusalFallback: vi.fn(async () => fallback),
    saveRefusalFallback: vi.fn(async (update) => ({ ...fallback, ...update, availableOrder: fallback.availableOrder })),
  };
}

function EnglishSettings({ api }: { api: LLMProviderSettingsApiClient }) {
  const { setLocale } = useLocale();
  return <><button onClick={() => setLocale("en")}>English</button><LLMProviderSettings apiClient={api} /></>;
}

describe("provider settings", () => {
  it("switches the Settings view between Japanese and English", async () => {
    const user = userEvent.setup();
    render(<LocaleProvider><EnglishSettings api={client()} /></LocaleProvider>);
    expect(screen.getByRole("heading", { name: /接続設定/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /完了通知/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /拒否時の切替/ })).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "OpenAI 画像API" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "English" }));
    expect(screen.getByRole("heading", { name: /Provider settings/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "OpenAI image API" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Processing complete/ })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: /Refusal fallback/ })).toBeInTheDocument();
  });

  it("keeps help keyboard accessible and localizes the other image providers", async () => {
    const api = client();
    vi.mocked(api.getProviderStatuses).mockResolvedValue([
      { providerId: "google", label: "Google Gemini image API", configured: false, requiresCredential: true },
      { providerId: "bfl", label: "Black Forest Labs image API", configured: false, requiresCredential: true },
    ]);
    render(<LLMProviderSettings apiClient={api} />);
    expect(await screen.findByRole("heading", { name: "Google Gemini 画像API" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Black Forest Labs 画像API" })).toBeInTheDocument();
    const trigger = screen.getByRole("button", { name: "接続設定の説明" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter", code: "Enter" });
    expect(screen.getByRole("dialog", { name: "接続設定の説明" })).toBeInTheDocument();
    fireEvent.keyDown(trigger, { key: "Escape", code: "Escape" });
    expect(screen.queryByRole("dialog", { name: "接続設定の説明" })).not.toBeInTheDocument();
    expect(trigger).toHaveFocus();
  });

  it("shows write-only password controls without exposing existing credentials", async () => {
    const { container } = render(<LLMProviderSettings apiClient={client(true)} />);
    expect(await screen.findByRole("status", { name: "NovelAI 設定状況" })).toHaveTextContent("設定済み");
    expect(screen.getByRole("status", { name: "OpenAI 画像API 設定状況" })).toHaveTextContent("未設定");
    fireEvent.click(screen.getByRole("button", { name: "接続設定の説明" }));
    expect(screen.getByRole("dialog", { name: "接続設定の説明" })).toHaveTextContent(/ブラウザーに返されません/);
    expect(screen.getAllByLabelText("APIキー / トークン")).toHaveLength(3);
    expect(container.querySelectorAll('input[type="password"]')).toHaveLength(3);
    expect(screen.getAllByRole("button", { name: "保存" })).toHaveLength(3);
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);
  });

  it("saves a credential, clears the draft and refreshes configured status", async () => {
    const api = client();
    const changed = vi.fn();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} onProviderSettingsChanged={changed} />);
    await screen.findByRole("status", { name: "NovelAI 設定状況" });
    const input = screen.getAllByLabelText("APIキー / トークン")[0];
    await user.type(input, "pst-test-secret");
    await user.click(screen.getAllByRole("button", { name: "保存" })[0]);
    await waitFor(() => expect(api.saveProviderCredential).toHaveBeenCalledWith({ providerId: "novelai", credential: "pst-test-secret" }));
    expect(input).toHaveValue("");
    expect(screen.getByText(".envに保存しました")).toBeInTheDocument();
    expect(screen.getByRole("status", { name: "NovelAI 設定状況" })).toHaveTextContent("設定済み");
    expect(changed).toHaveBeenCalledOnce();
  });

  it("refreshes status and notifies the capability view", async () => {
    const api = client();
    const changed = vi.fn();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} onProviderSettingsChanged={changed} />);
    await screen.findByRole("status", { name: "NovelAI 設定状況" });
    await user.click(screen.getByRole("button", { name: "設定状況を更新" }));
    await waitFor(() => expect(changed).toHaveBeenCalledOnce());
    expect(api.getProviderStatuses).toHaveBeenCalledTimes(2);
  });

  it("retains notification preferences independently", async () => {
    const change = vi.fn();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={client()} onCompletionSoundEnabledChange={change} />);
    const toggle = screen.getByRole("switch", { name: /処理の完了時に通知音/ });
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(change).toHaveBeenCalledWith(true);
    expect(window.localStorage.length).toBe(0);
  });

  it("saves refusal fallback without exposing credentials", async () => {
    const api = client();
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} />);
    await screen.findByRole("switch", { name: /内容が拒否されたら/ });
    await user.click(screen.getByRole("checkbox", { name: /DeepInfra/i }));
    await user.click(screen.getByRole("button", { name: "切替設定を保存" }));
    await waitFor(() => expect(api.saveRefusalFallback).toHaveBeenCalledWith({
      enabled: true,
      order: ["llp_grok_gateway", "llp_local_openai"],
    }));
    expect(screen.getByText("切替設定を.envに保存しました")).toBeInTheDocument();
  });

  it("keeps the existing Vercel AI Gateway row write-only and restores presence after refresh", async () => {
    const gateway = { providerId: "vercel_ai_gateway", label: "Vercel AI Gateway", configured: true, requiresCredential: true };
    const api: LLMProviderSettingsApiClient = {
      getProviderStatuses: vi.fn(async () => [gateway]),
      saveProviderCredential: vi.fn(async () => [{ ...gateway, configured: true }]),
      getRefusalFallback: vi.fn(async () => ({
        enabled: true,
        order: ["llp_grok_gateway"],
        availableOrder: ["llp_grok_gateway"],
      })),
      saveRefusalFallback: vi.fn(async (update) => ({ ...update, availableOrder: ["llp_grok_gateway"] })),
    };
    const user = userEvent.setup();
    render(<LLMProviderSettings apiClient={api} />);
    const card = await screen.findByRole("region", { name: "Vercel AI Gateway 接続設定" });
    const input = within(card).getByLabelText("APIキー / トークン");
    await user.type(input, "gateway-write-only-test");
    await user.click(within(card).getByRole("button", { name: "保存" }));
    await waitFor(() => expect(api.saveProviderCredential).toHaveBeenCalledWith({ providerId: "vercel_ai_gateway", credential: "gateway-write-only-test" }));
    expect(input).toHaveValue("");
    expect(screen.getByRole("status", { name: "Vercel AI Gateway 設定状況" })).toHaveTextContent("設定済み");
    await user.click(screen.getByRole("button", { name: "設定状況を更新" }));
    await waitFor(() => expect(api.getProviderStatuses).toHaveBeenCalledTimes(2));
    expect(input).toHaveValue("");
    expect(screen.queryByText("gateway-write-only-test")).not.toBeInTheDocument();
  });

  it("reports an unavailable request without inventing configured providers", async () => {
    render(<LLMProviderSettings apiClient={{
      getProviderStatuses: vi.fn().mockRejectedValue(new Error("private-detail")),
      saveProviderCredential: vi.fn(),
      getRefusalFallback: vi.fn().mockRejectedValue(new Error("private-detail")),
      saveRefusalFallback: vi.fn(),
    }} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Provider status is temporarily unavailable.");
    expect(screen.queryByText("private-detail")).not.toBeInTheDocument();
  });
});

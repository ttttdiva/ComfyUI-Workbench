import { useCallback, useEffect, useState } from "react";
import { StudioApiError } from "./api/client";
import type { LLMProviderSettingStatus, LLMProviderSettingsApiClient, LLMRefusalFallbackSettings } from "./api/llmSettingsTypes";
import { Switch } from "./StudioPrimitives";
import { InlineHelp } from "./components/ui";
import { useLocale } from "./i18n";

const fallbackLabels: Record<string, string> = {
  llp_grok_gateway: "Grok / AI Gateway",
  llp_deepinfra_cloud: "DeepInfra",
  llp_local_openai: "Local LLM (Heretic only)",
};

const defaultFallback: LLMRefusalFallbackSettings = {
  enabled: true,
  order: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
  availableOrder: ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"],
};

export interface LLMProviderSettingsProps {
  apiClient: LLMProviderSettingsApiClient;
  onClose?: () => void;
  onProviderSettingsChanged?: () => void;
  completionSoundEnabled?: boolean;
  onCompletionSoundEnabledChange?: (enabled: boolean) => void;
}

/** Credentials are write-only: the server persists them to root .env and never returns their values. */
export function LLMProviderSettings({ apiClient, onClose, onProviderSettingsChanged, completionSoundEnabled = false, onCompletionSoundEnabledChange }: LLMProviderSettingsProps) {
  const { t } = useLocale();
  const [providers, setProviders] = useState<LLMProviderSettingStatus[]>([]);
  const [fallback, setFallback] = useState<LLMRefusalFallbackSettings>(defaultFallback);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string>();
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [savingProviderId, setSavingProviderId] = useState<string>();
  const [savedProviderId, setSavedProviderId] = useState<string>();
  const [savingFallback, setSavingFallback] = useState(false);
  const [savedFallback, setSavedFallback] = useState(false);
  const [nsfwInstruction, setNsfwInstruction] = useState(() => window.sessionStorage.getItem("gs.instructionProfile") === "nsfw");

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(undefined);
    try {
      const [nextProviders, nextFallback] = await Promise.all([
        apiClient.getProviderStatuses(),
        apiClient.getRefusalFallback(),
      ]);
      setProviders(nextProviders);
      setFallback(nextFallback);
    } catch (cause: unknown) {
      setError(cause instanceof StudioApiError ? cause.message : "Provider status is temporarily unavailable.");
    } finally {
      setLoading(false);
    }
  }, [apiClient]);

  useEffect(() => { void refresh(); }, [refresh]);

  const saveCredential = useCallback(async (providerId: string) => {
    const credential = drafts[providerId]?.trim() ?? "";
    if (!credential) {
      setError("Enter a credential before saving.");
      return;
    }
    setSavingProviderId(providerId);
    setSavedProviderId(undefined);
    setError(undefined);
    try {
      const next = await apiClient.saveProviderCredential({ providerId, credential });
      setProviders(next);
      setDrafts((current) => ({ ...current, [providerId]: "" }));
      setSavedProviderId(providerId);
      onProviderSettingsChanged?.();
    } catch (cause: unknown) {
      setError(cause instanceof StudioApiError ? cause.message : "Provider credential could not be saved.");
    } finally {
      setSavingProviderId(undefined);
    }
  }, [apiClient, drafts, onProviderSettingsChanged]);

  const saveFallback = useCallback(async () => {
    setSavingFallback(true);
    setSavedFallback(false);
    setError(undefined);
    try {
      const next = await apiClient.saveRefusalFallback({ enabled: fallback.enabled, order: fallback.order });
      setFallback(next);
      setSavedFallback(true);
      onProviderSettingsChanged?.();
    } catch (cause: unknown) {
      setError(cause instanceof StudioApiError ? cause.message : "Refusal fallback could not be saved.");
    } finally {
      setSavingFallback(false);
    }
  }, [apiClient, fallback.enabled, fallback.order, onProviderSettingsChanged]);

  const toggleFallbackProvider = useCallback((providerId: string, checked: boolean) => {
    setSavedFallback(false);
    setFallback((current) => {
      const selected = new Set(current.order);
      if (checked) selected.add(providerId);
      else selected.delete(providerId);
      return { ...current, order: current.availableOrder.filter((item) => selected.has(item)) };
    });
  }, []);

  return <section className="llm-settings page-view" aria-labelledby="llm-settings-title">
    <div className="page-heading llm-settings-heading">
      <div><p className="eyebrow">{t("settings.providerSettings", "SETTINGS / PROVIDERS")}</p><h1 id="llm-settings-title">{t("settings.title", "Provider settings")} <InlineHelp label={t("settings.title", "Provider settings")}>{t("settings.titleHelp", "Enter provider API keys or tokens here and choose Save. The server writes them to the repository root .env file. Saved credentials are write-only: existing values are never sent back to this browser. Status indicates whether a credential is configured, not whether a provider request has succeeded.")}</InlineHelp></h1></div>
      {onClose && <button className="secondary-button" type="button" onClick={onClose}>{t("settings.back", "Back to Studio")}</button>}
    </div>
    <section className="panel-card llm-settings-card" aria-labelledby="completion-sound-settings-title">
      <div className="llm-settings-card-heading"><div><p className="eyebrow">{t("settings.notifications", "NOTIFICATIONS")}</p><h2 id="completion-sound-settings-title">{t("settings.completion", "Processing complete")} <InlineHelp label={t("settings.completion", "Processing complete")}>{t("settings.completionHelp", "A short chime plays once when a run reaches a terminal state.")}</InlineHelp></h2></div></div>
      <Switch id="completion-sound-enabled" label={t("settings.sound", "Play a notification sound when processing completes")} checked={completionSoundEnabled} onCheckedChange={onCompletionSoundEnabledChange} />
      <Switch id="nsfw-instruction-profile" label={t("settings.nsfw", "Use the NSFW prompt instruction for image and video assistants")} checked={nsfwInstruction} onCheckedChange={(checked) => { window.sessionStorage.setItem("gs.instructionProfile", checked ? "nsfw" : "general"); setNsfwInstruction(checked); }} />
    </section>
    <section className="panel-card llm-settings-card" aria-labelledby="refusal-fallback-settings-title">
      <div className="llm-settings-card-heading"><div><p className="eyebrow">{t("settings.assistant", "PROMPT ASSISTANT")}</p><h2 id="refusal-fallback-settings-title">{t("settings.fallback", "Refusal fallback")} <InlineHelp label={t("settings.fallback", "Refusal fallback")}>{t("settings.fallbackHelp", "After a content refusal, retry the same instruction with a looser LLM. Timeouts, transport failures, and malformed JSON do not switch providers. Fallback never grants new egress approval or invents a DeepInfra budget. Grok uses the existing Vercel AI Gateway key. Worker processes may need a restart after saving.")}</InlineHelp></h2></div></div>
      <Switch id="refusal-fallback-enabled" label={t("settings.retry", "Retry with a looser model after a content refusal")} checked={fallback.enabled} onCheckedChange={(checked) => { setSavedFallback(false); setFallback((current) => ({ ...current, enabled: checked })); }} />
      <fieldset className="llm-settings-fallback-order" disabled={!fallback.enabled}>
        <legend className="field-label">{t("settings.order", "Fallback order")}</legend>
        {fallback.availableOrder.map((providerId) => {
          const label = providerId === "llp_local_openai" ? t("settings.local", fallbackLabels[providerId]) : fallbackLabels[providerId] ?? providerId;
          return <label className="field-label" htmlFor={`refusal-fallback-${providerId}`} key={providerId}>
            <input
              id={`refusal-fallback-${providerId}`}
              type="checkbox"
              checked={fallback.order.includes(providerId)}
              onChange={(event) => toggleFallbackProvider(providerId, event.target.checked)}
            />
            {label}
          </label>;
        })}
      </fieldset>
      <div className="llm-settings-actions">
        <button className="primary-button" type="button" onClick={() => { void saveFallback(); }} disabled={savingFallback}>
          {savingFallback ? t("settings.saving", "Saving…") : t("settings.saveFallback", "Save fallback")}
        </button>
        {savedFallback && <span className="form-hint" role="status">{t("settings.fallbackSaved", "Saved fallback to .env")}</span>}
      </div>
    </section>
    <section className="llm-settings-providers" aria-label={t("settings.providerStatus", "Provider configuration status")}>
      {loading && <p className="form-hint">{t("settings.checking", "Checking provider status…")}</p>}
      {!loading && providers.length === 0 && <p className="form-hint">{t("settings.empty", "No provider status is available for this session.")}</p>}
      {providers.map((provider) => {
        const originalLabel = provider.label ?? provider.providerId;
        const labelKeys: Record<string, [string, string]> = {
          openai: ["OpenAI image API", "settings.openaiImage"],
          google: ["Google Gemini image API", "settings.googleImage"],
          bfl: ["Black Forest Labs image API", "settings.bflImage"],
        };
        const localizedLabel = labelKeys[provider.providerId];
        const label = localizedLabel && originalLabel === localizedLabel[0] ? t(localizedLabel[1], originalLabel) : originalLabel;
        const videoHelp = provider.providerId === "fal" ? t("settings.falHelp", "The fal API key (FAL_KEY) is used for video previsualization. H3 Max Turbo is billed to your fal account, separately from Comfy credentials and credits.") : provider.providerId === "comfy" ? t("settings.comfyHelp", "The Comfy API key (COMFY_API_KEY) is used for Seedance 2.0 generation with depth video and character images. A key and credits linked to the Comfy workspace are required. Configured status does not confirm Router eligibility, balance, or successful generation.") : undefined;
        return <section className="panel-card llm-settings-card" aria-label={`${label} ${t("settings.providerSettings", "provider settings")}`} key={provider.providerId}>
          <div className="llm-settings-card-heading"><h2>{label} {videoHelp && <InlineHelp label={`${label} ${t("settings.providerSettings", "provider")}`}>{videoHelp}</InlineHelp>}</h2>
            <span className={`status-badge ${provider.configured ? "ready" : "quiet"}`} role="status" aria-label={`${label} ${t("settings.status", "status")}`}>{provider.configured ? t("settings.configured", "Configured") : t("settings.notConfigured", "Not configured")}</span>
          </div>
          {provider.reason && <InlineHelp label={t("settings.statusDetails", "Connection status details")}>{provider.reason}</InlineHelp>}
          {provider.requiresCredential !== false && <>
            <label className="field-label" htmlFor={`provider-credential-${provider.providerId}`}>{t("settings.credential", "API key / token")}</label>
            <input
              id={`provider-credential-${provider.providerId}`}
              type="password"
              autoComplete="new-password"
              spellCheck={false}
              value={drafts[provider.providerId] ?? ""}
              placeholder={provider.configured ? t("settings.replace", "Configured — enter a new value to replace") : t("settings.enter", "Enter API key or token")}
              onChange={(event) => {
                setSavedProviderId(undefined);
                setDrafts((current) => ({ ...current, [provider.providerId]: event.target.value }));
              }}
            />
            <div className="llm-settings-actions">
              <button className="primary-button" type="button" onClick={() => { void saveCredential(provider.providerId); }} disabled={savingProviderId === provider.providerId || !(drafts[provider.providerId]?.trim())}>
                {savingProviderId === provider.providerId ? t("settings.saving", "Saving…") : t("settings.save", "Save")}
              </button>
              {savedProviderId === provider.providerId && <span className="form-hint" role="status">{t("settings.saved", "Saved to .env")}</span>}
            </div>
          </>}
        </section>;
      })}
    </section>
    <div className="llm-settings-actions"><button className="text-button" type="button" onClick={() => { void refresh().then(() => onProviderSettingsChanged?.()); }} disabled={loading}>{t("settings.refresh", "Refresh status")}</button></div>
    {error && <p className="llm-notice error" role="alert">{error}</p>}
  </section>;
}

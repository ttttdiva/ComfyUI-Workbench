import { useEffect, useMemo, useState } from "react";
import { promptBundleToDirectComposeDraft } from "./promptBundleComposer";
import type { ImageCommandDraft } from "./imageCommandComposer";
import type { PromptBundle, VariationProgramApiClient } from "./api/variationProgramTypes";

export interface PromptBundleQuickSelectProps {
  apiClient: VariationProgramApiClient;
  /** Optional preloaded catalog for callers that already own the read state. */
  bundles?: readonly PromptBundle[];
  /** Applying a bundle only updates the caller's Direct Compose draft. */
  onApply: (draft: ImageCommandDraft, bundle: PromptBundle) => void | Promise<void>;
  disabled?: boolean;
}

function bundleErrorMessage(reason: unknown): string {
  if (reason instanceof Error && reason.message.trim()) return reason.message;
  return "Prompt Bundle catalog could not be loaded.";
}

/**
 * Small, keyboard accessible selector for server-resolved Prompt Bundles.
 * Generation remains a separate user action owned by the enclosing composer.
 */
export function PromptBundleQuickSelect({ apiClient, bundles: suppliedBundles, onApply, disabled = false }: PromptBundleQuickSelectProps) {
  const [loadedBundles, setLoadedBundles] = useState<PromptBundle[]>([]);
  const [loading, setLoading] = useState(suppliedBundles === undefined);
  const [error, setError] = useState<string>();
  const [applyingId, setApplyingId] = useState<string>();
  const [notice, setNotice] = useState<string>();

  useEffect(() => {
    if (suppliedBundles !== undefined) {
      setLoadedBundles([...suppliedBundles]);
      setLoading(false);
      setError(undefined);
      return;
    }
    let active = true;
    const loader = apiClient.listPromptBundles;
    if (!loader) {
      setLoadedBundles([]);
      setLoading(false);
      setError(undefined);
      return () => { active = false; };
    }
    setLoading(true);
    setError(undefined);
    void loader().then((next) => {
      if (!active) return;
      setLoadedBundles(next);
    }).catch((reason: unknown) => {
      if (!active) return;
      setLoadedBundles([]);
      setError(bundleErrorMessage(reason));
    }).finally(() => {
      if (active) setLoading(false);
    });
    return () => { active = false; };
  }, [apiClient, suppliedBundles]);

  const bundles = useMemo(() => [...(suppliedBundles ?? loadedBundles)], [loadedBundles, suppliedBundles]);
  const apply = async (bundle: PromptBundle) => {
    const draft = promptBundleToDirectComposeDraft(bundle);
    if (!draft || applyingId || disabled) return;
    setApplyingId(bundle.id);
    setError(undefined);
    setNotice(undefined);
    try {
      await onApply(draft, bundle);
      setNotice(`${bundle.label} applied.`);
    } catch (reason: unknown) {
      setError(bundleErrorMessage(reason));
    } finally {
      setApplyingId(undefined);
    }
  };

  return <section className="prompt-bundle-quick-select" aria-label="Prompt Bundle quick select">
    <div className="section-heading"><div><p className="eyebrow">PROMPT BUNDLES</p><h3>Quick select</h3></div></div>
    {loading && <p className="form-hint" role="status" aria-live="polite">Loading Prompt Bundles…</p>}
    {error && <p className="form-error" role="alert">{error}</p>}
    {!loading && !error && bundles.length === 0 && <p className="form-hint" role="status">No Prompt Bundles are configured.</p>}
    {!loading && bundles.length > 0 && <div className="prompt-bundle-quick-select-list">
      {bundles.map((bundle) => {
        const draft = promptBundleToDirectComposeDraft(bundle);
        const unavailable = !bundle.available || !draft;
        const bundleReasons = Array.isArray(bundle.unavailableReasons) ? bundle.unavailableReasons : [];
        const reasons = bundleReasons.length ? bundleReasons : (!bundle.available || draft ? [] : ["invalid_bundle_projection"]);
        const reason = reasons.length ? ` · ${reasons.join(", ")}` : "";
        return <div className="prompt-bundle-quick-select-item" key={bundle.id}>
          <div><strong>{bundle.label}</strong>{bundle.description && <p className="form-hint">{bundle.description}</p>}{unavailable && <p className="form-error" role="status">Unavailable{reason}</p>}</div>
          <button type="button" className="secondary-button tiny" disabled={disabled || unavailable || Boolean(applyingId)} onClick={() => void apply(bundle)} aria-label={`Apply prompt bundle ${bundle.label}`}>
            {applyingId === bundle.id ? "Applying…" : "Apply to draft"}
          </button>
        </div>;
      })}
    </div>}
    {notice && <p className="form-hint" role="status" aria-live="polite">{notice}</p>}
  </section>;
}

export default PromptBundleQuickSelect;

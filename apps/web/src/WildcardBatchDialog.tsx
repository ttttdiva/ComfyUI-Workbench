import { useEffect, useRef, useState } from "react";
import type { VariationProgramApiClient, WildcardExpandResult } from "./api/variationProgramTypes";
import { stripPromptComments } from "./promptText";

export type WildcardSeedPolicy = "fixed" | "increment" | "random";

export interface WildcardBatchItem {
  ordinal: number;
  prompt: string;
  seed?: number;
}

/** True when a prompt contains Variation template syntax worth expanding. */
export function hasWildcardSyntax(prompt: string): boolean {
  const text = stripPromptComments(prompt);
  return /__@?[A-Za-z0-9][A-Za-z0-9_.\-/]*__/.test(text) || /\{@?[^{}]*\|[^{}]*\}/.test(text) || /\{\d+(?:-\d+)?\$\$/.test(text);
}

/** Seeds for each expanded prompt. `random` leaves the seed to the provider. */
export function batchSeeds(count: number, policy: WildcardSeedPolicy, baseSeed: number | undefined): Array<number | undefined> {
  if (policy === "random") return Array.from({ length: count }, () => undefined);
  const base = baseSeed ?? Math.floor(Math.random() * 2 ** 31);
  return Array.from({ length: count }, (_, index) => (policy === "fixed" ? base : base + index));
}

export interface WildcardBatchDialogProps {
  apiClient: Pick<VariationProgramApiClient, "expandTemplate">;
  prompt: string;
  modelLabel?: string;
  baseSeed?: number;
  /** Reason the batch cannot be queued now (model not ready, Direct Compose, ...). */
  blockedReason?: string;
  metered?: boolean;
  onSubmit: (items: WildcardBatchItem[]) => Promise<void>;
  onClose: () => void;
  /** Concrete prompts chosen elsewhere (Prompt Search); skips expansion. */
  initialPrompts?: string[];
}

/** Expand a wildcard prompt into concrete prompts, preview them, then queue
 * one ordinary image Run per prompt. Nothing is queued before confirmation. */
export function WildcardBatchDialog({ apiClient, prompt, modelLabel, baseSeed, blockedReason, metered = false, onSubmit, onClose, initialPrompts }: WildcardBatchDialogProps) {
  const fixedItems = initialPrompts?.length ? { items: initialPrompts.map((value, ordinal) => ({ ordinal, prompt: value, references: [] })), sequentialTotal: null, hasSequential: false, truncated: false } satisfies WildcardExpandResult : undefined;
  const [mode, setMode] = useState<"random" | "sequential">("sequential");
  const [count, setCount] = useState(8);
  const [seedPolicy, setSeedPolicy] = useState<WildcardSeedPolicy>("increment");
  const [masterSeed, setMasterSeed] = useState(() => Math.floor(Math.random() * 1_000_000));
  const [result, setResult] = useState<WildcardExpandResult | undefined>(fixedItems);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [meteredAccepted, setMeteredAccepted] = useState(false);
  const closeRef = useRef<HTMLButtonElement>(null);
  const template = stripPromptComments(prompt).trim();

  useEffect(() => { closeRef.current?.focus(); }, []);
  useEffect(() => { if (!initialPrompts?.length) setResult(undefined); }, [initialPrompts, mode, count, masterSeed, template]);

  const expand = async () => {
    if (!apiClient.expandTemplate) return;
    setBusy(true);
    setError(undefined);
    try {
      setResult(await apiClient.expandTemplate({ templateSource: template, mode, count, masterSeed }));
    } catch (reason) {
      setResult(undefined);
      setError(reason instanceof Error ? reason.message : "The prompt could not be expanded.");
    } finally {
      setBusy(false);
    }
  };
  const seeds = result ? batchSeeds(result.items.length, seedPolicy, baseSeed) : [];
  const submit = async () => {
    if (!result?.items.length) return;
    setBusy(true);
    setError(undefined);
    try {
      await onSubmit(result.items.map((item, index) => ({ ordinal: item.ordinal, prompt: item.prompt, seed: seeds[index] })));
      onClose();
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "The batch could not be queued.");
    } finally {
      setBusy(false);
    }
  };

  return <div className="wildcard-batch-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget && !busy) onClose(); }}>
    <section className="wildcard-batch-dialog panel-card" role="dialog" aria-modal="true" aria-labelledby="wildcard-batch-title" onKeyDown={(event) => { if (event.key === "Escape" && !busy) { event.stopPropagation(); onClose(); } }}>
      <header className="wildcard-batch-header">
        <h3 id="wildcard-batch-title">{initialPrompts?.length ? "Prompt batch" : "Wildcard batch"}</h3>
        <button ref={closeRef} type="button" className="icon-button" aria-label="Close wildcard batch" onClick={onClose} disabled={busy}>×</button>
      </header>
      <p className="form-hint">Each expanded prompt becomes one ordinary image Run with the current model and settings. <code>{"{@a|b}"}</code> and <code>__@path__</code> enumerate sequentially; other choices are random.</p>
      <div className="wildcard-batch-controls">
        {!initialPrompts?.length && <>
        <label>Mode<select className="studio-select" value={mode} onChange={(event) => setMode(event.target.value as "random" | "sequential")}><option value="sequential">Sequential (enumerate)</option><option value="random">Random</option></select></label>
        <label>Max prompts<input className="studio-input" type="number" min={1} max={100} value={count} onChange={(event) => setCount(Math.max(1, Math.min(100, Number(event.target.value) || 1)))} /></label>
        <label>Seed policy<select className="studio-select" value={seedPolicy} onChange={(event) => setSeedPolicy(event.target.value as WildcardSeedPolicy)}><option value="increment">Increment from base seed</option><option value="fixed">Same seed for all</option><option value="random">Random per image</option></select></label>
        </>}
        {!initialPrompts?.length && mode === "random" && <label>Expansion seed<input className="studio-input" type="number" min={0} value={masterSeed} onChange={(event) => setMasterSeed(Math.max(0, Math.floor(Number(event.target.value) || 0)))} /></label>}
        {!initialPrompts?.length && <button type="button" className="secondary-button" onClick={() => void expand()} disabled={busy || !template || !apiClient.expandTemplate}>{busy && !result ? "Expanding…" : "Preview prompts"}</button>}
      </div>
      {error && <p className="form-error" role="alert">{error}</p>}
      {result && <>
        <dl className="wildcard-batch-summary" aria-label="Batch summary">
          <div><dt>Prompts</dt><dd>{result.items.length}{result.sequentialTotal ? ` of ${result.sequentialTotal} combinations` : ""}</dd></div>
          <div><dt>Estimated jobs</dt><dd>{result.items.length}</dd></div>
          <div><dt>Model</dt><dd>{modelLabel ?? "Current model"}</dd></div>
          <div><dt>Seeds</dt><dd>{seedPolicy === "random" ? "Random" : seeds.length ? `${seeds[0]}${seeds.length > 1 && seedPolicy === "increment" ? `…${seeds[seeds.length - 1]}` : ""}` : "-"}</dd></div>
        </dl>
        {result.truncated && <p className="form-hint" role="status">Only the first {result.items.length} sequential combinations are shown; raise Max prompts (up to 100) to include more.</p>}
        {mode === "sequential" && !result.hasSequential && <p className="form-hint" role="status">No sequential choices found; use <code>{"{@a|b}"}</code> or <code>__@path__</code> to enumerate.</p>}
        <ol className="wildcard-batch-list" aria-label="Expanded prompts">
          {result.items.map((item, index) => <li key={item.ordinal}><span className="wildcard-batch-ordinal">#{item.ordinal + 1}{seeds[index] !== undefined ? ` · seed ${seeds[index]}` : ""}</span><span className="wildcard-batch-prompt">{item.prompt}</span></li>)}
        </ol>
        {metered && <label className="assistant-egress-consent"><input type="checkbox" checked={meteredAccepted} onChange={(event) => setMeteredAccepted(event.target.checked)} />I understand this queues {result.items.length} metered generations.</label>}
      </>}
      {blockedReason && <p className="form-error" role="alert">{blockedReason}</p>}
      <footer className="wildcard-batch-actions">
        <button type="button" className="secondary-button" onClick={onClose} disabled={busy}>Cancel</button>
        <button type="button" className="primary-button" onClick={() => void submit()} disabled={busy || !result?.items.length || Boolean(blockedReason) || (metered && !meteredAccepted)}>{busy && result ? "Queueing…" : `Queue ${result?.items.length ?? 0} image${result?.items.length === 1 ? "" : "s"}`}</button>
      </footer>
    </section>
  </div>;
}

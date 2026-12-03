import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MossCaptionApiError } from "./api/mossCaptionClient";
import {
  isMossCaptionJobActive,
  isMossCaptionJobFullySuccessful,
  type MossCaptionApiClient,
  type MossCaptionCapabilities,
  type MossCaptionExportFormat,
  type MossCaptionJob,
  type MossCaptionJobSummary,
  type MossCaptionSourceRef,
  type MossCaptionTriplet,
} from "./api/mossCaptionTypes";
import {
  mossCaptionSidecarBaseName,
  parseMossCaptionSidecar,
  serializeMossCaptionSdScripts,
  serializeMossCaptionSidecar,
  type MossCaptionSidecar,
} from "./MossCaptionSidecar";
import "./MossCaptionPanel.css";

export interface MossCaptionPanelSource extends MossCaptionSourceRef {
  label: string;
}

interface MossCaptionPanelProps {
  sources: MossCaptionPanelSource[];
  apiClient: MossCaptionApiClient;
  onClose: () => void;
  onUsePrompt?: (prompt: string) => void;
}

type PanelView = "new" | "saved";

const EMPTY_CAPABILITIES: MossCaptionCapabilities = {
  enabled: false,
  profiles: [],
  reason: "Server caption capability has not been checked.",
  promptRevision: "",
  maxSources: 0,
};

function friendlyError(error: unknown): string {
  if (error instanceof MossCaptionApiError) return error.message;
  return "The caption request could not be completed.";
}

function makeIdempotencyKey(): string {
  const random = typeof crypto !== "undefined" && "randomUUID" in crypto ? crypto.randomUUID() : Math.random().toString(36).slice(2);
  return `moss-caption-${Date.now().toString(36)}-${random}`;
}

function safeDownload(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => { if (typeof URL.revokeObjectURL === "function") URL.revokeObjectURL(url); }, 0);
}

function downloadText(filename: string, content: string, mimeType: string): void {
  safeDownload(filename, new Blob([content], { type: mimeType }));
}

function jobStatusLabel(job: MossCaptionJob): string {
  if (isMossCaptionJobFullySuccessful(job)) return "Completed";
  if (job.status === "succeeded") return "Results incomplete";
  if (job.status === "partial_failed") return "Partially failed";
  if (job.status === "cancel_requested") return "Cancellation requested";
  if (job.status === "cancelled") return "Cancelled";
  if (job.status === "failed") return "Failed";
  return job.status === "queued" ? "Queued" : "Running";
}

function summaryStatusLabel(job: MossCaptionJobSummary): string {
  return job.status === "partial_failed" ? "Partially failed"
    : job.status === "cancel_requested" ? "Cancellation requested"
      : job.status === "succeeded" ? (Boolean(job.profileId && job.promptRevision && job.modelRevision) && job.counts.total > 0 && job.counts.succeeded === job.counts.total && job.counts.failed === 0 && job.counts.cancelled === 0 && job.counts.queued === 0 && job.counts.running === 0 ? "Completed" : "Results incomplete")
        : job.status === "failed" ? "Failed"
          : job.status === "cancelled" ? "Cancelled"
            : job.status === "queued" ? "Queued" : "Running";
}

function displayDate(value: string): string {
  if (!value) return "Saved caption job";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Saved caption job" : date.toLocaleString();
}

function getCaptionTriplet(item: MossCaptionJob["items"][number]): MossCaptionTriplet | null {
  return item.status === "succeeded" ? item.result : null;
}

async function readTextFile(file: File): Promise<string> {
  if (typeof file.text === "function") return file.text();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("file_read_error"));
    reader.onload = () => typeof reader.result === "string" ? resolve(reader.result) : reject(new Error("file_read_error"));
    reader.readAsText(file);
  });
}

export function MossCaptionPanel({ sources, apiClient, onClose, onUsePrompt }: MossCaptionPanelProps) {
  const [view, setView] = useState<PanelView>("new");
  const [capabilities, setCapabilities] = useState<MossCaptionCapabilities>(EMPTY_CAPABILITIES);
  const [capabilitiesLoading, setCapabilitiesLoading] = useState(false);
  const [selectedProfileId, setSelectedProfileId] = useState("");
  const [idempotencyKey, setIdempotencyKey] = useState(makeIdempotencyKey);
  const [jobs, setJobs] = useState<MossCaptionJobSummary[]>([]);
  const [job, setJob] = useState<MossCaptionJob>();
  const [pendingJobId, setPendingJobId] = useState<string>();
  const [jobsLoading, setJobsLoading] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [notice, setNotice] = useState<string>();
  const [sidecar, setSidecar] = useState<MossCaptionSidecar>();
  const [sidecarError, setSidecarError] = useState<string>();
  const [sidecarReading, setSidecarReading] = useState(false);

  const dialogRef = useRef<HTMLElement>(null);
  const applyingPromptRef = useRef(false);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;
  useEffect(() => {
    const focusableSelector = "button:not(:disabled), [href], input:not(:disabled), select:not(:disabled), textarea:not(:disabled), summary, [tabindex]:not([tabindex=\"-1\"])";
    const isTabbable = (element: HTMLElement) => {
      if (element.closest("[aria-hidden], [hidden]")) return false;
      const closedDetails = element.closest("details:not([open])");
      return !closedDetails || (element.tagName === "SUMMARY" && element.parentElement === closedDetails);
    };
    const getFocusable = (root: HTMLElement) => Array.from(root.querySelectorAll<HTMLElement>(focusableSelector)).filter(isTabbable);
    const restore = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const frame = window.requestAnimationFrame(() => {
      const dialog = dialogRef.current;
      (dialog ? getFocusable(dialog)[0] ?? dialog : null)?.focus();
    });
    const onKeyDown = (event: KeyboardEvent) => {
      const dialog = dialogRef.current;
      if (!dialog) return;
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const focusable = getFocusable(dialog);
      if (!focusable.length || !dialog.contains(document.activeElement)) {
        event.preventDefault();
        (focusable[0] ?? dialog).focus();
        return;
      }
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.cancelAnimationFrame(frame);
      window.removeEventListener("keydown", onKeyDown);
      if (restore?.isConnected) window.requestAnimationFrame(() => restore.focus());
    };
  }, []);

  const sourceKey = useMemo(() => sources.map((source) => `${source.sourceType}:${source.sourceId}:${source.checksum}`).join("|"), [sources]);
  const loadCapabilities = useCallback(async () => {
    setCapabilitiesLoading(true);
    try {
      const result = await apiClient.capabilities();
      setCapabilities(result);
      setSelectedProfileId((current) => result.profiles.some((profile) => profile.profileId === current) ? current : result.profiles[0]?.profileId ?? "");
      setError(undefined);
    } catch (caught) {
      setCapabilities({ ...EMPTY_CAPABILITIES, reason: "Image caption availability could not be checked." });
      setError(friendlyError(caught));
    } finally {
      setCapabilitiesLoading(false);
    }
  }, [apiClient]);

  const loadSavedJobs = useCallback(async () => {
    setJobsLoading(true);
    setError(undefined);
    try {
      setJobs(await apiClient.listJobs(50));
    } catch (caught) {
      setError(friendlyError(caught));
    } finally {
      setJobsLoading(false);
    }
  }, [apiClient]);

  const jobId = job?.jobId;
  const jobStatus = job?.status;

  useEffect(() => {
    if (!jobId || !jobStatus || !isMossCaptionJobActive(jobStatus)) return;
    const timer = window.setInterval(() => {
      void apiClient.getJob(jobId).then(setJob).catch((caught) => setError(friendlyError(caught)));
    }, 1800);
    return () => window.clearInterval(timer);
  }, [apiClient, jobId, jobStatus]);

  useEffect(() => {
    setSidecar(undefined);
    setSidecarError(undefined);
    setJob(undefined);
    setPendingJobId(undefined);
    setNotice(undefined);
  }, [sourceKey]);

  useEffect(() => {
    setIdempotencyKey(makeIdempotencyKey());
  }, [sourceKey, selectedProfileId, capabilities.promptRevision]);

  const sourcesHaveValidChecksums = sources.every((source) => /^[a-f0-9]{64}$/i.test(source.checksum));
  const sourcesMatchCapabilities = sources.length > 0 && sources.length <= capabilities.maxSources && sourcesHaveValidChecksums;
  const localImportSource = sources.length === 1 ? sources[0] : undefined;
  const sidecarBaseName = localImportSource ? mossCaptionSidecarBaseName(localImportSource.label, localImportSource.checksum) : "caption";

  const createJob = async () => {
    setError(undefined);
    setNotice(undefined);
    if (!capabilities.enabled || !sourcesMatchCapabilities || !selectedProfileId) return;
    setBusy(true);
    let createdJobId: string | undefined;
    try {
      const created = await apiClient.createJob({ profileId: selectedProfileId, idempotencyKey, sources });
      createdJobId = created.jobId;
      setPendingJobId(created.jobId);
      setView("saved");
      setNotice("Caption job created. Loading its saved result status…");
      const detail = await apiClient.getJob(created.jobId);
      setJob(detail);
      setPendingJobId(undefined);
      setJobs((current) => [detail, ...current.filter((saved) => saved.jobId !== detail.jobId)]);
      setIdempotencyKey(makeIdempotencyKey());
      setNotice("Caption job created. Results remain separate from saved captions.");
    } catch (caught) {
      setError(friendlyError(caught));
      if (createdJobId) {
        setJob(undefined);
        setNotice("The job was created. Its saved status is being recovered; retrying this request keeps the same idempotency key.");
        void loadSavedJobs();
      }
      if (caught instanceof MossCaptionApiError && caught.status === 409) void loadCapabilities();
    } finally {
      setBusy(false);
    }
  };

  const openSavedJobs = () => {
    setView("saved");
    setJob(undefined);
    void loadSavedJobs();
  };

  const openJob = async (jobId: string) => {
    setBusy(true);
    setError(undefined);
    try {
      setJob(await apiClient.getJob(jobId));
      setPendingJobId(undefined);
      setIdempotencyKey(makeIdempotencyKey());
    }
    catch (caught) { setError(friendlyError(caught)); }
    finally { setBusy(false); }
  };

  const performJobAction = async (action: "resume" | "cancel") => {
    if (!job) return;
    setBusy(true);
    setError(undefined);
    try {
      const updated = action === "resume" ? await apiClient.resumeJob(job.jobId) : await apiClient.cancelJob(job.jobId);
      setJob(updated);
      setJobs((current) => current.map((saved) => saved.jobId === updated.jobId ? updated : saved));
      setNotice(action === "resume" ? "Resume requested." : "Cancellation requested. Any active provider attempt will settle before the job stops.");
    } catch (caught) { setError(friendlyError(caught)); }
    finally { setBusy(false); }
  };

  const exportSavedJob = async (format: MossCaptionExportFormat) => {
    if (!job || !job.items.some((item) => item.status === "succeeded" && item.result)) return;
    setBusy(true);
    setError(undefined);
    try {
      const blob = await apiClient.exportJob(job.jobId, format);
      const date = job.createdAt.slice(0, 10) || "saved";
      safeDownload(`moss-captions-${date}-${format}.zip`, blob);
      setNotice(format === "sd_scripts" ? "Saved captions exported as sd-scripts sidecars." : "Saved caption JSON sidecars exported.");
    } catch (caught) { setError(friendlyError(caught)); }
    finally { setBusy(false); }
  };

  const importLocalSidecar = async (file?: File) => {
    setSidecar(undefined);
    setSidecarError(undefined);
    if (!file) return;
    if (!localImportSource) { setSidecarError("Select exactly one image before importing a sidecar."); return; }
    if (file.size > 512 * 1024) { setSidecarError("This local sidecar is larger than the supported size."); return; }
    setSidecarReading(true);
    try {
      const input = await readTextFile(file);
      const parsed = parseMossCaptionSidecar(input, localImportSource.checksum);
      if (parsed.valid === false) { setSidecarError(parsed.error); return; }
      setSidecar(parsed.sidecar);
    } catch {
      setSidecarError("The local sidecar could not be read.");
    } finally { setSidecarReading(false); }
  };

  const reExportLocalSidecar = (format: "txt" | "json") => {
    if (!sidecar || !localImportSource) return;
    const basename = sidecarBaseName;
    if (format === "txt") downloadText(`${basename}.txt`, serializeMossCaptionSdScripts(sidecar.captions), "text/plain;charset=utf-8");
    else downloadText(`${basename}.json`, serializeMossCaptionSidecar(sidecar), "application/json;charset=utf-8");
    setNotice(format === "txt" ? "Local captions exported as an sd-scripts sidecar." : "Local caption JSON re-exported.");
  };

  const matchingSource = (item: MossCaptionJob["items"][number]) => sources.find((source) => source.sourceType === item.sourceType && source.sourceId === item.sourceId && source.checksum.toLowerCase() === item.checksum.toLowerCase());
  const profileOptions = capabilities.profiles;
  const completedResults = job?.items.filter((item) => getCaptionTriplet(item)) ?? [];

  return <div className="moss-caption-backdrop" role="presentation" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section ref={dialogRef} className="moss-caption-dialog" role="dialog" aria-modal="true" aria-labelledby="moss-caption-title" tabIndex={-1}>
      <header className="moss-caption-header">
        <div><p className="eyebrow">IMAGE CAPTIONS</p><h2 id="moss-caption-title">MOSS Caption</h2><p>Long, medium, and short suggestions for explicitly selected images.</p></div>
        <button type="button" className="text-button tiny" onClick={onClose} aria-label="Close MOSS Caption">Close</button>
      </header>
      <nav className="moss-caption-tabs" aria-label="Caption actions">
        <button type="button" aria-pressed={view === "new"} onClick={() => { setView("new"); setError(undefined); }}>New captions</button>
        <button type="button" aria-pressed={view === "saved"} onClick={openSavedJobs}>Saved jobs</button>
      </nav>
      {error && <p className="form-error" role="alert">{error}</p>}
      {notice && <p className="form-hint" role="status">{notice}</p>}

      {view === "new" && <div className="moss-caption-content">
        <section className="moss-caption-selection" aria-label="Selected image sources">
          <div><strong>{sources.length} image{sources.length === 1 ? "" : "s"} selected</strong><span>Each source checksum is pinned before the request.</span></div>
          <ul>{sources.map((source) => <li key={`${source.sourceType}:${source.sourceId}`}><span>{source.label}</span><small>{source.sourceType === "output_version" ? "Generated output" : "Asset"}</small></li>)}</ul>
        </section>
        <section className="moss-caption-capability" aria-live="polite">
          {capabilitiesLoading ? <p role="status">Checking server caption capability…</p>
            : !capabilities.enabled || profileOptions.length === 0 ? <div><strong>{capabilities.promptRevision ? "Unavailable" : "Capability not checked"}</strong><p>{capabilities.reason ?? "No verified image caption profile is available."}</p><button type="button" className="text-button tiny" onClick={() => void loadCapabilities()}>{capabilities.promptRevision ? "Check again" : "Check server caption capability"}</button></div>
              : <>
                <label>Server profile{profileOptions.length > 1 ? <select className="studio-select" value={selectedProfileId} onChange={(event) => setSelectedProfileId(event.target.value)}>{profileOptions.map((profile) => <option value={profile.profileId} key={profile.profileId}>{profile.label}</option>)}</select> : <span className="moss-caption-profile-label">{profileOptions[0]?.label}</span>}</label>
                <small>Server-owned profile and prompt revisions are pinned when the job starts.</small>
                {sources.length > capabilities.maxSources && <p className="form-hint" role="status">Select no more than {capabilities.maxSources} images for this request.</p>}
                {!sources.length && <p className="form-hint" role="status">Select at least one image first.</p>}
                {!sourcesHaveValidChecksums && <p className="form-hint" role="status">A selected image is missing a valid source checksum.</p>}
              </>}
        </section>
        {capabilities.enabled && <button type="button" className="primary-button" onClick={() => void createJob()} disabled={busy || capabilitiesLoading || !sourcesMatchCapabilities || !selectedProfileId}>{busy ? "Creating…" : "Create caption job"}</button>}
        <p className="moss-caption-preservation-note">Caption results stay here and are exported only when requested. They never replace an existing caption or source image.</p>

        <details className="moss-caption-local-sidecar" open={sources.length === 1}>
          <summary>Import and re-export a local JSON sidecar</summary>
          <p>This validates caption data against the selected image checksum. It makes no caption service or model request.</p>
          <p className="moss-caption-sd-scripts-note">For multiline sd-scripts captions, enable <code>enable_multiline_caption=true</code>, use separator <code>---===---</code>, and confirm the installed sd-scripts version supports this format.</p>
          <label className="moss-caption-file-label">Choose JSON sidecar<input type="file" accept="application/json,.json" disabled={!localImportSource || sidecarReading} onChange={(event) => { const file = event.currentTarget.files?.[0]; event.currentTarget.value = ""; void importLocalSidecar(file); }} /></label>
          {sidecarReading && <span role="status">Reading local sidecar…</span>}
          {sidecarError && <p className="form-error" role="alert">{sidecarError}</p>}
          {sidecar && <div className="moss-caption-local-preview"><strong>Validated sidecar for {localImportSource?.label}</strong><CaptionTripletView captions={sidecar.captions} /><div className="moss-caption-actions"><button type="button" className="secondary-button tiny" onClick={() => reExportLocalSidecar("txt")}>Download .txt</button><button type="button" className="secondary-button tiny" onClick={() => reExportLocalSidecar("json")}>Download JSON</button></div></div>}
        </details>
      </div>}

      {view === "saved" && <div className="moss-caption-content">
        <div className="moss-caption-saved-toolbar"><strong>Saved caption jobs</strong><button type="button" className="text-button tiny" onClick={() => void loadSavedJobs()} disabled={jobsLoading}>{jobsLoading ? "Refreshing…" : "Refresh"}</button></div>
        {pendingJobId && !job && <p role="status">Job {pendingJobId} was created. <button type="button" className="text-button tiny" onClick={() => void openJob(pendingJobId)} disabled={busy}>Retry loading its status</button></p>}
        {jobsLoading && !jobs.length && <p role="status">Loading saved jobs…</p>}
        {!jobsLoading && !jobs.length && !job && <p className="moss-caption-empty">No saved caption jobs in this scope.</p>}
        {jobs.length > 0 && <ul className="moss-caption-job-list">{jobs.map((saved) => <li key={saved.jobId}>
          <div><strong>{displayDate(saved.createdAt)}</strong><span>{summaryStatusLabel(saved)} · {saved.counts.succeeded}/{saved.counts.total} images</span></div>
          <button type="button" className="secondary-button tiny" onClick={() => void openJob(saved.jobId)} disabled={busy}>Open results</button>
        </li>)}</ul>}
        {job && <section className="moss-caption-job-detail" aria-label="Saved caption results">
          <header><div><h3>{displayDate(job.createdAt)}</h3><p>{jobStatusLabel(job)} · {completedResults.length}/{job.items.length || job.counts.total} images · prompt revision pinned</p></div><div className="moss-caption-actions">
            {isMossCaptionJobActive(job.status) && job.status !== "cancel_requested" && <button type="button" className="text-button tiny" onClick={() => void performJobAction("cancel")} disabled={busy}>Cancel job</button>}
            {(job.status === "failed" || job.status === "partial_failed" || job.status === "cancelled") && <button type="button" className="text-button tiny" onClick={() => void performJobAction("resume")} disabled={busy}>Resume failed items</button>}
          </div></header>
          {job.status === "partial_failed" && <p className="form-hint" role="status">Some images failed. Successful results are shown individually and remain exportable.</p>}
          {job.status === "succeeded" && !isMossCaptionJobFullySuccessful(job) && <p className="form-error" role="alert">The saved job is incomplete; it is not reported as a complete success.</p>}
          {job.items.length === 0 && <p className="moss-caption-empty">This saved job has no result items.</p>}
          <div className="moss-caption-result-list">{job.items.map((item, index) => {
            const captions = getCaptionTriplet(item);
            const source = matchingSource(item);
            const short = captions?.short;
            const canUsePrompt = Boolean(onUsePrompt && isMossCaptionJobFullySuccessful(job) && source && typeof short === "string" && short.trim());
            return <article key={item.itemId || `${item.sourceType}:${item.sourceId}:${index}`} className="moss-caption-result">
              <header><strong>{source?.label ?? `Image ${index + 1}`}</strong><span className={`moss-caption-item-status moss-caption-status-${item.status}`}>{item.status === "succeeded" && captions ? "Completed" : item.status === "succeeded" ? "Incomplete" : item.status === "failed" ? "Failed" : item.status === "cancelled" ? "Cancelled" : item.status === "queued" ? "Queued" : "Running"}</span></header>
              {captions ? <CaptionTripletView captions={captions} /> : item.errorCode ? <p className="form-hint">This image did not produce a caption result.</p> : null}
              {canUsePrompt && <button type="button" className="secondary-button tiny" onClick={() => {
                if (applyingPromptRef.current || !onUsePrompt || typeof short !== "string") return;
                applyingPromptRef.current = true;
                try { onUsePrompt(short); onClose(); } catch (caught) { applyingPromptRef.current = false; throw caught; }
              }}>短文でプロンプトを置換</button>}
            </article>;
          })}</div>
          {completedResults.length > 0 && <div className="moss-caption-export-actions"><span>Export saved results</span><p className="moss-caption-sd-scripts-note">For multiline sd-scripts captions, enable <code>enable_multiline_caption=true</code>, use separator <code>---===---</code>, and confirm the installed sd-scripts version supports this format.</p><button type="button" className="secondary-button tiny" onClick={() => void exportSavedJob("sd_scripts")} disabled={busy}>sd-scripts ZIP</button><button type="button" className="secondary-button tiny" onClick={() => void exportSavedJob("json")} disabled={busy}>JSON sidecars ZIP</button></div>}
        </section>}
      </div>}
    </section>
  </div>;
}

function CaptionTripletView({ captions }: { captions: MossCaptionTriplet }) {
  return <dl className="moss-caption-triplet">{(["long", "medium", "short"] as const).map((variant) => <div key={variant}><dt>{variant}</dt><dd>{captions[variant]}</dd></div>)}</dl>;
}

export default MossCaptionPanel;

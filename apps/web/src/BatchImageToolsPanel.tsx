import { useEffect, useMemo, useState } from "react";
import type {
  ImageToolBatch,
  ImageToolBatchOperation,
  ImageToolCapabilities,
  ImageToolSource,
  ImageToolsApiClient,
} from "./api/imageToolsClient";
import "./ImageTools.css";

export interface BatchImageToolsPanelProps {
  sources: ImageToolSource[];
  apiClient: ImageToolsApiClient;
  onRunCreated?: (runId: string) => void;
  onClose: () => void;
}

const TERMINAL = new Set(["succeeded", "failed", "cancelled", "quarantined"]);

export function BatchImageToolsPanel({ sources, apiClient, onRunCreated, onClose }: BatchImageToolsPanelProps) {
  const [operation, setOperation] = useState<ImageToolBatchOperation>("resize");
  const [capabilities, setCapabilities] = useState<ImageToolCapabilities>();
  const [batch, setBatch] = useState<ImageToolBatch>();
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string>();

  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [format, setFormat] = useState<"png" | "jpeg" | "webp" | "tiff">("png");
  const [quality, setQuality] = useState(92);
  const [scale, setScale] = useState(2);
  const [profileId, setProfileId] = useState("");
  const [brightness, setBrightness] = useState(1);
  const [contrast, setContrast] = useState(1);
  const [saturation, setSaturation] = useState(1);
  const [sharpness, setSharpness] = useState(1);
  const [gamma, setGamma] = useState(1);

  useEffect(() => {
    let active = true;
    void apiClient.capabilities().then((value) => {
      if (active) setCapabilities(value);
    }).catch(() => undefined);
    return () => { active = false; };
  }, [apiClient]);

  useEffect(() => {
    const defaults: Partial<Record<ImageToolBatchOperation, string>> = {
      background_remove: "solid_color",
      upscale: "local_lanczos",
      denoise: "local_median",
      deblur: "local_unsharp",
      jpeg_artifact: "local_jpeg_cleanup",
    };
    setProfileId(defaults[operation] ?? "");
  }, [operation]);

  useEffect(() => {
    if (!batch || batch.status === "completed") return;
    let active = true;
    const timer = window.setTimeout(() => {
      void apiClient.getBatch(batch.batchId).then((next) => {
        if (active) setBatch(next);
      }).catch(() => {
        if (active) setMessage("Batch status could not be refreshed.");
      });
    }, 900);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [apiClient, batch]);

  const params = useMemo<Record<string, unknown>>(() => {
    switch (operation) {
      case "resize": return { width, height };
      case "convert": return { format, quality, strip_metadata: true };
      case "metadata_strip": return { format, quality, strip_metadata: true };
      case "upscale": return { profile_id: profileId || "local_lanczos", scale };
      case "background_remove": return { profile_id: profileId || "solid_color", mode: "corner", tolerance: 24, feather: 1.5 };
      case "denoise": return { profile_id: profileId || "local_median", size: 3 };
      case "deblur": return { profile_id: profileId || "local_unsharp", radius: 2, percent: 150, threshold: 3 };
      case "jpeg_artifact": return { profile_id: profileId || "local_jpeg_cleanup", strength: 1 };
      case "adjust": return { brightness, contrast, saturation, sharpness, gamma };
      case "auto_color": return { cutoff: 0.5 };
      case "rotate": return { degrees: 90 };
      case "flip": return { axis: "horizontal" };
      case "crop": return { x: 0, y: 0, width, height };
      case "watermark_text": return { text: "Generated with Generation Studio", font_size: 32, opacity: 160, tile: false, color: "white", x: 0.02, y: 0.02 };
      case "watermark_image": return {};
      default: return {};
    }
  }, [brightness, contrast, format, gamma, height, operation, profileId, quality, saturation, scale, sharpness, width]);

  const operationProfiles = capabilities?.operations[operation] ?? [];
  const selectedProfileUnavailable = operationProfiles.some((profile) => profile.profileId === profileId && !profile.available);
  const batchComplete = batch?.status === "completed";

  const create = async () => {
    if (!sources.length || busy || operation === "watermark_image") return;
    setBusy(true);
    setMessage(undefined);
    try {
      const next = await apiClient.createBatch({
        sources,
        operation,
        parameters: params,
        idempotencyKey: "image-tools-batch:" + Date.now(),
      });
      setBatch(next);
      next.items.forEach((item) => onRunCreated?.(item.runId));
      setMessage("Batch queued.");
    } catch (reason: unknown) {
      setMessage(reason instanceof Error ? reason.message : "Batch could not be created.");
    } finally {
      setBusy(false);
    }
  };

  const cancel = async () => {
    if (!batch || busy) return;
    setBusy(true);
    try {
      setBatch(await apiClient.cancelBatch(batch.batchId));
    } catch {
      setMessage("Batch could not be cancelled.");
    } finally {
      setBusy(false);
    }
  };

  const retry = async (runId: string) => {
    if (!batch || busy) return;
    setBusy(true);
    try {
      setBatch(await apiClient.retryBatchItem(batch.batchId, runId));
    } catch {
      setMessage("Batch item could not be retried.");
    } finally {
      setBusy(false);
    }
  };

  return <div className="image-tools-overlay" role="dialog" aria-modal="true" aria-label="Batch Image Tools">
    <section className="image-tools-workspace panel-card image-tools-batch-panel">
      <header className="image-tools-heading">
        <div>
          <p className="eyebrow">IMAGE TOOLS / BATCH</p>
          <h2>{sources.length} images</h2>
          <p>Each item becomes its own durable image_tool Run and immutable child OutputVersion.</p>
        </div>
        <button type="button" className="icon-button" aria-label="Close Batch Image Tools" onClick={onClose}>×</button>
      </header>

      {!batch && <div className="image-tools-operation-row">
        <label>Operation
          <select value={operation} onChange={(event) => setOperation(event.target.value as ImageToolBatchOperation)}>
            <option value="resize">Resize</option>
            <option value="convert">Convert / Export</option>
            <option value="metadata_strip">Strip Metadata</option>
            <option value="background_remove">Remove Background</option>
            <option value="adjust">Manual Adjust</option>
            <option value="auto_color">Auto Color</option>
            <option value="denoise">Denoise</option>
            <option value="deblur">Deblur</option>
            <option value="jpeg_artifact">JPEG Cleanup</option>
            <option value="upscale">Upscale</option>
            <option value="rotate">Rotate 90°</option>
            <option value="flip">Flip Horizontal</option>
          </select>
        </label>
        {(operation === "resize" || operation === "crop") && <><label>Width <input type="number" min="1" value={width} onChange={(event) => setWidth(Number(event.target.value))} /></label><label>Height <input type="number" min="1" value={height} onChange={(event) => setHeight(Number(event.target.value))} /></label></>}
        {(operation === "convert" || operation === "metadata_strip") && <><label>Format <select value={format} onChange={(event) => setFormat(event.target.value as typeof format)}><option value="png">PNG</option><option value="jpeg">JPEG</option><option value="webp">WebP</option><option value="tiff">TIFF</option></select></label><label>Quality <input type="number" min="1" max="100" value={quality} onChange={(event) => setQuality(Number(event.target.value))} /></label></>}
        {operation === "upscale" && <label>Scale <select value={scale} onChange={(event) => setScale(Number(event.target.value))}><option value={2}>2×</option><option value={3}>3×</option><option value={4}>4×</option></select></label>}
        {operationProfiles.length > 0 && <label>Profile <select value={profileId} onChange={(event) => setProfileId(event.target.value)}>{operationProfiles.map((profile) => <option key={profile.profileId} value={profile.profileId} disabled={!profile.available}>{profile.label}{profile.builtin ? "" : profile.available ? " · AI" : " · Unavailable"}</option>)}</select></label>}
        {operation === "adjust" && <><label>Brightness <input type="number" min="0" max="4" step="0.05" value={brightness} onChange={(event) => setBrightness(Number(event.target.value))} /></label><label>Contrast <input type="number" min="0" max="4" step="0.05" value={contrast} onChange={(event) => setContrast(Number(event.target.value))} /></label><label>Saturation <input type="number" min="0" max="4" step="0.05" value={saturation} onChange={(event) => setSaturation(Number(event.target.value))} /></label><label>Sharpness <input type="number" min="0" max="4" step="0.05" value={sharpness} onChange={(event) => setSharpness(Number(event.target.value))} /></label><label>Gamma <input type="number" min="0.1" max="5" step="0.05" value={gamma} onChange={(event) => setGamma(Number(event.target.value))} /></label></>}
      </div>}

      {!batch && selectedProfileUnavailable && <p className="form-error">選択したprofileはこのruntimeでUnavailableです。</p>}
      {!batch && <div className="image-tools-actions">
        <span role="status">{message}</span>
        <button type="button" className="secondary-button" onClick={onClose}>Cancel</button>
        <button type="button" className="primary-button" onClick={() => void create()} disabled={busy || !sources.length || selectedProfileUnavailable}>{busy ? "Queueing…" : "Run batch"}</button>
      </div>}

      {batch && <section className="image-tools-batch-status">
        <div className="section-heading"><div><p className="eyebrow">BATCH STATUS</p><h3>{batch.status}</h3></div><span className="section-meta">{batch.total} runs</span></div>
        <dl className="image-tools-batch-counts">{Object.entries(batch.counts).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
        <div className="image-tools-batch-items">{batch.items.map((item) => <article key={item.runId} className="panel-card">
          <div><strong>#{Number(item.index) + 1}</strong><span>{item.status}</span></div>
          <small>{item.runId}</small>
          {TERMINAL.has(item.status) && item.status !== "succeeded" && <button type="button" className="secondary-button tiny" disabled={busy} onClick={() => void retry(item.runId)}>Retry</button>}
        </article>)}</div>
        <div className="image-tools-actions">
          <span role="status">{message}</span>
          {!batchComplete && <button type="button" className="secondary-button" disabled={busy} onClick={() => void cancel()}>Cancel remaining</button>}
          <button type="button" className="primary-button" onClick={onClose}>Close</button>
        </div>
      </section>}
    </section>
  </div>;
}

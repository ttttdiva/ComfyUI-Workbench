import { useEffect, useState } from "react";
import type { DatasetHandoffResult, DatasetHandoffSource, ImageToolsApiClient } from "./api/imageToolsClient";
import "./ImageTools.css";

export interface SendToDatasetPanelProps {
  sources: DatasetHandoffSource[];
  apiClient: ImageToolsApiClient;
  onClose: () => void;
}

/**
 * Send to LoRA Dataset: packages the selected images into a handoff bundle for
 * the LoRA workspace (70). Tags and captions are edited there, not here.
 */
export function SendToDatasetPanel({ sources, apiClient, onClose }: SendToDatasetPanelProps) {
  const [includeMetadata, setIncludeMetadata] = useState(true);
  const [outboxConfigured, setOutboxConfigured] = useState<boolean>();
  const [maxItems, setMaxItems] = useState(200);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<DatasetHandoffResult>();
  const [message, setMessage] = useState<string>();
  // One idempotency key per opened panel: resending the same selection
  // returns the same handoff id, which the LoRA workspace imports once.
  const [idempotencyKey] = useState(() => "dataset-handoff:" + Date.now() + ":" + Math.random().toString(36).slice(2, 10));

  useEffect(() => {
    let active = true;
    void apiClient.datasetHandoffCapabilities?.().then((value) => {
      if (!active) return;
      setOutboxConfigured(value.outboxConfigured);
      setMaxItems(value.maxItems);
    }).catch(() => { if (active) setOutboxConfigured(false); });
    return () => { active = false; };
  }, [apiClient]);

  const input = () => ({ sources, includeGenerationMetadata: includeMetadata, idempotencyKey });
  const tooMany = sources.length > maxItems;

  const send = async () => {
    if (!apiClient.createDatasetHandoff || busy || tooMany) return;
    setBusy(true);
    setMessage(undefined);
    try {
      setResult(await apiClient.createDatasetHandoff(input()));
    } catch (reason: unknown) {
      setMessage(reason instanceof Error ? reason.message : "Handoffを作成できませんでした。");
    } finally {
      setBusy(false);
    }
  };

  const download = async () => {
    if (!apiClient.downloadDatasetHandoff || busy || tooMany) return;
    setBusy(true);
    setMessage(undefined);
    try {
      const { blob, fileName } = await apiClient.downloadDatasetHandoff(input());
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = fileName;
      anchor.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setMessage(`${fileName} をダウンロードしました。LoRA Dataset ReviewのImportで取り込んでください。`);
    } catch (reason: unknown) {
      setMessage(reason instanceof Error ? reason.message : "Bundleをダウンロードできませんでした。");
    } finally {
      setBusy(false);
    }
  };

  return <div className="image-tools-overlay" role="dialog" aria-modal="true" aria-label="Send to LoRA Dataset">
    <section className="image-tools-workspace panel-card image-tools-batch-panel">
      <header className="image-tools-heading">
        <div>
          <p className="eyebrow">LORA DATASET HANDOFF</p>
          <h2>{sources.length} images</h2>
          <p>選択画像とchecksum・安全なprovenanceをhandoff bundleにまとめ、LoRA workspace（70）のDataset Reviewで Preview → Apply します。Tag / Captionの編集はLoRA側で行います。</p>
        </div>
        <button type="button" className="icon-button" aria-label="Close Send to LoRA Dataset" onClick={onClose}>×</button>
      </header>
      <div className="image-tools-operation-row">
        <label className="image-tools-checkbox"><input type="checkbox" checked={includeMetadata} onChange={(event) => setIncludeMetadata(event.target.checked)} /> 生成prompt / seed / modelを参考情報として含める（credential・path・workflow graphは含めません）</label>
      </div>
      {tooMany && <p className="form-error">1回のhandoffは最大{maxItems}枚です。</p>}
      {outboxConfigured === false && <p className="form-hint">LoRA inbox（server設定のoutbox）が未設定のため、bundleのダウンロードで受け渡します。</p>}
      {result && <p className="form-hint" role="status">送信しました: {result.bundleName}（{result.itemCount}枚, {Math.round(result.byteSize / 1024)} KB）。LoRA Dataset Review → Import (73 handoff) のInboxに表示されます。</p>}
      <footer className="image-tools-actions">
        <span role="status">{message}</span>
        <button type="button" className="secondary-button" onClick={onClose}>Close</button>
        {apiClient.downloadDatasetHandoff && <button type="button" className="secondary-button" disabled={busy || tooMany} onClick={() => void download()}>Download bundle</button>}
        {outboxConfigured && <button type="button" className="primary-button" disabled={busy || tooMany || Boolean(result)} onClick={() => void send()}>{busy ? "Sending…" : "Send to LoRA inbox"}</button>}
      </footer>
    </section>
  </div>;
}

import { useEffect, useRef, useState } from "react";
import { ProtectedVideo } from "./VideoWorkspace";
import type { CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { ProtectedMediaLoader } from "./Gallery";
import { captureVideoFrame, type VideoFrameCapture } from "./conversation/videoFrame";
import { previewSelectionKey } from "./conversation/previewAdapter";

export type VideoFrameEditHandler = (capture: VideoFrameCapture, isCurrent: () => boolean) => Promise<void>;

export function VideoFrameEditor({ output, loadAssetMedia, onEdit }: { output: CreationArtifactOutput; loadAssetMedia?: ProtectedMediaLoader; onEdit?: VideoFrameEditHandler }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const key = previewSelectionKey(output);
  const currentKey = useRef(key); currentKey.current = key;
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const [time, setTime] = useState(0);
  const [ready, setReady] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const updateTime = () => { const video = videoRef.current; setTime(video?.currentTime ?? 0); setReady(Boolean(video && video.readyState >= 2 && !video.seeking)); };
  const edit = async () => {
    if (!videoRef.current || !onEdit || busy) return;
    const video = videoRef.current; video.pause();
    const timestampMs = Math.round(video.currentTime * 1000);
    const sameOutput = () => mounted.current && currentKey.current === key;
    const isCurrent = () => sameOutput() && videoRef.current === video && !video.seeking && Math.round(video.currentTime * 1000) === timestampMs;
    setBusy(true); setError(undefined);
    try { const capture = await captureVideoFrame(video, output, isCurrent); if (isCurrent()) await onEdit(capture, isCurrent); }
    catch (reason) { if (sameOutput()) setError(!isCurrent() ? "選択フレームが変わりました。現在の再生位置から選び直してください。" : reason instanceof Error ? reason.message : "フレーム編集を開始できません。"); }
    finally { if (sameOutput()) setBusy(false); }
  };
  return <div className="video-frame-editor">
    <ProtectedVideo assetRoute={output.assetRoute!} posterRoute={output.posterRoute} label={output.label ?? "Generated video"} className="media-stage-video" loadAssetMedia={loadAssetMedia} videoRef={videoRef} onFramePositionChange={updateTime} />
    <div className="video-frame-controls" aria-label="動画フレーム編集">
      <span>選択時刻 {time.toFixed(3)}s · 編集範囲: 1フレーム画像</span>
      <label>時刻（秒）<input type="number" aria-label="動画フレーム時刻（秒）" min="0" max={output.durationMs ? output.durationMs / 1000 : undefined} step="0.001" value={time} onChange={event => {
        const value = Number(event.target.value); const video = videoRef.current;
        if (!video || !Number.isFinite(value) || value < 0 || (Number.isFinite(video.duration) && value > video.duration)) return;
        video.pause(); setReady(false); setTime(value); video.currentTime = value;
      }} /></label>
      <button type="button" className="secondary-button" disabled={!ready || busy || !onEdit || !output.assetId || !output.outputVersionId || !output.checksum} onClick={() => void edit()}>{busy ? "フレームを保存中…" : "このフレームを会話で編集"}</button>
      <small>再生位置を選んで停止してください。Image の全体／マスク編集に渡し、編集結果から新しい動画を作成できます。</small>
      {error && <p role="alert">{error}</p>}
    </div>
  </div>;
}

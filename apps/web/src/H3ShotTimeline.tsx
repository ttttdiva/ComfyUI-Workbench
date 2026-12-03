import type { H3DirectorDraft } from "./api/h3Draft";

/** 既存Shot開始時刻だけを可視化。未指定時刻を推定・保存しない。 */
export function H3ShotTimeline({ draft, selectedShotId, onSelectShot }: { draft: H3DirectorDraft; selectedShotId?: string; onSelectShot?: (id: string) => void }) {
  if (draft.mode !== "directed" || !draft.shots.length) return null;
  const duration = Math.max(1, draft.durationMs);
  const focusShot = (index: number) => {
    onSelectShot?.(draft.shots[index].shotId);
    window.requestAnimationFrame(() => {
    const field = document.querySelector<HTMLTextAreaElement>(`[aria-label="Shot ${index + 1} scene"]`);
    field?.focus(); field?.scrollIntoView?.({ block: "nearest", behavior: "smooth" });
    });
  };
  return <section className="h3-shot-timeline" aria-label="Shot timing">
    <header><strong>Shot timing</strong><span>{(duration / 1000).toFixed(1)} s</span></header>
    <div className="h3-time-ruler" aria-hidden="true">{Array.from({ length: 6 }, (_, index) => <span key={index}>{(duration * index / 5000).toFixed(1)}s</span>)}</div>
    <div className="h3-timed-shots">{draft.shots.map((shot, index) => {
      if (shot.startTimeMs === null) return null;
      const next = index === draft.shots.length - 1 ? duration : draft.shots[index + 1].startTimeMs;
      const width = next === null ? undefined : Math.max(0, Math.min(duration, next) - shot.startTimeMs);
      return <button aria-pressed={shot.shotId === selectedShotId} key={shot.shotId} style={{ left: `${Math.min(100, shot.startTimeMs / duration * 100)}%`, width: width === undefined ? "90px" : `${Math.max(1, width / duration * 100)}%` }} title={shot.descriptionJa || `Shot ${index + 1}`} onClick={() => focusShot(index)}><strong>Shot {index + 1}</strong><small>{(shot.startTimeMs / 1000).toFixed(1)}s{next !== null && next > shot.startTimeMs ? ` – ${(Math.min(next, duration) / 1000).toFixed(1)}s` : " · start"}</small></button>;
    })}</div>
    {draft.shots.some(shot => shot.startTimeMs === null) && <div className="h3-auto-shots">{draft.shots.map((shot,index) => shot.startTimeMs === null && <button aria-pressed={shot.shotId === selectedShotId} key={shot.shotId} onClick={() => focusShot(index)}>Shot {index + 1} · Auto timing</button>)}</div>}
  </section>;
}

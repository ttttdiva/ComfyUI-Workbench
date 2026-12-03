import type { CanvasNode, CanvasSourceBinding } from "../api/canvasTypes";
import { scopedMediaRoute, useProtectedMedia, type ProtectedMediaLoader } from "../Gallery";
import { scrubCanvasDisplayText } from "../canvas/semanticDisplay";

function OutputCandidate({ node, binding, index, busy, loadAssetMedia, onAdopt }: {
  node: CanvasNode; binding: CanvasSourceBinding; index: number; busy: boolean;
  loadAssetMedia?: ProtectedMediaLoader; onAdopt: (nodeId: string, candidateId: string) => void;
}) {
  const mime = binding.mimeType ?? "";
  const video = mime.startsWith("video/");
  const route = scopedMediaRoute(video ? binding.previewUrl ?? undefined : binding.thumbnailUrl ?? binding.previewUrl ?? undefined);
  const media = useProtectedMedia(route, loadAssetMedia);
  const adopted = node.currentOutput?.bindingId === binding.bindingId;
  const label = `${scrubCanvasDisplayText(node.title)} · Result ${index + 1}`;
  return <article className="conversation-output-candidate">
    {media.url ? video ? <video src={media.url} controls preload="metadata" aria-label={label} /> : <img src={media.url} alt={label} /> : <p>{media.loading ? "Loading result…" : "Preview unavailable"}</p>}
    <button type="button" className="secondary-button" disabled={busy || adopted || node.status === "stale" || !binding.sourceChecksum} onClick={() => onAdopt(node.nodeId, binding.bindingId)}>{adopted ? "Adopted" : "Use this result"}</button>
  </article>;
}

/** 既存候補を表示し、既存adopt_output/CASへ接続するだけのprojection。 */
export function CanvasConversationOutputs({ nodes, busy = false, loadAssetMedia, onAdopt }: {
  nodes: readonly CanvasNode[]; busy?: boolean; loadAssetMedia?: ProtectedMediaLoader;
  onAdopt: (nodeId: string, candidateId: string) => void;
}) {
  if (!nodes.some((node) => node.candidates?.length)) return null;
  return <section aria-label="Generated results" className="conversation-output-review">
    <h3>Generated results</h3>
    <p>Review a result, then use it as the selected work.</p>
    {nodes.flatMap((node) => (node.candidates ?? []).map((binding, index) => <OutputCandidate key={`${node.nodeId}:${binding.bindingId}`} node={node} binding={binding} index={index} busy={busy} loadAssetMedia={loadAssetMedia} onAdopt={onAdopt} />))}
  </section>;
}

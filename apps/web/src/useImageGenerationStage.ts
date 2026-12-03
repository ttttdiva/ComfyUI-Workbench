import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { ImageGenerationApiClient } from "./api/imageGenerationTypes";
import type { Job } from "./api/types";

export interface ImageJobChangeMeta { origin: "user-start" | "poll" }

/** Runが返した不変IDで解決する。Historyの先頭や別Runの最新画像は採用しない。 */
export function resolveImageRunOutput(job: Job | undefined, outputs: (CreationArtifactOutput | undefined)[]): CreationArtifactOutput | undefined {
  if (!job || job.status !== "succeeded" || !job.outputVersionId || !job.assetId || !/^ast_[A-Za-z0-9_-]+$/.test(job.assetId) || (job.outputKind && job.outputKind !== "image")) return undefined;
  const route = `/api/v1/assets/${job.assetId}/content`;
  const projected = outputs.find(output => output?.media === "image" && output.status === "succeeded"
    && output.outputVersionId === job.outputVersionId && output.assetId === job.assetId
    && (!output.runId || output.runId === job.id) && output.assetRoute === route);
  if (projected) return projected;
  if (job.output?.assetRoute !== route) return undefined;
  return {
    runId: job.id, outputVersionId: job.outputVersionId, assetId: job.assetId,
    media: "image", status: "succeeded", createdAt: job.createdAt, updatedAt: job.createdAt,
    assetRoute: route, posterRoute: job.output.posterRoute ?? job.output.thumbnailRoute,
    width: job.output.width || undefined, height: job.output.height || undefined, label: job.output.label,
  };
}

/** Creation未紐付けの単発Runも、開始時のscope/選択と不変Run IDでStageへ接続する。 */
export function useImageGenerationStage({ apiClient, scopeKey, artifactId, artifactOutputVersionId, surfaceKey, outputs, onJobChange }: {
  apiClient?: ImageGenerationApiClient;
  scopeKey?: string;
  artifactId?: string;
  artifactOutputVersionId?: string;
  surfaceKey: string;
  outputs: (CreationArtifactOutput | undefined)[];
  onJobChange?: (job: Job, meta: ImageJobChangeMeta) => void;
}) {
  const context = useMemo(() => ({ apiClient, scopeKey, artifactId, surfaceKey }), [apiClient, scopeKey, artifactId, surfaceKey]);
  type Context = typeof context;
  type Intent = { context: Context; unbound: boolean; artifactOutputVersionId?: string; previous?: Intent; lastJob?: Job; failed?: boolean };
  const currentContext = useRef(context);
  currentContext.current = context;
  const mounted = useRef(true);
  useEffect(() => { mounted.current = true; return () => { mounted.current = false; }; }, []);
  const latestIntent = useRef<Intent>();
  const currentArtifactOutput = useRef(artifactOutputVersionId);
  currentArtifactOutput.current = artifactOutputVersionId;
  const runs = useRef(new Map<string, Intent>());
  const observed = useRef(new Set<string>());
  const notify = useRef(onJobChange);
  notify.current = onJobChange;
  const [active, setActive] = useState<{ context: Context; job: Job }>();
  const [completed, setCompleted] = useState<{ context: Context; job: Job; artifactOutputVersionId?: string }>();
  const [selected, setSelected] = useState<{ context: Context; output?: CreationArtifactOutput }>();

  const trackedClient = useMemo(() => apiClient ? {
    ...apiClient,
    async createGeneration(input) {
      const intent: Intent = { context, unbound: !input.creationArtifactPin, artifactOutputVersionId: currentArtifactOutput.current, previous: latestIntent.current };
      if (mounted.current && currentContext.current === context) {
        latestIntent.current = intent;
        // 所有pin付きRunは既存Creation投影へ任せ、保存待ち中のHistory選択を守る。
        if (intent.unbound) setSelected(undefined);
        else setCompleted(undefined);
      }
      try {
        const job = await apiClient.createGeneration(input);
        runs.current.set(job.id, intent);
        return job;
      } catch (error) {
        intent.failed = true;
        if (mounted.current && currentContext.current === context && latestIntent.current === intent) {
          let previous = intent.previous;
          while (previous?.failed) previous = previous.previous;
          latestIntent.current = previous;
          // 次の送信が失敗した時は、その待機中に届いた前Runの終端も取りこぼさない。
          if (previous?.context === context && previous.lastJob) {
            setActive({ context, job: previous.lastJob });
            if (previous.unbound && previous.lastJob.status === "succeeded") setCompleted({ context, job: previous.lastJob, artifactOutputVersionId: previous.artifactOutputVersionId });
          }
        }
        throw error;
      }
    },
  } satisfies ImageGenerationApiClient : undefined, [apiClient, context]);

  const onJobUpdate = useCallback((job: Job) => {
    const current = currentContext.current;
    const intent = runs.current.get(job.id);
    const owner = intent?.context ?? context;
    if (intent) intent.lastJob = job;
    // 別Project/clientへ到着した旧応答は共有Queueへの通知も破棄する。
    if (!mounted.current || owner.apiClient !== current.apiClient || owner.scopeKey !== current.scopeKey) return;
    const origin = observed.current.has(job.id) ? "poll" : "user-start";
    observed.current.add(job.id);
    notify.current?.(job, { origin });
    if (owner !== current || (intent && intent !== latestIntent.current)) return;
    setActive({ context: current, job });
    // pollだけでは自動選択権を与えない。開始したRunの成功のみを保持する。
    if (intent?.unbound && job.status === "succeeded") setCompleted({ context: current, job, artifactOutputVersionId: intent.artifactOutputVersionId });
  }, [context]);
  const selectPreview = useCallback((output?: CreationArtifactOutput) => setSelected({ context, output }), [context]);
  // 後続の正規Creation出力が届いたら、古い未紐付けpreviewで隠さない。
  const completedIsCurrent = completed?.context === context && (artifactOutputVersionId === completed.artifactOutputVersionId || artifactOutputVersionId === completed.job.outputVersionId);
  const completedOutput = resolveImageRunOutput(completedIsCurrent ? completed.job : undefined, outputs);
  const hasExplicitPreview = selected?.context === context && Boolean(selected.output);
  return {
    apiClient: trackedClient,
    activeJob: active?.context === context ? active.job : undefined,
    previewOutput: selected?.context === context ? selected.output : completedOutput,
    hasExplicitPreview,
    selectPreview,
    onJobUpdate,
  };
}

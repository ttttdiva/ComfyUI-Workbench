import { act, renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { createFakeImageGenerationApiClient, normalizeImageGenerationJob } from "./api/imageGenerationClient";
import type { CreationArtifactOutput } from "./api/creationArtifactsClient";
import type { Job } from "./api/types";
import { resolveImageRunOutput, useImageGenerationStage } from "./useImageGenerationStage";

const input = { prompt: "Image", inputAssetIds: [], idempotencyKey: "stage-test" };
const queued = (id = "one"): Job => ({ id: `run_${id}`, status: "queued", progress: 0, prompt: "Image", profile: "Image", createdAt: "2026-10-04T00:00:00Z" });
const succeeded = (id = "one"): Job => normalizeImageGenerationJob({ job_id: `run_${id}`, status: "succeeded", output_asset_ids: [`ast_${id}`], output_version_ids: [`outv_${id}`], created_at: "2026-10-04T00:00:00Z" });
const output = (id = "one"): CreationArtifactOutput => ({ ...resolveImageRunOutput(succeeded(id), [])!, checksum: "a".repeat(64), width: 1536, height: 1280 });
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }

function harness() {
  const apiClient = createFakeImageGenerationApiClient();
  const create = vi.spyOn(apiClient, "createGeneration").mockResolvedValue(queued());
  const onJobChange = vi.fn();
  const initialProps = { apiClient, scopeKey: "project-one", artifactId: undefined as string | undefined, artifactOutputVersionId: undefined as string | undefined, surfaceKey: "compose", outputs: [] as CreationArtifactOutput[], onJobChange };
  const hook = renderHook(props => useImageGenerationStage(props), { initialProps });
  const start = async () => { let job!: Job; await act(async () => { job = await hook.result.current.apiClient!.createGeneration(input); hook.result.current.onJobUpdate(job); }); return job; };
  return { ...hook, initialProps, create, onJobChange, start };
}

describe("画像RunからStageへの不変出力解決", () => {
  it("実APIと同じIDのみの成功応答を正規content routeへ接続する", () => {
    expect(resolveImageRunOutput(succeeded(), [])).toMatchObject({ runId: "run_one", outputVersionId: "outv_one", assetId: "ast_one", assetRoute: "/api/v1/assets/ast_one/content" });
  });
  it("Historyの先頭ではなく一致するOutputVersionを使い寸法とchecksumを保持する", () => {
    const exact = output();
    expect(resolveImageRunOutput(succeeded(), [output("other"), exact])).toBe(exact);
  });
  it.each([
    { status: "running" as const }, { status: "failed" as const }, { status: "cancelled" as const },
    { outputKind: "video" as const }, { outputVersionId: undefined }, { assetId: undefined },
    { output: { assetRoute: "https://other.example/image.png", width: 1, height: 1, label: "External" } },
  ])("不完全・別media・不正routeの成功らしき値を表示しない: %j", patch => {
    expect(resolveImageRunOutput({ ...succeeded(), ...patch }, [])).toBeUndefined();
  });
  it("同じOutputVersionでもRun/Assetが矛盾するHistoryは採用しない", () => {
    expect(resolveImageRunOutput(succeeded(), [{ ...output(), runId: "run_other" }])?.checksum).toBeUndefined();
    expect(resolveImageRunOutput(succeeded(), [{ ...output(), assetId: "ast_other" }])?.checksum).toBeUndefined();
  });
});

describe("画像Stageの開始権限とscope", () => {
  it("未紐付けRunの開始とpollを区別し、成功画像を表示して次の生成中も保持する", async () => {
    const h = harness();
    await h.start();
    act(() => h.result.current.onJobUpdate(succeeded()));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_one");
    expect(h.onJobChange.mock.calls.map(call => call[1].origin)).toEqual(["user-start", "poll"]);
    h.create.mockResolvedValue(queued("two")); await h.start();
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_one");
    act(() => h.result.current.onJobUpdate(succeeded("two")));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_two");
  });
  it("明示History選択を遅い成功pollで上書きせず、次のGenerateで自動表示へ戻る", async () => {
    const h = harness(); await h.start();
    act(() => h.result.current.selectPreview(output("history")));
    act(() => h.result.current.onJobUpdate(succeeded()));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_history");
    h.create.mockResolvedValue(succeeded("two")); await h.start();
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_two");
  });
  it("所有pin付きRunはCreation投影へ任せ、明示Historyを解除しない", async () => {
    const h = harness(); await h.start();
    act(() => h.result.current.onJobUpdate(succeeded()));
    act(() => h.result.current.selectPreview(output("history")));
    h.create.mockResolvedValue(succeeded("pinned"));
    await act(async () => {
      const job = await h.result.current.apiClient!.createGeneration({ ...input, creationArtifactPin: { artifactId: "creation-one", revisionId: "revision-one", revisionChecksum: "a".repeat(64) } });
      h.result.current.onJobUpdate(job);
    });
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_history");
    act(() => h.result.current.selectPreview(undefined));
    expect(h.result.current.previewOutput).toBeUndefined();
  });
  it("新しい開始後に旧Runのsubmit応答・成功pollが返ってもStageを奪わない", async () => {
    const h = harness(); const old = deferred<Job>();
    h.create.mockReturnValueOnce(old.promise).mockResolvedValueOnce(succeeded("new"));
    let oldRequest!: Promise<Job>;
    act(() => { oldRequest = h.result.current.apiClient!.createGeneration(input); });
    await h.start();
    await act(async () => { old.resolve(succeeded()); h.result.current.onJobUpdate(await oldRequest); });
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_new");
    expect(h.result.current.activeJob?.id).toBe("run_new");
  });
  it.each([true, false])("次の送信失敗後は前Runの成功を復元する（待機中の完了=%s）", async duringPending => {
    const h = harness(); await h.start();
    let reject!: (reason: Error) => void;
    h.create.mockReturnValue(new Promise<Job>((_resolve, fail) => { reject = fail; }));
    let failure!: Promise<unknown>;
    act(() => { failure = h.result.current.apiClient!.createGeneration(input).catch(error => error); });
    if (duringPending) act(() => h.result.current.onJobUpdate(succeeded()));
    await act(async () => { reject(new Error("Queue unavailable")); await failure; });
    if (!duringPending) act(() => h.result.current.onJobUpdate(succeeded()));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_one");
    expect(h.result.current.activeJob?.status).toBe("succeeded");
  });
  it("失敗rollbackでも待機中の明示Historyを変更しない", async () => {
    const h = harness(); await h.start();
    let reject!: (reason: Error) => void;
    h.create.mockReturnValue(new Promise<Job>((_resolve, fail) => { reject = fail; }));
    let failure!: Promise<unknown>;
    act(() => { failure = h.result.current.apiClient!.createGeneration(input).catch(error => error); });
    act(() => { h.result.current.selectPreview(output("history")); h.result.current.onJobUpdate(succeeded()); });
    await act(async () => { reject(new Error("Queue unavailable")); await failure; });
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_history");
  });
  it("さらに新しい開始があれば古い送信失敗でrollbackしない", async () => {
    const h = harness(); await h.start();
    let reject!: (reason: Error) => void;
    h.create.mockReturnValueOnce(new Promise<Job>((_resolve, fail) => { reject = fail; })).mockResolvedValueOnce(succeeded("new"));
    let failure!: Promise<unknown>;
    act(() => { failure = h.result.current.apiClient!.createGeneration(input).catch(error => error); });
    await h.start();
    await act(async () => { reject(new Error("Queue unavailable")); await failure; });
    act(() => h.result.current.onJobUpdate(succeeded()));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_new");
  });
  it("後続の正規Creation出力を古い未紐付けpreviewで隠さない", async () => {
    const h = harness(); await h.start();
    act(() => h.result.current.onJobUpdate(succeeded()));
    expect(h.result.current.previewOutput?.outputVersionId).toBe("outv_one");
    h.rerender({ ...h.initialProps, artifactOutputVersionId: "outv_new_creation" });
    expect(h.result.current.previewOutput).toBeUndefined();
  });
  it.each(["artifact", "surface", "project", "client"])("%s切替後に旧成功応答が表示されず、戻っても再生されない", async kind => {
    const h = harness(); await h.start(); const oldUpdate = h.result.current.onJobUpdate;
    const next = { ...h.initialProps,
      ...(kind === "artifact" ? { artifactId: "artifact-two" } : {}),
      ...(kind === "surface" ? { surfaceKey: "video" } : {}),
      ...(kind === "project" ? { scopeKey: "project-two" } : {}),
      ...(kind === "client" ? { apiClient: createFakeImageGenerationApiClient() } : {}),
    };
    h.rerender(next);
    act(() => oldUpdate(succeeded()));
    expect(h.result.current.previewOutput).toBeUndefined();
    expect(h.result.current.activeJob).toBeUndefined();
    if (kind === "project" || kind === "client") expect(h.onJobChange).toHaveBeenCalledTimes(1);
    h.rerender(h.initialProps);
    act(() => oldUpdate(succeeded()));
    expect(h.result.current.previewOutput).toBeUndefined();
  });
  it("遅いsubmit応答もProject切替後とunmount後は共有通知へ流さない", async () => {
    const h = harness(); const pending = deferred<Job>(); h.create.mockReturnValue(pending.promise);
    let request!: Promise<Job>; const update = h.result.current.onJobUpdate;
    act(() => { request = h.result.current.apiClient!.createGeneration(input); });
    h.rerender({ ...h.initialProps, scopeKey: "project-two" });
    await act(async () => { pending.resolve(succeeded()); update(await request); });
    expect(h.onJobChange).not.toHaveBeenCalled();
    h.unmount(); act(() => update(succeeded()));
    expect(h.onJobChange).not.toHaveBeenCalled();
  });
  it("未開始のpollやHistory再取得だけでは自動表示しない", () => {
    const h = harness(); act(() => h.result.current.onJobUpdate(succeeded()));
    h.rerender({ ...h.initialProps, outputs: [output()] });
    expect(h.result.current.previewOutput).toBeUndefined();
  });
  it("同じclientと選択の再renderではadapterを作り直さず、正確なHistoryで後から補完する", async () => {
    const h = harness(); const client = h.result.current.apiClient; await h.start();
    act(() => h.result.current.onJobUpdate(succeeded()));
    h.rerender({ ...h.initialProps, outputs: [output("other"), output()] });
    expect(h.result.current.apiClient).toBe(client);
    expect(h.result.current.previewOutput).toMatchObject({ outputVersionId: "outv_one", width: 1536, checksum: "a".repeat(64) });
  });
});

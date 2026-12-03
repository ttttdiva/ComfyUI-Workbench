import { afterEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { CreationArtifactCreateInput } from "./api/creationArtifactsClient";
import { PrevisVideoApiError } from "./api/previsVideoClient";
import { PrevisVideoWorkspace, buildPrevisMotionReferenceArtifactInput, canApprovePrevisStage, canonicalPrevisRoute, depthMatchesDraft, initialPrevisDraft, isUncertainPrevisSubmission, parseAgentTiming } from "./PrevisVideoWorkspace";
import type { PrevisAgentWorkOrder, PrevisCapabilities, PrevisSession, PrevisStage, PrevisVideoApiClient } from "./api/previsVideoTypes";

// 動画bytesの認証・URL解放は既存ProtectedVideoの回帰テストが所有する。
vi.mock("./VideoWorkspace", () => ({ ProtectedVideo: ({ assetRoute, label }: { assetRoute: string; label: string }) => <video src={assetRoute} aria-label={label} /> }));
vi.mock("./Gallery", () => ({ useProtectedMedia: () => ({ url: undefined, loading: false, error: false, retry: vi.fn() }) }));

const source = { source_type: "asset" as const, source_id: "ast_source", asset_id: "ast_source", checksum: "a".repeat(64), mime_type: "video/mp4", duration_ms: 5000 };
const character = { source_type: "asset" as const, source_id: "ast_character", asset_id: "ast_character", checksum: "b".repeat(64), mime_type: "image/png" };
const depthPin = { ...source, source_id: "ast_depth", asset_id: "ast_depth", checksum: "c".repeat(64) };
const quote = { quote_id: "quote_1", provider_id: "comfy_seedance", model_id: "seedance-2.0", currency: "USD", estimated_cost_micros: 200_000, maximum_cost_micros: 250_000, actual_cost_micros: null, source: "official estimate", quoted_at: "2026-10-12T00:00:00Z", expires_at: "2099-01-01T00:00:00Z" };
const capabilities: PrevisCapabilities = { previs: { available: true, provider_id: "fal", model_id: "minimax/h3-max-turbo/text-to-video", limits: {} }, depth: { available: true, limits: {} }, final: { available: true, provider_id: "comfy_seedance", model_id: "seedance-2.0", limits: {} } };

function workOrder(revision = 1): PrevisAgentWorkOrder {
  return { schema_version: 1, kind: "previs_agent_work_order", agent: "codex", agent_label: "Codex", session_id: "pvs_session", source_revision: revision, candidate_revision: 1, parent_stage_id: null, work_order_digest: "9".repeat(64), instruction: JSON.stringify({ kind: "previs_agent_work_order", delivery: "user_upload" }), brief: { title: "テスト制作", direction_prompt: "人物を横から追う", previs_settings: initialPrevisDraft().previs_settings, source, character }, prior_candidate: null, delivery_contract: { method: "user_upload_to_generation_studio", accepted_media: "video/*", required_facts: ["duration_ms", "fps"], external_execution_started: false, workbench_connection_created: false, instruction_only: true, references_transferred: false, reference_attachment: "user_must_attach_manually" }, timing_format: { unit: "milliseconds", cue: ["start_ms", "end_ms", "description"] } };
}

function stage(overrides: Partial<PrevisStage> = {}): PrevisStage {
  return { stage_id: "pvs_stage", session_id: "pvs_session", stage: "final", request_digest: "d".repeat(64), dependency_digest: "e".repeat(64), request_snapshot: { source, character, depth: depthPin, finish_prompt: "アニメの画風" }, status: "awaiting_approval", output: null, quote, can_resume_result: false, cancellation: { studio_cancelled: false, external_stop_confirmed: false, charges_may_apply: false }, created_at: "2026-10-12T00:00:00Z", ...overrides };
}

function session(overrides: Partial<PrevisSession> = {}): PrevisSession {
  return { ...initialPrevisDraft(), session_id: "pvs_session", title: "テスト制作", revision: 1, direction_prompt: "人物を横から追う", finish_prompt: "アニメの画風", source, character, stages: [], created_at: "2026-10-12T00:00:00Z", updated_at: "2026-10-12T00:00:00Z", ...overrides };
}

function client(initial = session(), caps = capabilities) {
  let saved = structuredClone(initial);
  const put = (value: PrevisStage) => { saved = { ...saved, revision: saved.revision + 1, stages: [...saved.stages.filter(item => item.stage_id !== value.stage_id), value] }; return structuredClone(value); };
  const api: PrevisVideoApiClient = {
    getCapabilities: vi.fn(async () => caps), listSessions: vi.fn(async () => [structuredClone(saved)]),
    createSession: vi.fn(async () => structuredClone(saved)), getSession: vi.fn(async () => structuredClone(saved)),
    updateSession: vi.fn(async (_id, patch) => { saved = { ...saved, ...patch, revision: saved.revision + 1 }; return structuredClone(saved); }),
    preparePrevis: vi.fn(async () => put(stage({ stage: "previs", request_snapshot: { direction_prompt: saved.direction_prompt, previs_settings: saved.previs_settings } }))),
    exportAgentWorkOrder: vi.fn(async () => workOrder(saved.revision)),
    importAgentCandidate: vi.fn(async () => structuredClone(saved)),
    prepareDepth: vi.fn(async () => put(stage({ stage: "depth", status: "queued", run_id: "run_depth", quote: null, request_snapshot: { source, depth_settings: {} } }))),
    prepareFinal: vi.fn(async () => put(stage({ needs_egress_approval: true, quote: null }))),
    approveEgress: vi.fn(async () => put(stage({ needs_egress_approval: false }))),
    approveStage: vi.fn(async () => put(stage({ status: "queued", run_id: "run_final" }))),
    adoptStage: vi.fn(async () => structuredClone(saved)),
    cancelStage: vi.fn(async () => put(stage({ status: "cancelled", cancellation: { studio_cancelled: true, external_stop_confirmed: false, charges_may_apply: true } }))),
    resumeResult: vi.fn(async () => put(stage({ status: "output_pending", provider_generation_id: "external_1", run_id: "run_final" }))),
  };
  return { api, setSaved: (value: PrevisSession) => { saved = value; } };
}

afterEach(() => { cleanup(); vi.useRealTimers(); vi.restoreAllMocks(); });

describe("プレビズの承認・不変参照", () => {
  it("見積なし、予算不足、期限切れ、未確定checksum、未送信同意を許可しない", () => {
    expect(canApprovePrevisStage(stage(), 250_000)).toBe(true);
    expect(canApprovePrevisStage(stage(), 249_999)).toBe(false);
    expect(canApprovePrevisStage(stage({ quote: null }), 250_000)).toBe(false);
    expect(canApprovePrevisStage(stage({ quote: { ...quote, maximum_cost_micros: null } }), 250_000)).toBe(false);
    expect(canApprovePrevisStage(stage({ quote: { ...quote, expires_at: "2000-01-01" } }), 250_000)).toBe(false);
    expect(canApprovePrevisStage(stage({ request_digest: "" }), 250_000)).toBe(false);
    expect(canApprovePrevisStage(stage({ needs_egress_approval: true }), 250_000)).toBe(false);
    expect(canApprovePrevisStage(stage({ provider_generation_state: "submit_uncertain" }), 250_000)).toBe(false);
  });

  it("素材やDepth設定が変わると古いDepthを現在の結果にしない", () => {
    const current = { ...initialPrevisDraft(), source };
    const depth = stage({ stage: "depth", status: "succeeded", output: depthPin, request_snapshot: { source, depth_settings: { input_size: 518, invert: false, fp32: false } } });
    expect(depthMatchesDraft(depth, current)).toBe(true);
    expect(depthMatchesDraft(depth, { ...current, finish_prompt: "新しい画風", character })).toBe(true);
    expect(depthMatchesDraft(depth, { ...current, source: { ...source, checksum: "f".repeat(64) } })).toBe(false);
    expect(depthMatchesDraft(depth, { ...current, depth_settings: { invert: true } })).toBe(false);
    expect(depthMatchesDraft(depth, { ...current, depth_settings: { input_size: 532 } })).toBe(false);
    expect(canonicalPrevisRoute(source)).toBe("/api/v1/assets/ast_source/content");
    expect(canonicalPrevisRoute({ ...source, asset_id: "https://provider.example/private" })).toBeUndefined();
  });

  it("agent timingを秒区間からboundedなms cueへ変換する", () => {
    expect(parseAgentTiming("0.00-1.25: dolly in\n1.25–5.00: hold", 5000)).toEqual([
      { start_ms: 0, end_ms: 1250, description: "dolly in" },
      { start_ms: 1250, end_ms: 5000, description: "hold" },
    ]);
    expect(() => parseAgentTiming("0-5 command", 5000)).toThrow();
    expect(() => parseAgentTiming("0-6: too long", 5000)).toThrow();
  });
});

describe("通常Video内のプレビズ制作", () => {
  it("Codex向け作業指示だけを書き出しagent接続や生成を開始しない", async () => {
    const { api } = client();
    render(<PrevisVideoWorkspace apiClient={api} />);
    const button = await screen.findByRole("button", { name: "作業指示をコピー" });
    await userEvent.click(button);
    await waitFor(() => expect(api.exportAgentWorkOrder).toHaveBeenCalledWith("pvs_session", { expected_revision: 1, agent: "codex", parent_stage_id: null }));
    expect(await screen.findByText(/Workbenchはagentへ接続・実行していません/)).toBeInTheDocument();
    expect(api.preparePrevis).not.toHaveBeenCalled(); expect(api.approveEgress).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("unsafeな作業指示はclipboardへコピーしない", async () => {
    const { api } = client();
    api.exportAgentWorkOrder = vi.fn(async () => { throw new PrevisVideoApiError(422, "previs_agent_work_order_unsafe"); });
    const writeText = vi.fn(async () => undefined);
    const previous = Object.getOwnPropertyDescriptor(navigator, "clipboard");
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    try {
      render(<PrevisVideoWorkspace apiClient={api} />);
      await userEvent.click(await screen.findByRole("button", { name: "作業指示をコピー" }));
      expect(await screen.findByRole("alert")).toHaveTextContent(/作業指示に書き出せない/);
      expect(writeText).not.toHaveBeenCalled();
      expect(screen.queryByText("書き出したdata-only作業指示")).not.toBeInTheDocument();
    } finally {
      if (previous) Object.defineProperty(navigator, "clipboard", previous);
      else Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it("作業指示を書き出した直後のdraft編集で取込を失効し、編集中の値を保持する", async () => {
    const { api } = client();
    const uploadAsset = vi.fn(async () => ({ assetId: "ast_should_not_upload", mimeType: "video/mp4", checksum: "f".repeat(64), state: "ready" as const }));
    render(<PrevisVideoWorkspace apiClient={api} videoApiClient={{ uploadAsset }} />);
    await userEvent.click(await screen.findByRole("button", { name: "作業指示をコピー" }));
    await screen.findByText("書き出したdata-only作業指示");
    const direction = screen.getByLabelText("演出指示");
    fireEvent.change(direction, { target: { value: "書き出し後に追加した未保存の指示" } });
    expect(direction).toHaveValue("書き出し後に追加した未保存の指示");
    expect(screen.queryByText("書き出したdata-only作業指示")).not.toBeInTheDocument();
    const input = screen.getByLabelText("agent完成動画を候補へ取り込む");
    expect(input).toBeDisabled();
    fireEvent.change(input, { target: { files: [new File(["video"], "stale.mp4", { type: "video/mp4" })] } });
    await act(async () => Promise.resolve());
    expect(api.importAgentCandidate).not.toHaveBeenCalled(); expect(uploadAsset).not.toHaveBeenCalled();
    expect(direction).toHaveValue("書き出し後に追加した未保存の指示");
  });

  it("外部Provider未設定でも既存動画のローカルDepthを利用できる", async () => {
    const { api } = client(session(), { ...capabilities, previs: { ...capabilities.previs, available: false, reason: "credentials_missing" }, final: { ...capabilities.final, available: false, reason: "credentials_missing" } });
    const onRunStarted = vi.fn(); render(<PrevisVideoWorkspace apiClient={api} onRunStarted={onRunStarted} />);
    const depthButton = await screen.findByRole("button", { name: "Depthだけを作成・再利用" });
    await waitFor(() => expect(depthButton).toBeEnabled());
    expect(screen.getByRole("button", { name: "プレビズを生成" })).toBeDisabled();
    await userEvent.click(depthButton);
    await waitFor(() => expect(api.prepareDepth).toHaveBeenCalledOnce());
    expect(api.preparePrevis).not.toHaveBeenCalled(); expect(api.prepareFinal).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled(); expect(api.approveEgress).not.toHaveBeenCalled();
    expect(onRunStarted).toHaveBeenCalledWith("run_depth");
  });

  it("プレビズの成功だけで本生成を開始しない", async () => {
    const previous = stage({ stage: "previs", status: "succeeded", output: source, quote: null });
    const { api } = client(session({ stages: [previous] }));
    render(<PrevisVideoWorkspace apiClient={api} />);
    await screen.findByText("候補履歴"); await waitFor(() => expect(api.getSession).toHaveBeenCalled());
    expect(api.prepareFinal).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
    await userEvent.click(await screen.findByRole("button", { name: "プレビュー" }));
    expect(api.adoptStage).not.toHaveBeenCalled();
  });

  it("本生成は素材送信と料金の2段階同意が終わるまで投入しない", async () => {
    const { api } = client(); const user = userEvent.setup();
    render(<PrevisVideoWorkspace apiClient={api} />);
    const start = screen.getByRole("button", { name: "このプレビズで本生成" }); await waitFor(() => expect(start).toBeEnabled()); await user.click(start);
    const dialog = await screen.findByRole("dialog");
    expect(api.approveEgress).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
    const estimate = within(dialog).getByRole("button", { name: "素材送信に同意して見積り取得" }); expect(estimate).toBeDisabled();
    await user.click(within(dialog).getByLabelText("この工程の素材・指示の外部送信を承認する")); await user.click(estimate);
    await waitFor(() => expect(api.approveEgress).toHaveBeenCalledOnce());
    const generate = await within(dialog).findByRole("button", { name: "承認して生成" }); expect(generate).toBeDisabled(); expect(api.approveStage).not.toHaveBeenCalled();
    await user.click(within(dialog).getByLabelText("この工程の素材・指示の外部送信を承認する"));
    await user.click(within(dialog).getByLabelText("表示した予算内で、この候補を1回生成する費用を承認する"));
    await waitFor(() => expect(generate).toBeEnabled()); await user.click(generate);
    await waitFor(() => expect(api.approveStage).toHaveBeenCalledOnce());
    expect(api.approveStage).toHaveBeenCalledWith("pvs_session", "pvs_stage", expect.objectContaining({ quote_id: "quote_1", expected_request_digest: "d".repeat(64), max_cost_micros: 250_000, external_egress_approved: true, billing_approved: true }));
  });

  it("閉じると送信せず、同じ候補から確認を開き直せる", async () => {
    const { api } = client(); render(<PrevisVideoWorkspace apiClient={api} />);
    const start = screen.getByRole("button", { name: "このプレビズで本生成" }); await waitFor(() => expect(start).toBeEnabled()); await userEvent.click(start);
    await userEvent.click(within(await screen.findByRole("dialog")).getByRole("button", { name: "閉じる" }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument(); expect(api.approveStage).not.toHaveBeenCalled(); expect(api.approveEgress).not.toHaveBeenCalled();
    await userEvent.click(await screen.findByRole("button", { name: "送信・費用を確認" })); expect(await screen.findByRole("dialog")).toBeInTheDocument();
    expect(api.prepareFinal).toHaveBeenCalledOnce();
  });

  it("動画uploadは既存Asset APIを使い、serverのchecksumを保存する", async () => {
    const { api } = client(session({ source: null }));
    const uploadAsset = vi.fn(async () => ({ assetId: "ast_uploaded_video", label: "motion.mp4", mediaType: "video" as const, mimeType: "video/mp4", state: "ready" as const, checksum: "f".repeat(64), contentUrl: "/api/v1/assets/ast_uploaded_video/content", durationMs: 5000 }));
    const onAssetChange = vi.fn();
    render(<PrevisVideoWorkspace apiClient={api} videoApiClient={{ uploadAsset }} onAssetChange={onAssetChange} />);
    const input = screen.getByLabelText("動画をアップロード"); await waitFor(() => expect(input).toBeEnabled());
    const file = new File(["local-video-fixture"], "motion.mp4", { type: "video/mp4" });
    await userEvent.upload(input, file);
    await waitFor(() => expect(api.updateSession).toHaveBeenCalledWith("pvs_session", expect.objectContaining({ source: expect.objectContaining({ source_id: "ast_uploaded_video", checksum: "f".repeat(64) }) })));
    expect(uploadAsset).toHaveBeenCalledWith(file); expect(onAssetChange).toHaveBeenCalledOnce(); expect(api.approveEgress).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("採用済み動画はreference_videoとcamera/action timingを持つ不変motion handoffにする", async () => {
    const imported = stage({ stage: "previs", status: "succeeded", origin: "agent_import", output: source, quote: null, request_snapshot: { direction_prompt: "人物を横から追う", previs_settings: initialPrevisDraft().previs_settings, agent_work_order: { agent: "codex", source_revision: 1, candidate_revision: 2, parent_stage_id: null, work_order_digest: "9".repeat(64) } }, result_metadata: { duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "ゆっくり右へpan" }], action_timing: [{ start_ms: 500, end_ms: 4000, description: "人物が歩いて振り返る" }], agent_provenance: { agent: "codex", agent_label: "Codex", delivery: "user_uploaded", connection_state: "not_connected", source_revision: 1, candidate_revision: 2, parent_stage_id: null, work_order_digest: "9".repeat(64) } } });
    const { api } = client(session({ selected_previs_stage_id: imported.stage_id, stages: [imported] }));
    const artifact = { id: "pdr_agent_motion", media: "video" as const, label: "テスト制作 · motion reference", prompt: "motion guidance", status: "edited", revisionId: "prv_agent_motion", revisionChecksum: "1".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-10-12T00:00:00Z", updatedAt: "2026-10-12T00:00:00Z" };
    const create = vi.fn(async (_input: CreationArtifactCreateInput) => artifact);
    const onCreationArtifactCreated = vi.fn();
    render(<PrevisVideoWorkspace apiClient={api} creationArtifactsApiClient={{ create }} onCreationArtifactCreated={onCreationArtifactCreated} />);
    await userEvent.click(await screen.findByRole("button", { name: "実動画をreference_videoとしてVideoへ" }));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());
    const input = create.mock.calls[0][0];
    expect(input.references).toEqual([{ source_type: "asset", reference_id: source.asset_id, checksum: source.checksum, role: "reference_video" }]);
    expect(input.settings?.previs_motion_handoff).toMatchObject({ source_session_id: "pvs_session", source_stage_id: imported.stage_id, source_video_asset_id: source.asset_id, source_video_checksum: source.checksum, source_revision: 1, candidate_revision: 2, duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", timing_consumption: "informational_until_profile_contract" });
    expect(input.settings?.previs_motion_handoff).toMatchObject({ camera_timing: imported.result_metadata?.camera_timing, action_timing: imported.result_metadata?.action_timing });
    expect(input.prompt).toContain("0–2500 ms: ゆっくり右へpan");
    expect(input.prompt).toContain("人物が歩いて振り返る");
    expect(input.idempotencyKey).toBe(`previs-motion-reference:${imported.stage_id}:${source.checksum}`);
    expect(onCreationArtifactCreated).toHaveBeenCalledWith(artifact);
    expect(api.preparePrevis).not.toHaveBeenCalled(); expect(api.prepareFinal).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("不採用または別revision候補はmotion referenceへ変換しない", () => {
    const imported = stage({ stage: "previs", status: "succeeded", origin: "agent_import", output: source, quote: null, request_snapshot: { direction_prompt: "人物を横から追う" }, result_metadata: { duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "pan" }], action_timing: [{ start_ms: 500, end_ms: 4000, description: "walk" }], agent_provenance: { agent: "codex", agent_label: "Codex", delivery: "user_uploaded", connection_state: "not_connected", source_revision: 1, candidate_revision: 2, parent_stage_id: null, work_order_digest: "9".repeat(64) } } });
    expect(() => buildPrevisMotionReferenceArtifactInput(session({ selected_previs_stage_id: "a-different-stage" }), imported)).toThrow();
    expect(() => buildPrevisMotionReferenceArtifactInput(session({ selected_previs_stage_id: imported.stage_id, source: { ...source, checksum: "f".repeat(64) } }), imported)).toThrow();
  });

  it("明示採用したagent動画だけを実PNGへdecodeしてfirst_frame Asset pinでVideoへ渡す", async () => {
    const imported = stage({ stage: "previs", status: "succeeded", origin: "agent_import", output: source, quote: null, request_snapshot: { direction_prompt: "人物を横から追う", previs_settings: initialPrevisDraft().previs_settings, agent_work_order: { agent: "codex", source_revision: 1, candidate_revision: 1, parent_stage_id: null, work_order_digest: "9".repeat(64) } }, result_metadata: { duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [], action_timing: [], agent_provenance: { agent: "codex", agent_label: "Codex", delivery: "user_uploaded", connection_state: "not_connected", source_revision: 1, candidate_revision: 1, parent_stage_id: null, work_order_digest: "9".repeat(64) } } });
    const { api } = client(session({ selected_previs_stage_id: imported.stage_id, stages: [imported] }));
    const uploadAsset = vi.fn(async (file: File) => ({ assetId: "ast_first_frame", label: file.name, mediaType: "picture" as const, mimeType: "image/png", state: "ready" as const, checksum: "f".repeat(64), contentUrl: "/api/v1/assets/ast_first_frame/content" }));
    const artifact = { id: "pdr_agent_i2va", media: "video" as const, label: "テスト制作 · I2VA", prompt: "アニメの画風", status: "edited", revisionId: "prv_agent_i2va", revisionChecksum: "1".repeat(64), revision: 1, references: [], settings: {}, outputIds: [], outputCount: 0, createdAt: "2026-10-12T00:00:00Z", updatedAt: "2026-10-12T00:00:00Z" };
    const create = vi.fn(async (_input: CreationArtifactCreateInput) => artifact);
    const onCreationArtifactCreated = vi.fn();
    const loadAssetMedia = vi.fn(async () => new Blob(["video"], { type: "video/mp4" }));
    render(<PrevisVideoWorkspace apiClient={api} videoApiClient={{ uploadAsset }} creationArtifactsApiClient={{ create }} loadAssetMedia={loadAssetMedia} onCreationArtifactCreated={onCreationArtifactCreated} />);
    expect(screen.getByText(/先頭フレームのみのfallback.*動きの拘束を失います/)).toBeInTheDocument();
    const originalCreateElement = document.createElement.bind(document);
    vi.spyOn(document, "createElement").mockImplementation(((tagName: string, options?: ElementCreationOptions) => {
      const element = originalCreateElement(tagName, options);
      if (tagName === "video") {
        Object.defineProperties(element, { readyState: { configurable: true, value: 2 }, videoWidth: { configurable: true, value: 640 }, videoHeight: { configurable: true, value: 360 }, currentTime: { configurable: true, writable: true, value: 0 }, seeking: { configurable: true, value: false } });
        Object.defineProperty(element, "pause", { configurable: true, value: vi.fn() });
        Object.defineProperty(element, "load", { configurable: true, value: vi.fn(() => queueMicrotask(() => element.dispatchEvent(new Event("loadeddata")))) });
      }
      if (tagName === "canvas") {
        Object.defineProperty(element, "getContext", { configurable: true, value: vi.fn(() => ({ drawImage: vi.fn() })) });
        Object.defineProperty(element, "toBlob", { configurable: true, value: vi.fn((callback: BlobCallback) => callback(new Blob(["png"], { type: "image/png" }))) });
      }
      return element;
    }) as typeof document.createElement);
    const oldCreateObjectURL = URL.createObjectURL; const oldRevokeObjectURL = URL.revokeObjectURL;
    Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:previs") });
    Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
    try {
      await userEvent.click(await screen.findByRole("button", { name: "先頭フレームのみのfallback" }));
      await waitFor(() => expect(create).toHaveBeenCalledOnce());
      const input = create.mock.calls[0][0];
      const references = input.references ?? []; const settings = input.settings ?? {};
      expect(references).toEqual([{ source_type: "asset", reference_id: "ast_first_frame", checksum: "f".repeat(64), role: "first_frame" }]);
      expect(references.some((item: { source_type: string }) => item.source_type === "output_version")).toBe(false);
      expect(references.some(item => item.reference_id === source.asset_id)).toBe(false);
      expect(settings.previs_i2va_handoff).toMatchObject({ source_video_checksum: source.checksum, source_stage_id: imported.stage_id, capture_method: "browser_decoded_first_frame", motion_constraint: "first_frame_only_no_motion_retention" });
      expect(uploadAsset.mock.calls[0][0]).toBeInstanceOf(File); expect(uploadAsset.mock.calls[0][0].type).toBe("image/png");
      expect(onCreationArtifactCreated).toHaveBeenCalledWith(artifact);
      expect(api.preparePrevis).not.toHaveBeenCalled(); expect(api.prepareFinal).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
    } finally {
      Object.defineProperty(URL, "createObjectURL", { configurable: true, value: oldCreateObjectURL });
      Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: oldRevokeObjectURL });
    }
  });

  it("Depth待機後に確認を開き、完成時点では有料生成を始めない", async () => {
    const { api, setSaved } = client();
    const waiting = stage({ status: "waiting_depth", depth_stage_id: "depth_wait", quote: null, needs_egress_approval: true });
    api.prepareFinal = vi.fn(async () => { setSaved(session({ stages: [waiting], revision: 2 })); return waiting; });
    render(<PrevisVideoWorkspace apiClient={api} />);
    const start = screen.getByRole("button", { name: "このプレビズで本生成" }); await waitFor(() => expect(start).toBeEnabled());
    vi.useFakeTimers(); await act(async () => { fireEvent.click(start); });
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    setSaved(session({ revision: 3, stages: [stage({ needs_egress_approval: true, quote: null }), stage({ stage_id: "depth_wait", stage: "depth", status: "succeeded", output: depthPin, request_snapshot: { source, depth_settings: {} } })] }));
    await act(async () => { await vi.advanceTimersByTimeAsync(2100); });
    expect(screen.getByRole("dialog")).toBeInTheDocument(); expect(api.approveEgress).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("連続クリックを一つの候補作成にまとめる", async () => {
    const { api } = client(); let resolve: (value: PrevisStage) => void = () => undefined;
    api.prepareFinal = vi.fn(() => new Promise<PrevisStage>(done => { resolve = done; }));
    render(<PrevisVideoWorkspace apiClient={api} />);
    const start = screen.getByRole("button", { name: "このプレビズで本生成" }); await waitFor(() => expect(start).toBeEnabled());
    await act(async () => { fireEvent.click(start); fireEvent.click(start); });
    expect(api.prepareFinal).toHaveBeenCalledOnce(); await act(async () => resolve(stage())); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("仕上げ指示の変更で元動画とDepth設定を変更しない", async () => {
    const oldDepth = stage({ stage_id: "depth_old", stage: "depth", status: "succeeded", output: depthPin, request_snapshot: { source, depth_settings: { input_size: 518 } } });
    const { api } = client(session({ stages: [oldDepth], depth_settings: { input_size: 518 } })); render(<PrevisVideoWorkspace apiClient={api} />);
    const input = screen.getByLabelText("本生成の仕上げ指示"); await waitFor(() => expect(input).toHaveValue("アニメの画風"));
    fireEvent.change(input, { target: { value: "水彩画の画風" } });
    await userEvent.click(screen.getByRole("button", { name: "このプレビズで本生成" }));
    await waitFor(() => expect(api.prepareFinal).toHaveBeenCalledOnce());
    expect(api.updateSession).toHaveBeenCalledWith("pvs_session", expect.objectContaining({ source, character, depth_settings: { input_size: 518 }, finish_prompt: "水彩画の画風" }));
    expect(api.prepareDepth).not.toHaveBeenCalled(); expect(api.preparePrevis).not.toHaveBeenCalled();
  });

  it("受付未確認を通常の失敗・再生成として扱わない", async () => {
    const uncertain = stage({ status: "failed", provider_generation_state: "submit_uncertain", can_resume_result: false });
    expect(isUncertainPrevisSubmission(uncertain)).toBe(true);
    const { api } = client(session({ stages: [uncertain] })); render(<PrevisVideoWorkspace apiClient={api} />);
    await screen.findByText("外部で生成中・課金済みの可能性があります。新規生成は自動再送しません。");
    expect(screen.getByRole("button", { name: "プレビズを生成" })).toBeDisabled(); expect(screen.getByRole("button", { name: "このプレビズで本生成" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: "結果取得から再開" })).not.toBeInTheDocument(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("再読込した取得失敗は同じ外部結果の回収から再開する", async () => {
    const { api } = client(session({ stages: [stage({ status: "failed", provider_generation_id: "external_1", provider_generation_state: "result_failed", can_resume_result: true })] }));
    render(<PrevisVideoWorkspace apiClient={api} />); const buttons = await screen.findAllByRole("button", { name: "結果取得から再開" }); await userEvent.click(buttons[0]);
    await waitFor(() => expect(api.resumeResult).toHaveBeenCalledOnce()); expect(api.prepareFinal).not.toHaveBeenCalled(); expect(api.approveStage).not.toHaveBeenCalled();
  });

  it("取消後も外部停止未確認と課金の可能性を表示する", async () => {
    const { api } = client(session({ stages: [stage({ status: "queued", run_id: "run_final" })] })); render(<PrevisVideoWorkspace apiClient={api} />);
    await userEvent.click((await screen.findAllByRole("button", { name: "取消" }))[0]);
    await screen.findByText(/Studio側は取消済みです。外部の停止は未確認です。 料金が発生する可能性があります。/);
    expect(api.cancelStage).toHaveBeenCalledOnce();
  });

  it("unmount後の復元応答でsession選択callbackを呼ばない", async () => {
    const { api } = client(); const onSessionChange = vi.fn();
    let resolve: (value: PrevisSession) => void = () => undefined;
    api.getSession = vi.fn(() => new Promise<PrevisSession>(done => { resolve = done; }));
    const view = render(<PrevisVideoWorkspace apiClient={api} onSessionChange={onSessionChange} />);
    await waitFor(() => expect(api.getSession).toHaveBeenCalled());
    const signal = vi.mocked(api.getSession).mock.calls[0][1];
    view.unmount(); expect(signal?.aborted).toBe(true);
    await act(async () => resolve(session()));
    expect(onSessionChange).not.toHaveBeenCalled();
  });

  it("遅い別sessionの応答を現在の選択へ適用しない", async () => {
    const first = client(); const second = client(session({ session_id: "pvs_other", title: "別の制作", source: null, character: null }));
    let resolve: (value: PrevisSession) => void = () => undefined;
    first.api.getSession = vi.fn(() => new Promise<PrevisSession>(done => { resolve = done; }));
    const view = render(<PrevisVideoWorkspace apiClient={first.api} />); await waitFor(() => expect(first.api.getSession).toHaveBeenCalled());
    view.rerender(<PrevisVideoWorkspace apiClient={second.api} />); await waitFor(() => expect(second.api.getSession).toHaveBeenCalled());
    await act(async () => resolve(session()));
    await waitFor(() => expect(screen.getByRole("button", { name: "このプレビズで本生成" })).toBeDisabled());
    expect(document.querySelector('video[src="/api/v1/assets/ast_source/content"]')).toBeNull();
  });

  it("現在採用中のagent MP4だけをtyped H3 Production handoffへ渡す", async () => {
    const provenance = { agent: "codex" as const, agent_label: "Codex", delivery: "user_uploaded" as const, connection_state: "not_connected" as const, source_revision: 5, candidate_revision: 2, parent_stage_id: "pvs_parent_0001", work_order_digest: "9".repeat(64) };
    const handoffSource = { ...source, source_id: "ast_previs_sample_0001", asset_id: "ast_previs_sample_0001" };
    const candidate = stage({
      stage_id: "pvs_agent_candidate_r2", stage: "previs", origin: "agent_import", status: "succeeded", output: handoffSource,
      request_snapshot: { direction_prompt: "人物が左から入り右を指す。" },
      result_metadata: { agent_provenance: provenance, duration_ms: 5000, duration_basis: "browser_media_metadata", fps: 24, fps_basis: "agent_declared", camera_timing: [{ start_ms: 0, end_ms: 2500, description: "enter" }], action_timing: [{ start_ms: 2500, end_ms: 5000, description: "point right" }] },
    });
    const initial = session({ revision: 5, source: handoffSource, selected_previs_stage_id: candidate.stage_id, stages: [candidate] });
    const { api } = client(initial);
    const onHandoff = vi.fn();
    render(<PrevisVideoWorkspace apiClient={api} onH3ProductionHandoff={onHandoff} />);
    await userEvent.click(await screen.findByRole("button", { name: "H3 Productionへvideo Referenceを準備" }));
    expect(onHandoff).toHaveBeenCalledOnce();
    expect(onHandoff).toHaveBeenCalledWith(expect.objectContaining({
      source_revision: 5, candidate_revision: 2, source_stage_id: candidate.stage_id,
      asset_id: handoffSource.asset_id, asset_checksum: handoffSource.checksum, duration_ms: 5000, fps: 24,
      camera_timing: [{ start_ms: 0, end_ms: 2500, description: "enter" }],
      action_timing: [{ start_ms: 2500, end_ms: 5000, description: "point right" }],
    }));
    expect(api.preparePrevis).not.toHaveBeenCalled(); expect(api.prepareFinal).not.toHaveBeenCalled();
    expect(api.approveStage).not.toHaveBeenCalled(); expect(api.resumeResult).not.toHaveBeenCalled();
  });
});

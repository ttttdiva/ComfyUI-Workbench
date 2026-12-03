import { act, cleanup, configure, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { createBrowserAuthSession } from "../api/auth";
import { ProductionApp } from "./productionRuntime";

const checksum = "a".repeat(64);
const profile = { video_profile_id: "vpf_h3", label: "Native H3", enabled: true, verification: "verified", native_h3: true, h3_denoise_fixed: 1, mode: "I2VA", workflow_selector_id: "wsl_h3", workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", generation_model_ids: ["gmd_h3"], generation_model_options: [{ id: "gmd_h3", label: "H3 Model" }], adapter_ids: ["wad_native"], h3_lora_options: [{ id: "wad_age_slider", label: "Age Slider" }], supported_binding_roles: ["first_frame"], defaults: { width: 768, height: 768, duration_ms: 1625, fps: 24, denoise: 1 } };
const source = { asset_id: "ast_source", label: "Source picture", media_type: "picture", mime_type: "image/png", state: "ready", checksum, content_url: "/api/v1/assets/ast_source/content" };
type Row = Record<string, unknown>;
function fixture() {
  const requests: Array<{ path: string; method: string; body?: Row }> = [];
  const artifacts: Row[] = [];
  const plans: Row[] = [];
  const jobs: Row[] = [];
  const session = { session_id: "ses_video", family_id: "fam_video", principal_id: "prn_video", scope: { workspace_id: "wsp_video", project_id: "prj_video_qa_test" } };
  const server = { requests, artifacts, plans, jobs, planWait: undefined as Promise<void> | undefined, saveWait: undefined as Promise<void> | undefined, saveStatus: 200, assistantPlans: false, planReadWait: undefined as Promise<void> | undefined, previewWait: undefined as Promise<void> | undefined };
  const fetchMock = vi.fn<typeof fetch>(async (input, init) => {
    const path = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, "https://studio.test").pathname;
    const method = init?.method ?? "GET";
    const body = init?.body ? JSON.parse(String(init.body)) as Row : undefined;
    requests.push({ path, method, body });
    if (path === "/api/v1/auth/session") return Response.json({ access_token: "synthetic-access", refresh_token: "synthetic-refresh", session });
    if (path === "/api/v1/session") return Response.json(session);
    if (path === "/api/v1/projects") return Response.json([{ project_id: "prj_video_qa_test", workspace_id: "wsp_video", label: "Video QA", created_at: "2026-10-05T00:00:00Z" }]);
    if (path === "/api/v1/health") return Response.json({ status: "ok" });
    if (path === "/api/v1/assets") return Response.json({ items: [source], has_more: false });
    if (path.startsWith("/api/v1/assets/")) return new Response(new Blob(["synthetic media"], { type: "image/png" }));
    if (path === "/api/v1/video/capabilities") return Response.json({ capabilities: [], input_roles: [{ role: "first_frame", label: "First frame", media_type: "image", enabled: true, verification: "verified" }] });
    if (path === "/api/v1/video/profiles") return Response.json({ items: [profile] });
    if (path === "/api/v1/video/jobs") return Response.json({ items: jobs });
    if (path === "/api/v1/video/history") return Response.json({ items: [...plans, ...jobs] });
    if (path === "/api/v1/assistant/artifacts" && method === "GET") return Response.json({ items: artifacts });
    if (path === "/api/v1/assistant/artifacts" && method === "POST") {
      const artifact = { ...body, artifact_id: `pdr_video_000${artifacts.length}`, current_revision_id: `prv_video_${artifacts.length}_1`, current_revision_checksum: checksum, revision: 1, label: "UI Video", status: "draft", references: body?.references ?? [], settings: body?.settings ?? {}, output_ids: [], output_count: 0, created_at: "2026-10-05T00:00:00Z", updated_at: "2026-10-05T00:00:00Z" };
      artifacts.push(artifact); return Response.json(artifact, { status: 201 });
    }
    if (path.match(/\/assistant\/artifacts\/[^/]+\/save$/)) {
      await server.saveWait;
      if (server.saveStatus !== 200) return Response.json({ error: { message: "CAS conflict" } }, { status: server.saveStatus });
      const artifact = artifacts.find(item => path.includes(String(item.artifact_id)))!;
      Object.assign(artifact, body, { revision: Number(artifact.revision) + 1, current_revision_id: `prv_video_saved_${Number(artifact.revision) + 1}`, current_revision_checksum: "b".repeat(64) });
      return Response.json(artifact);
    }
    // Production owns this callback too; no test-only App callbacks are omitted.
    if (path.match(/\/assistant\/artifacts\/[^/]+$/)) {
      const artifact = artifacts.find(item => path.endsWith(String(item.artifact_id)));
      if (!artifact) {
        const plan = server.assistantPlans ? plans.find(item => path.endsWith(String(item.video_plan_id))) : undefined;
        if (plan) return Response.json({ artifact_id: plan.video_plan_id, media: "video", label: "Saved Video Plan", current_revision_id: plan.video_plan_id, current_revision_checksum: plan.plan_checksum, references: [], settings: {}, current_revision: { revision_id: plan.video_plan_id, revision: 1, checksum: plan.plan_checksum, media: "video", canonical_prompt: { media: "video", scene: plan.prompt } } });
        return Response.json({ error: "Unbound legacy plan" }, { status: 404 });
      }
      return Response.json({ ...artifact, current_revision: { revision_id: artifact.current_revision_id, revision: artifact.revision, checksum: artifact.current_revision_checksum, media: "video", references: artifact.references, settings: artifact.settings, canonical_prompt: { media: "video", scene: artifact.prompt } } });
    }
    if (path === "/api/v1/video/plans/manual") {
      await server.planWait;
      const plan = { ...body, video_plan_id: `vpl_ui_test_000${plans.length}`, plan_checksum: "c".repeat(64), created_at: "2026-10-05T00:00:00Z" };
      plans.push(plan); return Response.json(plan, { status: 201 });
    }
    if (path.match(/\/video\/plans\/[^/]+\/preview$/)) { await server.previewWait; return Response.json({ video_preview_id: "vpv_ui", video_plan_id: plans.at(-1)?.video_plan_id, validation_state: "valid", checks: [{ label: "Workflow", ok: true }], preview_checksum: "d".repeat(64) }); }
    if (path === "/api/v1/video/previews/vpv_ui/apply") return Response.json({ video_application_id: "vapp_ui", video_plan_id: plans.at(-1)?.video_plan_id, status: "awaiting_confirmation", proposal_checksum: "e".repeat(64) });
    if (path === "/api/v1/video/applications/vapp_ui/run") {
      const job = { video_job_id: "vjob_ui", video_plan_id: plans.at(-1)?.video_plan_id, status: "queued", progress: 0, label: "H3 UI run" };
      jobs.push(job); return Response.json(job, { status: 201 });
    }
    if (path.startsWith("/api/v1/video/plans/")) { await server.planReadWait; return Response.json(plans.find(item => path.endsWith(String(item.video_plan_id))) ?? {}, { status: 200 }); }
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetchMock);
  return Object.assign(server, { fetchMock, async mount() { const auth = createBrowserAuthSession({ fetchImpl: fetchMock });
  await auth.issue({ bootstrapToken: "synthetic-only" }); return render(<ProductionApp auth={auth} />); } });
}

beforeEach(() => { configure({ asyncUtilTimeout: 20_000 }); localStorage.clear(); sessionStorage.clear(); window.history.replaceState(null, "", "/?studio=create&surface=video-generate"); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); window.history.replaceState(null, "", "/"); });

const DOCS = { name: "Creation / Save / Rename" } as const;
async function openCreationDocumentTools() {
  const open = screen.queryByRole("dialog", DOCS); if (open) return;
  fireEvent.click(await screen.findByRole("button", DOCS));
  await screen.findByRole("dialog", DOCS);
}
const docs = () => within(screen.getByRole("dialog", DOCS));
async function closeCreationDocumentTools() {
  const open = screen.queryByRole("dialog", DOCS);
  if (open) fireEvent.click(within(open).getByRole("button", { name: "Close" }));
  await waitFor(() => expect(screen.queryByRole("dialog", DOCS)).not.toBeInTheDocument());
}
async function pick(label: string, option: string) {
  const user = userEvent.setup();
  await user.click(screen.getByRole("combobox", { name: label }));
  await user.click(await screen.findByRole("option", { name: option }));
  await waitFor(() => expect(screen.queryByRole("listbox")).not.toBeInTheDocument());
  expect(screen.getByRole("combobox", { name: label })).toHaveTextContent(option);
}
const generateButton = () => screen.getByRole("button", { name: "Generate" });

async function editNewVideo(createDraft = true) {
  await openCreationDocumentTools();
  if (createDraft) {
    await waitFor(() => expect(docs().getByRole("button", { name: "New video" })).toBeEnabled());
    fireEvent.click(docs().getByRole("button", { name: "New video" }));
    await waitFor(() => expect(within(screen.getByRole("region", { name: "Current Creation" })).getByRole("heading", { name: "UI Video" })).toBeInTheDocument());
  } else {
    await waitFor(() => expect(screen.getByRole("region", { name: "Current Creation" })).toBeInTheDocument());
  }
  await closeCreationDocumentTools();
  fireEvent.click(await screen.findByRole("tab", { name: "Model" }));
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toHaveValue("vpf_h3"));
  fireEvent.change(screen.getByLabelText("Final video prompt"), { target: { value: "Keep the person and move gently" } });
  await pick("H3 LoRA", "Age Slider");
  fireEvent.click(screen.getByRole("tab", { name: "Inputs" }));
  fireEvent.change(screen.getByLabelText("first frame asset"), { target: { value: "ast_source" } });
  fireEvent.click(screen.getByRole("tab", { name: "Settings" }));
  fireEvent.change(screen.getByLabelText("Video seed"), { target: { value: "7301020" } });
  if ((screen.getByRole("checkbox", { name: "Audio" }) as HTMLInputElement).checked) fireEvent.click(screen.getByRole("checkbox", { name: "Audio" }));
  await waitFor(() => expect(generateButton()).toBeEnabled());
  return generateButton;
}


it("独立監査: Historyの初回読込中は手編集を受け付けず保存値を一貫して復元する", async () => {
  const server = fixture(); let release!: () => void;
  const legacy = { video_plan_id: "vpl_legacy_fixture", mode: "manual", prompt: "Legacy quiet scene", plan_checksum: "f".repeat(64), workflow_selection: { workflow_selector_id: "wsl_h3", workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", generation_model_id: "gmd_h3", adapter_id: "wad_native", verified: true, named_parameters: [{ name: "seed", value: 7301013 }, { name: "denoise", value: 1 }] }, asset_bindings: [{ source_type: "asset", source_id: "ast_source", source_checksum: checksum, role: "first_frame", label: "<Picture 1>", media_type: "image" }], media_settings: { width: 768, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: { enabled: true, codec: "aac" } } };
  server.plans.push(legacy);
  server.jobs.push({ video_job_id: "vjob_legacy", video_plan_id: "vpl_legacy_fixture", label: "Legacy H3", status: "succeeded", progress: 100, output: { asset_id: "ast_legacy", output_version_id: "outv_legacy", asset_route: "/api/v1/assets/ast_legacy/content", checksum, width: 768, height: 768 } });
  await server.mount();
  const output = await screen.findByRole("button", { name: "Preview output 1" });
  server.planReadWait = new Promise<void>(resolve => { release = resolve; });
  fireEvent.contextMenu(output);
  fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
  await waitFor(() => expect(server.requests.some(item => item.method === "GET" && item.path === "/api/v1/video/plans/vpl_legacy_fixture")).toBe(true));
  expect(screen.getByLabelText("Final video prompt")).toBeDisabled();
  const before = (screen.getByLabelText("Final video prompt") as HTMLTextAreaElement).value;
  await userEvent.type(screen.getByLabelText("Final video prompt"), "Must not be typed while loading");
  expect(screen.getByLabelText("Final video prompt")).toHaveValue(before);
  await act(async () => { release(); });
  await waitFor(() => expect(screen.getByLabelText("Final video prompt")).toHaveValue("Legacy quiet scene"));
  await waitFor(() => expect(screen.getByLabelText("Final video prompt")).toBeEnabled());
}, 60000);

it("独立監査: preview待ち中の別draft選択は古いapplyとrunを止める", async () => {
  const server = fixture(); let release!: () => void;
  server.previewWait = new Promise<void>(resolve => { release = resolve; });
  await server.mount(); fireEvent.click((await editNewVideo())());
  await waitFor(() => expect(server.requests.some(item => item.path.endsWith("/preview") && item.method === "POST")).toBe(true));
  await openCreationDocumentTools();
  await waitFor(() => expect(docs().getByRole("button", { name: "New video" })).toBeEnabled());
  fireEvent.click(docs().getByRole("button", { name: "New video" }));
  await closeCreationDocumentTools();
  await waitFor(() => expect(server.artifacts).toHaveLength(2));
  await act(async () => { release(); });
  expect(server.requests.filter(item => item.path.endsWith("/apply") || item.path.endsWith("/run"))).toHaveLength(0);
}, 60000);

it("独立監査: 旧Historyの再生成は実vpl Assistant hydrationで自己中断しない", async () => {
  const server = fixture(); let release!: () => void;
  server.assistantPlans = true;
  server.previewWait = new Promise<void>(resolve => { release = resolve; });
  const legacy = { video_plan_id: "vpl_legacy_fixture", mode: "manual", prompt: "Legacy quiet scene", plan_checksum: "f".repeat(64), workflow_selection: { workflow_selector_id: "wsl_h3", workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", generation_model_id: "gmd_h3", adapter_id: "wad_native", verified: true, named_parameters: [{ name: "seed", value: 7301013 }, { name: "denoise", value: 1 }] }, asset_bindings: [{ source_type: "asset", source_id: "ast_source", source_checksum: checksum, role: "first_frame", label: "<Picture 1>", media_type: "image" }], media_settings: { width: 768, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: { enabled: true, codec: "aac" } } };
  server.plans.push(legacy);
  server.jobs.push({ video_job_id: "vjob_legacy", video_plan_id: "vpl_legacy_fixture", label: "Legacy H3", status: "succeeded", progress: 100, output: { asset_id: "ast_legacy", output_version_id: "outv_legacy", asset_route: "/api/v1/assets/ast_legacy/content", checksum, width: 768, height: 768 } });

  await server.mount();
  fireEvent.contextMenu(await screen.findByRole("button", { name: "Preview output 1" }));
  fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
  await waitFor(() => expect(screen.getByLabelText("Final video prompt")).toHaveValue("Legacy quiet scene"));
  const generate = generateButton;
  await waitFor(() => expect(generate()).toBeEnabled());
  fireEvent.click(generate());
  await waitFor(() => expect(server.requests.some(item => item.path.endsWith("/preview") && item.method === "POST")).toBe(true));
  await act(async () => undefined);
  await act(async () => { release(); });
  expect(server.requests.filter(item => item.path.endsWith("/run") && item.method === "POST"), server.requests.map(item => `${item.method} ${item.path}`).join("\n")).toHaveLength(1);
}, 60000);

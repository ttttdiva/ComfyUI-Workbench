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
  const server = { requests, artifacts, plans, jobs, planWait: undefined as Promise<void> | undefined, saveWait: undefined as Promise<void> | undefined, saveStatus: 200 };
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
    if (path.startsWith("/api/v1/video/jobs/")) return Response.json(jobs.find(item => path.endsWith(String(item.video_job_id))) ?? {}, { status: 200 });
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
        const plan = plans.find(item => path.endsWith(String(item.video_plan_id)));
        if (plan) return Response.json({ artifact_id: plan.video_plan_id, media: "video", current_revision_id: plan.video_plan_id, current_revision_checksum: plan.plan_checksum, current_revision: { revision_id: plan.video_plan_id, revision: 1, checksum: plan.plan_checksum, media: "video", canonical_prompt: { media: "video", scene: plan.prompt }, settings: plan.media_settings, references: [] } });
        return Response.json({ error: "Missing artifact" }, { status: 404 });
      }
      return Response.json({ ...artifact, current_revision: { revision_id: artifact.current_revision_id, revision: artifact.revision, checksum: artifact.current_revision_checksum, media: "video", references: artifact.references, settings: artifact.settings, canonical_prompt: { media: "video", scene: artifact.prompt } } });
    }
    if (path === "/api/v1/video/plans/manual") {
      await server.planWait;
      const plan = { ...body, video_plan_id: `vpl_ui_test_000${plans.length}`, plan_checksum: "c".repeat(64), created_at: "2026-10-05T00:00:00Z" };
      plans.push(plan); return Response.json(plan, { status: 201 });
    }
    if (path.match(/\/video\/plans\/[^/]+\/preview$/)) return Response.json({ video_preview_id: "vpv_ui", video_plan_id: plans.at(-1)?.video_plan_id, validation_state: "valid", checks: [{ label: "Workflow", ok: true }], preview_checksum: "d".repeat(64) });
    if (path === "/api/v1/video/previews/vpv_ui/apply") return Response.json({ video_application_id: "vapp_ui", video_plan_id: plans.at(-1)?.video_plan_id, status: "awaiting_confirmation", proposal_checksum: "e".repeat(64) });
    if (path === "/api/v1/video/applications/vapp_ui/run") {
      const job = { video_job_id: "vjob_ui", video_plan_id: plans.at(-1)?.video_plan_id, status: "queued", progress: 0, label: "H3 UI run" };
      jobs.push(job); return Response.json(job, { status: 201 });
    }
    if (path.startsWith("/api/v1/video/plans/")) return Response.json(plans.find(item => path.endsWith(String(item.video_plan_id))) ?? {}, { status: 200 });
    return Response.json([]);
  });
  vi.stubGlobal("fetch", fetchMock);
  return Object.assign(server, { fetchMock, async mount() { const auth = createBrowserAuthSession({ fetchImpl: fetchMock });
  await auth.issue({ bootstrapToken: "synthetic-only" }); return render(<ProductionApp auth={auth} />); } });
}

beforeEach(() => { configure({ asyncUtilTimeout: 20_000 }); localStorage.clear(); sessionStorage.clear(); window.history.replaceState(null, "", "/?studio=create&surface=video-generate"); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); window.history.replaceState(null, "", "/"); });

async function selectSettingsTab() {
  await screen.findByRole("tab", { name: /^(設定|Settings)$/ });
  await waitFor(() => expect(screen.getByRole("tab", { name: /^(設定|Settings)$/ })).toBeEnabled());
  fireEvent.click(screen.getByRole("tab", { name: /^(設定|Settings)$/ }));
}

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
  await waitFor(() => expect(screen.getByLabelText("Video profile")).toBeEnabled());
  fireEvent.change(screen.getByLabelText("Final video prompt"), { target: { value: "Keep the person and move gently" } });
  await pick("H3 LoRA", "Age Slider");
  fireEvent.click(screen.getByRole("tab", { name: "Inputs" }));
  fireEvent.change(screen.getByLabelText("first frame asset"), { target: { value: "ast_source" } });
  await selectSettingsTab();
  fireEvent.change(screen.getByLabelText("Video seed"), { target: { value: "7301020" } });
  if ((screen.getByRole("checkbox", { name: "Audio" }) as HTMLInputElement).checked) fireEvent.click(screen.getByRole("checkbox", { name: "Audio" }));
  await waitFor(() => expect(generateButton()).toBeEnabled());
  return generateButton;
}

it("ProductionAppの通常New videoはCAS保存→plan→preview→apply→Runを一度で完了する", async () => {
  const server = fixture(); const firstMount = await server.mount();
  const generate = await editNewVideo();
  fireEvent.click(generate());
  fireEvent.click(generate());
  await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/run") && request.method === "POST")).toHaveLength(1));
  const save = server.requests.find(request => request.path.endsWith("/save"))!;
  expect(save.body?.settings).toEqual(expect.objectContaining({ seed: 7301020, audio: false, h3_lora: { adapter_id: "wad_age_slider", strength: 1 } }));
  expect(save.body?.references).toEqual([expect.objectContaining({ reference_id: "ast_source", role: "first_frame" })]);
  expect(server.plans).toHaveLength(1);
  expect(server.plans[0].creation_artifact_pin).toEqual({ artifact_id: server.artifacts[0].artifact_id, revision_id: server.artifacts[0].current_revision_id, revision_checksum: server.artifacts[0].current_revision_checksum });
  expect(server.requests.findIndex(request => request.path.endsWith("/save"))).toBeLessThan(server.requests.findIndex(request => request.path.endsWith("/plans/manual")));
  await openCreationDocumentTools();
  fireEvent.click(within(docs().getByRole("region", { name: "Creation documents" })).getByRole("button", { name: /UI Video.*Video draft/ }));
  await closeCreationDocumentTools();
  await selectSettingsTab();
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301020));
  expect(screen.getByRole("checkbox", { name: "Audio" })).not.toBeChecked();
  firstMount.unmount();
  await server.mount();
  await selectSettingsTab();
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301020));
  expect(screen.getByRole("checkbox", { name: "Audio" })).not.toBeChecked();
  fireEvent.click(screen.getByRole("tab", { name: "Model" }));
  expect(screen.getByRole("combobox", { name: "H3 LoRA" })).toHaveTextContent("Age Slider");
  fireEvent.click(screen.getByRole("tab", { name: "Inputs" }));
  expect(screen.getByLabelText("first frame asset")).toHaveValue("ast_source");
}, 60000);


it("Production Historyの旧unbound出力にも設定読込を表示しimmutable planを復元する", async () => {
  const server = fixture();
  const legacy = { video_plan_id: "vpl_legacy_fixture", mode: "manual", prompt: "Legacy quiet scene", plan_checksum: "f".repeat(64), workflow_selection: { workflow_selector_id: "wsl_h3", workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", generation_model_id: "gmd_h3", adapter_id: "wad_native", verified: true, h3_lora: { adapter_id: "wad_age_slider", strength: 1 }, named_parameters: [{ name: "seed", value: 7301013 }, { name: "denoise", value: 0.35 }] }, asset_bindings: [{ source_type: "asset", source_id: "ast_source", source_checksum: checksum, role: "first_frame", label: "<Picture 1>", media_type: "image" }], media_settings: { width: 768, height: 768, duration_ms: 1625, fps: 24, codec: "h264", audio: { enabled: true, codec: "aac" } } };
  server.plans.push(legacy);
  server.jobs.push({ video_job_id: "vjob_legacy", video_plan_id: "vpl_legacy_fixture", label: "Legacy H3", status: "succeeded", progress: 100, output: { asset_id: "ast_legacy", output_version_id: "outv_legacy", asset_route: "/api/v1/assets/ast_legacy/content", checksum, width: 768, height: 768 } });
  const firstMount = await server.mount();
  const output =  await screen.findByRole("button", { name: "Preview output 1" });
  const beforePrompt = (screen.getByLabelText("Final video prompt") as HTMLTextAreaElement).value;
  fireEvent.click(output);
  expect(screen.getByLabelText("Final video prompt")).toHaveValue(beforePrompt);
  fireEvent.contextMenu(output);
  fireEvent.click(screen.getByRole("menuitem", { name: "設定を読み込む" }));
  await openCreationDocumentTools();
  expect(docs().getByRole("region", { name: "Current Creation" })).toBeInTheDocument();
  await closeCreationDocumentTools();
  await selectSettingsTab();
   await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
  expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
  expect(screen.getByRole("checkbox", { name: "Audio" })).toBeChecked();
  expect(screen.getByRole("button", { name: "Generate" })).toBeDisabled();
  server.artifacts.push({ artifact_id: "pdr_unrelated_document", media: "video", label: "Unrelated draft", prompt: "An unrelated scene", status: "draft", current_revision_id: "prv_unrelated_document", current_revision_checksum: checksum, revision: 1, references: [], settings: { workflow_version_id: "wfv_h3", render_profile_id: "rpf_h3", seed: 999, denoise: 1 }, output_ids: [], output_count: 0, created_at: "", updated_at: "" });
  firstMount.unmount();
  await server.mount();
  await selectSettingsTab();
  await waitFor(() => expect(screen.getByLabelText("Video seed")).toHaveValue(7301013));
  expect(screen.getByLabelText("Video denoise")).toHaveValue(0.35);
  expect(screen.getByRole("checkbox", { name: "Audio" })).toBeChecked();

  fireEvent.click(screen.getByRole("button", { name: "新規生成をDenoise 1.0にする" }));
  fireEvent.click(screen.getByRole("button", { name: "Generate" }));
   await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/run") && request.method === "POST")).toHaveLength(1));
  expect(server.requests.some(request => request.path.endsWith("/save"))).toBe(false);
  expect(legacy.workflow_selection.named_parameters).toContainEqual({ name: "denoise", value: 0.35 });
  expect(server.plans[1]).toEqual(expect.objectContaining({ workflow_selection: expect.objectContaining({ h3_lora: { adapter_id: "wad_age_slider", strength: 1 }, named_parameters: expect.arrayContaining([{ name: "seed", value: 7301013 }, { name: "denoise", value: 1 }]) }), asset_bindings: legacy.asset_bindings }));
}, 60000);


it("CAS 409はplanを作らずbusyを解除し、再試行で一つのRunへ進む", async () => {
  const server = fixture(); server.saveStatus = 409; await server.mount();
  const generate = await editNewVideo(); fireEvent.click(generate());
  await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/save"))).toHaveLength(1));
  await waitFor(() => expect(generate()).toBeEnabled());
  expect(server.plans).toHaveLength(0);
  server.saveStatus = 200; fireEvent.click(generate());
  await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/run") && request.method === "POST")).toHaveLength(1));
}, 60000);

it("保存中にImageへ移動した場合はVideoに戻さず古いGenerateを実行しない", async () => {
  const server = fixture(); let release!: () => void;
  server.saveWait = new Promise<void>(resolve => { release = resolve; });
  await server.mount(); const generate = await editNewVideo(); fireEvent.click(generate());
  await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/save"))).toHaveLength(1));
  fireEvent.click(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ }));
  await act(async () => { release(); });
  expect(within(screen.getByRole("navigation", { name: "Global" })).getByRole("button", { name: /^(画像|Image)$/ })).toHaveAttribute("aria-current", "page");
  expect(server.plans).toHaveLength(0);
}, 60000);


it("文書未選択のProduction Video Generateも全controlsを新draftへ保存して実行する", async () => {
  const server = fixture(); await server.mount();
  fireEvent.click((await editNewVideo(false))());
  await waitFor(() => expect(server.requests.filter(request => request.path.endsWith("/run") && request.method === "POST")).toHaveLength(1));
  expect(server.artifacts).toHaveLength(1);
  expect(server.artifacts[0].settings).toEqual(expect.objectContaining({ seed: 7301020, audio: false, h3_lora: { adapter_id: "wad_age_slider", strength: 1 } }));
  expect(server.plans[0].creation_artifact_pin).toEqual({ artifact_id: server.artifacts[0].artifact_id, revision_id: server.artifacts[0].current_revision_id, revision_checksum: server.artifacts[0].current_revision_checksum });
}, 60000);

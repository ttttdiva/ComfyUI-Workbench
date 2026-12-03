import { expect, it, vi } from "vitest";
import { createHttpVideoApiClient } from "./videoClient";
import type { VideoPlanInput } from "./videoTypes";

it("sends Turbo steps as named settings and restores them from the plan", async () => {
  const bodies: Array<Record<string, any>> = [];
  const fetchImpl = vi.fn<typeof fetch>(async (_url, init) => {
    const body = JSON.parse(String(init?.body)); bodies.push(body);
    return new Response(JSON.stringify({ video_plan_id: "vpl_test", mode: "manual", workflow_selection: body.workflow_selection, media_settings: body.media_settings, asset_bindings: [] }), { status: 201 });
  });
  const client = createHttpVideoApiClient({ workspaceId: "wsp_test", projectId: "prj_test", fetchImpl });
  const input: VideoPlanInput = { source: "manual", prompt: "Test", workflow: "ws", workflowVersion: "wv", renderProfile: "rp", model: "model", nativeH3: true, h3Turbo: true, settings: { durationMs: 5167, fps: 24, codec: "h264", audio: true, seed: 42, variation: 0, strength: 1, denoise: 1, stageValues: {}, turboSteps: 8 }, bindings: [] };
  const plan = await client.createManualPlan(input);
  expect(bodies[0].workflow_selection).toMatchObject({ generation_method: "h3_turbo", relay_hires: false });
  expect(bodies[0].workflow_selection.named_parameters).toContainEqual({ name: "steps", value: 8 });
  expect(bodies[0].workflow_selection.named_parameters).not.toContainEqual(expect.objectContaining({ name: "strength" }));
  expect(plan.settings.turboSteps).toBe(8);
  await expect(client.createManualPlan({ ...input, settings: { ...input.settings, turboSteps: 5 } })).rejects.toThrow(/4, 6 or 8/);
  expect(bodies).toHaveLength(1);
  await client.createManualPlan({ ...input, h3Turbo: false });
  expect(bodies[1].workflow_selection).not.toHaveProperty("generation_method");
  expect(bodies[1].workflow_selection).not.toHaveProperty("relay_hires");
  expect(bodies[1].workflow_selection.named_parameters).not.toContainEqual(expect.objectContaining({ name: "steps" }));
});

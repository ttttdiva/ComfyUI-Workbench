import { describe, expect, it, vi } from "vitest";
import { createDrawingPlanApiClient, DrawingPlanApiError } from "./drawingPlanClient";
import { DrawingPlanContractError, normalizeDrawingPlan } from "./drawingPlanTypes";
import { createEmptyDrawingPlan } from "../drawingPlanLogic";

const jsonResponse = (status: number, body?: unknown) =>
  new Response(body === undefined ? "" : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

const savedPlanPayload = {
  sequence_id: "seq-1",
  sequence_revision: 4,
  plan_revision: 2,
  plan_sha256: "plan-sha",
  plan: {
    schema: "drawing_plan.v1",
    plan_id: "dp1",
    revision: 2,
    sha256: "plan-sha",
    mode: "manga",
    render_method: "page_direct",
    dialogue_policy: "faithful",
    source_ranges: [],
    characters: [],
    pages: [{ id: "pg1", ordinal: 1, reading_direction: "rtl", panels: [] }],
  },
};

describe("DrawingPlanApiClient availability probe", () => {
  it("treats GET 405 as registered and GET 404 as unregistered without POSTing", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(init?.method).toBe("GET");
      const url = String(input);
      if (url.endsWith("/drawing-plan/plan")) return jsonResponse(405);
      if (url.endsWith("/drawing-plan/prepare")) return jsonResponse(404, { detail: "Not Found" });
      if (url.endsWith("/drawing-plan/execute")) return jsonResponse(405);
      throw new Error(`unexpected url ${url}`);
    });
    const client = createDrawingPlanApiClient({ fetchImpl });
    const availability = await client.probeAvailability("seq-1");
    expect(availability.planning).toBe("registered");
    expect(availability.prepare).toBe("unregistered");
    expect(availability.execute).toBe("registered");
    expect(availability.jobs).toBe("registered");
  });

  it("reports auth_error when the probe is rejected with 401", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(401, { detail: "unauthorized" }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const availability = await client.probeAvailability("seq-1");
    expect(availability.planning).toBe("auth_error");
  });

  it("treats a StaticFiles plain-text 404 and a non-Not-Found 404 as unknown, not unregistered", async () => {
    const textResponse = (status: number, body: string) =>
      new Response(body, { status, headers: { "Content-Type": "text/plain" } });
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.endsWith("/drawing-plan/plan")) return textResponse(404, "Not Found");
      if (url.endsWith("/drawing-plan/prepare")) return jsonResponse(404, { detail: "Sequence not found" });
      if (url.endsWith("/drawing-plan/execute")) return textResponse(404, "Not Found");
      throw new Error(`unexpected url ${url}`);
    });
    const client = createDrawingPlanApiClient({ fetchImpl });
    const availability = await client.probeAvailability("seq-1");
    expect(availability.planning).toBe("unknown");
    expect(availability.prepare).toBe("unknown");
    expect(availability.execute).toBe("unknown");
  });

  it("uses the Allow header on 405: POST absent means unregistered, POST present means registered", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input) => {
      const url = String(input);
      if (url.endsWith("/drawing-plan/plan")) return new Response("", { status: 405, headers: { Allow: "GET, HEAD" } });
      if (url.endsWith("/drawing-plan/prepare")) return new Response("", { status: 405, headers: { Allow: "POST, GET" } });
      if (url.endsWith("/drawing-plan/execute")) return new Response("", { status: 405 });
      throw new Error(`unexpected url ${url}`);
    });
    const client = createDrawingPlanApiClient({ fetchImpl });
    const availability = await client.probeAvailability("seq-1");
    expect(availability.planning).toBe("unregistered");
    expect(availability.prepare).toBe("registered");
    expect(availability.execute).toBe("registered");
  });
});

describe("DrawingPlanApiClient saved plan", () => {
  it("returns null only for the not-saved 404 detail", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(404, { detail: "Drawing plan is not saved for this sequence" }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    await expect(client.getDrawingPlan("seq-1")).resolves.toBeNull();
  });

  it("throws not_found when the sequence itself is missing", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(404, { detail: "Sequence not found" }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const error = await client.getDrawingPlan("seq-1").catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(DrawingPlanApiError);
    expect(error).toMatchObject({ code: "not_found", status: 404 });
  });

  it("normalizes a saved plan response", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(200, savedPlanPayload));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const saved = await client.getDrawingPlan("seq-1");
    expect(saved?.sequence_revision).toBe(4);
    expect(saved?.plan_revision).toBe(2);
    expect(saved?.plan.pages[0].id).toBe("pg1");
  });

  it("sends the bearer token and PUT body for saves, and maps 409 to conflict", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async (input, init) => {
      expect(String(input)).toBe("/api/v1/sequences/seq-1/drawing-plan");
      expect(init?.method).toBe("PUT");
      expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer test-token");
      const body = JSON.parse(String(init?.body)) as { sequence_revision: number; plan: unknown };
      expect(body.sequence_revision).toBe(4);
      expect(body.plan).toBeDefined();
      return jsonResponse(409, { detail: { code: "sequence_revision_conflict", message: "stale" } });
    });
    const client = createDrawingPlanApiClient({ fetchImpl, getToken: () => "test-token" });
    const error = await client
      .saveDrawingPlan("seq-1", { sequence_revision: 4, plan: createEmptyDrawingPlan({ planId: "dp1" }) })
      .catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(DrawingPlanApiError);
    expect(error).toMatchObject({ code: "conflict", status: 409 });
  });
});

describe("strict plan normalization", () => {
  const basePlan = {
    schema: "drawing_plan.v1",
    plan_id: "dp1",
    mode: "manga",
    render_method: "page_direct",
    dialogue_policy: "faithful",
    source_ranges: [],
    characters: [],
    pages: [],
    utterance_inventory_status: "partial",
    unconfirmed_utterances: [{ utterance_id: "u1", reason: "話者が不明" }],
  };

  it("keeps structured unconfirmed utterances instead of filtering them out", () => {
    const plan = normalizeDrawingPlan(basePlan);
    expect(plan.unconfirmed_utterances).toEqual([{ utterance_id: "u1", reason: "話者が不明" }]);
  });

  it("rejects unknown enum values instead of rewriting them to defaults", () => {
    expect(() => normalizeDrawingPlan({ ...basePlan, mode: "comic" })).toThrow(DrawingPlanContractError);
    expect(() => normalizeDrawingPlan({ ...basePlan, render_method: "batch" })).toThrow(DrawingPlanContractError);
    expect(() => normalizeDrawingPlan({ ...basePlan, utterance_inventory_status: "done" })).toThrow(DrawingPlanContractError);
  });

  it("rejects a foreign schema and string-only unconfirmed entries", () => {
    expect(() => normalizeDrawingPlan({ ...basePlan, schema: "drawing_plan.v999" })).toThrow(DrawingPlanContractError);
    expect(() => normalizeDrawingPlan({ ...basePlan, unconfirmed_utterances: ["u1"] })).toThrow(DrawingPlanContractError);
  });
});

describe("DrawingPlanApiClient planning", () => {
  it("returns the candidate on 201", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () =>
      jsonResponse(201, { plan: savedPlanPayload.plan, plan_id: "dp1", sequence_id: "seq-1", sequence_revision: 4, plan_sha256: "plan-sha" }),
    );
    const client = createDrawingPlanApiClient({ fetchImpl });
    const candidate = await client.planDrawingPlan("seq-1", { source_ranges: [] });
    expect(candidate.plan.plan_id).toBe("dp1");
    expect(candidate.plan_sha256).toBe("plan-sha");
  });

  it("surfaces 202 as a pending error carrying the job id, never as a fake success", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(202, { detail: { job_id: "job-9", status: "running" } }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const error = await client.planDrawingPlan("seq-1", { source_ranges: [] }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(DrawingPlanApiError);
    expect(error).toMatchObject({ code: "drawing_plan_planning_pending", status: 202, jobId: "job-9" });
  });

  it("maps 401 to unauthorized without retrying", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(401, { detail: "unauthorized" }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const error = await client.planDrawingPlan("seq-1", { source_ranges: [] }).catch((caught: unknown) => caught);
    expect(error).toMatchObject({ code: "unauthorized", status: 401 });
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it("maps POST 405 to drawing_plan_endpoint_unregistered", async () => {
    const fetchImpl = vi.fn<typeof fetch>(async () => jsonResponse(405, { detail: "Method Not Allowed" }));
    const client = createDrawingPlanApiClient({ fetchImpl });
    const error = await client.planDrawingPlan("seq-1", { source_ranges: [] }).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(DrawingPlanApiError);
    expect(error).toMatchObject({ code: "drawing_plan_endpoint_unregistered", status: 405 });
  });
});


describe("作画計画 v2 の編集情報", () => {
  const createV2Plan = () => ({
    ...createEmptyDrawingPlan({ planId: "dp_manga" }),
    schema: "drawing_plan.v2" as const,
    pages: [{
      id: "page_one",
      ordinal: 1,
      reading_direction: "rtl" as const,
      canvas: { width: 1200, height: 1800 },
      panels: [{
        id: "panel_one",
        reading_order: 1,
        frame: { kind: "rect" as const, x: 0.5, y: 0, width: 0.5, height: 0.4 },
        visual: {
          kind: "page_crop" as const,
          output_version_id: "outv_original_page",
          crop: { x: 0.05, y: 0.1, width: 0.4, height: 0.3 },
        },
        appearances: [{
          id: "appearance_one",
          character_id: "character_one",
          position: { x: 0.25, y: 0.75 },
        }],
        dialogues: [{
          id: "dialogue_one",
          text: "こんにちは。\nまた会えましたね。",
          speaker_character_id: "character_one",
          lettering: {
            mode: "overlay" as const,
            bounds: { x: 0.6, y: 0.05, width: 0.3, height: 0.5 },
            writing_mode: "vertical-rl" as const,
            bubble_shape: "ellipse" as const,
            font_id: "manga-font",
            font_size: 32,
          },
        }],
      }],
    }],
  });

  it("読込・保存・再読込で枠・切抜き・人物位置・台詞配置と v2 を維持する", async () => {
    const rawPlan = createV2Plan();
    const payload = { ...savedPlanPayload, plan: rawPlan };
    const fetchImpl = vi.fn<typeof fetch>(async (_input, init) => {
      if (init?.method === "PUT") {
        const body = JSON.parse(String(init.body));
        expect(body.sequence_revision).toBe(4);
        expect(body.plan).toMatchObject(JSON.parse(JSON.stringify(rawPlan)));
        return jsonResponse(200, { ...payload, plan: body.plan });
      }
      return jsonResponse(200, payload);
    });
    const client = createDrawingPlanApiClient({ fetchImpl });
    const loaded = await client.getDrawingPlan("seq-1");
    expect(loaded).not.toBeNull();
    if (!loaded) throw new Error("保存済み計画が見つかりません");
    const saved = await client.saveDrawingPlan("seq-1", { sequence_revision: 4, plan: loaded.plan });
    const reloaded = await client.getDrawingPlan("seq-1");

    expect(saved.plan.schema).toBe("drawing_plan.v2");
    expect(saved.plan.pages[0]).toMatchObject(rawPlan.pages[0]);
    expect(saved.plan.pages[0].panels?.[0].frame).not.toEqual(rawPlan.pages[0].panels[0].visual.crop);
    expect(reloaded?.plan).toEqual(saved.plan);
    expect(fetchImpl).toHaveBeenCalledTimes(3);
  });

  it("任意の v2 項目を省略した計画には座標や文字設定を補わない", () => {
    const plan = normalizeDrawingPlan({
      ...createEmptyDrawingPlan({ planId: "dp_plain" }),
      schema: "drawing_plan.v2",
      pages: [{ id: "page_one", ordinal: 1, panels: [{
        id: "panel_one", reading_order: 1,
        appearances: [{ id: "appearance_one", character_id: "character_one" }],
        dialogues: [{ id: "dialogue_one", text: "本文" }],
      }] }],
    });
    const panel = plan.pages[0].panels?.[0];
    if (!panel?.appearances || !panel.dialogues) throw new Error("コマの人物・台詞が見つかりません");
    expect(plan.pages[0]).not.toHaveProperty("canvas");
    expect(panel).not.toHaveProperty("frame");
    expect(panel).not.toHaveProperty("visual");
    expect(panel.appearances[0]).not.toHaveProperty("position");
    expect(panel.dialogues[0]).not.toHaveProperty("lettering");
  });

  it("独立出力の画像参照も切抜きを強制せず維持する", () => {
    const rawPlan = createV2Plan();
    const page = rawPlan.pages[0];
    const panel = page.panels[0];
    const visual = { kind: "output", output_version_id: "outv_panel_image" };
    const plan = normalizeDrawingPlan({
      ...rawPlan, pages: [{ ...page, panels: [{ ...panel, visual }] }],
    });
    expect(plan.pages[0].panels?.[0].visual).toEqual(visual);
  });

  it.each(["canvas", "frame", "visual", "position", "lettering"])(
    "v1 への %s の混在を黙って破棄せず拒否する",
    (field) => {
      const source = createV2Plan().pages[0];
      const panel = source.panels[0];
      const legacyPanel = {
        id: panel.id, reading_order: panel.reading_order,
        appearances: [{ id: "appearance_one", character_id: "character_one",
          ...(field === "position" ? { position: panel.appearances[0].position } : {}) }],
        dialogues: [{ id: "dialogue_one", text: "本文",
          ...(field === "lettering" ? { lettering: panel.dialogues[0].lettering } : {}) }],
        ...(field === "frame" ? { frame: panel.frame } : {}),
        ...(field === "visual" ? { visual: panel.visual } : {}),
      };
      expect(() => normalizeDrawingPlan({
        ...createEmptyDrawingPlan({ planId: "dp_legacy" }),
        pages: [{ id: source.id, ordinal: 1, panels: [legacyPanel],
          ...(field === "canvas" ? { canvas: source.canvas } : {}) }],
      })).toThrow(DrawingPlanContractError);
    },
  );

  it.each([
    ["範囲外の矩形", "frame", { kind: "rect", x: 0.9, y: 0, width: 0.2, height: 1 }],
    ["ゼロ面積の矩形", "frame", { kind: "rect", x: 0, y: 0, width: 0, height: 1 }],
    ["非有限の矩形", "frame", { kind: "rect", x: Number.NaN, y: 0, width: 1, height: 1 }],
    ["未知の枠設定", "frame", { kind: "rect", x: 0, y: 0, width: 1, height: 1, rotation: 30 }],
    ["切抜き欠落", "visual", { kind: "page_crop", output_version_id: "outv_original_page" }],
    ["不正な出力参照", "visual", { kind: "output", output_version_id: "/tmp/panel.png" }],
  ])("%s を既定値への置換や切り捨てで受理しない", (_label, field, value) => {
    const rawPlan = createV2Plan();
    const page = rawPlan.pages[0];
    expect(() => normalizeDrawingPlan({
      ...rawPlan, pages: [{ ...page, panels: [{ ...page.panels[0], [String(field)]: value }] }],
    })).toThrow(DrawingPlanContractError);
  });

  it("不正な人物位置・文字設定・大きすぎるキャンバスを拒否する", () => {
    const rawPlan = createV2Plan();
    const page = rawPlan.pages[0];
    const panel = page.panels[0];
    for (const position of [{ x: true, y: 0 }, { x: 1.01, y: 0.5 }]) {
      expect(() => normalizeDrawingPlan({
        ...rawPlan, pages: [{ ...page, panels: [{ ...panel,
          appearances: [{ ...panel.appearances[0], position }],
        }] }],
      })).toThrow(DrawingPlanContractError);
    }
    for (const lettering of [{ mode: "other" }, { mode: "overlay", font_id: "../font.ttf" }]) {
      expect(() => normalizeDrawingPlan({
        ...rawPlan, pages: [{ ...page, panels: [{ ...panel,
          dialogues: [{ ...panel.dialogues[0], lettering }],
        }] }],
      })).toThrow(DrawingPlanContractError);
    }
    expect(() => normalizeDrawingPlan({
      ...rawPlan, pages: [{ ...page, canvas: { width: 16384, height: 16384 } }],
    })).toThrow(DrawingPlanContractError);
  });
});

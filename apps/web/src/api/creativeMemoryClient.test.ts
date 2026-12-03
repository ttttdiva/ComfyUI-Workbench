import { describe, expect, it, vi } from "vitest";
import { createHttpCreativeMemoryApiClient } from "./creativeMemoryClient";
import type { CreativeMemoryFacet } from "./creativeMemoryTypes";

const facet: CreativeMemoryFacet = {
  label: "Camera push-in",
  canonical: "camera_push_in",
  description: "slow forward camera move",
  synonyms: ["dolly in"],
  related: ["camera_motion"],
  category: "camera",
  concept_id: "fct_server_owned_12345678",
  goal_facet_id: "gft_server_owned_12345678",
};

describe("Creative Memory HTTP client write DTOs", () => {
  it("strips server-owned facet identity before Goal, feedback parser, and pairwise writes", async () => {
    const bodies: Array<{ path: string; body: Record<string, unknown> }> = [];
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const path = new URL(url, "http://studio.local").pathname;
      const body = init?.body ? JSON.parse(String(init.body)) as Record<string, unknown> : {};
      bodies.push({ path, body });
      let payload: unknown = {};
      if (path.includes("/goals/")) payload = { goal_id: "gol_write_12345678", title: "goal", description: "", modality: "video", status: "active", revision: 2, facets: [facet], created_at: "2026-09-18T00:00:00Z", updated_at: "2026-09-18T00:00:00Z" };
      if (path.endsWith("/assistant/parse-feedback")) payload = { claims: [], source: "fallback", confidence: 0.5 };
      if (path.endsWith("/pairwise")) payload = { pairwise_id: "pw_write_12345678" };
      return new Response(JSON.stringify(payload), { status: 200, headers: { "content-type": "application/json" } });
    }) as typeof fetch;
    const client = createHttpCreativeMemoryApiClient({ baseUrl: "http://studio.local", fetchImpl });

    await client.updateGoal("gol_write_12345678", { title: "goal", description: "", modality: "video", facets: [facet], status: "active" });
    await client.parseFeedback("camera good", [facet]);
    await client.recordPairwise({ goal_id: "gol_write_12345678", attempt_a_id: "gatt_a_12345678", attempt_b_id: "gatt_b_12345678", facets: [{ facet, preference: "b", note: "" }] });

    const goalFacet = ((bodies.find((row) => row.path.includes("/goals/"))?.body.facets as Record<string, unknown>[])[0]);
    const parseFacet = (((bodies.find((row) => row.path.endsWith("/assistant/parse-feedback"))?.body.goal_facets as Record<string, unknown>[])[0]));
    const pairwiseFacet = ((((bodies.find((row) => row.path.endsWith("/pairwise"))?.body.facets as Array<Record<string, unknown>>)[0]).facet as Record<string, unknown>));
    for (const value of [goalFacet, parseFacet, pairwiseFacet]) {
      expect(value).toMatchObject({ label: "Camera push-in", canonical: "camera_push_in" });
      expect(value).not.toHaveProperty("concept_id");
      expect(value).not.toHaveProperty("goal_facet_id");
    }
  });
});

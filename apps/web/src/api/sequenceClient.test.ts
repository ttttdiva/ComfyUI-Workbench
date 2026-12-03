import { describe, expect, it, vi } from "vitest";
import { createSequenceApiClient } from "./sequenceClient";
import { normalizeSequence } from "./sequenceTypes";
import { normalizeStoryboardPlannerProposal } from "../storyboardPlannerTypes";

describe("sequence HTTP errors", () => {
  it("preserves typed code/message/retryable fields from an HTTP detail envelope", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({ detail: { code: "comfy_unavailable", message: "Start ComfyUI", action: "start_comfyui", retryable: true } }), { status: 503, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });
    await expect(client.listSequences()).rejects.toMatchObject({ status: 503, code: "comfy_unavailable", message: "Start ComfyUI", retryable: true });
  });
});

describe("sequence Storyboard projection", () => {
  it("normalizes durable reference, duration, attention, and adopted OutputVersion fields", () => {
    const value = normalizeSequence({ id: "seq_storyboard_aaaaaaaa", title: "Board", status: "draft", items: [{
      item_id: "sqi_scene_aaaaaaaa",
      title: "Scene",
      presets: { duration_seconds: 8 },
      overrides: {
        media_kind: "audio",
        storyboard_reference_bindings: [{ source_type: "asset", source_id: "ast_reference_aaaaaaaa", source_checksum: "a".repeat(64), label: "Reference" }],
        adopted_output_version_id: "out_adopted_aaaaaaaa",
      },
      needs_attention: true,
    }] });
    expect(value.items[0]).toMatchObject({ durationSeconds: 8, mediaKind: "audio", needsAttention: true, adoptedOutputVersionId: "out_adopted_aaaaaaaa", referenceBindings: [{ sourceType: "asset", sourceId: "ast_reference_aaaaaaaa", assetId: "ast_reference_aaaaaaaa", label: "Reference" }] });
  });

  it("serializes Storyboard scene bindings without uploading bytes and calls typed lifecycle routes", async () => {
    const fetchImpl = vi.fn(async (request: RequestInfo | URL, _init?: RequestInit) => {
      const path = String(request);
      if (path.endsWith("/archive")) return new Response(null, { status: 204 });
      return new Response(JSON.stringify({ id: "seq_storyboard_aaaaaaaa", title: "Board", status: "draft", items: [{ item_id: "sqi_scene_aaaaaaaa", title: "Scene" }] }), { status: 200, headers: { "content-type": "application/json" } });
    });
    const client = createSequenceApiClient({ fetchImpl });
    await client.updateSequence("seq_storyboard_aaaaaaaa", { revision: 2, items: [{ itemId: "sqi_scene_aaaaaaaa", durationSeconds: 6, referenceBindings: [{ sourceType: "asset", sourceId: "ast_reference_aaaaaaaa", assetId: "ast_reference_aaaaaaaa", sourceChecksum: "b".repeat(64) }], overrides: {} }] });
    const updateInit = fetchImpl.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(String(updateInit.body))).toEqual(expect.objectContaining({ revision: 2, items: [expect.objectContaining({ presets: { duration_seconds: 6 }, overrides: { storyboard_reference_bindings: [expect.objectContaining({ source_type: "asset", source_id: "ast_reference_aaaaaaaa", asset_id: "ast_reference_aaaaaaaa" })] } })] }));
    expect(String(updateInit.body)).not.toContain("data:");

    await client.duplicateSequence?.("seq_storyboard_aaaaaaaa", { revision: 2, operationIdempotencyKey: "duplicate-storyboard-1" });
    await client.archiveSequence?.("seq_storyboard_aaaaaaaa", 2);
    await client.adoptItemOutput?.("seq_storyboard_aaaaaaaa", "sqi_scene_aaaaaaaa", "out_version_aaaaaaaa", 2);
    expect(fetchImpl.mock.calls.slice(1).map(([path, init]) => [String(path), (init as RequestInit).method])).toEqual([
      ["/api/v1/sequences/seq_storyboard_aaaaaaaa/duplicate", "POST"],
      ["/api/v1/sequences/seq_storyboard_aaaaaaaa/archive", "POST"],
      ["/api/v1/sequences/seq_storyboard_aaaaaaaa/items/sqi_scene_aaaaaaaa/adopt-output", "POST"],
    ]);
    expect(JSON.parse(String((fetchImpl.mock.calls[1][1] as RequestInit).body))).toEqual({ revision: 2, operation_idempotency_key: "duplicate-storyboard-1" });
    expect(JSON.parse(String((fetchImpl.mock.calls[2][1] as RequestInit).body))).toEqual({ revision: 2 });
    expect(JSON.parse(String((fetchImpl.mock.calls[3][1] as RequestInit).body))).toEqual({ output_version_id: "out_version_aaaaaaaa", revision: 2 });
  });

  it("serializes a stable create idempotency key for response-loss retries", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ id: "seq_storyboard_aaaaaaaa", title: "Board", status: "draft", items: [{ item_id: "sqi_scene_aaaaaaaa", title: "Scene" }] }), { status: 201, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });
    const input = { title: "Board", items: [{ title: "Scene" }], operationIdempotencyKey: "canvas-storyboard-001" };
    await client.createSequence(input);
    await client.createSequence(input);
    const bodies = fetchImpl.mock.calls.map(([, init]) => JSON.parse(String((init as RequestInit).body)));
    expect(bodies).toEqual([
      expect.objectContaining({ operation_idempotency_key: "canvas-storyboard-001" }),
      expect.objectContaining({ operation_idempotency_key: "canvas-storyboard-001" }),
    ]);
  });

  it("sends revision CAS pins with ordered scene mutations and generation", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ id: "seq_storyboard_aaaaaaaa", title: "Board", status: "draft", revision: 4, items: [{ item_id: "sqi_scene_aaaaaaaa", title: "Scene" }] }), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });
    await client.addItem("seq_storyboard_aaaaaaaa", { title: "Scene" }, 1, 3);
    await client.deleteItem("seq_storyboard_aaaaaaaa", "sqi_scene_aaaaaaaa", 4);
    await client.duplicateItem("seq_storyboard_aaaaaaaa", "sqi_scene_aaaaaaaa", 2, 5);
    await client.reorderItem("seq_storyboard_aaaaaaaa", "sqi_scene_aaaaaaaa", 0, 6);
    await client.generateItem("seq_storyboard_aaaaaaaa", "sqi_scene_aaaaaaaa", { revision: 7, operationIdempotencyKey: "generate-scene-1", acceptMeteredGeneration: true });
    const bodies = fetchImpl.mock.calls.map(([, init]) => JSON.parse(String((init as RequestInit).body)));
    expect(bodies).toEqual([
      expect.objectContaining({ index: 1, revision: 3 }),
      { revision: 4 },
      { index: 2, revision: 5 },
      { index: 0, revision: 6 },
      { operation_idempotency_key: "generate-scene-1", revision: 7, accept_metered_generation: true },
    ]);
  });

  it("round-trips reusable Character identity and additive planner provenance", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ id: "seq_storyboard_aaaaaaaa", title: "Board", status: "draft", revision: 5, character: { name: "Aoi", prompt_component_ref: { component_id: "cmp_aoi", component_revision_id: "crv_aoi" } }, provenance: { storyboard_planner: { contractVersion: "storyboard-planner.v1", proposalId: "sbp_1" } }, items: [{ item_id: "sqi_scene_aaaaaaaa", title: "Scene" }] }), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });
    await client.updateSequence("seq_storyboard_aaaaaaaa", {
      revision: 4,
      character: { name: "Aoi", prompt_component_ref: { component_id: "cmp_aoi", component_revision_id: "crv_aoi" } },
      provenance: { storyboard_planner: { contractVersion: "storyboard-planner.v1", proposalId: "sbp_1" } },
      items: [{ itemId: "sqi_scene_aaaaaaaa", title: "Scene" }],
    });
    const body = JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body));
    expect(body).toMatchObject({
      revision: 4,
      character: { name: "Aoi", prompt_component_ref: { component_id: "cmp_aoi", component_revision_id: "crv_aoi" } },
      provenance: { storyboard_planner: { proposalId: "sbp_1" } },
    });
    const hydrated = await client.getSequence("seq_storyboard_aaaaaaaa");
    expect(hydrated.character.prompt_component_ref).toEqual({ component_id: "cmp_aoi", component_revision_id: "crv_aoi" });
    expect(hydrated.provenance?.storyboard_planner).toEqual({ contractVersion: "storyboard-planner.v1", proposalId: "sbp_1" });
  });
});

describe("canonical Storyboard planner routes", () => {
  const checksum = "a".repeat(64);
  const wireProposal = {
    proposal_id: "sbp_storyboard_aaaaaaaa",
    contract_version: "storyboard-planner.v1",
    storyboard_id: "seq_storyboard_aaaaaaaa",
    base_revision: 7,
    requested_scene_count: 1,
    direction: "A quiet arrival",
    context: {
      character_name: "Aoi",
      identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "crv_aoi" }],
    },
    scenes: [{
      item_id: "sqi_scene_aaaaaaaa",
      ordinal: 1,
      title: "Arrival",
      description: "A quiet arrival",
      dynamic_tags: ["station", "arrival"],
      pose_action: "walking",
      expression: "focused",
      composition_camera: "wide",
      environment_background: "station",
      clothing_reinforcement: [{ region: "upper_body", tags: ["blue jacket"] }],
      negative_delta: ["extra people"],
      constraints: [],
      speaker: "",
      dialogue: "",
      placement: "bottom",
    }],
    proposal_checksum: checksum,
  };

  it("uses canonical plan/get URLs and payload fields, auth, and response normalization", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify(wireProposal), { status: 201, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ baseUrl: "https://studio.test", getToken: () => "memory-token", fetchImpl });

    const planned = await client.planStoryboard("seq_storyboard_aaaaaaaa", {
      direction: "A quiet arrival",
      sceneCount: 1,
      context: { characterName: "Aoi", identityComponentRefs: [{ componentId: "cmp_aoi", componentRevisionId: "crv_aoi" }] },
      providerId: "provider-a",
      modelId: "model-a",
      baseRevision: 7,
      operationIdempotencyKey: "storyboard-plan-001",
    });
    expect(planned).toMatchObject({ proposalId: wireProposal.proposal_id, proposalChecksum: checksum, storyboardId: wireProposal.storyboard_id, baseRevision: 7 });
    expect(planned.scenes[0]).toMatchObject({ itemId: "sqi_scene_aaaaaaaa", dynamicTags: ["station", "arrival"], negativeDelta: ["extra people"] });

    const planCall = fetchImpl.mock.calls[0];
    expect(String(planCall[0])).toBe("https://studio.test/api/v1/sequences/seq_storyboard_aaaaaaaa/storyboard/plan");
    expect((planCall[1] as RequestInit).method).toBe("POST");
    expect(JSON.parse(String((planCall[1] as RequestInit).body))).toEqual({
      intent: "A quiet arrival",
      scene_count: 1,
      character_context: { character_name: "Aoi", identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "crv_aoi" }] },
      provider_id: "provider-a",
      model_id: "model-a",
      revision: 7,
      operation_idempotency_key: "storyboard-plan-001",
    });
    const planHeaders = new Headers((planCall[1] as RequestInit).headers);
    expect(planHeaders.get("Authorization")).toBe("Bearer memory-token");
    expect(planHeaders.get("Content-Type")).toBe("application/json");
    expect(planHeaders.get("Accept")).toBe("application/json");

    const fetched = await client.getStoryboardPlan("seq_storyboard_aaaaaaaa", "sbp/storyboard_aaaaaaaa");
    expect(fetched.proposalChecksum).toBe(checksum);
    expect(String(fetchImpl.mock.calls[1][0])).toBe("https://studio.test/api/v1/sequences/seq_storyboard_aaaaaaaa/storyboard/plans/sbp%2Fstoryboard_aaaaaaaa");
    expect((fetchImpl.mock.calls[1][1] as RequestInit).method).toBeUndefined();
  });

  it("round-trips Character resolution fields and keeps ambiguous candidates for an explicit retry", async () => {
    const ambiguousProposal = {
      ...wireProposal,
      character_id: "char_aoi",
      context: {
        character_id: "char_aoi",
        character_name: "Aoi",
        identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "crv_aoi" }],
      },
      character_resolution: {
        status: "ambiguous",
        query: "Aoi",
        candidates: [
          {
            character_id: "char_aoi",
            name: "Aoi",
            canonical_tag: "aoi",
            aliases: ["葵"],
            works: ["Work A"],
            identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "crv_aoi" }],
          },
          {
            character_id: "char_aoi_alt",
            name: "Aoi",
            canonical_tag: "aoi_alt",
            aliases: ["葵・別"],
            works: ["Work B"],
            identity_component_refs: [{ component_id: "cmp_aoi_alt", component_revision_id: "crv_aoi_alt" }],
          },
        ],
      },
    };
    const selectedProposal = {
      ...ambiguousProposal,
      character_id: "char_aoi_alt",
      character_resolution: {
        status: "selected",
        query: "Aoi",
        character_id: "char_aoi_alt",
        candidates: [ambiguousProposal.character_resolution.candidates[1]],
      },
    };
    const fetchImpl = vi.fn()
      .mockResolvedValueOnce(new Response(JSON.stringify({ detail: { code: "character_ambiguous", message: "Choose a Character", query: "Aoi", candidates: ambiguousProposal.character_resolution.candidates } }), { status: 409, headers: { "content-type": "application/json" } }))
      .mockResolvedValueOnce(new Response(JSON.stringify(selectedProposal), { status: 201, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });

    const first = await client.planStoryboard("seq_storyboard_aaaaaaaa", { direction: "Aoi arrival", sceneCount: 1, characterQuery: "Aoi" }).catch((error: unknown) => error);
    expect(first).toMatchObject({ code: "character_ambiguous", characterQuery: "Aoi", characterCandidates: ambiguousProposal.character_resolution.candidates });

    const selected = await client.planStoryboard("seq_storyboard_aaaaaaaa", {
      direction: "Aoi arrival",
      sceneCount: 1,
      characterId: "char_aoi_alt",
      characterQuery: "Aoi",
    });
    expect(selected.characterId).toBe("char_aoi_alt");
    expect(selected.characterResolution).toMatchObject({ status: "selected", characterId: "char_aoi_alt" });
    expect(JSON.parse(String((fetchImpl.mock.calls[1][1] as RequestInit).body))).toMatchObject({ character_id: "char_aoi_alt", character_query: "Aoi" });
  });

  it("serializes Character resolution and proposal fields on Apply", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ proposal: { ...wireProposal, character_id: "char_new", character_proposal: { name: "New heroine", aliases: ["heroine"], canonical_tag: "new_heroine", positive_prompt: "new heroine, silver hair", negative_prompt: "text", global_style: "clean illustration" }, character_resolution: { status: "missing", query: "New heroine", proposed_character: { name: "New heroine", aliases: ["heroine"], canonical_tag: "new_heroine", positive_prompt: "new heroine, silver hair", negative_prompt: "text", global_style: "clean illustration" } } }, proposal_checksum: checksum }), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ fetchImpl });
    const proposal = normalizeStoryboardPlannerProposal({
      ...wireProposal,
      characterId: "char_new",
      characterResolution: {
        status: "missing" as const,
        query: "New heroine",
        candidates: [],
        proposedCharacter: {
          name: "New heroine",
          aliases: ["heroine"],
          canonicalTag: "new_heroine",
          positivePrompt: "new heroine, silver hair",
          negativePrompt: "text",
          globalStyle: "clean illustration",
        },
      },
      characterProposal: {
        name: "New heroine",
        aliases: ["heroine"],
        canonicalTag: "new_heroine",
        positivePrompt: "new heroine, silver hair",
        negativePrompt: "text",
        globalStyle: "clean illustration",
      },
    });
    const result = await client.applyStoryboardPlan("seq_storyboard_aaaaaaaa", wireProposal.proposal_id, {
      proposal,
      baseRevision: 7,
      expectedProposalChecksum: checksum,
      revision: 7,
      operationIdempotencyKey: "storyboard-character-apply-1",
    });
    expect(result.proposal?.characterProposal).toMatchObject({ name: "New heroine", positivePrompt: "new heroine, silver hair" });
    const body = JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body));
    expect(body.proposal).toMatchObject({
      character_id: "char_new",
      character_proposal: { name: "New heroine", positive_prompt: "new heroine, silver hair" },
      character_resolution: { status: "missing", query: "New heroine", proposed_character: { name: "New heroine", positive_prompt: "new heroine, silver hair" } },
    });
  });

  it("sends Apply proposal identity, checksum, CAS revisions, idempotency, and conflict flags", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ proposal: wireProposal, proposal_checksum: checksum, sequence: { id: "seq/storyboard_aaaaaaaa", title: "Board", status: "draft", revision: 8, items: [] } }), { status: 200, headers: { "content-type": "application/json" } }));
    const client = createSequenceApiClient({ getToken: () => "memory-token", fetchImpl });
    const proposal = {
      proposalId: wireProposal.proposal_id,
      contractVersion: "storyboard-planner.v1" as const,
      storyboardId: wireProposal.storyboard_id,
      baseRevision: 7,
      requestedSceneCount: 1,
      direction: wireProposal.direction,
      context: { characterName: "Aoi", identityComponentRefs: [{ componentId: "cmp_aoi", componentRevisionId: "crv_aoi" }] },
      scenes: [{
        ordinal: 1,
        itemId: "sqi_scene_aaaaaaaa",
        title: "Arrival",
        description: "A quiet arrival",
        dynamicTags: ["station", "arrival"],
        poseAction: "walking",
        expression: "focused",
        compositionCamera: "wide",
        environmentBackground: "station",
        clothingReinforcement: [{ region: "upper_body", tags: ["blue jacket"] }],
        negativeDelta: ["extra people"],
        constraints: [],
        speaker: "",
        dialogue: "",
        placement: "bottom",
      }],
      proposalChecksum: checksum,
    };

    const result = await client.applyStoryboardPlan("seq_storyboard_aaaaaaaa", "sbp_storyboard_aaaaaaaa", {
      proposal,
      baseRevision: 7,
      expectedProposalChecksum: checksum,
      revision: 8,
      operationIdempotencyKey: "storyboard-apply-001",
      preserveUnplannedItems: false,
      allowDestructiveRemoval: true,
      force: true,
    });
    expect(result.proposal?.proposalChecksum).toBe(checksum);
    expect(result.sequence?.revision).toBe(8);
    expect(String(fetchImpl.mock.calls[0][0])).toBe("/api/v1/sequences/seq_storyboard_aaaaaaaa/storyboard/plans/sbp_storyboard_aaaaaaaa/apply");
    expect(JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body))).toEqual({
      proposal: {
        proposal_id: wireProposal.proposal_id,
        contract_version: "storyboard-planner.v1",
        storyboard_id: wireProposal.storyboard_id,
        base_revision: 7,
        requested_scene_count: 1,
        direction: "A quiet arrival",
        context: { character_name: "Aoi", identity_component_refs: [{ component_id: "cmp_aoi", component_revision_id: "crv_aoi" }] },
        scenes: wireProposal.scenes,
      },
      revision: 8,
      expected_proposal_checksum: checksum,
      operation_idempotency_key: "storyboard-apply-001",
      preserve_unplanned_items: false,
      allow_destructive_removal: true,
      force: true,
    });
    expect(new Headers((fetchImpl.mock.calls[0][1] as RequestInit).headers).get("Authorization")).toBe("Bearer memory-token");
  });

  it("does not replace a proposal base revision with the current Apply revision", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ proposal: wireProposal, proposal_checksum: checksum }), { status: 200 }));
    const client = createSequenceApiClient({ fetchImpl });
    await client.applyStoryboardPlan("seq_storyboard_aaaaaaaa", "sbp_storyboard_aaaaaaaa", {
      proposal: {
        proposalId: wireProposal.proposal_id,
        contractVersion: "storyboard-planner.v1",
        storyboardId: wireProposal.storyboard_id,
        baseRevision: 7,
        requestedSceneCount: 1,
        direction: wireProposal.direction,
        context: { characterName: "Aoi", identityComponentRefs: [{ componentId: "cmp_aoi", componentRevisionId: "crv_aoi" }] },
        scenes: [{
          itemId: "sqi_scene_aaaaaaaa",
          ordinal: 1,
          title: "Arrival",
          description: "A quiet arrival",
          dynamicTags: ["station", "arrival"],
          poseAction: "walking",
          expression: "focused",
          compositionCamera: "wide",
          environmentBackground: "station",
          clothingReinforcement: [{ region: "upper_body", tags: ["blue jacket"] }],
          negativeDelta: ["extra people"],
          constraints: [],
          speaker: "",
          dialogue: "",
          placement: "bottom",
        }],
        proposalChecksum: checksum,
      },
      baseRevision: 7,
      expectedProposalChecksum: checksum,
      revision: 99,
      operationIdempotencyKey: "storyboard-apply-002",
    });
    const body = JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body));
    expect(body.proposal.base_revision).toBe(7);
    expect(body.revision).toBe(99);
  });

  it("uses the canonical cancel URL without projecting a proposal client-side", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ status: "cancelled", proposal_id: "sbp_storyboard_aaaaaaaa", sequence_id: "seq_storyboard_aaaaaaaa", proposal: wireProposal }), { status: 200 }));
    const client = createSequenceApiClient({ fetchImpl });
    const result = await client.cancelStoryboardPlan("seq_storyboard_aaaaaaaa", "sbp/storyboard_aaaaaaaa");
    expect(result.status).toBe("cancelled");
    expect(result.proposal?.proposalChecksum).toBe(checksum);
    expect(String(fetchImpl.mock.calls[0][0])).toBe("/api/v1/sequences/seq_storyboard_aaaaaaaa/storyboard/plans/sbp%2Fstoryboard_aaaaaaaa/cancel");
    expect((fetchImpl.mock.calls[0][1] as RequestInit).method).toBe("POST");
    expect((fetchImpl.mock.calls[0][1] as RequestInit).body).toBeUndefined();
  });

  it("keeps typed HTTP errors and auth behavior on planner routes", async () => {
    const fetchImpl = vi.fn(async (_request: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify({ detail: { code: "assistant_provider_unavailable", message: "Assistant unavailable", retryable: true } }), { status: 503 }));
    const client = createSequenceApiClient({ getToken: () => "planner-token", fetchImpl });
    await expect(client.planStoryboard("seq_storyboard_aaaaaaaa", { direction: "Plan", sceneCount: 1 })).rejects.toMatchObject({ status: 503, code: "assistant_provider_unavailable", message: "Assistant unavailable", retryable: true });
    const errorHeaders = new Headers((fetchImpl.mock.calls[0][1] as RequestInit).headers);
    expect(errorHeaders.get("Authorization")).toBe("Bearer planner-token");
    expect(errorHeaders.get("Accept")).toBe("application/json");
    expect(errorHeaders.get("Content-Type")).toBe("application/json");
  });
});

import { describe, expect, it, vi } from "vitest";
import { createFakeAssistantEditingApiClient, createHttpAssistantEditingApiClient } from "./assistantEditingClient";

const checksum = "a".repeat(64);

describe("AssistantEditingApiClient", () => {
  it("keeps real PromptDraft top-level settings on the current revision without changing CAS pins", async () => {
    const settings = { image_model_selection_id: "ims_fixture", width: 768, height: 1024, seed: 23, image_semantics: { inpaint: { assetId: "ast_source", maskAssetId: "ast_mask" } } };
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      artifact_id: "pdr_settings_fixture", media: "image", current_revision_id: "prv_fixture", current_revision_checksum: checksum,
      current_revision: { revision_id: "prv_fixture", artifact_id: "pdr_settings_fixture", media: "image", revision: 2, checksum, canonical_prompt: { media: "image", positive: "A room", negative: "", subject: "", composition: "", lighting: "", constraints: [] }, settings: {}, references: [] },
      settings, references: [], revisions: [], output_ids: [],
    }), { status: 200 }));
    const artifact = await createHttpAssistantEditingApiClient({ fetchImpl }).getArtifact("pdr_settings_fixture");
    expect(artifact.settings).toEqual(settings);
    expect(artifact.currentRevision.settings).toEqual(settings);
    expect(artifact.currentRevisionId).toBe("prv_fixture");
    expect(artifact.currentRevisionChecksum).toBe(checksum);
    expect(artifact.currentRevision.checksum).toBe(checksum);
  });

  it("maps durable snake_case resources to safe camelCase DTOs", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
      expect(String(input)).toBe("/api/v1/assistant/artifacts/pdr_test_artifact");
      return new Response(JSON.stringify({
        artifact_id: "pdr_test_artifact",
        workspace_id: "wsp_test",
        project_id: "prj_test",
        media: "image",
        current_revision_id: "crv_test_revision",
        current_revision_checksum: checksum,
        current_revision: {
          revision_id: "crv_test_revision",
          artifact_id: "pdr_test_artifact",
          workspace_id: "wsp_test",
          project_id: "prj_test",
          media: "image",
          canonical_prompt: { media: "image", positive: "A quiet room", negative: "blur", subject: "room", composition: "wide", lighting: "soft", constraints: [] },
          references: [], settings: {}, revision: 3, parent_revision_id: "crv_previous", source: "assistant", checksum, created_at: "2026-01-01T00:00:00Z",
        },
        revisions: [], references: [], settings: {}, output_ids: [], created_at: "2026-01-01T00:00:00Z",
      }), { status: 200 });
    });
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const artifact = await client.getArtifact("pdr_test_artifact");
    expect(artifact).toMatchObject({ artifactId: "pdr_test_artifact", currentRevisionId: "crv_test_revision", media: "image" });
    expect(artifact.currentRevision.canonicalPrompt).toMatchObject({ positive: "A quiet room", negative: "blur" });
    expect("artifact_id" in artifact).toBe(false);
  });

  it("reads the server-owned Prompt LLM catalog without runtime/profile discovery", async () => {
    const fetchImpl = vi.fn(async (input: RequestInfo | URL) => {
      expect(String(input)).toBe("/api/v1/assistant/capabilities");
      return new Response(JSON.stringify({
        providers: [
          {
            provider_id: "llp_deepinfra_cloud",
            label: "DeepInfra",
            provider_kind: "remote_api",
            enabled: true,
            default: true,
            configured: false,
            available: false,
            status: "needs_api_key",
            requires_credential: true,
            requires_external_egress: true,
            managed_runtime: false,
            supports_cost_budget: true,
            default_max_cost_micros: 10000,
            server_issued: true,
            evidence: { verification: "blocked", source: "operator" },
            version_refs: [],
            models: [{ model_id: "lmd_deepseek_v4_flash_0731", label: "DeepSeek V4 Flash 0731", enabled: true, configured: false, available: false, status: "needs_api_key", verification: "blocked", server_issued: true, capabilities: ["image_prompt", "video_prompt"] }],
          },
          {
            provider_id: "llp_codex_cli",
            label: "Codex CLI",
            provider_kind: "cli",
            enabled: true,
            configured: true,
            available: true,
            status: "available",
            requires_credential: false,
            requires_external_egress: true,
            managed_runtime: false,
            supports_cost_budget: false,
            server_issued: true,
            evidence: { verification: "configured", source: "runtime" },
            version_refs: [],
            models: [{ model_id: "lmd_codex_cli_default", label: "Codex CLI default", enabled: true, configured: true, available: true, status: "available", verification: "configured", server_issued: true, capabilities: ["image_prompt"] }],
          },
        ],
      }), { status: 200 });
    });
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const capabilities = await client.getCapabilities!();
    expect(capabilities).toEqual(expect.arrayContaining([
      expect.objectContaining({ providerId: "llp_deepinfra_cloud", modelId: "lmd_deepseek_v4_flash_0731", configured: false, available: false, verification: "blocked", requiresExternalEgress: true }),
      expect.objectContaining({ providerId: "llp_codex_cli", modelId: "lmd_codex_cli_default", configured: true, available: true, verification: "configured" }),
    ]));
    expect(fetchImpl).toHaveBeenCalledTimes(1);
  });

  it.each([
    { kind: "image", subject: "room", scene: "wide", style: "soft", composition: "wide", lighting: "soft", negative_constraints: [], reference_bindings: [] },
    { media: "image", positive: "room", negative: "", subject: "room", composition: "wide", lighting: "soft", constraints: [], scene: "legacy" },
    { media: "image", positive: "room", negative: "", subject: "room", composition: "wide", lighting: "soft", constraints: [], negative_constraints: [] },
  ])("rejects a non-canonical image prompt shape instead of translating it", async (canonicalPrompt) => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      artifact_id: "pdr_legacy_shape",
      workspace_id: "wsp_test",
      project_id: "prj_test",
      media: "image",
      current_revision_id: "crv_legacy_shape",
      current_revision_checksum: checksum,
      current_revision: {
        revision_id: "crv_legacy_shape",
        artifact_id: "pdr_legacy_shape",
        workspace_id: "wsp_test",
        project_id: "prj_test",
        media: "image",
        canonical_prompt: canonicalPrompt,
        references: [], settings: {}, revision: 1, parent_revision_id: null, source: "baseline", checksum, created_at: "2026-01-01T00:00:00Z",
      },
      revisions: [], references: [], settings: {}, output_ids: [], created_at: "2026-01-01T00:00:00Z",
    }), { status: 200 }));
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    await expect(client.getArtifact("pdr_legacy_shape")).rejects.toThrow("Assistant image prompt is not canonical");
  });

  it("serializes proposal/apply requests without exposing server error detail", async () => {
    const requests: Array<{ url: string; body?: unknown }> = [];
    const fetchImpl = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push({ url: String(input), body: init?.body ? JSON.parse(String(init.body)) : undefined });
      if (String(input).endsWith("/proposals")) return new Response(JSON.stringify({ proposal_id: "aps_test_proposal", session_id: "ses_test_session", artifact_id: "pdr_test_artifact", workspace_id: "wsp_test", project_id: "prj_test", base_revision_id: "crv_base", base_revision_checksum: checksum, proposed_revision: { revision_id: "crv_next", artifact_id: "pdr_test_artifact", workspace_id: "wsp_test", project_id: "prj_test", media: "image", canonical_prompt: { media: "image", positive: "A brighter room", negative: "", subject: "room", composition: "wide", lighting: "bright", constraints: [] }, references: [], settings: {}, revision: 2, parent_revision_id: "crv_base", source: "assistant", checksum, created_at: "2026-01-01T00:00:00Z" }, patch: { changed_fields: ["lighting"], preserved_fields: ["subject", "composition"] }, status: "proposed", proposal_checksum: checksum, created_at: "2026-01-01T00:00:00Z" }), { status: 201 });
      return new Response(JSON.stringify({ error: { message: "internal prompt and credential details", request_id: "req_safe" } }), { status: 409 });
    });
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const proposal = await client.createProposal({ sessionId: "ses_test_session", instruction: "Make the light warmer", baseRevisionId: "crv_base", baseRevisionChecksum: checksum, idempotencyKey: "proposal-test-1" });
    expect(proposal.proposalId).toBe("aps_test_proposal");
    expect(proposal.baseRevisionId).toBe("crv_base");
    expect(proposal.patch).toMatchObject({ changedFields: ["lighting"] });
    expect(requests[0]).toMatchObject({ url: "/api/v1/assistant/proposals", body: { session_id: "ses_test_session", base_revision_id: "crv_base", idempotency_key: "proposal-test-1" } });
    expect(requests[0].body).not.toHaveProperty("target_prompt_profile_id");
    await expect(client.applyProposal("aps_test_proposal", { expectedBaseRevisionId: "crv_base", expectedBaseRevisionChecksum: checksum })).rejects.toMatchObject({ status: 409, code: "conflict", message: "The Studio resource changed; reload before continuing." });
    expect(requests[1].body).toMatchObject({ expected_base_revision_id: "crv_base", expected_base_revision_checksum: checksum });
  });

  it("passes material pins and modes and maps the reference plan", async () => {
    const binding = { handle: "alice", component_id: "vpc_alice", component_revision_id: "vpcr_alice", checksum };
    const wirePlan = { ...binding, asset_id: "ast_alice", mode: "anima_ref_adapter_v2", strength: 0.7 };
    const fetchImpl = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      expect(JSON.parse(String(init?.body))).toMatchObject({ material_bindings: [binding], active_reference_modes: ["anima_ref_adapter_v2"] });
      return new Response(JSON.stringify({ proposal_id: "aps_test", reference_plan: [wirePlan] }), { status: 201 });
    });
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const proposal = await client.createProposal({ sessionId: "ses_test", instruction: "@alice", baseRevisionId: "crv_base", baseRevisionChecksum: checksum, idempotencyKey: "material", materialBindings: [binding], activeReferenceModes: ["anima_ref_adapter_v2"] });
    expect(proposal.referencePlan).toEqual([{ handle: "alice", componentId: "vpc_alice", componentRevisionId: "vpcr_alice", assetId: "ast_alice", mode: "anima_ref_adapter_v2", strength: 0.7 }]);
  });

  it("sends the target prompt profile only when one is selected", async () => {
    const bodies: unknown[] = [];
    const fetchImpl = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      bodies.push(init?.body ? JSON.parse(String(init.body)) : undefined);
      return new Response(JSON.stringify({ error: { message: "stop" } }), { status: 409 });
    });
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    await expect(client.createProposal({ sessionId: "ses_test_session", instruction: "x", baseRevisionId: "crv_base", baseRevisionChecksum: checksum, idempotencyKey: "proposal-profile-1", targetPromptProfileId: "anima" })).rejects.toMatchObject({ status: 409 });
    expect(bodies[0]).toMatchObject({ target_prompt_profile_id: "anima" });
  });

  it("keeps the allowlisted provider-unavailable action useful without exposing arbitrary detail", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      error: {
        code: "provider_unavailable",
        message: "untrusted backend detail must not be reflected",
        request_id: "req_provider_unavailable",
        retryable: true,
        details: { action: "configure_assistant_provider", internal_path: "C:\\private\\model.gguf" },
      },
    }), { status: 503 }));
    const client = createHttpAssistantEditingApiClient({ fetchImpl });

    await expect(client.createProposal({
      sessionId: "ses_test_session",
      instruction: "Warm the light",
      baseRevisionId: "crv_base",
      baseRevisionChecksum: checksum,
      idempotencyKey: "proposal-provider-unavailable",
    })).rejects.toMatchObject({
      status: 503,
      code: "request_error",
      retryable: true,
      requestId: "req_provider_unavailable",
      message: "Assistant provider is unavailable. Configure an Assistant provider in Settings and try again.",
    });
  });

  it.each([
    ["structured_refusal", "The selected Prompt LLM refused this instruction."],
    ["content_filter", "The selected Prompt LLM blocked this instruction with a content filter."],
    ["text_refusal", "The selected Prompt LLM returned a refusal."],
    ["http_error", "The Prompt LLM provider rejected the request (HTTP 400)."],
    ["transport_timeout", "The Prompt LLM request timed out."],
    ["transport_unavailable", "The Prompt LLM provider could not be reached or communication failed."],
    ["json_parse", "The Prompt LLM returned invalid JSON."],
    ["typed_validation", "The Prompt LLM response did not match the required typed format."],
  ] as const)("projects the safe %s diagnostic without provider detail", async (kind, message) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      error: {
        code: "provider_unavailable",
        message: "raw provider response, C:\\private\\model.gguf, and secret must not escape",
        request_id: "req_diagnostic",
        retryable: kind === "transport_timeout" || kind === "transport_unavailable",
        ...(kind === "http_error"
          ? { details: { diagnostic: { kind, http_status: 400 }, internal_path: "C:\\private\\model.gguf" } }
          : { kind }),
      },
    }), { status: kind === "http_error" ? 400 : 503 }));
    const client = createHttpAssistantEditingApiClient({ fetchImpl });

    const error = await client.createProposal({
      sessionId: "ses_test_session",
      instruction: "Warm the light",
      baseRevisionId: "crv_base",
      baseRevisionChecksum: checksum,
      idempotencyKey: `proposal-diagnostic-${kind}`,
    }).catch((caught: unknown) => caught);

    expect(error).toMatchObject({ diagnostic: { kind }, message });
    expect(JSON.stringify(error)).not.toContain("private");
    expect(JSON.stringify(error)).not.toContain("secret");
  });

  it.each([
    ["content_filter", 400, 400, "The selected Prompt LLM blocked this instruction with a content filter. (HTTP 400)"],
    ["structured_refusal", 400, 400, "The selected Prompt LLM refused this instruction. (HTTP 400)"],
    ["http_error", 400, 400, "The Prompt LLM provider rejected the request (HTTP 400)."],
    ["content_filter", 399, undefined, "The selected Prompt LLM blocked this instruction with a content filter."],
    ["http_error", 600, undefined, "The Prompt LLM provider rejected the request."],
  ] as const)("retains only bounded provider HTTP status for %s", async (kind, wireStatus, expectedStatus, message) => {
    const fetchImpl = vi.fn<typeof fetch>(async () => new Response(JSON.stringify({
      error: { code: "provider_unavailable", kind, http_status: wireStatus, retryable: false },
    }), { status: 503 }));
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const error = await client.createProposal({
      sessionId: "ses_test_session",
      instruction: "Keep the composition",
      baseRevisionId: "crv_base",
      baseRevisionChecksum: checksum,
      idempotencyKey: `proposal-diagnostic-status-${kind}-${wireStatus}`,
    }).catch((caught: unknown) => caught);
    expect(error).toMatchObject({ diagnostic: { kind, ...(expectedStatus === undefined ? {} : { httpStatus: expectedStatus }) }, message });
    if (expectedStatus === undefined) expect((error as { diagnostic?: { httpStatus?: number } }).diagnostic?.httpStatus).toBeUndefined();
  });

  it("keeps logical H3 media and checksum_override across HTTP mapping", async () => {
    const fetchImpl = vi.fn(async () => new Response(JSON.stringify({
      artifact_id: "h3p_test_artifact",
      workspace_id: "wsp_test",
      project_id: "prj_test",
      media: "video",
      current_revision_id: "crv_h3_revision",
      current_revision_checksum: checksum,
      current_revision: {
        revision_id: "crv_h3_revision",
        artifact_id: "h3p_test_artifact",
        workspace_id: "wsp_test",
        project_id: "prj_test",
        media: "video",
        canonical_prompt: { media: "video", scene: "typed H3 projection" },
        references: [], settings: {}, revision: 2, parent_revision_id: null, source: "assistant", checksum_override: checksum, created_at: "2026-01-01T00:00:00Z",
      },
      revisions: [], references: [], settings: {}, output_ids: [], created_at: "2026-01-01T00:00:00Z",
    }), { status: 200 }));
    const client = createHttpAssistantEditingApiClient({ fetchImpl });
    const artifact = await client.getArtifact("h3p_test_artifact");
    expect(artifact.media).toBe("h3");
    expect(artifact.currentRevision.media).toBe("h3");
    expect(artifact.currentRevision.checksum).toBe(checksum);
  });

  it("keeps fake video/H3 media and typed H3 proposal content through Start Over", async () => {
    const client = createFakeAssistantEditingApiClient();
    const h3 = await client.getArtifact("h3p_fake_artifact");
    expect(h3.media).toBe("h3");
    const session = await client.createSession({ artifactId: h3.artifactId, media: "h3", idempotencyKey: "h3-chat" });
    const proposal = await client.createProposal({ sessionId: session.sessionId, instruction: "カメラだけ固定", baseRevisionId: h3.currentRevisionId, baseRevisionChecksum: h3.currentRevisionChecksum, idempotencyKey: "h3-proposal" });
    expect(proposal.patch).toMatchObject({ changedFields: ["h3_content"], preservedFields: ["references", "settings"] });
    expect(proposal.patch.typedContent).toBeTruthy();
    const next = await client.startOver(h3.artifactId, { canonicalPrompt: { kind: "h3_base", mode: "T2VA", integrated_multimodal_description: "fresh", overall_soundscape: "room tone", non_diegetic_music: "none" }, expectedRevisionId: h3.currentRevisionId, expectedRevisionChecksum: h3.currentRevisionChecksum });
    expect(next.media).toBe("h3");
  });
});

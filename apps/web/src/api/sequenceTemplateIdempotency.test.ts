import { describe, expect, it, vi } from "vitest";
import { createSequenceApiClient } from "./sequenceClient";

describe("sequence template idempotency", () => {
  it("serializes save and instantiate operation keys and does not expose receipt fields", async () => {
    const fetchImpl = vi.fn(async (request: RequestInfo | URL, _init?: RequestInit) => {
      const path = String(request);
      if (path.endsWith("/template")) {
        return new Response(JSON.stringify({ id: "sqt_template_aaaaaaaa", name: "Template", summary: "", items: [{ item_id: "sqi_template_aaaaaaaa", title: "Scene" }] }), { status: 201, headers: { "content-type": "application/json" } });
      }
      return new Response(JSON.stringify({ id: "seq_instance_aaaaaaaa", title: "Template", status: "draft", items: [{ item_id: "sqi_instance_aaaaaaaa", title: "Scene" }] }), { status: 201, headers: { "content-type": "application/json" } });
    });
    const client = createSequenceApiClient({ fetchImpl });

    await client.saveAsTemplate("seq_source_aaaaaaaa", { name: "Template", operationIdempotencyKey: "save-template-client-01" });
    await client.instantiateTemplate("sqt_template_aaaaaaaa", { operationIdempotencyKey: "instantiate-template-client-01" });

    const saveBody = JSON.parse(String((fetchImpl.mock.calls[0][1] as RequestInit).body));
    const instantiateBody = JSON.parse(String((fetchImpl.mock.calls[1][1] as RequestInit).body));
    expect(saveBody).toEqual({ name: "Template", operation_idempotency_key: "save-template-client-01" });
    expect(instantiateBody).toEqual({ variables: {}, operation_idempotency_key: "instantiate-template-client-01" });
    expect(saveBody).not.toHaveProperty("_sequence_creation_receipt");
    expect(instantiateBody).not.toHaveProperty("_sequence_creation_receipt");
  });
});

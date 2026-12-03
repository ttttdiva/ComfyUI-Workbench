import { describe, expect, it, vi } from "vitest";
import { parsePromptLibraryImport, serializePromptLibrary } from "./LibraryWorkspace";
import { createHttpVariationProgramApiClient, mapComponent } from "./api/variationProgramClient";

const raw = { component_id: "c1", role_id: "character", namespace_path: "catalog/work/alice", status: "active", latest_revision_id: "r1", latest_revision: { component_id: "c1", component_revision_id: "r1", label: "アリス", template_source: "", positive_segments: [{ segment_key: "character", category: "positive", template_source: "alice_(work_a)", weight: 1, literal_tag: true }, { segment_key: "work", category: "positive", template_source: "work_a", weight: 1, literal_tag: true }], metadata: { kind: "character", mode: "literal" } } };
describe("literal tagのPrompt Library往復", () => {
  it("空template + literal segmentsを保持し、provider用escapeを保存しない", async () => {
    const component = mapComponent(raw);
    const parsed = parsePromptLibraryImport(serializePromptLibrary([component]));
    expect(parsed.errors).toEqual([]);
    expect(parsed.items[0].positiveSegments).toEqual(component.latestRevision?.positiveSegments);
    expect(parsed.items[0].templateSource).toBe("");
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify(raw), { status: 201 }));
    await createHttpVariationProgramApiClient({ fetchImpl }).createComponent(parsed.items[0]);
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.positive_segments).toEqual(raw.latest_revision.positive_segments);
  });
  it("既存templateはliteral_tagを追加しない", async () => {
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) => new Response(JSON.stringify(raw), { status: 201 }));
    await createHttpVariationProgramApiClient({ fetchImpl }).createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "test/plain", label: "plain", templateSource: "plain", positiveSegments: [{ segmentKey: "extra", category: "positive", templateSource: "soft light", weight: 1 }] });
    const body = JSON.parse(String(fetchImpl.mock.calls[0]?.[1]?.body));
    expect(body.positive_segments[0]).not.toHaveProperty("literal_tag");
  });
  it.each([{ literalTag: "true" }, { weight: 0 }, { weight: 11 }, { templateSource: "https://private.example" }, { segmentKey: "../../bad" }])("不正segmentをpreviewで拒否する: %j", patch => {
    const exported = JSON.parse(serializePromptLibrary([mapComponent(raw)]));
    Object.assign(exported.components[0].positiveSegments[0], patch);
    expect(parsePromptLibraryImport(JSON.stringify(exported)).valid).toBe(false);
  });
  it("segmentのsecret/URLもexport対象から除外する", () => {
    const component = mapComponent({ ...raw, latest_revision: { ...raw.latest_revision, positive_segments: [{ ...raw.latest_revision.positive_segments[0], template_source: "https://private.example" }] } });
    expect(JSON.parse(serializePromptLibrary([component])).components).toEqual([]);
  });
});

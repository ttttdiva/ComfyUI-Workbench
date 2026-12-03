import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VariationComponentManager } from "./VariationComponentManager";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";

async function choose(user: ReturnType<typeof userEvent.setup>, name: string, label: string) {
  await user.click(screen.getByRole("combobox", { name }));
  await user.click(await screen.findByRole("option", { name: label }));
}

describe("VariationComponentManager", () => {
  it("adds a Character through one component operation without a global mapping editor", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const create = vi.spyOn(client, "createComponent");
    render(<VariationComponentManager apiClient={client} />);
    await user.type(screen.getByRole("textbox", { name: "Namespace path" }), "characters/original/gamma");
    await user.type(screen.getByRole("textbox", { name: "Component label" }), "Gamma");
    await user.type(screen.getByRole("textbox", { name: "Positive template" }), "a synthetic character");
    await user.type(screen.getByRole("textbox", { name: "自然文" }), "A person stands in a garden.");
    await user.click(screen.getByRole("button", { name: "Add Character" }));
    await waitFor(() => expect(create).toHaveBeenCalledWith(expect.objectContaining({ componentKind: "selectable", roleId: "character", namespacePath: expect.stringContaining("gamma"), naturalText: "A person stands in a garden." })));
    expect(screen.queryByText(/exclusive|global mapping/i)).not.toBeInTheDocument();
  });

  it("validates templates and shows line-aware errors", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    render(<VariationComponentManager apiClient={client} />);
    fireEvent.change(screen.getByRole("textbox", { name: "Positive template" }), { target: { value: "{{ unsafe }}" } });
    await user.click(screen.getByRole("button", { name: "Parse / Validate" }));
    expect(await screen.findByRole("alert")).toHaveTextContent(/Jinja expressions are not supported/i);
  });

  it("uses the canonical atomic bulk component operation", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const bulk = vi.spyOn(client, "bulkCreateComponents");
    render(<VariationComponentManager apiClient={client} />);
    await user.type(screen.getByRole("textbox", { name: "Namespace path" }), "characters/bulk");
    await user.click(screen.getByText("一括追加", { selector: "summary" }));
    await user.type(screen.getByRole("textbox", { name: "Bulk components" }), "Alice | blue-haired character\nBob | red-haired character");
    await user.click(screen.getByRole("button", { name: "Bulk add" }));
    await waitFor(() => expect(bulk).toHaveBeenCalledWith(expect.objectContaining({
      components: expect.arrayContaining([
        expect.objectContaining({ namespacePath: "characters/bulk/alice", label: "Alice", templateSource: "blue-haired character" }),
        expect.objectContaining({ namespacePath: "characters/bulk/bob", label: "Bob", templateSource: "red-haired character" }),
      ]),
    })));
  });

  it("supports role and namespace filters plus revision history", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    render(<VariationComponentManager apiClient={client} />);
    await screen.findByRole("heading", { name: /components/ });
    await choose(user, "Component role filter", "Outfit");
    expect((await screen.findAllByText(/Outfit default/i)).length).toBeGreaterThan(0);
    await user.click(screen.getByRole("button", { name: "Edit revision" }));
    expect(screen.getByRole("button", { name: "Append revision" })).toBeInTheDocument();
    await user.click(screen.getByText("詳細設定", { selector: "summary" }));
    expect(screen.getByText(/Program, Schema, and existing components stay immutable/i)).toBeInTheDocument();
  });

  it("filters the component list by label, namespace, and template text", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/search/alice", label: "Search Alice", templateSource: "blue-haired character" });
    await client.createComponent({ componentKind: "selectable", roleId: "outfit", namespacePath: "outfits/search/coat", label: "Search Coat", templateSource: "long coat" });
    render(<VariationComponentManager apiClient={client} />);
    await screen.findByText("Search Alice", { selector: "strong" });
    expect(screen.getByText("Search Coat", { selector: "strong" })).toBeInTheDocument();
    await user.type(screen.getByRole("textbox", { name: "Component search" }), "alice");
    expect(screen.getByText("Search Alice", { selector: "strong" })).toBeInTheDocument();
    expect(screen.queryByText("Search Coat", { selector: "strong" })).not.toBeInTheDocument();
    await user.clear(screen.getByRole("textbox", { name: "Component search" }));
    await user.type(screen.getByRole("textbox", { name: "Component search" }), "outfits/search");
    expect(screen.getByText("Search Coat", { selector: "strong" })).toBeInTheDocument();
    expect(screen.queryByText("Search Alice", { selector: "strong" })).not.toBeInTheDocument();
  });
});


it("does not replace generation candidates with a filtered or archived library", async () => {
  const user = userEvent.setup();
  const client = createFakeVariationProgramApiClient();
  const onChanged = vi.fn();
  const all = await client.listComponents({ includeRevisions: true });
  render(<VariationComponentManager apiClient={client} onChanged={onChanged} />);
  await waitFor(() => expect(onChanged).toHaveBeenCalled());
  await choose(user, "Component role filter", "Outfit");
  await user.type(screen.getByRole("textbox", { name: "Namespace prefix" }), "no-match");
  await choose(user, "Component status filter", "Archived");
  expect(screen.getByText("No components match this filter.")).toBeInTheDocument();
  expect(onChanged.mock.calls.every(([items]) => items.length === all.filter(item => item.status === "active").length)).toBe(true);
});

it("preserves a two-person pose and unedited metadata when appending a revision", async () => {
  const user = userEvent.setup();
  const client = createFakeVariationProgramApiClient();
  const pose = await client.createComponent({ componentKind: "selectable", roleId: "pose", namespacePath: "custom/pose/pair", label: "Pair QA", templateSource: "two people standing", metadata: { kind: "pose", party_size: 2, frame_count: 4 }, parameters: { action: "standing" } });
  const append = vi.spyOn(client, "createComponentRevision");
  render(<VariationComponentManager apiClient={client} />);
  const label = await screen.findByText("Pair QA", { selector: "strong" });
  await user.click(within(label.closest("article")!).getByRole("button", { name: "Edit revision" }));
  expect(screen.getByRole("combobox", { name: "Pose party size" })).toHaveTextContent("2人");
  await user.clear(screen.getByRole("textbox", { name: "Component label" }));
  await user.type(screen.getByRole("textbox", { name: "Component label" }), "Pair QA renamed");
  await user.click(screen.getByRole("button", { name: "Append revision" }));
  await waitFor(() => expect(append).toHaveBeenCalledWith(pose.componentId, expect.objectContaining({ metadata: expect.objectContaining({ party_size: 2, frame_count: 4 }), parameters: { action: "standing" }, expectedLatestRevisionId: pose.latestRevisionId })));
});

it("自然文を既存revisionから編集し、新しいrevisionに保存する", async () => {
  const user = userEvent.setup();
  const client = createFakeVariationProgramApiClient();
  await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: "characters/natural", label: "Natural", templateSource: "person", naturalText: "A person walks." });
  const save = vi.spyOn(client, "createComponentRevision");
  render(<VariationComponentManager apiClient={client} />);
  const row = (await screen.findByText("Natural", { selector: "strong" })).closest("article")!;
  await user.click(within(row).getByText(/Revision history/));
  expect(within(row).getByText("自然文: A person walks.")).toBeInTheDocument();
  await user.click(within(row).getByRole("button", { name: "Edit revision" }));
  const field = screen.getByRole("textbox", { name: "自然文" });
  expect(field).toHaveValue("A person walks.");
  await user.clear(field);
  await user.type(field, "A person runs.");
  await user.click(screen.getByRole("button", { name: "Append revision" }));
  await waitFor(() => expect(save).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ naturalText: "A person runs." })));
});

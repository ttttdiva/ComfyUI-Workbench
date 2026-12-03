import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { VariationProgramComposer } from "./VariationProgramComposer";
import { createFakeVariationProgramApiClient } from "./api/variationProgramClient";

const imageRequest = { prompt: "A clean synthetic studio", negativePrompt: "blur", inputAssetIds: [], imageModelSelectionId: "model_fake" };

async function choose(user: ReturnType<typeof userEvent.setup>, name: string, label: string) {
  await user.click(screen.getByRole("combobox", { name }));
  await user.click(await screen.findByRole("option", { name: label }));
}

describe("VariationProgramComposer", () => {
  it("renders Program/Schema selectors and Pose-first slot controls", async () => {
    const client = createFakeVariationProgramApiClient();
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);
    await screen.findByRole("heading", { name: "Pose" });
    expect(screen.getByRole("combobox", { name: "Prompt Program" }).closest("details")).not.toHaveAttribute("open");
    await userEvent.setup().click(screen.getByText("詳細設定", { selector: "summary" }));
    expect(screen.getByRole("combobox", { name: "Prompt Program" })).toHaveTextContent("Pose-first Character Scene");
    expect(screen.getByRole("combobox", { name: "Prompt Schema" })).toHaveTextContent("Default prompt categories");
    expect(screen.getByRole("heading", { name: "Pose" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Character [0]" })).toBeInTheDocument();
    await choose(userEvent.setup(), "Party size", "2人");
    expect(await screen.findByRole("heading", { name: "Character [1]" })).toBeInTheDocument();
  });

  it("renders one mode control for each non-slot stage", async () => {
    const client = createFakeVariationProgramApiClient();
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Pose" });

    expect(screen.getAllByRole("combobox", { name: "Pose mode" })).toHaveLength(1);
    expect(screen.getAllByRole("combobox", { name: "Background mode" })).toHaveLength(1);
    expect(screen.getAllByRole("combobox", { name: "Camera mode" })).toHaveLength(1);
    expect(screen.getAllByRole("combobox", { name: "Lighting mode" })).toHaveLength(1);
  });

  it("clamps fixed-only previews to one unique combination", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const createPreview = vi.spyOn(client, "createPreview");
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Pose" });
    for (const name of ["Pose mode", "Character[0] mode", "Outfit[0] mode", "Expression[0] mode", "Background mode"]) {
      await choose(user, name, "指定");
    }

    expect(await screen.findByText(/Fixed selections produce one unique combination/i)).toBeInTheDocument();
    expect(screen.getByRole("spinbutton", { name: "V2 combinations" })).toHaveValue(1);
    await user.click(screen.getByRole("button", { name: "Preview 1 combinations" }));
    await waitFor(() => expect(createPreview).toHaveBeenCalledWith(expect.objectContaining({ sampleCount: 1 })));
  });

  it("keeps multiple samples for random namespace-filtered previews", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const createPreview = vi.spyOn(client, "createPreview");
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Pose" });
    await user.click(screen.getByLabelText("Pose filter"));
    const poseFilter = screen.getByRole("textbox", { name: "Pose namespace filter" });
    await user.clear(poseFilter);
    await user.type(poseFilter, "poses/portrait/one_person");
    await user.click(await screen.findByRole("button", { name: "Preview 8 combinations" }));
    await waitFor(() => expect(createPreview).toHaveBeenCalledWith(expect.objectContaining({ sampleCount: 8 })));
  });

  it("previews without creating a Job, exposes trace, locks stage+slot, rerolls, and submits selected IDs", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const preview = vi.spyOn(client, "createPreview");
    const reroll = vi.spyOn(client, "rerollPreview");
    const submit = vi.spyOn(client, "submitPreview");
    const onJobCreated = vi.fn();
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={onJobCreated} />);
    await user.click(await screen.findByRole("button", { name: /Preview 8 combinations/i }));
    await screen.findByRole("heading", { name: /8 combinations/i });
    expect(preview).toHaveBeenCalledWith(expect.objectContaining({ programRevisionId: "vpgr_fake_scene_1", promptSchemaRevisionId: "vpsr_fake_default_1" }));
    expect(onJobCreated).not.toHaveBeenCalled();
    await user.click(screen.getByText(/Saved V2 Previews \(1\)/i));
    expect(screen.getByText(/Pose-first Character Scene · Default prompt categories · 8 combinations/i)).toBeInTheDocument();
    expect(screen.getAllByText(/Trace \/ compiled plan/i).length).toBeGreaterThan(0);
    await user.click(screen.getByRole("checkbox", { name: "Select V2 combination 1" }));
    await user.click(screen.getAllByRole("button", { name: /Lock Character\[0\]/i })[0]);
    await user.click(screen.getByRole("button", { name: "Reroll unlocked" }));
    await waitFor(() => expect(reroll).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ locks: [{ stageId: "character", slotIndex: 0 }] })));
    await user.click(screen.getByRole("checkbox", { name: "Select V2 combination 1" }));
    await user.click(screen.getByRole("button", { name: /Generate selected \(1\)/i }));
    await waitFor(() => expect(submit).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ combinationIds: expect.any(Array) })));
    expect(onJobCreated).toHaveBeenCalledTimes(1);
  });

  it("marks a preview stale when the semantic image fingerprint changes", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const { rerender } = render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} imageRequestFingerprint="a" onJobCreated={vi.fn()} />);
    await user.click(await screen.findByRole("button", { name: /Preview 8 combinations/i }));
    await screen.findByRole("heading", { name: /8 combinations/i });
    rerender(<VariationProgramComposer apiClient={client} imageRequest={{ ...imageRequest, prompt: "changed" }} imageRequestFingerprint="b" onJobCreated={vi.fn()} />);
    expect(await screen.findByRole("alert")).toHaveTextContent(/changed after this Preview/i);
    expect(screen.getByRole("button", { name: /Generate selected \(0\)/i })).toBeDisabled();
  });

  it("shows the inspectable structured detail and projects a multi-frame Pose through the Variation client", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const pose = await client.createComponent({ componentKind: "selectable", roleId: "pose", namespacePath: "poses/test/multi-frame", label: "Multi-frame walk", templateSource: "walking", metadata: { frameCount: 3, partySizes: [1] } });
    const projectSequence = vi.spyOn(client, "projectSequence");
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Pose" });
    await choose(user, "Pose mode", "指定");
    await choose(user, "Pose fixed component", pose.latestRevision!.label);
    await user.click(screen.getByRole("button", { name: /Preview 8 combinations/i }));

    expect(await screen.findByText("Common / base")).toBeInTheDocument();
    expect(screen.getByText(/Legacy flat display prompt/i)).toBeInTheDocument();
    expect(screen.getByText(/Prompt provenance/i)).toBeInTheDocument();
    expect(screen.getByText(/Pose frames: 3/i)).toBeInTheDocument();
    const sequenceButton = screen.getByRole("button", { name: "Create Sequence (3 frames)" });
    expect(sequenceButton).toBeInTheDocument();

    await user.click(sequenceButton);
    await waitFor(() => expect(projectSequence).toHaveBeenCalledWith(expect.any(String), expect.objectContaining({ combinationId: expect.any(String), operationIdempotencyKey: expect.stringContaining("variation-sequence-projection") })));
    expect(await screen.findByText(/Sequence seq_variation_/i)).toBeInTheDocument();
  });

  it("surfaces a server-owned multi-frame projection capability error", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    const pose = await client.createComponent({ componentKind: "selectable", roleId: "pose", namespacePath: "poses/test/rejected", label: "Rejected multi-frame Pose", templateSource: "jumping", metadata: { frameCount: 4, partySizes: [1] } });
    client.projectSequence = vi.fn(async () => { throw new Error("Unsupported multi-frame Pose projection for this capability."); });
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);

    await screen.findByRole("heading", { name: "Pose" });
    await choose(user, "Pose mode", "指定");
    await choose(user, "Pose fixed component", pose.latestRevision!.label);
    await user.click(screen.getByRole("button", { name: /Preview 8 combinations/i }));
    await user.click(await screen.findByRole("button", { name: "Create Sequence (4 frames)" }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/Unsupported multi-frame Pose projection/i);
  });

  it("filters a long fixed-component list when many candidates exist", async () => {
    const user = userEvent.setup();
    const client = createFakeVariationProgramApiClient();
    for (let index = 0; index < 13; index += 1) {
      await client.createComponent({ componentKind: "selectable", roleId: "character", namespacePath: `characters/library/hero-${index}`, label: `Hero ${index}`, templateSource: `hero ${index}` });
    }
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);
    await screen.findByRole("heading", { name: "Character [0]" });
    await choose(user, "Character[0] mode", "指定");
    const filter = await screen.findByRole("textbox", { name: "Character[0] candidate filter" });
    await user.type(filter, "Hero 12");
    await user.click(screen.getByRole("combobox", { name: "Character[0] fixed component" }));
    expect(await screen.findByRole("option", { name: "Hero 12" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "Hero 0" })).not.toBeInTheDocument();
  });

  it("lists Character Scene Collection first without hiding the original Character Scene", async () => {
    const client = createFakeVariationProgramApiClient();
    const original = await client.listPrograms();
    const collection = {
      ...original[0],
      programId: "vpg_character_scene_set_test",
      label: "Character Scene Collection",
      latestRevisionId: "vpgr_character_scene_set_v1_test",
      latestRevision: {
        ...original[0].latestRevision!,
        programRevisionId: "vpgr_character_scene_set_v1_test",
        programId: "vpg_character_scene_set_test",
        label: "Character Scene Collection",
        programKind: "character_scene",
        kind: "character_scene",
      },
    };
    client.listPrograms = async () => [original[0], collection, original[1]];
    render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);
    await userEvent.setup().click(await screen.findByText("詳細設定", { selector: "summary" }));
    const program = screen.getByRole("combobox", { name: "Prompt Program" });
    expect(program).toHaveTextContent("Character Scene Collection");
    await userEvent.setup().click(program);
    expect(await screen.findByRole("option", { name: /Character Scene Collection/ })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Pose-first Character Scene/ })).toBeInTheDocument();
  });
});


it("素材管理から Library の素材セクションへ移動する", async () => {
  const user = userEvent.setup();
  const onOpenMaterials = vi.fn();
  render(<VariationProgramComposer apiClient={createFakeVariationProgramApiClient()} imageRequest={imageRequest} onJobCreated={vi.fn()} onOpenMaterials={onOpenMaterials} />);
  await screen.findByRole("heading", { name: "Pose" });
  await user.click(screen.getByRole("button", { name: "素材を管理" }));
  expect(onOpenMaterials).toHaveBeenCalledOnce();
  expect(screen.queryByRole("dialog", { name: "素材を管理" })).not.toBeInTheDocument();
});

it("プレビューの詳細に適用Profileを表示する", async () => {
  const user = userEvent.setup();
  const client = createFakeVariationProgramApiClient();
  const original = client.createPreview.bind(client);
  vi.spyOn(client, "createPreview").mockImplementation(async input => {
    const preview = await original(input);
    preview.combinations[0].promptProfileId = "anima";
    preview.combinations[0].promptProfileVersion = "1";
    return preview;
  });
  render(<VariationProgramComposer apiClient={client} imageRequest={imageRequest} onJobCreated={vi.fn()} />);
  await user.click(await screen.findByRole("button", { name: "Preview 8 combinations" }));
  await user.click((await screen.findAllByText("Trace / compiled plan"))[0]);
  expect(screen.getByText("anima · 1")).toBeInTheDocument();
});

"""Style統合の旧checksum互換・resource-only・worker拒否境界。"""

from copy import deepcopy

import pytest
from generation_studio.domain import ImageExecutionSelection, RunStatus
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.variation_program import (
    GenericComponentMetadata,
    PromptComponent,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    compute_prompt_component_revision_checksum,
)
from generation_studio.variation_style import StyleSubmit, digest

from apps.api.variation_program_routes import PromptComponentRevisionWire
from apps.worker.runner import StudioWorker, WorkerConfig, _variation_lineage
from tests.backend.test_variation_style_bridge import integrated  # noqa: F401


def _revision(binding=None, *, role="style", kind="selectable"):
    metadata = {"kind": "generic"}
    if binding is not None:
        metadata["style_binding"] = binding
    payload = PromptComponentRevisionInput(
        label="既存Style", template_source="watercolor texture",
        default_category="positive", metadata=metadata,
    )
    component = PromptComponent(
        component_id="vpc_legacy_style", role_id=role,
        component_kind=kind, namespace_path="style/legacy",
    )
    return PromptComponentRevision.from_input(
        component=component, revision_id="vpcr_legacy_style", revision=1, input=payload,
    )


def test_unbound_legacy_input_and_revision_keep_published_checksums():
    # 3e7aae09以前のdomainで計算した固定値。新optional fieldで既存pinを変えない。
    payload = PromptComponentRevisionInput(
        label="既存Style", template_source="watercolor texture", default_category="positive",
    )
    assert compute_prompt_component_revision_checksum(payload) == (
        "af8570524a6baf756a262c96dc6146a620ade649988b47c0b576128b8b87c824"
    )
    revision = _revision()
    assert revision.checksum == "4de55920bfc1f86c4dbf2d4f9218b0a5d4b3911592a3d5c8b51d7b45fb59d229"
    assert "style_binding" not in payload.model_dump()["metadata"]
    assert "style_binding" not in revision.model_dump(mode="json")["metadata"]
    assert GenericComponentMetadata(style_binding=None).model_dump() == (
        GenericComponentMetadata().model_dump()
    )


@pytest.mark.parametrize("binding", [
    {"image_model_selection_id": "ims_testmodel123"},
    {"preset": {"preset_id": "pst_stylepreset1", "revision": 1, "checksum": "a" * 64}},
    {"references": [{"asset_id": "ast_styleref123", "checksum": "b" * 64}]},
    {"loras": [{"adapter_id": "ila_stylelora12", "checksum": "c" * 64}]},
])
def test_closed_resource_binding_roundtrips_and_changes_revision_checksum(binding):
    data = {"label": "Resources", "metadata": {"kind": "generic", "style_binding": binding}}
    payload = PromptComponentRevisionInput(**data)
    assert PromptComponentRevisionWire(**data).template_source == ""
    component = PromptComponent(
        component_id="vpc_resources123", role_id="style", namespace_path="style/resources",
    )
    revision = PromptComponentRevision.from_input(
        component=component, revision_id="vpcr_resources123", revision=1, input=payload,
    )
    restored = PromptComponentRevision.model_validate_json(revision.model_dump_json())
    assert restored == revision
    assert restored.metadata.style_binding.executable
    assert _revision(binding).checksum != _revision().checksum


@pytest.mark.parametrize("role", ["background", "character", "outfit", "pose", "expression"])
def test_style_binding_rejected_before_role_metadata_promotion(role):
    binding = {"image_model_selection_id": "ims_testmodel123"}
    with pytest.raises(ValueError, match="style_binding"):
        _revision(binding, role=role)
    saved = _revision(binding).model_dump(mode="json")
    saved["role_id"] = role
    with pytest.raises(ValueError, match="style_binding"):
        PromptComponentRevision.model_validate(saved)


def test_style_binding_rejected_on_fragments_when_created_or_rehydrated():
    binding = {"image_model_selection_id": "ims_testmodel123"}
    with pytest.raises(ValueError, match="style_binding"):
        _revision(binding, role=None, kind="fragment")
    saved = _revision(binding).model_dump(mode="json")
    saved.update(role_id=None, component_kind="fragment")
    with pytest.raises(ValueError, match="style_binding"):
        PromptComponentRevision.model_validate(saved)


@pytest.mark.parametrize("model", [PromptComponentRevisionInput, PromptComponentRevisionWire])
@pytest.mark.parametrize("binding", [
    {"image_model_selection_id": "ims_testmodel123", "runtime_path": "relative-path"},
    {"image_model_selection_id": "ims_testmodel123", "credential": "synthetic-value"},
    {"references": [{"asset_id": "ast_styleref123", "checksum": "b" * 64, "unknown": True}]},
])
def test_unknown_resource_fields_rejected_even_with_prompt_content(model, binding):
    with pytest.raises(ValueError):
        model(
            label="Unsafe", template_source="valid prompt", default_category="positive",
            metadata={"kind": "generic", "style_binding": binding},
        )


async def test_resource_only_same_model_style_reaches_worker_without_prompt_mutation(integrated):  # noqa: F811
    h = integrated
    row = await h.store.create_component(h.scope, {
        "role_id": "style", "namespace_path": "style/resource-success", "label": "Pinned model",
        "metadata": {"kind": "generic", "style_binding": {
            "image_model_selection_id": h.selection["image_model_selection_id"],
        }},
    }, idempotency_key="resource-success-component")
    result = await h.service.create(h.scope, h.request(styles=[{
        "component_id": row["component_id"], "component_revision_id": row["latest_revision_id"],
    }]))
    await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="resource-success-submit",
        accept_metered_generation=True,
    ))
    assert len(h.calls) == 1
    assert h.calls[0]["prompt"].count("fixed base") == 1
    assert "watercolor texture" not in h.calls[0]["prompt"]
    assert h.lineages[0]["style_comparison"]["style_component_id"] == row["component_id"]


@pytest.mark.parametrize("target", [
    "selection_seed", "negative_prompt", "nested_prompt", "unknown_style_field",
    "null_style", "duplicate_style_member", "member_checksum", "request_checksum",
])
async def test_worker_rejects_tampered_style_resources_and_closed_lineage(integrated, target):  # noqa: F811
    h = integrated
    result = await h.service.create(h.scope, h.request())
    await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="boundaries-style-submit",
        accept_metered_generation=True,
    ))
    payload = deepcopy(h.calls[0])
    payload["variation_lineage"] = deepcopy(h.lineages[0])
    lineage = payload["variation_lineage"]
    if target == "selection_seed":
        payload["image_selection"]["settings"]["seed"] = 1
    elif target == "negative_prompt":
        payload["negative_prompt"] += " changed"
    elif target == "nested_prompt":
        payload["generation_settings"]["prompt"] = "changed"
    elif target == "unknown_style_field":
        lineage["style_comparison"]["runtime_path"] = "relative-path"
    elif target == "null_style":
        lineage["style_comparison"] = None
    elif target == "duplicate_style_member":
        lineage["members"].append(deepcopy(next(
            member for member in lineage["members"] if member["role_id"] == "style"
        )))
    elif target == "member_checksum":
        next(member for member in lineage["members"] if member["role_id"] == "style")[
            "component_checksum"
        ] = "0" * 64
    else:
        lineage["style_comparison"]["canonical_request_checksum"] = "0" * 64
    with pytest.raises(ValueError):
        _variation_lineage(payload)


@pytest.mark.parametrize("field", ["generation_settings", "image_selection", "selection_settings"])
@pytest.mark.parametrize("invalid", [None, [], "invalid"])
async def test_malformed_style_setting_containers_are_quarantined(
    integrated, tmp_path, field, invalid,  # noqa: F811
):
    h = integrated
    result = await h.service.create(h.scope, h.request())
    await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="shape-style-submit",
        accept_metered_generation=True,
    ))
    payload = deepcopy(h.calls[0])
    payload["variation_lineage"] = deepcopy(h.lineages[0])
    queue = InMemoryRunQueue()
    created = await queue.create_run(h.scope, payload, idempotency_key="shape-worker-run")
    run_id = created.run.run_id
    assert _variation_lineage(created.run.request_json) == h.lineages[0]
    # ingressを通過して保存された後の不正rowを、再起動worker境界で検証する。
    stored = queue._runs[run_id].request_json
    if field == "selection_settings":
        stored["image_selection"]["settings"] = invalid
    else:
        stored[field] = invalid
    with pytest.raises(ValueError):
        _variation_lineage(stored)
    worker = StudioWorker(queue, object(), CasStorage(tmp_path / "cas"), h.scope,
                          WorkerConfig("wrk_style_boundary"))
    assert await worker.run_once() == run_id
    quarantined = await queue.get_run(h.scope, run_id)
    assert quarantined.status == RunStatus.QUARANTINED
    assert quarantined.quarantine_reason == "remote_manifest_invalid"
    assert await worker.run_once() is None
    assert not queue._output_versions


@pytest.mark.parametrize("pin_mode", ["omitted", "null", "pinned"])
async def test_saved_style_request_preserves_attested_owner_pin(
    integrated, tmp_path, pin_mode,  # noqa: F811
):
    h = integrated
    original_prepare = h.bridge.prepare_callback
    pin = {
        "artifact_id": "pdr_style_owner1", "revision_id": "prv_style_owner1",
        "revision_checksum": "a" * 64, "media": "image",
    }

    async def prepare(*args, **kwargs):
        prepared = await original_prepare(*args, **kwargs)
        # 本番prepareのimage Run形状を合成catalog IDだけで作る。
        prepared.update(purpose="image_generation", output_kind="image")
        prepared["image_selection"] = ImageExecutionSelection(
            image_model_selection_id=h.selection["image_model_selection_id"],
            engine_id="ien_synthetic123", family_id="ifm_synthetic123",
            model_id="imd_synthetic123", settings=prepared["generation_settings"],
        ).model_dump(mode="json")
        if pin_mode == "omitted":
            prepared.pop("creation_artifact_pin", None)
        else:
            prepared["creation_artifact_pin"] = pin if pin_mode == "pinned" else None
        return prepared

    h.bridge.prepare_callback = prepare
    result = await h.service.create(h.scope, h.request())
    await h.service.submit(h.scope, result["comparison_id"], StyleSubmit(
        cell_ids=[result["cells"][0]["cell_id"]], idempotency_key="owner-style-submit",
        accept_metered_generation=True,
    ))
    payload = deepcopy(h.calls[0])
    payload["variation_lineage"] = deepcopy(h.lineages[0])
    queue = InMemoryRunQueue()
    created = await queue.create_run(h.scope, payload, idempotency_key="owner-style-run")
    stored = created.run.request_json
    assert _variation_lineage(stored) == h.lineages[0]
    worker = StudioWorker(queue, object(), CasStorage(tmp_path / "cas"), h.scope,
                          WorkerConfig("wrk_style_owner"))
    manifest = await worker._manifest_for_run(created.run)
    assert manifest.provenance["variation"] == h.lineages[0]
    # 旧canonical requestはraw digestのままで、workerに互換bypassを設けない。
    assert h.lineages[0]["style_comparison"]["canonical_request_checksum"] == digest(h.calls[0])
    if pin_mode == "pinned":
        assert stored["creation_artifact_pin"] == pin
        tampered = deepcopy(stored)
        tampered["creation_artifact_pin"]["revision_checksum"] = "b" * 64
        with pytest.raises(ValueError, match="checksum"):
            _variation_lineage(tampered)
    else:
        assert "creation_artifact_pin" not in payload
        assert "creation_artifact_pin" not in stored

from __future__ import annotations

from types import SimpleNamespace

import pytest

from generation_studio.domain import (
    ImageExecutionSelection,
    ImageLoraSelectionSnapshot,
    MembershipRole,
    RunSnapshot,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_DMD_LORAS,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_DMD_SELECTION_ID,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_WORKFLOW,
)
from generation_studio.moss_image_workflows import (
    MOSS_IMAGE_RUNTIME_BINDINGS,
    build_moss_image_dmd_graph,
)

from apps.api.main import (
    _canonical_moss_image_settings,
    _catalog_lora_snapshots,
    _safe_image_generation_snapshot,
    prepare_canonical_image_run,
)
from apps.worker.runner import _is_moss_image_image_request


def _selection(profile) -> dict[str, object]:
    return {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": MOSS_IMAGE_FAMILY_ID,
        "model_id": profile.model_id,
        "image_model_selection_id": profile.selection_id,
        "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
        "settings": dict(profile.defaults),
    }


def test_dmd_canonical_settings_use_variant_default_and_preserve_disabled_state() -> None:
    latest = MOSS_IMAGE_DMD_LORAS[1]
    canonical = _canonical_moss_image_settings(
        {
            "generation_settings": {
                "lora_1_id": latest.adapter_id,
                "lora_1_enabled": False,
            }
        },
        _selection(MOSS_IMAGE_DMD_PROFILE),
    )

    assert canonical["steps"] == 8
    assert canonical["cfg"] == 1.0
    assert canonical["lora_1_id"] == latest.adapter_id
    assert canonical["lora_1_strength"] == 0.7
    assert canonical["lora_1_enabled"] is False


def test_dmd_canonical_rejects_cfg_zero_unknown_adapter_and_second_slot() -> None:
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    with pytest.raises(ValueError, match="exactly 8 steps and CFG 1"):
        _canonical_moss_image_settings(
            {"generation_settings": {"steps": 8, "cfg": 0}},
            selection,
        )
    with pytest.raises(ValueError, match="lora_invalid"):
        _canonical_moss_image_settings(
            {"generation_settings": {"steps": 8, "cfg": 1.0}},
            selection,
        )
    with pytest.raises(ValueError, match="not allowlisted"):
        _canonical_moss_image_settings(
            {"generation_settings": {"lora_1_id": "wad_unknown_dmd_12345678"}},
            selection,
        )
    with pytest.raises(ValueError, match="lora_invalid"):
        _canonical_moss_image_settings(
            {
                "generation_settings": {
                    "lora_1_id": MOSS_IMAGE_DMD_LORAS[0].adapter_id,
                    "lora_2_id": MOSS_IMAGE_DMD_LORAS[1].adapter_id,
                }
            },
            selection,
        )


def test_rehydrated_lora_rows_override_flattened_stale_values_and_empty_clears() -> None:
    option = MOSS_IMAGE_DMD_LORAS[1]
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    selection["lora_selections"] = []
    with pytest.raises(ValueError, match="lora_invalid"):
        _canonical_moss_image_settings(
            {
                "generation_settings": {
                    "lora_1_id": option.adapter_id,
                    "lora_1_strength": 0.7,
                    "lora_1_enabled": False,
                },
                "lora_1_id": option.adapter_id,
                "lora_1_enabled": False,
            },
            selection,
        )

    selection["lora_selections"] = [
        {"adapter_id": option.adapter_id, "strength": 0.7, "enabled": False}
    ]
    row_authority = _canonical_moss_image_settings(
        {
            "generation_settings": {
                "lora_1_id": MOSS_IMAGE_DMD_LORAS[0].adapter_id,
                "lora_1_strength": 1.0,
                "lora_1_enabled": True,
            }
        },
        selection,
    )
    assert row_authority["lora_1_id"] == option.adapter_id
    assert row_authority["lora_1_strength"] == 0.7
    assert row_authority["lora_1_enabled"] is False

    fallback = _canonical_moss_image_settings(
        {"generation_settings": {"lora_1_id": option.adapter_id}},
        {key: value for key, value in selection.items() if key != "lora_selections"},
    )
    assert fallback["lora_1_id"] == option.adapter_id
    assert fallback["lora_1_strength"] == 0.7


def test_base_sft_does_not_accept_dmd_lora_fields() -> None:
    with pytest.raises(ValueError, match="does not support LoRA"):
        _canonical_moss_image_settings(
            {
                "generation_settings": {
                    "lora_1_id": MOSS_IMAGE_DMD_LORAS[0].adapter_id,
                }
            },
            _selection(MOSS_IMAGE_PROFILE),
        )


def test_catalog_projection_allowlists_dmd_and_uses_variant_strength() -> None:
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    selection["lora_options"] = [{"adapter_id": MOSS_IMAGE_DMD_LORAS[1].adapter_id}]
    catalog = {"selections": [selection]}
    rows = _catalog_lora_snapshots(
        {"lora_1_id": MOSS_IMAGE_DMD_LORAS[1].adapter_id},
        catalog,
        MOSS_IMAGE_DMD_SELECTION_ID,
    )

    assert rows == ({"adapter_id": MOSS_IMAGE_DMD_LORAS[1].adapter_id, "strength": 0.7},)


def test_catalog_keeps_disabled_missing_dmd_adapter_but_fails_enabled_missing() -> None:
    option = MOSS_IMAGE_DMD_LORAS[1]
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    selection["lora_options"] = []
    catalog = {"selections": [selection]}

    assert _catalog_lora_snapshots(
        {"lora_1_id": option.adapter_id, "lora_1_enabled": False},
        catalog,
        MOSS_IMAGE_DMD_SELECTION_ID,
    ) == ({"adapter_id": option.adapter_id, "strength": 0.7, "enabled": False},)
    assert _catalog_lora_snapshots(
        {"lora_1_id": option.adapter_id},
        catalog,
        MOSS_IMAGE_DMD_SELECTION_ID,
    ) is None
    assert _catalog_lora_snapshots(
        {},
        catalog,
        MOSS_IMAGE_DMD_SELECTION_ID,
    ) is None


def test_dmd_graph_is_recognized_without_base_slg() -> None:
    request = {
        "image_selection": _selection(MOSS_IMAGE_DMD_PROFILE),
        "workflow_key": MOSS_IMAGE_WORKFLOW,
    }
    graph = build_moss_image_dmd_graph()

    assert "7" not in graph
    assert _is_moss_image_image_request(request, MOSS_IMAGE_RUNTIME_BINDINGS, graph)


@pytest.mark.asyncio
async def test_prepare_rehydrates_dmd_lora_rows_into_canonical_request(monkeypatch: pytest.MonkeyPatch) -> None:
    option = MOSS_IMAGE_DMD_LORAS[1]
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    selection["lora_selections"] = [{"adapter_id": option.adapter_id, "enabled": False}]

    async def _no_capabilities(_app_state):
        return None

    async def _no_workflow_refs(*_args, **_kwargs):
        return {}

    monkeypatch.setattr("apps.api.main._catalog_runtime_capabilities", _no_capabilities)
    monkeypatch.setattr("apps.api.main._ensure_image_workflow_refs", _no_workflow_refs)

    prepared = await prepare_canonical_image_run(
        SimpleNamespace(),
        ScopeContext(
            principal_id=opaque_id("prn"),
            session_id=opaque_id("ses"),
            workspace_id=opaque_id("wsp"),
            project_id=opaque_id("prj"),
            role=MembershipRole.OWNER,
        ),
        {
            "executor_kind": "comfy",
            "prompt": "a lantern",
            "image_selection": selection,
            "generation_settings": {},
            "input_asset_ids": [],
        },
    )

    assert prepared["generation_settings"]["steps"] == 8
    assert prepared["generation_settings"]["cfg"] == 1.0
    assert prepared["generation_settings"]["lora_1_id"] == option.adapter_id
    assert prepared["generation_settings"]["lora_1_strength"] == 0.7
    assert prepared["generation_settings"]["lora_1_enabled"] is False
    assert prepared["image_selection"]["lora_selections"][0]["enabled"] is False


@pytest.mark.asyncio
async def test_prepare_typed_default_rows_keep_legacy_flattened_lora_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    option = MOSS_IMAGE_DMD_LORAS[1]
    typed_selection = ImageExecutionSelection(
        image_model_selection_id=MOSS_IMAGE_DMD_SELECTION_ID,
        engine_id=MOSS_IMAGE_ENGINE_ID,
        family_id=MOSS_IMAGE_FAMILY_ID,
        model_id=MOSS_IMAGE_DMD_PROFILE.model_id,
        settings={**MOSS_IMAGE_DMD_PROFILE.defaults, "lora_1_id": option.adapter_id},
    )

    async def _resolve(_app_state, _selection_id, _settings=None, *, scope=None):
        del scope
        return typed_selection.model_dump(mode="python"), {}

    async def _no_capabilities(_app_state):
        return None

    async def _no_workflow_refs(*_args, **_kwargs):
        return {}

    monkeypatch.setattr("apps.api.main._resolve_image_selection", _resolve)
    monkeypatch.setattr("apps.api.main._catalog_runtime_capabilities", _no_capabilities)
    monkeypatch.setattr("apps.api.main._ensure_image_workflow_refs", _no_workflow_refs)

    prepared = await prepare_canonical_image_run(
        SimpleNamespace(),
        ScopeContext(
            principal_id=opaque_id("prn"),
            session_id=opaque_id("ses"),
            workspace_id=opaque_id("wsp"),
            project_id=opaque_id("prj"),
            role=MembershipRole.OWNER,
        ),
        {
            "executor_kind": "comfy",
            "prompt": "a lantern",
            "image_selection": typed_selection,
            "generation_settings": {},
            "input_asset_ids": [],
        },
    )

    assert prepared["generation_settings"]["lora_1_id"] == option.adapter_id
    assert prepared["generation_settings"]["lora_1_strength"] == 0.7
    assert prepared["generation_settings"]["lora_1_enabled"] is True


def _run(request: dict[str, object]) -> RunSnapshot:
    return RunSnapshot(
        run_id="run_moss_dmd_snapshot_01",
        principal_id="prn_moss_dmd_snapshot_01",
        workspace_id="wsp_moss_dmd_snapshot_01",
        project_id="prj_moss_dmd_snapshot_01",
        idempotency_key="moss-dmd-snapshot-01",
        request_digest="a" * 64,
        request_json=request,
        status=RunStatus.SUCCEEDED,
        purpose="image_generation",
        output_kind="image",
        executor_kind="comfy",
        manifest_id="man_moss_dmd_snapshot_01",
        output_version_id="outv_moss_dmd_snapshot_01",
        output_asset_ids=("ast_moss_dmd_snapshot_01",),
    )


def test_history_snapshot_keeps_disabled_dmd_row_and_omits_enabled_true() -> None:
    latest = MOSS_IMAGE_DMD_LORAS[1]
    selection = _selection(MOSS_IMAGE_DMD_PROFILE)
    selection["lora_selections"] = [
        {"adapter_id": latest.adapter_id, "strength": 0.7, "enabled": False}
    ]
    persisted_selection = {
        key: value for key, value in selection.items() if key != "workflow_binding"
    }
    run = _run(
        {
            "image_selection": persisted_selection,
            "generation_settings": {"steps": 8, "cfg": 1.0},
        }
    )
    manifest = {
        "manifest_id": run.manifest_id,
        "run_id": run.run_id,
        "scope": {"workspace_id": run.workspace_id, "project_id": run.project_id},
        "image_selection": persisted_selection,
    }

    snapshot = _safe_image_generation_snapshot(run, manifest)

    assert snapshot is not None
    assert snapshot.model_variant == "Dmd_8"
    assert snapshot.lora_selections[0].model_dump(mode="json")["enabled"] is False

    enabled = ImageLoraSelectionSnapshot(adapter_id=latest.adapter_id, strength=0.7)
    assert enabled.enabled is True
    assert "enabled" not in enabled.model_dump(mode="json")

"""Native H3 graph fallback for the Core reference-slot contract."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Self

import pytest
from generation_studio.core import DomainError, PostgresCoreStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_execution import validate_native_h3_graph_contract
from generation_studio.queue import InMemoryRunQueue

from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph, h3_native_t2va_graph


def _workflow(graph: dict[str, Any], definition: dict[str, Any] | None = None) -> Any:
    return SimpleNamespace(
        id="wfv_h3_native_refs",
        studio_definition_json=definition or {},
        compiled_graph_json=graph,
    )


def _binding_contract(graph: dict[str, Any], definition: dict[str, Any] | None = None) -> tuple[set[str], set[str], set[str]]:
    return PostgresCoreStore._workflow_binding_contract(_workflow(graph, definition), SimpleNamespace())


def test_native_ref2va_infers_flattened_dynamic_slots_even_when_unset() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_videos.ref_video_0": None,
            "ref_images.ref_image_0": None,
        }
    )

    _named, references, _capabilities = _binding_contract(graph)

    assert references == {"video_1", "picture_1"}


def test_native_ref2va_infers_audio_only_from_flattened_dynamic_audio_keys() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_video_audios.ref_video_audio_0": None,
            "ref_audios.ref_audio_1": None,
        }
    )

    _named, references, _capabilities = _binding_contract(graph)

    assert references == {"video_1", "picture_1", "audio_1", "audio_2"}


def test_native_ref2va_seeds_runtime_slots_when_register_drops_unconnected_keys() -> None:
    # The production register graph contains no ref_* keys after unconnected
    # dynamic-combo inputs are pruned, but the runtime binder creates these
    # first slots for a native Ref2VA node.
    _named, references, _capabilities = _binding_contract(h3_native_rf2va_graph())

    assert references == {"video_1", "picture_1"}


def test_native_ref2va_rejects_legacy_nested_dynamic_slots() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_videos": {"ref_video_0": None},
            "ref_images": {"ref_image_0": None},
            "ref_video_audios": {"ref_video_audio_0": None},
        }
    )

    errors = validate_native_h3_graph_contract(graph)
    _named, references, _capabilities = _binding_contract(graph)

    assert errors and "flattened dotted" in errors[0]
    assert references == set()


def test_explicit_semantic_reference_registry_wins_over_graph_fallback() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_videos.ref_video_0": None,
            "ref_images.ref_image_0": None,
            "ref_video_audios.ref_video_audio_0": None,
        }
    )

    _named, references, _capabilities = _binding_contract(graph, {"reference_slots": ["custom_reference"]})

    assert references == {"custom_reference"}


@pytest.mark.parametrize("registry_key, registry_value", [("reference_slots", []), ("reference_bindings", {})])
def test_empty_explicit_reference_registry_disables_graph_fallback(registry_key: str, registry_value: Any) -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_videos.ref_video_0": None,
            "ref_images.ref_image_0": None,
        }
    )

    _named, references, _capabilities = _binding_contract(graph, {registry_key: registry_value})

    assert references == set()


def test_native_graph_fallback_rejects_malformed_or_unknown_dynamic_keys() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            "ref_videos.ref_video_-1": None,
            "ref_videos.ref_video_00": None,
            "ref_images.ref_image_index": None,
            "ref_video_audios.ref_video_audio_": None,
            "ref_unknown.ref_video_0": None,
        }
    )

    _named, references, _capabilities = _binding_contract(graph)

    assert references == {"video_1", "picture_1"}


def test_native_graph_fallback_does_not_read_base_frames_or_dasiwa_graph() -> None:
    base = h3_native_t2va_graph()
    base["6"]["inputs"].update(
        {
            "first_frame": None,
            "last_frame": None,
            "ref_videos.ref_video_0": None,
            "ref_images.ref_image_0": None,
        }
    )
    assert _binding_contract(base)[1] == set()

    director = h3_native_rf2va_graph()
    director["director"] = {"class_type": "MiniMaxH3Director", "inputs": {}}
    director["6"]["inputs"].update({"ref_videos.ref_video_0": None, "ref_images.ref_image_0": None})
    assert _binding_contract(director)[1] == set()


class _RegistrySession:
    def __init__(self, workflow: Any, profile: Any) -> None:
        self.workflow = workflow
        self.profile = profile

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def scalar(self, statement: Any) -> Any:
        text = str(statement)
        if "render_profiles" in text:
            return self.profile
        if "workflow_versions" in text:
            return self.workflow
        return None


@pytest.mark.asyncio
async def test_validate_workflow_proposal_uses_inferred_native_reference_slots() -> None:
    graph = h3_native_rf2va_graph()
    workflow = _workflow(graph)
    profile = SimpleNamespace(
        id="rpf_h3_native_refs",
        workflow_version_id=workflow.id,
        enabled=True,
        verification="verified",
        capability_ids_json=[],
    )
    store = PostgresCoreStore(lambda: _RegistrySession(workflow, profile), InMemoryRunQueue())
    scope = ScopeContext(
        principal_id="prn_h3_native_refs",
        session_id="ses_h3_native_refs",
        workspace_id="wsp_h3_native_refs",
        project_id="prj_h3_native_refs",
        role=MembershipRole.OWNER,
    )
    request = {
        "workflow_version_id": workflow.id,
        "render_profile_id": profile.id,
        "operation": "generate",
        "named_inputs": {},
    }

    await store.validate_workflow_proposal(
        scope,
        {**request, "reference_bindings": {"video_1": "ast_video_00000001", "picture_1": "ast_picture_0001"}},
    )
    with pytest.raises(DomainError, match="reference binding"):
        await store.validate_workflow_proposal(
            scope,
            {**request, "reference_bindings": {"audio_1": "ast_audio_0000001"}},
        )

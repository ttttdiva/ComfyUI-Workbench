from collections.abc import Mapping, Sequence
from typing import Any
from types import SimpleNamespace

import pytest

from generation_studio.prompt_fragment_resolution import (
    PromptFragmentResolutionError,
    _checksum_matches,
    resolve_prompt_fragments,
)
from generation_studio.variation_program import (
    GenericComponentMetadata,
    PromptComponentKind,
    PromptComponentRevision,
    PromptComponentStatus,
    _sha,
)


WORKSPACE = "wsp_fragment_db01"
PROJECT = "prj_fragment_db01"


def _revision(*, component_id: str = "vpc_fragment01", revision_id: str = "vpcr_fragment01", allow_duplicate: bool = False) -> PromptComponentRevision:
    return PromptComponentRevision(
        component_revision_id=revision_id,
        component_id=component_id,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        revision=1,
        label="Colour choice",
        template_source="{red|blue}",
        default_category="positive",
        negative_template_source="low quality",
        component_kind=PromptComponentKind.FRAGMENT,
        namespace_path="snippets/colour",
        metadata=GenericComponentMetadata(mode="one-of-lines", allow_duplicate=allow_duplicate),
    )


def _component(*, component_id: str = "vpc_fragment01", status: str = "active") -> SimpleNamespace:
    return SimpleNamespace(
        component_id=component_id,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        component_kind="fragment",
        status=status,
        namespace_path="snippets/colour",
    )


def _reference(component_id: str = "vpc_fragment01", revision_id: str = "vpcr_fragment01") -> dict[str, str]:
    return {"component_id": component_id, "component_revision_id": revision_id}


def test_mapping_revision_compat_checksum_excludes_checksum_and_created_at() -> None:
    """A store projection must validate identically to its model projection."""

    revision = _nested_revision(
        component_id="vpc_checksum_map01",
        revision_id="vpcr_checksum_map01",
        namespace="snippets/checksum-map",
        source="mapping checksum",
    )
    unsigned = {
        key: value
        for key, value in revision.items()
        if key not in {"checksum", "created_at"}
    }
    revision["checksum"] = _sha(unsigned)

    assert _checksum_matches(revision) is True


def test_mapping_revision_checksum_does_not_trust_provided_value() -> None:
    revision = _nested_revision(
        component_id="vpc_checksum_map02",
        revision_id="vpcr_checksum_map02",
        namespace="snippets/checksum-map-tamper",
        source="original source",
    )
    unsigned = {
        key: value
        for key, value in revision.items()
        if key not in {"checksum", "created_at"}
    }
    revision["checksum"] = _sha(unsigned)
    assert _checksum_matches(revision) is True

    revision["template_source"] = "tampered source"

    assert _checksum_matches(revision) is False


def test_mapping_revision_created_at_is_not_checksum_semantic_input() -> None:
    revision = _nested_revision(
        component_id="vpc_checksum_map03",
        revision_id="vpcr_checksum_map03",
        namespace="snippets/checksum-created",
        source="stable content",
    )

    revision["created_at"] = "2026-08-28T00:00:00+00:00"
    unsigned = {
        key: value
        for key, value in revision.items()
        if key not in {"checksum", "created_at"}
    }
    revision["checksum"] = _sha(unsigned)

    assert _checksum_matches(revision) is True

    revision["created_at"] = "2026-08-29T12:34:56+00:00"

    assert _checksum_matches(revision) is True


def test_fragment_choice_is_server_deterministic_and_provenance_uses_parent_namespace() -> None:
    revision = _revision()
    component = _component()
    reference = _reference()
    first = resolve_prompt_fragments([reference], [revision], components=[component], workspace_id=WORKSPACE, project_id=PROJECT, master_seed=4)
    replay = resolve_prompt_fragments([reference], [revision], components=[component], workspace_id=WORKSPACE, project_id=PROJECT, master_seed=4)
    different_values = {
        resolve_prompt_fragments([reference], [revision], components=[component], workspace_id=WORKSPACE, project_id=PROJECT, master_seed=seed).positive
        for seed in range(20)
    }
    assert first.positive == replay.positive
    assert first.positive in {"red", "blue"}
    assert different_values == {"red", "blue"}
    assert first.provenance[0]["namespace"] == "snippets/colour"
    assert first.provenance[0]["component_revision_id"] == revision.component_revision_id
    assert first.negative == "low quality"


def test_fragment_identity_parent_status_and_duplicate_policy_fail_closed() -> None:
    revision = _revision()
    with pytest.raises(PromptFragmentResolutionError):
        resolve_prompt_fragments([_reference("vpc_other01")], [revision], components=[_component()], workspace_id=WORKSPACE, project_id=PROJECT)
    with pytest.raises(PromptFragmentResolutionError):
        resolve_prompt_fragments([_reference()], [revision], components=[_component(status="archived")], workspace_id=WORKSPACE, project_id=PROJECT)
    with pytest.raises(PromptFragmentResolutionError):
        resolve_prompt_fragments([_reference(), _reference()], [revision], components=[_component()], workspace_id=WORKSPACE, project_id=PROJECT)
    allowed = _revision(allow_duplicate=True)
    result = resolve_prompt_fragments([_reference(), _reference()], [allowed], components=[_component()], workspace_id=WORKSPACE, project_id=PROJECT)
    assert result.positive.count(",") == 1
    with pytest.raises(PromptFragmentResolutionError):
        resolve_prompt_fragments(
            [_reference(), _reference(revision_id="vpcr_fragment02")],
            [revision, _revision(revision_id="vpcr_fragment02")],
            components=[_component()],
            workspace_id=WORKSPACE,
            project_id=PROJECT,
        )


def _nested_revision(
    *,
    component_id: str,
    revision_id: str,
    namespace: str,
    source: str,
    revision: int = 1,
) -> dict[str, Any]:
    from generation_studio.variation_program import (
        PromptComponent,
        PromptComponentKind,
        PromptComponentRevision,
        PromptComponentRevisionInput,
    )

    stable = PromptComponent(
        component_id=component_id,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        component_kind=PromptComponentKind.FRAGMENT,
        namespace_path=namespace,
        status="active",
    )
    value = PromptComponentRevision.from_input(
        component=stable,
        revision_id=revision_id,
        revision=revision,
        input=PromptComponentRevisionInput(
            label=namespace,
            template_source=source,
            default_category="quality",
        ),
    )
    result = value.model_dump(mode="json")
    result["component_id"] = component_id
    result["component_revision_id"] = revision_id
    result["workspace_id"] = WORKSPACE
    result["project_id"] = PROJECT
    result["component_kind"] = "fragment"
    result["status"] = "active"
    result["namespace_path"] = namespace
    return result


def _nested_component(
    *,
    component_id: str,
    namespace: str,
    latest_revision: Mapping[str, Any],
    revisions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "component_id": component_id,
        "workspace_id": WORKSPACE,
        "project_id": PROJECT,
        "component_kind": "fragment",
        "status": "active",
        "namespace_path": namespace,
        "latest_revision_id": latest_revision["component_revision_id"],
        "latest_revision": dict(latest_revision),
        "revisions": [
            dict(item)
            for item in (revisions or (latest_revision,))
        ],
    }


def test_nested_fragment_revision_is_rendered_and_pinned() -> None:
    child = _nested_revision(
        component_id="vpc_nested_child01",
        revision_id="vpcr_nested_child01",
        namespace="snippets/child",
        source="nested blue",
    )
    parent = _nested_revision(
        component_id="vpc_nested_parent1",
        revision_id="vpcr_nested_parent1",
        namespace="snippets/parent",
        source="parent, __snippets/child__",
    )
    components = [
        _nested_component(
            component_id="vpc_nested_parent1",
            namespace="snippets/parent",
            latest_revision=parent,
        ),
        _nested_component(
            component_id="vpc_nested_child01",
            namespace="snippets/child",
            latest_revision=child,
        ),
    ]

    result = resolve_prompt_fragments(
        [{
            "component_id": "vpc_nested_parent1",
            "component_revision_id": "vpcr_nested_parent1",
        }],
        [parent, child],
        components=components,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        master_seed=7,
    )

    assert result.positive == "parent, nested blue"
    assert [
        item["component_revision_id"]
        for item in result.provenance
    ] == [
        "vpcr_nested_parent1",
        "vpcr_nested_child01",
    ]
    assert (
        result.provenance[1]["checksum"]
        == child["checksum"]
    )
    assert (
        result.provenance[1]["namespace"]
        == "snippets/child"
    )


def test_nested_revision_pin_survives_new_latest_for_reroll() -> None:
    child_v1 = _nested_revision(
        component_id="vpc_nested_child02",
        revision_id="vpcr_nested_child02v1",
        namespace="snippets/child2",
        source="old child",
        revision=1,
    )
    child_v2 = _nested_revision(
        component_id="vpc_nested_child02",
        revision_id="vpcr_nested_child02v2",
        namespace="snippets/child2",
        source="new child",
        revision=2,
    )
    parent = _nested_revision(
        component_id="vpc_nested_parent2",
        revision_id="vpcr_nested_parent2",
        namespace="snippets/parent2",
        source="parent, __snippets/child2__",
    )

    before_change = [
        _nested_component(
            component_id="vpc_nested_parent2",
            namespace="snippets/parent2",
            latest_revision=parent,
        ),
        _nested_component(
            component_id="vpc_nested_child02",
            namespace="snippets/child2",
            latest_revision=child_v1,
        ),
    ]
    initial = resolve_prompt_fragments(
        [{
            "component_id": "vpc_nested_parent2",
            "component_revision_id": "vpcr_nested_parent2",
        }],
        [parent, child_v1],
        components=before_change,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        master_seed=11,
    )
    child_pin = next(
        item
        for item in initial.provenance
        if item["component_revision_id"] == "vpcr_nested_child02v1"
    )

    after_change = [
        _nested_component(
            component_id="vpc_nested_parent2",
            namespace="snippets/parent2",
            latest_revision=parent,
        ),
        _nested_component(
            component_id="vpc_nested_child02",
            namespace="snippets/child2",
            latest_revision=child_v2,
            revisions=(child_v1, child_v2),
        ),
    ]

    unpinned = resolve_prompt_fragments(
        [{
            "component_id": "vpc_nested_parent2",
            "component_revision_id": "vpcr_nested_parent2",
        }],
        [parent, child_v1, child_v2],
        components=after_change,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        master_seed=11,
    )
    assert unpinned.positive == "parent, new child"

    rerolled = resolve_prompt_fragments(
        [{
            "component_id": "vpc_nested_parent2",
            "component_revision_id": "vpcr_nested_parent2",
        }],
        [parent, child_v1, child_v2],
        components=after_change,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        master_seed=12,
        pinned_revisions=[{
            "namespace_path": child_pin["namespace"],
            "component_id": child_pin["component_id"],
            "component_revision_id":
                child_pin["component_revision_id"],
            "component_checksum": child_pin["checksum"],
        }],
    )

    assert rerolled.positive == "parent, old child"
    nested = next(
        item
        for item in rerolled.provenance
        if item["namespace"] == "snippets/child2"
    )
    assert (
        nested["component_revision_id"]
        == "vpcr_nested_child02v1"
    )
    assert nested["checksum"] == child_v1["checksum"]


def test_nested_revision_is_deduped_by_revision_identity() -> None:
    child = _nested_revision(
        component_id="vpc_nested_child03",
        revision_id="vpcr_nested_child03",
        namespace="snippets/shared",
        source="shared",
    )
    parent = _nested_revision(
        component_id="vpc_nested_parent3",
        revision_id="vpcr_nested_parent3",
        namespace="snippets/parent3",
        source="__snippets/shared__, __snippets/shared__",
    )
    result = resolve_prompt_fragments(
        [{
            "component_id": "vpc_nested_parent3",
            "component_revision_id": "vpcr_nested_parent3",
        }],
        [parent, child],
        components=[
            _nested_component(
                component_id="vpc_nested_parent3",
                namespace="snippets/parent3",
                latest_revision=parent,
            ),
            _nested_component(
                component_id="vpc_nested_child03",
                namespace="snippets/shared",
                latest_revision=child,
            ),
        ],
        workspace_id=WORKSPACE,
        project_id=PROJECT,
    )

    assert result.positive == "shared, shared"
    assert [
        item["component_revision_id"]
        for item in result.provenance
    ].count("vpcr_nested_child03") == 1

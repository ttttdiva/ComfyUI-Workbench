"""Storyboard Character Apply の原子性に絞った合成テスト。

このファイルはHTTPのplan/apply境界と、scope付きCatalog/Prompt Libraryの
最小fakeだけを使う。実PostgreSQL、runtime、provider、ComfyUI、GPUには接続
しない。副作用を作った後に失敗するfakeを使い、Applyの再読込状態で
Character/Componentが残らないことを検証する。
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Mapping

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.character_catalog import CatalogError, InMemoryCharacterCatalogStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.sequence_postgres import PostgresSequenceService
from generation_studio.storyboard_planner import (
    STORYBOARD_PLANNER_CONTRACT_VERSION,
    StoryboardCharacterProposal,
    StoryboardCharacterResolution,
    StoryboardPlannerProposal,
    apply_storyboard_proposal_to_service_async,
)
from generation_studio.variation_program_postgres import (
    InMemoryPromptProgramStore,
    PromptProgramConflict,
)

from apps.api.sequence_routes import create_sequence_router


def _scope(label: str = "atomic") -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_storyboard_atomic_{label}",
        session_id=f"ses_storyboard_atomic_{label}",
        workspace_id=f"wsp_storyboard_atomic_{label}",
        project_id=f"prj_storyboard_atomic_{label}",
        role=MembershipRole.OWNER,
    )


def _service(sequence_id: str = "seq_storyboard_atomic") -> tuple[SequenceService, object]:
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": sequence_id,
            "image_model_selection_id": "ims_storyboard_atomic",
            "character_id": None,
            "character": {},
            "items": [
                {
                    "item_id": "sqi_storyboard_atomic_1",
                    "title": "Original",
                    "description": "Original scene",
                    "visual_prompt": "original scene",
                }
            ],
        }
    )
    return service, sequence


def _proposal(
    sequence: object,
    *,
    proposal_id: str = "sbp_storyboard_atomic",
    resolution: StoryboardCharacterResolution | Mapping[str, object] | None = None,
    character_proposal: StoryboardCharacterProposal | Mapping[str, object] | None = None,
    context: Mapping[str, object] | None = None,
) -> StoryboardPlannerProposal:
    return StoryboardPlannerProposal.model_validate(
        {
            "proposal_id": proposal_id,
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": sequence.id,
            "base_revision": sequence.revision,
            "requested_scene_count": 1,
            "direction": "atomic character scene",
            "context": context or {},
            "character_resolution": resolution,
            "character_proposal": character_proposal,
            "scenes": [
                {
                    "ordinal": 1,
                    "title": "Window",
                    "description": "The character looks toward a quiet window.",
                    "dynamic_tags": ["standing", "window"],
                    "pose_action": "looking outside",
                    "expression": "calm",
                    "composition_camera": "medium shot",
                    "environment_background": "studio",
                    "negative_delta": ["watermark"],
                    "placement": "center",
                }
            ],
        }
    )


class _Catalog:
    """Small scope-aware fake used for route-level tests."""

    def __init__(self, *, rows: list[dict[str, object]] | None = None) -> None:
        self.rows = rows or []
        self.created: dict[str, dict[str, object]] = {}
        self.create_calls = 0
        self.delete_calls = 0

    async def list_characters(self, scope: ScopeContext, **_kwargs: object) -> dict[str, object]:
        scoped = [row for row in self.rows if row.get("workspace_id", scope.workspace_id) == scope.workspace_id]
        return {"items": copy.deepcopy(scoped), "total": len(scoped)}

    async def get_character(self, scope: ScopeContext, character_id: str) -> dict[str, object]:
        for row in self.rows + list(self.created.values()):
            if row.get("character_id") == character_id and row.get("workspace_id", scope.workspace_id) == scope.workspace_id:
                return copy.deepcopy(row)
        error = CatalogError("catalog_character_not_found", "missing", 404)
        raise error

    async def create_character(
        self,
        scope: ScopeContext,
        payload: Mapping[str, object],
        *,
        idempotency_key: str,
    ) -> dict[str, object]:
        self.create_calls += 1
        character_id = f"ccc_atomic_{self.create_calls}"
        row = {
            "character_id": character_id,
            "workspace_id": scope.workspace_id,
            "name": str(payload["name"]),
            "canonical_tag": str(payload["canonical_tag"]),
            "ja_aliases": list(payload.get("ja_aliases", ())),
            "works": [],
            "idempotency_key": idempotency_key,
        }
        self.created[character_id] = row
        return copy.deepcopy(row)

    async def get_character_in_session(
        self, scope: ScopeContext, character_id: str, *, session: object
    ) -> dict[str, object]:
        del session
        return await self.get_character(scope, character_id)

    async def create_character_in_session(
        self,
        scope: ScopeContext,
        payload: Mapping[str, object],
        *,
        idempotency_key: str,
        session: object,
    ) -> dict[str, object]:
        del session
        return await self.create_character(scope, payload, idempotency_key=idempotency_key)

    async def delete_character(self, scope: ScopeContext, character_id: str) -> None:
        self.delete_calls += 1
        row = self.created.get(character_id)
        if row is not None and row.get("workspace_id") == scope.workspace_id:
            self.created.pop(character_id, None)


class _Components(InMemoryPromptProgramStore):
    """Prompt Library fake with a visible compensation hook."""

    def __init__(self, *, fail_after_create: bool = False) -> None:
        super().__init__()
        self.fail_after_create = fail_after_create
        self.create_calls = 0
        self.delete_calls = 0

    async def create_component(self, scope: ScopeContext, payload: object, *, idempotency_key: str | None = None):
        self.create_calls += 1
        result = await super().create_component(scope, payload, idempotency_key=idempotency_key)
        if self.fail_after_create:
            raise RuntimeError("synthetic component failure after durable write")
        return result

    async def delete_component(self, scope: ScopeContext, component_id: str) -> None:
        self.delete_calls += 1
        raw = self._components.get(component_id)
        if raw is None or raw.get("workspace_id") != scope.workspace_id or raw.get("project_id") != scope.project_id:
            return
        self._components.pop(component_id, None)
        for revision_id in self._component_revision_ids.pop(component_id, []):
            self._component_revisions.pop(revision_id, None)

    async def list_components_in_session(
        self,
        scope: ScopeContext,
        *,
        role_id: str | None = None,
        status: str | None = None,
        namespace_prefix: str | None = None,
        component_kind: str | None = None,
        include_revisions: bool = True,
        session: object,
    ):
        del session
        return await self.list_components(
            scope,
            role_id=role_id,
            status=status,
            namespace_prefix=namespace_prefix,
            component_kind=component_kind,
            include_revisions=include_revisions,
        )

    async def create_component_in_session(
        self,
        scope: ScopeContext,
        payload: object,
        *,
        idempotency_key: str | None = None,
        session: object,
    ):
        del session
        return await self.create_component(scope, payload, idempotency_key=idempotency_key)


class _CatalogCreateThenFail(_Catalog):
    async def create_character(self, scope: ScopeContext, payload: Mapping[str, object], *, idempotency_key: str):
        result = await super().create_character(scope, payload, idempotency_key=idempotency_key)
        raise RuntimeError(f"synthetic catalog failure after durable write: {result['character_id']}")


class _TransactionalSession:
    """Minimal caller-owned transaction used by the Postgres adapter seam."""

    def __init__(self, resources: tuple[object, ...]) -> None:
        self.resources = resources
        self.snapshots = [self._snapshot(resource) for resource in resources]

    @staticmethod
    def _snapshot(resource: object) -> object:
        if hasattr(resource, "snapshot_state"):
            return resource.snapshot_state()
        return copy.deepcopy(getattr(resource, "__dict__", {}))

    @staticmethod
    def _restore(resource: object, snapshot: object) -> None:
        if hasattr(resource, "restore_state"):
            resource.restore_state(snapshot)
            return
        state = getattr(resource, "__dict__", None)
        if isinstance(state, dict) and isinstance(snapshot, Mapping):
            state.clear()
            state.update(copy.deepcopy(dict(snapshot)))

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, _traceback):
        if exc_type is not None:
            for resource, snapshot in zip(self.resources, self.snapshots, strict=True):
                self._restore(resource, snapshot)
        return False

    def begin(self):
        return self


class _TransactionalSessionFactory:
    def __init__(self, resources: tuple[object, ...]) -> None:
        self.resources = resources

    def __call__(self) -> _TransactionalSession:
        return _TransactionalSession(self.resources)


def _resource_snapshot(resource: object) -> dict[str, object]:
    if isinstance(resource, _Catalog):
        return {
            "rows": copy.deepcopy(resource.rows),
            "created": copy.deepcopy(resource.created),
            "create_calls": resource.create_calls,
            "delete_calls": resource.delete_calls,
        }
    if isinstance(resource, _Components):
        return {
            "components": copy.deepcopy(resource._components),
            "revisions": copy.deepcopy(resource._component_revisions),
            "revision_ids": copy.deepcopy(resource._component_revision_ids),
            "idempotency": copy.deepcopy(resource._idempotency),
            "create_calls": resource.create_calls,
            "delete_calls": resource.delete_calls,
        }
    raise TypeError(type(resource).__name__)


def _resource_restore(resource: object, snapshot: Mapping[str, object]) -> None:
    if isinstance(resource, _Catalog):
        resource.rows = copy.deepcopy(snapshot["rows"])
        resource.created = copy.deepcopy(snapshot["created"])
        resource.create_calls = int(snapshot["create_calls"])
        resource.delete_calls = int(snapshot["delete_calls"])
        return
    if isinstance(resource, _Components):
        resource._components = copy.deepcopy(snapshot["components"])
        resource._component_revisions = copy.deepcopy(snapshot["revisions"])
        resource._component_revision_ids = copy.deepcopy(snapshot["revision_ids"])
        resource._idempotency = copy.deepcopy(snapshot["idempotency"])
        resource.create_calls = int(snapshot["create_calls"])
        resource.delete_calls = int(snapshot["delete_calls"])
        return
    raise TypeError(type(resource).__name__)


_Catalog.snapshot_state = _resource_snapshot  # type: ignore[attr-defined]
_Catalog.restore_state = _resource_restore  # type: ignore[attr-defined]
_Components.snapshot_state = _resource_snapshot  # type: ignore[attr-defined]
_Components.restore_state = _resource_restore  # type: ignore[attr-defined]


def _atomic_postgres_view(sequence: object, resources: tuple[object, ...]) -> PostgresSequenceService:
    view = PostgresSequenceService(_TransactionalSessionFactory(resources)).for_scope(_scope("atomic"))

    async def no_load(_scope: ScopeContext) -> None:
        return None

    async def no_persist(*_args, **_kwargs) -> None:
        return None

    view._load_scope = no_load  # type: ignore[method-assign]
    view._persist = no_persist  # type: ignore[method-assign]
    # ``create_sequence_router`` normally binds a root adapter to the auth
    # scope. This view is already bound to the synthetic scope; disable the
    # binder on the test double so it cannot discard the patched seams.
    view.for_scope = None  # type: ignore[method-assign]
    view.with_scope = None  # type: ignore[method-assign]
    view._service.save(sequence)
    return view


class _GuardedAtomicService:
    """Route double that rejects scoped ``get`` re-entry from the callback."""

    def __init__(self, sequence: object) -> None:
        self.inner = SequenceService(store=InMemorySequenceStore())
        self.inner.save(sequence)
        self.in_atomic = False
        self.callback_calls = 0

    def get(self, sequence_id: str):
        if self.in_atomic:
            raise AssertionError("atomic Character callback re-entered scoped service.get")
        return self.inner.get(sequence_id)

    async def apply_storyboard_proposal_atomic(self, sequence_id: str, proposal: object, **kwargs: object):
        self.in_atomic = True
        try:
            current = self.inner.get(sequence_id)
            factory = kwargs.pop("character_update_factory")
            self.callback_calls += 1
            character_update = factory(object(), current)
            if hasattr(character_update, "__await__"):
                character_update = await character_update
            return await apply_storyboard_proposal_to_service_async(
                self.inner,
                sequence_id,
                proposal,
                **kwargs,
                character_update=character_update,
            )
        finally:
            self.in_atomic = False


def _app(
    service: SequenceService,
    planner: object,
    catalog: object,
    components: object,
    *,
    scope_label: str = "atomic",
) -> FastAPI:
    scope = _scope(scope_label)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=planner,
            character_catalog_store=catalog,
            character_component_store=components,
        )
    )
    return app


def _missing_proposal(sequence: object) -> StoryboardPlannerProposal:
    proposed = StoryboardCharacterProposal(
        name="Atomic heroine",
        aliases=("atomic heroine",),
        canonical_tag="atomic_heroine",
        positive_prompt="atomic heroine, silver hair, blue coat",
        negative_prompt="text, watermark",
    )
    return _proposal(
        sequence,
        resolution=StoryboardCharacterResolution(
            status="missing",
            query="Atomic heroine",
            proposed_character=proposed,
        ),
        character_proposal=proposed,
    )


class _Planner:
    def __init__(self, factory):
        self.factory = factory

    def plan(self, sequence, *, context, **_kwargs):
        return self.factory(sequence, context)


def _plan_and_apply(client: TestClient, sequence_id: str, *, scope_label: str, key: str):
    planned = client.post(
        f"/api/v1/sequences/{sequence_id}/storyboard/plan",
        json={"characterQuery": "Atomic heroine", "direction": "new scene", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    checksum = planned.json()["proposal_checksum"]
    applied = client.post(
        f"/api/v1/sequences/{sequence_id}/storyboard/plans/sbp_storyboard_atomic/apply",
        json={"expectedProposalChecksum": checksum, "operation_idempotency_key": key},
    )
    return planned, applied


def test_apply_transaction_success_looks_up_missing_character_and_persists_one_identity() -> None:
    _domain_service, sequence = _service("seq_atomic_success")
    catalog = _Catalog()
    components = _Components()
    service = _atomic_postgres_view(sequence, (catalog, components))
    planner = _Planner(lambda current, context: _missing_proposal(current))
    client = TestClient(_app(service, planner, catalog, components))

    planned, applied = _plan_and_apply(client, sequence.id, scope_label="atomic", key="atomic-success-01")

    assert planned.status_code == 201
    assert applied.status_code == 200, applied.text
    current = asyncio.run(service.get(sequence.id))
    assert current is not None
    assert current.character_id == "ccc_atomic_1"
    refs = current.character.get("prompt_component_refs", ())
    assert len(refs) == 1
    assert refs[0]["component_id"].startswith("vpc_")
    assert len(catalog.created) == 1
    rows = asyncio.run(
        components.list_components(
            _scope("atomic"),
            role_id="character",
            namespace_prefix="character-catalog/ccc_atomic_1",
            include_revisions=True,
        )
    )
    assert len(rows) == 1
    assert rows[0]["component_id"] == refs[0]["component_id"]


def test_apply_transaction_success_looks_up_existing_character_and_componentizes_once() -> None:
    _domain_service, sequence = _service("seq_atomic_lookup")
    scope = _scope("atomic")
    catalog = _Catalog(
        rows=[
            {
                "character_id": "char_lookup_atomic",
                "workspace_id": scope.workspace_id,
                "name": "Lookup heroine",
                "canonical_tag": "lookup_heroine",
                "ja_aliases": [],
                "works": [
                    {
                        "work_id": "work_lookup_atomic",
                        "name": "Lookup work",
                        "canonical_tag": "lookup_work",
                    }
                ],
            }
        ]
    )
    components = _Components()
    service = _atomic_postgres_view(sequence, (catalog, components))
    planner = _Planner(lambda current, context: _proposal(current, context=context))
    client = TestClient(_app(service, planner, catalog, components))

    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={
            "characterId": "char_lookup_atomic",
            "characterQuery": "Lookup heroine",
            "direction": "reuse the selected Character",
            "scene_count": 1,
        },
    )
    assert planned.status_code == 201, planned.text
    checksum = planned.json()["proposal_checksum"]
    before_apply = asyncio.run(
        components.list_components(
            scope,
            role_id="character",
            namespace_prefix="character-catalog/char_lookup_atomic",
            include_revisions=True,
        )
    )
    assert before_apply == ()

    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_storyboard_atomic/apply",
        json={"expectedProposalChecksum": checksum, "operation_idempotency_key": "atomic-lookup-01"},
    )
    assert applied.status_code == 200, applied.text
    current = asyncio.run(service.get(sequence.id))
    assert current is not None
    assert current.character_id == "char_lookup_atomic"
    refs = current.character.get("identity_component_refs", ())
    assert len(refs) == 1
    assert refs[0]["component_revision_id"].startswith("vpcr_")
    rows = asyncio.run(
        components.list_components(
            scope,
            role_id="character",
            namespace_prefix="character-catalog/char_lookup_atomic/work_lookup_atomic",
            include_revisions=True,
        )
    )
    assert len(rows) == 1
    assert rows[0]["component_id"] == refs[0]["component_id"]
    assert components.create_calls == 1


def test_stale_sequence_cas_rolls_back_catalog_and_component_side_effects() -> None:
    _domain_service, sequence = _service("seq_atomic_stale")
    catalog = _Catalog()
    components = _Components()
    service = _atomic_postgres_view(sequence, (catalog, components))
    original_update = service._service.update
    raced = False

    def race_update(sequence_id: str, payload: Mapping[str, object]):
        nonlocal raced
        if payload.get("_storyboard_update_origin") == "planner" and not raced:
            raced = True
            current = service._service.get(sequence_id)
            assert current is not None
            original_update(sequence_id, {"revision": current.revision, "summary": "concurrent writer won"})
        return original_update(sequence_id, payload)

    service._service.update = race_update  # type: ignore[method-assign]
    client = TestClient(_app(service, _Planner(lambda current, context: _missing_proposal(current)), catalog, components))

    _planned, applied = _plan_and_apply(client, sequence.id, scope_label="atomic", key="atomic-stale-01")

    assert applied.status_code == 409, applied.text
    assert applied.json()["detail"]["code"] == "sequence_revision_conflict"
    current = asyncio.run(service.get(sequence.id))
    assert current is not None
    # The synthetic competing write happens inside the same caller-owned
    # transaction; rollback restores the pre-Apply cache as a real DB rollback
    # would leave the next read at the last committed snapshot.
    assert current.summary == sequence.summary
    assert current.revision == sequence.revision
    assert current.character_id is None
    assert current.character == {}
    assert catalog.created == {}
    assert components._components == {}


def test_catalog_failure_after_write_rolls_back_catalog_and_sequence() -> None:
    _domain_service, sequence = _service("seq_atomic_catalog_failure")
    catalog = _CatalogCreateThenFail()
    components = _Components()
    service = _atomic_postgres_view(sequence, (catalog, components))
    client = TestClient(_app(service, _Planner(lambda current, context: _missing_proposal(current)), catalog, components))

    _planned, applied = _plan_and_apply(client, sequence.id, scope_label="atomic", key="atomic-catalog-fail-01")

    assert applied.status_code == 503, applied.text
    assert applied.json()["detail"]["code"] == "assistant_provider_unavailable"
    current = asyncio.run(service.get(sequence.id))
    assert current is not None
    assert current.revision == sequence.revision
    assert current.character_id is None
    assert catalog.created == {}
    assert components._components == {}


def test_component_failure_after_write_rolls_back_component_catalog_and_sequence() -> None:
    _domain_service, sequence = _service("seq_atomic_component_failure")
    catalog = _Catalog()
    components = _Components(fail_after_create=True)
    service = _atomic_postgres_view(sequence, (catalog, components))
    client = TestClient(_app(service, _Planner(lambda current, context: _missing_proposal(current)), catalog, components))

    _planned, applied = _plan_and_apply(client, sequence.id, scope_label="atomic", key="atomic-component-fail-01")

    assert applied.status_code == 503, applied.text
    assert applied.json()["detail"]["code"] == "assistant_provider_unavailable"
    current = asyncio.run(service.get(sequence.id))
    assert current is not None
    assert current.revision == sequence.revision
    assert current.character_id is None
    assert catalog.created == {}
    assert components._components == {}
    assert components._component_revisions == {}
    assert components._component_revision_ids == {}
    assert components._idempotency == {}


def test_catalog_create_idempotency_replays_by_scope_and_rejects_different_payload() -> None:
    store = InMemoryCharacterCatalogStore()
    payload = {"name": "Aoi", "canonical_tag": "aoi", "ja_aliases": ["葵"]}
    key = "catalog-atomic-01"

    first = asyncio.run(store.create_character(_scope("scope-a"), payload, idempotency_key=key))
    replay = asyncio.run(store.create_character(_scope("scope-a"), payload, idempotency_key=key))
    other_scope = asyncio.run(store.create_character(_scope("scope-b"), payload, idempotency_key=key))

    assert first["character_id"] == replay["character_id"]
    assert replay["replayed"] is True
    assert other_scope["character_id"] != first["character_id"]
    with pytest.raises(CatalogError) as error:
        asyncio.run(
            store.create_character(
                _scope("scope-a"),
                {**payload, "canonical_tag": "aoi_changed"},
                idempotency_key=key,
            )
        )
    assert error.value.code == "catalog_idempotency_conflict"


def test_manual_character_path_does_not_require_catalog_or_component_transaction() -> None:
    service, sequence = _service("seq_atomic_manual")
    manual_character = {
        "name": "Manual heroine",
        "positive_prompt": "manual heroine, red scarf",
        "negative_prompt": "text",
    }
    updated = service.update_character(
        sequence.id,
        manual_character,
        character_id="char_manual_atomic",
        revision=sequence.revision,
    )
    planner = _Planner(lambda current, context: _proposal(current, context=context))
    client = TestClient(_app(service, planner, catalog=None, components=None))
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "manual scene", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_storyboard_atomic/apply",
        json={"expectedProposalChecksum": planned.json()["proposal_checksum"]},
    )
    assert applied.status_code == 200, applied.text
    current = service.get(sequence.id)
    assert current is not None
    assert current.character_id == updated.character_id
    assert current.character["positive_prompt"] == "manual heroine, red scarf"
    assert current.items[0].visual_prompt == "standing, window, looking outside, calm, medium shot, studio"


def test_atomic_callback_uses_supplied_snapshot_without_scoped_get_reentry() -> None:
    service, sequence = _service("seq_atomic_callback")
    scope = _scope("atomic")
    components = _Components()
    component = asyncio.run(
        components.create_component(
            scope,
            {
                "component_kind": "selectable",
                "role_id": "character",
                "namespace_path": "saved/manual-atomic",
                "label": "Manual heroine",
                "template_source": "manual heroine",
                "default_category": "positive",
                "positive_segments": [
                    {
                        "segment_key": "default",
                        "category": "positive",
                        "template_source": "manual heroine",
                    }
                ],
                "metadata": {"kind": "character"},
            },
            idempotency_key="seed-manual-atomic-component",
        )
    )
    manual_refs = [
        {
            "component_id": component["component_id"],
            "component_revision_id": component["latest_revision_id"],
            "checksum": component["latest_revision"]["checksum"],
            "role": "character",
        }
    ]
    sequence = service.update(
        sequence.id,
        {
            "revision": sequence.revision,
            "character_id": "char_manual_atomic",
            "character": {
                "name": "Manual heroine",
                "positive_prompt": "manual heroine",
                "prompt_component_refs": manual_refs,
            },
        },
    )
    guarded = _GuardedAtomicService(sequence)
    resolution = StoryboardCharacterResolution(
        status="matched",
        query="Manual heroine",
        character_id="char_manual_atomic",
        reason="same-scope persisted identity",
    )
    planner = _Planner(
        lambda current, context: _proposal(
            current,
            resolution=resolution,
            context={
                "character_id": "char_manual_atomic",
                "character_name": "Manual heroine",
                "base_positive": "manual heroine",
                "identity_component_refs": manual_refs,
            },
        )
    )
    client = TestClient(_app(guarded, planner, catalog=None, components=components))
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "reuse manual identity", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_storyboard_atomic/apply",
        json={"expectedProposalChecksum": planned.json()["proposal_checksum"]},
    )
    assert applied.status_code == 200, applied.text
    assert guarded.callback_calls == 1
    assert guarded.in_atomic is False


def test_component_namespace_concurrent_create_keeps_one_winner() -> None:
    async def scenario() -> None:
        store = InMemoryPromptProgramStore()
        scope = _scope("namespace")
        payload = {
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "character-catalog/char_namespace_atomic/work_namespace_atomic",
            "label": "Namespace heroine",
            "template_source": "",
            "default_category": "positive",
            "positive_segments": [{"segment_key": "character", "category": "positive", "template_source": "namespace heroine"}],
            "metadata": {"kind": "character"},
        }

        results = await asyncio.gather(
            store.create_component(scope, payload, idempotency_key="namespace-create-a"),
            store.create_component(scope, payload, idempotency_key="namespace-create-b"),
            return_exceptions=True,
        )
        assert sum(not isinstance(result, BaseException) for result in results) == 1
        assert sum(isinstance(result, PromptProgramConflict) for result in results) == 1
        rows = await store.list_components(scope, namespace_prefix="character-catalog/char_namespace_atomic")
        assert len(rows) == 1

    asyncio.run(scenario())


def test_component_bulk_namespace_failure_rolls_back_partial_components() -> None:
    class FailAfterFirst(InMemoryPromptProgramStore):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        async def create_component(self, scope, payload, *, idempotency_key=None):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("synthetic namespace transaction failure")
            return await super().create_component(scope, payload, idempotency_key=idempotency_key)

    async def scenario() -> None:
        store = FailAfterFirst()
        scope = _scope("namespace-rollback")
        payloads = [
            {
                "component_kind": "selectable",
                "role_id": "character",
                "namespace_path": f"character-catalog/char_namespace_atomic/work_{index}",
                "label": f"Namespace heroine {index}",
                "template_source": "",
                "default_category": "positive",
                "positive_segments": [{"segment_key": "character", "category": "positive", "template_source": f"heroine {index}"}],
                "metadata": {"kind": "character"},
            }
            for index in (1, 2)
        ]
        with pytest.raises(RuntimeError, match="namespace transaction failure"):
            await store.bulk_create_components(scope, payloads, idempotency_key="namespace-bulk-rollback-01")
        assert await store.list_components(scope, namespace_prefix="character-catalog/char_namespace_atomic") == ()
        assert store._components == {}
        assert store._component_revisions == {}
        assert store._component_revision_ids == {}
        assert store._idempotency == {}

    asyncio.run(scenario())

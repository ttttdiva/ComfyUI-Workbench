from __future__ import annotations

import asyncio
from copy import deepcopy
from types import MethodType, SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.core import DomainError, InMemoryCoreStore, PostgresCoreStore
from generation_studio.domain import GalleryItem
from generation_studio.llm import (
    InMemoryPromptStore,
    InvalidProposal,
    PostgresPromptStore,
)
from generation_studio.queue import InMemoryRunQueue
from tests.review_contract.test_f50_regressions import _prompt_fixture, _scope


class RestartProjectionStore(InMemoryPromptStore):
    """Process-empty fake whose immutable projections stand in for DB rows."""

    def __init__(self, persisted_draft: Any):
        super().__init__()
        self.persisted_draft = persisted_draft.model_copy(deep=True)
        self.persisted_revisions = {
            revision.revision_id: revision.model_copy(deep=True)
            for revision in persisted_draft.revisions
        }

    async def get_draft(self, scope: Any, draft_id: str) -> Any:
        if draft_id != self.persisted_draft.draft_id:
            raise KeyError("prompt draft not found")
        self._check_scope(scope, self.persisted_draft.workspace_id, self.persisted_draft.project_id)
        draft = self.persisted_draft.model_copy(deep=True)
        self.drafts[draft_id] = draft
        self.revisions.update({key: value.model_copy(deep=True) for key, value in self.persisted_revisions.items()})
        return draft

    async def get_revision(self, scope: Any, revision_id: str) -> Any:
        revision = self.persisted_revisions.get(revision_id)
        if revision is None:
            raise KeyError("prompt revision not found")
        await self.get_draft(scope, revision.draft_id)
        return revision.model_copy(deep=True)

    async def reuse_revision(self, scope: Any, revision_id: str, **kwargs: Any) -> Any:
        revision = await self.get_revision(scope, revision_id)
        self.revisions[revision_id] = revision
        return await super().reuse_revision(scope, revision_id, **kwargs)


def test_restart_api_artifact_projection_does_not_depend_on_process_cache() -> None:
    _source, scope, persisted_draft = asyncio.run(_prompt_fixture())
    restarted = RestartProjectionStore(persisted_draft)
    assert restarted.drafts == {} and restarted.revisions == {}

    with TestClient(create_app(scope=scope, llm_store=restarted)) as client:
        response = client.get(f"/api/v1/assistant/artifacts/{persisted_draft.draft_id}")
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["artifact_id"] == persisted_draft.draft_id
    assert payload["current_revision_id"] == persisted_draft.current_revision_id
    assert payload["current_revision_checksum"]
    assert "kind" not in payload["current_revision"]["canonical_prompt"]


@pytest.mark.asyncio
async def test_provider_cancel_failure_never_masks_authoritative_cancel_state() -> None:
    source, scope, _draft = await _prompt_fixture()
    job = next(iter(source.jobs.values()))
    row = SimpleNamespace(
        id=job.job_id,
        workspace_id=job.workspace_id,
        project_id=job.project_id,
        principal_id=job.principal_id,
        request_json=job.request.model_dump(mode="json"),
        provider_id=job.provider_id,
        model_id=job.model_id,
        system_instruction_id=job.system_instruction_id,
        few_shot_set_id=job.few_shot_set_id,
        output_format_id=job.output_format_id,
        request_digest=job.request_digest,
        purpose=job.purpose,
        media=job.request.media,
        status="running",
        error_code=None,
        cancel_requested=False,
        provider_generation_id="gen_aaaaaaaaaaaa",
        output_json=None,
        cancellation_requested_at=None,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )

    class CancelSession:
        def __init__(self) -> None:
            self.commits = 0

        async def __aenter__(self) -> "CancelSession":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        async def scalar(self, _statement: Any) -> Any:
            return row

        async def commit(self) -> None:
            self.commits += 1

    sessions: list[CancelSession] = []

    def factory() -> CancelSession:
        session = CancelSession()
        sessions.append(session)
        return session

    store = PostgresPromptStore(factory, providers=source.providers)

    async def provider_abort_fails(_provider_id: str, _model_id: str, _generation_id: str) -> None:
        raise RuntimeError("provider process disappeared")

    store.providers.cancel = provider_abort_fails  # type: ignore[method-assign]
    persisted: list[Any] = []

    async def capture_write(_scope_value: Any, **values: Any) -> None:
        persisted.append(values.get("job"))

    store._write = capture_write  # type: ignore[method-assign]
    cancelled = await store.cancel_job(scope, job.job_id)
    assert cancelled.cancel_requested is True
    assert cancelled.cancellation_requested_at is not None
    assert row.cancel_requested is True and sessions[0].commits == 1
    assert persisted and persisted[-1].cancel_requested is True


class AggregateDatabase:
    def __init__(self, *, fault_mode: str) -> None:
        self.fault_mode = fault_mode
        self.write_calls = 0
        self.committed: list[object] = []
        self.sessions: list["AggregateSession"] = []
        self.rows: dict[str, Any] = {}

    def session(self) -> "AggregateSession":
        value = AggregateSession(self)
        self.sessions.append(value)
        return value


class AggregateSession:
    def __init__(self, database: AggregateDatabase) -> None:
        self.database = database
        self.snapshot = deepcopy(database.rows)
        self.pending: list[object] = []
        self.commits = 0
        self.rollbacks = 0

    async def __aenter__(self) -> "AggregateSession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def add(self, value: object) -> None:
        self.database.write_calls += 1
        if self.database.fault_mode == "second_write" and self.database.write_calls == 2:
            raise RuntimeError("second aggregate row failed")
        self.pending.append(value)

    async def merge(self, value: object) -> None:
        self.add(value)

    async def flush(self) -> None:
        if self.database.fault_mode == "flush":
            raise RuntimeError("second aggregate row failed")

    async def scalar(self, statement: Any) -> Any:
        query = str(statement)
        if "identity_versions" in query:
            return self.database.rows.get("identity_version")
        if "identity_packs" in query:
            return self.database.rows.get("identity_pack")
        if "pattern_versions" in query:
            return self.database.rows.get("pattern_version")
        if "patterns" in query:
            return self.database.rows.get("pattern")
        return None

    async def commit(self) -> None:
        self.commits += 1
        self.database.committed.extend(self.pending)
        self.pending.clear()

    async def rollback(self) -> None:
        self.rollbacks += 1
        self.pending.clear()
        self.database.rows = deepcopy(self.snapshot)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "aggregate",
    ["publish_identity", "create_pattern_version", "promote_pattern", "create_evaluation"],
)
async def test_core_four_aggregates_share_one_session_and_roll_back(aggregate: str) -> None:
    """Every two-row Core mutation must be all-or-nothing in DB and cache."""

    scope = _scope()
    queue = InMemoryRunQueue()
    seed = InMemoryCoreStore(queue)
    database = AggregateDatabase(fault_mode="second_write" if aggregate == "create_evaluation" else "flush")
    store = PostgresCoreStore(database.session, queue)

    async def no_hydrate(_self: Any, _scope_value: Any) -> None:
        return None

    store._hydrate = MethodType(no_hydrate, store)  # type: ignore[method-assign]

    if aggregate == "publish_identity":
        refs = [
            {"asset_id": f"ast_{index:012d}", "role": role, "weight": 1.0}
            for index, role in enumerate(("face", "body", "style"), 1)
        ]
        pack = await seed.create_identity_pack(scope, {"label": "atomic identity", "references": refs})
        version = await seed.create_identity_version(scope, pack.pack_id, {"references": refs})
        store.packs = deepcopy(seed.packs)
        store.pack_references = deepcopy(seed.pack_references)
        store.identity_versions = deepcopy(seed.identity_versions)
        database.rows = {
            "identity_pack": SimpleNamespace(
                id=pack.pack_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                status="draft",
                latest_version_id=None,
            ),
            "identity_version": SimpleNamespace(
                id=version.version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pack_id=pack.pack_id,
                version=version.version,
                status="draft",
                successor_version_id=None,
                published_at=None,
            ),
        }
        watched = ("packs", "identity_versions")

        async def mutate() -> Any:
            return await store.publish_identity_version(scope, pack.pack_id, version.version_id)

    elif aggregate in {"create_pattern_version", "promote_pattern"}:
        pattern = await seed.create_pattern(scope, {"label": "atomic pattern"})
        if aggregate == "promote_pattern":
            version = await seed.create_pattern_version(scope, pattern.pattern_id, {"pose": "standing"})
        store.patterns = deepcopy(seed.patterns)
        store.pattern_versions = deepcopy(seed.pattern_versions)
        database.rows["pattern"] = SimpleNamespace(
            id=pattern.pattern_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            latest_version_id=pattern.latest_version_id,
            status=pattern.status,
        )
        if aggregate == "promote_pattern":
            database.rows["pattern_version"] = SimpleNamespace(
                id=version.version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                pattern_id=pattern.pattern_id,
                source_type=None,
                source_output_version_id=None,
                status=version.status,
            )
        watched = ("patterns", "pattern_versions", "promotions")

        async def mutate() -> Any:
            if aggregate == "create_pattern_version":
                return await store.create_pattern_version(scope, pattern.pattern_id, {"pose": "standing"})
            return await store.promote_pattern_good(scope, pattern.pattern_id, version.version_id)

    else:
        gallery = GalleryItem(
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            asset_id="ast_aaaaaaaaaaaa",
            checksum="a" * 64,
        )
        # Evaluation source IDs are canonical asset IDs; a Gallery ID is only
        # the read-model projection used to update the second aggregate row.
        # Register the source explicitly so the production store's strict
        # resolver can build the immutable snapshot before exercising rollback.
        store.register_asset(
            {
                "asset_id": gallery.asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": gallery.checksum,
                "mime_type": "image/png",
                "byte_size": 1,
                "state": "ready",
                "storage_key": f"assets/{gallery.asset_id}",
            }
        )
        # This aggregate test supplies a tiny in-memory source projection while
        # the session double only models transactional row writes.  Keep the
        # strict production source-ID checks, but resolve the registered asset
        # through the parent implementation instead of querying the synthetic
        # session (which intentionally has no Asset row branch).
        store.get_asset = MethodType(InMemoryCoreStore.get_asset, store)  # type: ignore[method-assign]
        store.gallery[gallery.gallery_id] = gallery
        watched = ("evaluations", "gallery")

        async def mutate() -> Any:
            return await store.create_evaluation(
                scope,
                {
                    "source_type": "asset",
                    "source_id": gallery.asset_id,
                    "winner_gallery_id": gallery.gallery_id,
                    "decision": "Good",
                    "reason": "atomic evaluation",
                },
            )

    before = {name: deepcopy(getattr(store, name)) for name in watched}
    database_before = deepcopy(database.rows)
    with pytest.raises(RuntimeError, match="second aggregate row failed"):
        await mutate()
    assert len(database.sessions) == 1, "all aggregate rows must use one transaction/session"
    assert database.committed == []
    assert database.rows == database_before
    assert database.sessions[0].rollbacks == 1 and database.sessions[0].commits == 0
    assert {name: getattr(store, name) for name in watched} == before


class RegistrySession:
    def __init__(self, workflow: Any, profile: Any):
        self.workflow = workflow
        self.profile = profile
        self.queries: list[str] = []

    async def __aenter__(self) -> "RegistrySession":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def scalar(self, statement: Any) -> Any:
        query = str(statement)
        self.queries.append(query)
        if "workflow_versions" in query:
            return self.workflow
        if "render_profiles" in query:
            return self.profile
        return None

    async def get(self, model: Any, _identity: Any, **_: Any) -> Any:
        name = getattr(model, "__name__", "")
        if name == "WorkflowVersion":
            return self.workflow
        if name == "RenderProfileRecord":
            return self.profile
        return None


@pytest.mark.asyncio
async def test_postgres_proposal_uses_db_studio_definition_not_static_allowlists() -> None:
    _source, scope, draft = await _prompt_fixture()
    capability_id = "cap_aaaaaaaaaaaa"
    workflow = SimpleNamespace(
        id="wfv_aaaaaaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        studio_definition_json={
            "inputs": [
                {"name": "db_seed", "kind": "seed", "required": False},
                {"name": "db_reference", "kind": "image", "required": False},
            ],
            "capabilities": [capability_id],
        },
    )
    profile = SimpleNamespace(
        id="rpf_aaaaaaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        workflow_version_id=workflow.id,
        capability_ids_json=[capability_id],
        enabled=True,
        verification="verified",
    )
    sessions: list[RegistrySession] = []

    def factory() -> RegistrySession:
        session = RegistrySession(workflow, profile)
        sessions.append(session)
        return session

    core_store = PostgresCoreStore(factory, InMemoryRunQueue())
    store = PostgresPromptStore(factory, workflow_validator=core_store.validate_workflow_proposal)
    store.drafts[draft.draft_id] = draft.model_copy(deep=True)
    store.revisions.update({revision.revision_id: revision.model_copy(deep=True) for revision in draft.revisions})

    async def cached_draft(_self: Any, scope_value: Any, draft_id: str) -> Any:
        value = _self.drafts[draft_id]
        _self._check_scope(scope_value, value.workspace_id, value.project_id)
        return value.model_copy(deep=True)

    async def cached_revision(_self: Any, scope_value: Any, revision_id: str) -> Any:
        value = _self.revisions[revision_id]
        await cached_draft(_self, scope_value, value.draft_id)
        return value.model_copy(deep=True)

    async def no_write(*_: Any, **__: Any) -> None:
        return None

    store.get_draft = MethodType(cached_draft, store)  # type: ignore[method-assign]
    store.get_revision = MethodType(cached_revision, store)  # type: ignore[method-assign]
    store._write = no_write  # type: ignore[method-assign]
    common = {
        "workflow_version_id": workflow.id,
        "render_profile_id": profile.id,
        "prompt_revision_id": draft.current_revision_id,
    }
    accepted = await store.create_proposal(
        scope,
        draft.draft_id,
        named_inputs={"db_seed": 7},
        reference_bindings={"db_reference": "ast_aaaaaaaaaaaa"},
        **common,
    )
    assert accepted.named_inputs == {"db_seed": 7}
    assert sessions and any("workflow_versions" in query for session in sessions for query in session.queries)

    with pytest.raises((InvalidProposal, DomainError), match="named|registry|input"):
        await store.create_proposal(scope, draft.draft_id, named_inputs={"seed": 7}, **common)
    with pytest.raises((InvalidProposal, DomainError), match="reference|registry"):
        await store.create_proposal(
            scope,
            draft.draft_id,
            reference_bindings={"reference": "ast_aaaaaaaaaaaa"},
            **common,
        )
    profile.capability_ids_json = ["cap_bbbbbbbbbbbb"]
    with pytest.raises((InvalidProposal, DomainError), match="capabilit|registry|workflow"):
        await store.create_proposal(scope, draft.draft_id, named_inputs={"db_seed": 7}, **common)

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from generation_studio.core import DomainError, PostgresCoreStore, h3_named_inputs_with_typed_controls
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext
from generation_studio.h3 import H3AssetBinding, H3Store, PostgresH3Store, _h3_reference_binding_slots, application_payload
from generation_studio.models import H3ApplicationRecord, H3PlanRecord, H3RevisionRecord
from generation_studio.llm import InMemoryPromptStore


WORKFLOW_ID = "wfv_aaaaaaaaaaaa"
PROFILE_ID = "rpf_aaaaaaaaaaaa"
SELECTOR_ID = "wsl_aaaaaaaaaaaa"
ASSET_ID = "ast_aaaaaaaaaaaa"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _binding() -> dict[str, str]:
    return {
        "source_type": "asset",
        "source_id": ASSET_ID,
        "source_checksum": "0" * 64,
        "media_type": "picture",
        "label": "<Picture 1>",
        "role": "reference",
    }


def _binding_for(*, source_id: str, media_type: str, label: str, role: str) -> dict[str, str]:
    value = _binding()
    value.update({"source_id": source_id, "media_type": media_type, "label": label, "role": role})
    return value


async def _ready_revision(
    scope: ScopeContext,
    *,
    reference_slots: set[str],
    asset_bindings: list[dict[str, str]] | None = None,
) -> tuple[H3Store, InMemoryPromptStore, Any]:
    async def validate_proposal(_scope: ScopeContext, request: dict[str, Any]) -> None:
        named_inputs = set(request["named_inputs"])
        bindings = request["reference_bindings"]
        if not set(bindings) <= reference_slots:
            raise DomainError("reference binding slot is not defined by selector")
        PostgresCoreStore._validate_semantic_diff(
            request["semantic_diff"],
            named_inputs=named_inputs,
            reference_slots=reference_slots,
        )

    prompt_store = InMemoryPromptStore(
        verified_workflow_ids={WORKFLOW_ID},
        verified_profile_ids={PROFILE_ID},
        workflow_validator=validate_proposal,
    )
    store = H3Store(
        prompt_store,
        verified_selectors={SELECTOR_ID: (WORKFLOW_ID, PROFILE_ID)},
    )
    create_kwargs: dict[str, Any] = {
        "natural_request": "Create a safe cinematic bakery scene.",
        "purpose": "h3_base",
        "provider_id": "fake",
        "model_id": "fake-v1",
        "mode": "T2VA",
        "idempotency_key": "h3-semantic-diff-job-01",
    }
    if asset_bindings:
        create_kwargs["asset_bindings"] = asset_bindings
        create_kwargs["idempotency_key"] = "h3-semantic-diff-job-asset-01"
    job = await store.create_job(scope, **create_kwargs)
    await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await store.get_plan(scope, job.plan_id or "")
    preview = await store.preview(scope, plan.plan_id, idempotency_key="h3-semantic-diff-preview-01")
    await store.validate_preview(scope, preview.preview_id, idempotency_key="h3-semantic-diff-validation-01")
    revision = await store.get_revision(scope, plan.current_revision_id or "")
    return store, prompt_store, revision


@pytest.mark.asyncio
async def test_apply_revision_excludes_typed_execution_controls_from_named_inputs() -> None:
    scope = _scope()
    store, prompt_store, revision = await _ready_revision(scope, reference_slots=set())
    plan = await store.get_plan(scope, revision.plan_id)
    store.plans[plan.plan_id] = plan.model_copy(
        update={
            "workflow_controls": plan.workflow_controls.model_copy(
                update={"duration_seconds": 10.0, "adapter_strength": 0.65, "adapter_id": "wad_aaaaaaaaaaaa", "seed": 731113, "planner_external_egress_approved": True},
            ),
        },
    )

    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=SELECTOR_ID,
        idempotency_key="h3-typed-controls-apply-01",
    )

    proposal = prompt_store.proposals[application.workflow_proposal_id or ""]
    assert "duration_seconds" not in proposal.named_inputs
    assert "adapter_strength" not in proposal.named_inputs
    assert "adapter_id" not in proposal.named_inputs
    assert "seed" not in proposal.named_inputs
    assert "planner_external_egress_approved" not in proposal.named_inputs
    assert application.workflow_controls.seed == 731113
    assert application.workflow_controls.planner_external_egress_approved is True
    assert application.workflow_controls.duration_seconds == 10.0
    assert application.workflow_controls.adapter_strength == 0.65


@pytest.mark.asyncio
async def test_apply_revision_rejects_forged_character_swap_control_on_generic_content() -> None:
    """A browser cannot enable Character Swap by mutating controls after planning."""
    from generation_studio.h3_character_swap import CHARACTER_SWAP_PRESET_ID

    scope = _scope()
    store, _prompt_store, revision = await _ready_revision(scope, reference_slots=set())
    plan = await store.get_plan(scope, revision.plan_id)
    store.plans[plan.plan_id] = plan.model_copy(
        update={
            "workflow_controls": plan.workflow_controls.model_copy(
                update={
                    "pipeline_preset_id": CHARACTER_SWAP_PRESET_ID,
                    "duration_seconds": 5.0,
                    "adapter_id": "wad_aaaaaaaaaaaa",
                    "adapter_strength": 1.0,
                },
            ),
        },
    )

    with pytest.raises(ValueError, match="character_swap_source_ownership"):
        await store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=SELECTOR_ID,
            idempotency_key="h3-pipeline-preset-apply-01",
        )


def test_core_projects_duration_seconds_into_run_named_inputs() -> None:
    """Core registry 検証の後段で duration だけが named_inputs へ投影される。"""

    projected = h3_named_inputs_with_typed_controls(
        {"prompt": "typed H3 output"},
        {"duration_seconds": 10.0, "adapter_strength": 0.65, "adapter_id": "wad_aaaaaaaaaaaa",
         "seed": 731113, "planner_external_egress_approved": True},
    )

    assert projected == {"prompt": "typed H3 output", "duration_seconds": 10.0}


def test_core_projection_is_noop_without_duration() -> None:
    source = {"prompt": "typed H3 output"}
    projected = h3_named_inputs_with_typed_controls(source, {"adapter_strength": 0.65})

    assert projected == {"prompt": "typed H3 output"}
    assert projected is not source


@pytest.mark.asyncio
async def test_h3_apply_uses_prompt_only_diff_without_assets_or_reference_slots() -> None:
    scope = _scope()
    store, prompt_store, revision = await _ready_revision(scope, reference_slots=set())

    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=SELECTOR_ID,
        idempotency_key="h3-semantic-diff-apply-01",
    )

    expected = {"keep": [], "change": ["prompt"]}
    assert application.semantic_diff == expected
    proposal = prompt_store.proposals[application.workflow_proposal_id or ""]
    assert proposal.semantic_diff == expected
    assert proposal.reference_bindings == {}


@pytest.mark.asyncio
async def test_h3_apply_uses_concrete_reference_slot_diff_for_asset_binding() -> None:
    scope = _scope()
    store, prompt_store, revision = await _ready_revision(
        scope,
        reference_slots={"picture_1"},
        asset_bindings=[_binding()],
    )

    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=SELECTOR_ID,
        idempotency_key="h3-semantic-diff-apply-02",
    )

    proposal = prompt_store.proposals[application.workflow_proposal_id or ""]
    assert proposal.reference_bindings == {"picture_1": ASSET_ID}
    assert proposal.semantic_diff == [
        {"field": "named_input", "name": "prompt", "before": None, "after": revision.exact_output},
        {"field": "reference_binding", "name": "picture_1", "before": None, "after": ASSET_ID},
    ]
    assert application.semantic_diff == proposal.semantic_diff
    assert application_payload(application)["semantic_diff"] == {
        "keep": [],
        "change": ["prompt", "reference_binding"],
    }


@pytest.mark.asyncio
async def test_h3_apply_rejects_asset_binding_when_selector_has_no_matching_reference_slot() -> None:
    scope = _scope()
    store, _prompt_store, revision = await _ready_revision(
        scope,
        reference_slots=set(),
        asset_bindings=[_binding()],
    )

    with pytest.raises(DomainError, match="reference|slot"):
        await store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=SELECTOR_ID,
            idempotency_key="h3-semantic-diff-apply-03",
        )
    assert not store.applications


@pytest.mark.asyncio
async def test_h3_apply_idempotency_singleflight_persists_one_proposal_and_application() -> None:
    scope = _scope()
    store, prompt_store, revision = await _ready_revision(scope, reference_slots=set())

    applications = await asyncio.gather(*(
        store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=SELECTOR_ID,
            idempotency_key="h3-semantic-diff-apply-concurrent-01",
        )
        for _ in range(20)
    ))

    assert {item.application_id for item in applications} == {applications[0].application_id}
    assert {item.workflow_proposal_id for item in applications} == {applications[0].workflow_proposal_id}
    assert len(store.applications) == 1
    assert len(prompt_store.proposals) == 1

    store.verified_selectors["wsl_bbbbbbbbbbbb"] = (WORKFLOW_ID, PROFILE_ID)
    with pytest.raises(IdempotencyConflict):
        await store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id="wsl_bbbbbbbbbbbb",
            idempotency_key="h3-semantic-diff-apply-concurrent-01",
        )


@pytest.mark.asyncio
async def test_h3_apply_maps_mixed_media_slots_from_labels_not_tuple_position() -> None:
    scope = _scope()
    bindings = [
        _binding_for(source_id="ast_bbbbbbbbbbbb", media_type="audio", label="<Audio 1>", role="audio"),
        _binding_for(source_id="ast_cccccccccccc", media_type="picture", label="<Picture 2>", role="reference"),
        _binding_for(source_id="ast_dddddddddddd", media_type="picture", label="<Picture 1>", role="reference"),
    ]
    store, prompt_store, revision = await _ready_revision(
        scope,
        reference_slots={"audio_1", "picture_1", "picture_2"},
        asset_bindings=bindings,
    )

    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=SELECTOR_ID,
        idempotency_key="h3-semantic-diff-apply-labels-01",
    )

    proposal = prompt_store.proposals[application.workflow_proposal_id or ""]
    assert proposal.reference_bindings == {
        "audio_1": "ast_bbbbbbbbbbbb",
        "picture_2": "ast_cccccccccccc",
        "picture_1": "ast_dddddddddddd",
    }


@pytest.mark.asyncio
async def test_h3_apply_rejects_duplicate_canonical_reference_labels() -> None:
    scope = _scope()
    bindings = [
        _binding_for(source_id="ast_bbbbbbbbbbbb", media_type="picture", label="<Picture 1>", role="reference"),
        _binding_for(source_id="ast_cccccccccccc", media_type="picture", label="<Picture 1>", role="reference"),
    ]
    store, prompt_store, revision = await _ready_revision(
        scope,
        reference_slots={"picture_1"},
        asset_bindings=bindings,
    )

    with pytest.raises(ValueError, match="duplicate|reference slot"):
        await store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=SELECTOR_ID,
            idempotency_key="h3-semantic-diff-apply-labels-02",
        )
    assert not store.applications and not prompt_store.proposals


def test_h3_reference_slot_mapper_uses_media_counters_only_for_absent_labels_and_rejects_invalid_labels() -> None:
    picture = H3AssetBinding.model_construct(
        source_type="asset", source_id="ast_bbbbbbbbbbbb", source_checksum="0" * 64,
        media_type="picture", label="", role="reference",
    )
    audio = H3AssetBinding.model_construct(
        source_type="asset", source_id="ast_cccccccccccc", source_checksum="0" * 64,
        media_type="audio", label="", role="audio",
    )
    assert _h3_reference_binding_slots((picture, audio)) == {
        "picture_1": "ast_bbbbbbbbbbbb",
        "audio_1": "ast_cccccccccccc",
    }
    invalid = picture.model_copy(update={"label": "<Picture 0>"})
    with pytest.raises(ValueError, match="canonical reference label"):
        _h3_reference_binding_slots((invalid,))


class _ApplyGateDatabase:
    def __init__(self, revision: Any, plan: Any) -> None:
        self.rows = {
            "H3RevisionRecord": SimpleNamespace(
                id=revision.revision_id,
                plan_id=revision.plan_id,
                principal_id=revision.principal_id,
            ),
            "H3PlanRecord": SimpleNamespace(id=plan.plan_id),
        }
        self.applications: list[Any] = []
        self.lock = asyncio.Lock()
        self.select_log: list[tuple[str, bool]] = []

    def __call__(self) -> "_ApplyGateSession":
        return _ApplyGateSession(self)


class _ApplyGateSession:
    def __init__(self, database: _ApplyGateDatabase) -> None:
        self.database = database
        self.pending: list[Any] = []
        self.owns_lock = False

    async def __aenter__(self) -> "_ApplyGateSession":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        if self.owns_lock and self.database.lock.locked():
            self.database.lock.release()

    async def scalar(self, statement: Any) -> Any:
        if not self.owns_lock:
            await self.database.lock.acquire()
            self.owns_lock = True
        model = statement.column_descriptions[0]["entity"]
        self.database.select_log.append((model.__name__, getattr(statement, "_for_update_arg", None) is not None))
        if model is H3ApplicationRecord:
            return self.database.applications[0] if self.database.applications else None
        return self.database.rows.get(model.__name__)

    def add(self, value: Any) -> None:
        self.pending.append(value)

    async def commit(self) -> None:
        self.database.applications.extend(self.pending)
        self.pending.clear()
        if self.owns_lock and self.database.lock.locked():
            self.database.lock.release()
            self.owns_lock = False

    async def rollback(self) -> None:
        self.pending.clear()
        if self.owns_lock and self.database.lock.locked():
            self.database.lock.release()
            self.owns_lock = False


class _NoHydratePostgresH3Store(PostgresH3Store):
    async def load_scope(self, _scope: ScopeContext) -> None:
        return None


@pytest.mark.asyncio
async def test_postgres_h3_apply_gate_replays_durable_winner_without_duplicate_proposal() -> None:
    scope = _scope()
    source, prompt_store, revision = await _ready_revision(scope, reference_slots=set())
    plan = source.plans[revision.plan_id]
    database = _ApplyGateDatabase(revision, plan)
    store = _NoHydratePostgresH3Store(
        database,
        prompt_store,
        verified_selectors={SELECTOR_ID: (WORKFLOW_ID, PROFILE_ID)},
    )
    store.jobs.update(source.jobs)
    store.plans.update(source.plans)
    store.previews.update(source.previews)
    store.validations.update(source.validations)
    store.revisions.update(source.revisions)

    applications = await asyncio.gather(*(
        store.apply_revision(
            scope,
            revision.revision_id,
            workflow_selector_id=SELECTOR_ID,
            idempotency_key="h3-semantic-diff-pg-apply-01",
        )
        for _ in range(2)
    ))

    assert {item.application_id for item in applications} == {applications[0].application_id}
    assert len(database.applications) == 1
    assert len(prompt_store.proposals) == 1
    assert database.select_log[:4] == [
        ("H3RevisionRecord", False),
        ("H3PlanRecord", True),
        ("H3RevisionRecord", True),
        ("H3ApplicationRecord", True),
    ]

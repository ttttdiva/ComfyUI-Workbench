from __future__ import annotations

import re
from pathlib import Path

import pytest

from generation_studio.models import PromptGenerationJobRecord
from generation_studio.domain import MembershipRole, ScopeContext, body_digest
from generation_studio.llm import InMemoryPromptStore, LLMError, PromptAssetLoader, PromptRequest, prompt_request_digest, canvas_agent_prompt_ids, _canvas_agent_plan_id
from generation_studio.canvas import CanvasAgentPlan
from generation_studio.assistant_editing import persist_canvas_agent_plan

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db/migrations/versions/0016_prompt_generation_purpose.py"


def test_prompt_generation_job_record_maps_purpose_and_provider_handle() -> None:
    columns = PromptGenerationJobRecord.__table__.c
    purpose = columns["purpose"]
    assert purpose.type.length == 32
    assert purpose.nullable is False
    assert purpose.default is not None and purpose.default.arg == "image_prompt"
    assert purpose.server_default is not None
    assert "image_prompt" in str(purpose.server_default.arg)
    assert columns["provider_generation_id"].type.length == 160

    constraints = {
        constraint.name: constraint
        for constraint in PromptGenerationJobRecord.__table__.constraints
        if constraint.name
    }
    assert "ck_llm_job_purpose" in constraints
    assert "uq_llm_job_scope_id" in constraints
    assert "uq_llm_job_idempotency" in constraints
    # The mapped keyword must be accepted by the same constructor used by
    # PostgresPromptStore._write for an H3 video job.
    row = PromptGenerationJobRecord(
        id="pgj_purpose_01",
        principal_id="prn_purpose_01",
        workspace_id="wsp_purpose_01",
        project_id="prj_purpose_01",
        media="video",
        purpose="h3_base",
        request_text="A safe H3 scene",
        request_json={"media": "video", "purpose": "h3_base", "request": "A safe H3 scene"},
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_id="siv_purpose_01",
        few_shot_set_id="fsv_purpose_01",
        output_format_id="ofv_purpose_01",
        request_digest="0" * 64,
        idempotency_key="purpose-test-01",
        provider_generation_id="gen_purpose_01",
    )
    assert row.purpose == "h3_base"
    assert row.provider_generation_id == "gen_purpose_01"


def test_prompt_purpose_repair_migration_is_additive_and_scoped() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0016_prompt_generation_purpose"' in source
    assert 'down_revision: str | None = "0015_asset_scope_key"' in source
    assert "ADD COLUMN IF NOT EXISTS purpose VARCHAR(32)" in source
    assert "request_json->>'purpose'" in source
    assert "ALTER COLUMN purpose SET NOT NULL" in source
    assert "ck_llm_job_purpose" in source
    assert "c.conrelid" in source
    assert "pg_get_constraintdef" in source
    assert "regexp_matches" in source
    assert "array_agg(DISTINCT captures[1] ORDER BY captures[1])" in source
    assert "actual_values <> expected_values" in source
    assert "DROP CONSTRAINT ck_llm_job_purpose" in source
    for purpose in ("image_prompt", "video_prompt", "improve_prompt", "h3_base", "h3_reference"):
        assert purpose in source
    assert "workspace_id" in source and "project_id" in source
    # Downgrade must not erase the 0004-owned purpose column on a 0015 DB.
    assert "DROP COLUMN IF EXISTS purpose" not in source


def test_prompt_purpose_pg16_any_rendering_matches_the_canonical_literal_set() -> None:
    # PostgreSQL 16 pretty-prints ``IN (...)`` as ``= ANY (ARRAY[...])`` in
    # pg_get_constraintdef.  The migration compares quoted literals, not the
    # spelling, so this equivalent definition must be treated as idempotent.
    pg16_any = (
        "CHECK ((purpose)::text = ANY ((ARRAY["
        "'h3_base'::character varying, 'h3_reference'::character varying, "
        "'image_prompt'::character varying, 'improve_prompt'::character varying, "
        "'video_prompt'::character varying]::text[])))"
    )
    literals = sorted(set(re.findall(r"'([^']+)'", pg16_any)))
    assert literals == ["h3_base", "h3_reference", "image_prompt", "improve_prompt", "video_prompt"]


def test_canvas_prompt_assets_keep_legacy_ids_but_record_storage_media() -> None:
    loader = PromptAssetLoader()
    image = loader.load("canvas", purpose="canvas_plan")
    text = loader.load("canvas", purpose="text")
    video = loader.load("canvas", purpose="video")
    audio = loader.load("canvas", purpose="audio")
    assert image.storage_media == "image"
    assert text.storage_media == "image"
    assert video.storage_media == "video"
    assert audio.storage_media == "video"
    # Canvas plans reuse the reviewed image/video packs; adding
    # ``storage_media`` must not alter the pre-existing server-issued IDs.
    assert image.system_instruction_id == loader.load("image", purpose="image_prompt").system_instruction_id
    assert video.system_instruction_id == loader.load("video", purpose="video_prompt").system_instruction_id


def test_non_canvas_h3_assets_remain_video_storage() -> None:
    loader = PromptAssetLoader()
    h3_base = loader.load("video", purpose="h3_base")
    h3_reference = loader.load("video", purpose="h3_reference")
    assert h3_base.storage_media == "video"
    assert h3_reference.storage_media == "video"
    assert h3_base.system_instruction_id.startswith("siv_h3_base_v1_")
    assert h3_reference.system_instruction_id.startswith("siv_h3_reference_v1_")


def test_legacy_request_digest_ignores_only_new_canvas_none_fields() -> None:
    legacy = PromptRequest(
        media="video",
        purpose="h3_base",
        request="legacy serialized request",
        idempotency_key="legacy-request-digest-01",
    ).model_dump(mode="json")
    # This is the exact shape stored before Canvas fields were introduced.
    for field in ("canvas_id", "canvas_revision_id", "canvas_revision_checksum", "canvas_plan_mode"):
        legacy.pop(field, None)
    legacy_digest = body_digest(legacy)
    hydrated = PromptRequest.model_validate(legacy)
    assert prompt_request_digest(hydrated) == legacy_digest
    # Existing nullable fields remain part of the historical digest; only the
    # four newly-added Canvas keys are elided.
    assert "timeout_ms" in legacy and hydrated.timeout_ms == legacy["timeout_ms"]


def test_canvas_request_base_pin_is_all_or_none_and_mode_scoped() -> None:
    base = {
        "media": "canvas",
        "purpose": "canvas_plan",
        "request": "typed plan",
    }
    pinned = PromptRequest(
        **base,
        idempotency_key="canvas-request-pin-01",
        canvas_id="cvs_canvas_pin_01",
        canvas_revision_id="cvr_canvas_pin_01",
        canvas_revision_checksum="a" * 64,
        canvas_plan_mode="reviewed",
    )
    assert pinned.canvas_plan_mode == "reviewed"
    # Historical rows without the new nullable fields remain readable.
    assert PromptRequest(**base, idempotency_key="canvas-request-pin-02").canvas_id is None
    import pytest

    with pytest.raises(ValueError):
        PromptRequest(**base, canvas_id="cvs_canvas_pin_01", idempotency_key="canvas-request-pin-03")
    with pytest.raises(ValueError):
        PromptRequest(
            **{
                **base,
                "media": "image",
                "purpose": "image_prompt",
                "canvas_id": "cvs_canvas_pin_01",
                "canvas_revision_id": "cvr_canvas_pin_01",
                "canvas_revision_checksum": "a" * 64,
                "canvas_plan_mode": "reviewed",
                "idempotency_key": "canvas-request-pin-04",
            }
        )


@pytest.mark.asyncio
async def test_reviewed_canvas_cancellation_stays_terminal_without_provider_repair() -> None:
    scope = ScopeContext(
        principal_id="prn_canvas_cancel_01",
        session_id="ses_canvas_cancel_01",
        workspace_id="wsp_canvas_cancel_01",
        project_id="prj_canvas_cancel_01",
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptStore()
    request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="cancelled reviewed plan",
        idempotency_key="canvas-cancelled-01",
        canvas_id="cvs_canvas_cancel_01",
        canvas_revision_id="cvr_canvas_cancel_01",
        canvas_revision_checksum="a" * 64,
        canvas_plan_mode="reviewed",
    )
    job = await store.create_job(scope, request)
    store.jobs[job.job_id] = job.model_copy(update={"status": "cancelled"})
    terminal = await store.process_job(scope, job.job_id)
    assert terminal.status == "cancelled"
    assert terminal.draft_id is None

    store.jobs[job.job_id] = job.model_copy(update={"cancel_requested": True})
    requested = await store.process_job(scope, job.job_id)
    assert requested.status == "cancelled"
    assert requested.cancel_requested is True


@pytest.mark.asyncio
async def test_reviewed_canvas_persist_after_cancel_never_resurrects_job() -> None:
    scope = ScopeContext(
        principal_id="prn_canvas_persist_cancel_01",
        session_id="ses_canvas_persist_cancel_01",
        workspace_id="wsp_canvas_persist_cancel_01",
        project_id="prj_canvas_persist_cancel_01",
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptStore()
    request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="persist cancelled reviewed plan",
        idempotency_key="canvas-persist-cancel-01",
        canvas_id="cvs_canvas_persist_cancel_01",
        canvas_revision_id="cvr_canvas_persist_cancel_01",
        canvas_revision_checksum="a" * 64,
        canvas_plan_mode="reviewed",
    )
    job = await store.create_job(scope, request)
    draft_id, revision_id = canvas_agent_prompt_ids(job.job_id)
    plan = CanvasAgentPlan(
        plan_id=_canvas_agent_plan_id(job.job_id),
        canvas_id=request.canvas_id,
        base_canvas_revision_id=request.canvas_revision_id,
        base_canvas_checksum=request.canvas_revision_checksum,
        summary="cancelled",
        actions=(),
        created_at=job.created_at,
    )
    # Build the same deterministic DTOs through the public facade, then mark
    # the durable job cancelled before retrying persistence.
    store.jobs[job.job_id] = job.model_copy(update={"status": "cancelled"})
    with pytest.raises(LLMError, match="cancelled Canvas Agent plan"):
        await persist_canvas_agent_plan(store, scope, job, plan, proposal_id="aps_canvas_persist_cancel_01")
    assert store.jobs[job.job_id].status == "cancelled"
    assert draft_id not in store.drafts
    assert revision_id not in store.revisions


@pytest.mark.asyncio
async def test_live_canvas_job_is_not_exposed_by_reviewed_plan_seams() -> None:
    scope = ScopeContext(
        principal_id="prn_canvas_live_seam_01",
        session_id="ses_canvas_live_seam_01",
        workspace_id="wsp_canvas_live_seam_01",
        project_id="prj_canvas_live_seam_01",
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptStore()
    request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="future live plan",
        idempotency_key="canvas-live-seam-01",
        canvas_id="cvs_canvas_live_seam_01",
        canvas_revision_id="cvr_canvas_live_seam_01",
        canvas_revision_checksum="a" * 64,
        canvas_plan_mode="live",
    )
    job = await store.create_job(scope, request)
    internal_key = store._canvas_job_namespace_key(request.canvas_id, request.idempotency_key)
    assert await store.find_canvas_agent_job_by_idempotency(scope, request.canvas_id, internal_key) is None
    with pytest.raises(KeyError):
        await store.get_canvas_agent_job(scope, request.canvas_id, job.job_id)

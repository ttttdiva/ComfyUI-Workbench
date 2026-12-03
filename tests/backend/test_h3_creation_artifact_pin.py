from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from generation_studio.domain import (
    MembershipRole,
    ScopeContext,
    normalize_creation_artifact_pin,
)
from generation_studio.models import Run
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_h3_pin_12345678",
        session_id="ses_h3_pin_12345678",
        workspace_id="wsp_h3_pin_12345678",
        project_id="prj_h3_pin_12345678",
        role=MembershipRole.OWNER,
    )


def _h3_prompt_pin() -> dict[str, object]:
    return {
        "source": "h3_revision",
        "artifact_id": "h3p_prompt_pin_12345678",
        "revision_id": "h3r_prompt_pin_12345678",
        "revision_checksum": "a" * 64,
        "media": "h3",
        "canonical_prompt": {
            "kind": "h3_base",
            "mode": "T2VA",
            "integrated_multimodal_description": "A safe H3 shot",
            "overall_soundscape": "quiet",
            "non_diegetic_music": "none",
        },
        "compiled_prompt": "A safe H3 shot",
        "compiled_negative_prompt": "",
        "settings": {},
        "references": [],
    }


def _video_prompt_pin() -> dict[str, object]:
    return {
        "source": "assistant_revision",
        "artifact_id": "pdr_prompt_pin_12345678",
        "revision_id": "prv_prompt_pin_12345678",
        "revision_checksum": "a" * 64,
        "media": "video",
        "canonical_prompt": {"media": "video", "scene": "A safe video scene"},
        "compiled_prompt": "A safe video scene",
        "compiled_negative_prompt": "",
        "settings": {},
        "references": [],
    }


def _creation_pin() -> dict[str, str]:
    return {
        "artifact_id": "pdr_creation_pin_12345678",
        "revision_id": "prv_creation_pin_12345678",
        "revision_checksum": "b" * 64,
        "media": "video",
    }


def test_h3_prompt_pin_and_independent_creation_pin_normalize_together() -> None:
    creation_pin = _creation_pin()

    assert normalize_creation_artifact_pin(creation_pin, prompt_pin=_h3_prompt_pin()) == creation_pin


def test_same_media_prompt_pin_identity_mismatch_is_still_rejected() -> None:
    with pytest.raises(ValueError, match="does not match prompt_pin"):
        normalize_creation_artifact_pin(_creation_pin(), prompt_pin=_video_prompt_pin())


@pytest.mark.parametrize(
    "prompt_pin",
    [
        {},
        {**_h3_prompt_pin(), "artifact_id": "pdr_forged_12345678"},
        {**_h3_prompt_pin(), "revision_id": "prv_forged_12345678"},
        {**_h3_prompt_pin(), "source": "assistant_revision"},
        {**_h3_prompt_pin(), "media": "video"},
        {**_h3_prompt_pin(), "canonical_prompt": {"kind": "forged"}},
    ],
)
def test_incomplete_or_forged_h3_prompt_pin_cannot_bypass_identity_comparison(
    prompt_pin: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        normalize_creation_artifact_pin(_creation_pin(), prompt_pin=prompt_pin)


@pytest.mark.asyncio
async def test_inmemory_queue_persists_h3_prompt_and_creation_pins_independently() -> None:
    scope = _scope()
    prompt_pin = _h3_prompt_pin()
    creation_pin = _creation_pin()
    result = await InMemoryRunQueue().create_run(
        scope,
        {
            "purpose": "h3_base",
            "output_kind": "video",
            "h3_application_id": "h3a_pin_12345678",
            "h3_revision_id": "h3r_prompt_pin_12345678",
            "h3_plan_id": "h3p_prompt_pin_12345678",
            "prompt_pin": prompt_pin,
            "creation_artifact_pin": creation_pin,
        },
        idempotency_key="h3-queue-pins-0001",
    )

    assert result.run.request_json["prompt_pin"] == prompt_pin
    assert result.run.request_json["creation_artifact_pin"] == creation_pin


@pytest.mark.asyncio
async def test_inmemory_queue_rejects_incomplete_prompt_pin_before_persistence() -> None:
    queue = InMemoryRunQueue()

    with pytest.raises(ValueError, match="prompt_pin is invalid"):
        await queue.create_run(
            _scope(),
            {
                "purpose": "h3_base",
                "output_kind": "video",
                "prompt_pin": {},
                "creation_artifact_pin": _creation_pin(),
            },
            idempotency_key="h3-queue-invalid-pin-01",
        )

    assert queue._runs == {}


@pytest.mark.asyncio
async def test_postgres_repository_persists_h3_prompt_and_creation_pins_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = _scope()
    prompt_pin = _h3_prompt_pin()
    creation_pin = _creation_pin()
    session = MagicMock()
    session.scalar = AsyncMock(return_value=None)
    session.flush = AsyncMock()
    repository = PostgresRunRepository(session)
    # ORM server defaults are populated by PostgreSQL.  This test only needs
    # to inspect the durable request envelope emitted before the flush.
    monkeypatch.setattr(PostgresRunRepository, "_to_snapshot", staticmethod(lambda run: run))

    created = await repository.create_run(
        scope,
        {
            "purpose": "h3_base",
            "output_kind": "video",
            "h3_application_id": "h3a_pin_12345678",
            "h3_revision_id": "h3r_prompt_pin_12345678",
            "h3_plan_id": "h3p_prompt_pin_12345678",
            "prompt_pin": prompt_pin,
            "creation_artifact_pin": creation_pin,
        },
        "h3-repository-pins-0001",
    )

    assert isinstance(created, Run)
    assert created.request_json["prompt_pin"] == prompt_pin
    assert created.request_json["creation_artifact_pin"] == creation_pin


@pytest.mark.asyncio
async def test_postgres_repository_rejects_incomplete_prompt_pin_before_persistence() -> None:
    session = MagicMock()
    session.scalar = AsyncMock(return_value=None)
    session.flush = AsyncMock()
    repository = PostgresRunRepository(session)

    with pytest.raises(ValueError, match="prompt_pin is invalid"):
        await repository.create_run(
            _scope(),
            {
                "purpose": "h3_base",
                "output_kind": "video",
                "prompt_pin": {},
                "creation_artifact_pin": _creation_pin(),
            },
            "h3-repository-invalid-pin-01",
        )

    session.add_all.assert_not_called()


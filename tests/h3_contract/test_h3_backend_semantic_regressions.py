from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext
from generation_studio.h3 import H3Store, _fake_content, validate_h3_content
from generation_studio.llm import InMemoryPromptStore


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def test_h3_backend_semantics_cover_cjk_markers_modes_and_reference_prefixes() -> None:
    japanese = "\u65e5\u672c\u8a9e"
    tagged = {
        "kind": "h3_base",
        "mode": "T2VA",
        "integrated_multimodal_description": (
            "[Shot 1] Live-action cinematic scene; the camera pushes in "
            f"while (S1) speaks and says <d>[Japanese] {japanese}。</d>."
        ),
        "overall_soundscape": "Natural room ambience.",
        "non_diegetic_music": "A restrained instrumental score.",
    }
    assert validate_h3_content(tagged) == []
    untagged = dict(tagged)
    untagged["integrated_multimodal_description"] = (
        f"[Shot 1] {japanese}; the camera pushes in."
    )
    assert any(error["code"] == "not_english" for error in validate_h3_content(untagged))

    for mode in ("T2VA", "I2VA", "FL2VA", "L2VA"):
        assert validate_h3_content(_fake_content("base", mode, "safe request", ())) == []

    reference = _fake_content("reference", None, "safe request", ())
    reference = reference.model_copy(
        update={"summary": "[video editing + audio reuse] A concise English summary."}
    )
    assert validate_h3_content(reference) == []

    multi_transition = dict(tagged)
    multi_transition["integrated_multimodal_description"] = (
        "[Shot 1] A cinematic camera pushes in <scenetrans> while speaking. "
        "[Shot 2] At 00:02.000 The camera cuts to a new view <scenetrans>."
    )
    assert validate_h3_content(multi_transition) == []


@pytest.mark.parametrize("purpose", ["base", "reference"])
@pytest.mark.parametrize("field", ["overall_soundscape", "non_diegetic_music"])
def test_h3_backend_rejects_dialogue_tags_in_audio_fields(purpose: str, field: str) -> None:
    content = _fake_content(purpose, "T2VA" if purpose == "base" else None, "safe request", ())
    invalid = content.model_copy(update={field: "Room tone with <d>[English] hidden dialogue</d>."})

    errors = validate_h3_content(invalid)

    assert any(error["code"] == "dialogue_location" and error["field"] == field for error in errors)


def test_h3_backend_cross_resource_idempotency_and_lease_recovery() -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})

    async def exercise() -> None:
        store = H3Store(InMemoryPromptStore())
        first = await store.create_job(
            scope,
            natural_request="first request",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-regression-job-01",
        )
        try:
            await store.create_job(
                scope,
                natural_request="different request",
                purpose="h3_base",
                provider_id="fake",
                model_id="fake-v1",
                mode="T2VA",
                idempotency_key="h3-regression-job-01",
            )
        except IdempotencyConflict:
            pass
        else:  # pragma: no cover - regression assertion
            raise AssertionError("cross-resource job idempotency must conflict")

        await store.process_job(worker_scope, first.job_id)
        plan = await store.get_plan(scope, first.plan_id or "")
        await store.preview(scope, plan.plan_id, idempotency_key="h3-regression-preview-01")
        second = await store.create_job(
            scope,
            natural_request="second request",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-regression-job-02",
        )
        await store.process_job(worker_scope, second.job_id)
        second_plan = await store.get_plan(scope, second.plan_id or "")
        try:
            await store.preview(scope, second_plan.plan_id, idempotency_key="h3-regression-preview-01")
        except IdempotencyConflict:
            pass
        else:  # pragma: no cover - regression assertion
            raise AssertionError("cross-resource preview idempotency must conflict")

        expired = first.model_copy(
            update={
                "status": "running",
                "attempt": first.max_attempts,
                "lease_owner": "wrk_h3_regression_01",
                "lease_expires_at": first.updated_at - timedelta(seconds=1),
            }
        )
        store.jobs[first.job_id] = expired
        recovered = await store.recover_jobs(worker_scope)
        assert recovered[0].status == "failed"
        assert recovered[0].error_code == "max_attempts_exceeded"

    asyncio.run(exercise())

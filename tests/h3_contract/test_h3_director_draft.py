from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
import generation_studio.h3 as h3_module
from generation_studio.h3 import (
    H3DirectorDialogue,
    H3DirectorDraft,
    H3DirectorReference,
    H3DirectorShot,
    H3DirectorSpeaker,
    H3BaseContent,
    H3Store,
    H3_MOTION_GRAPHICS_PROFILE_VERSION,
    compile_h3_director_draft,
    h3_motion_graphics_beat_count,
    h3_motion_graphics_primary_title,
    parse_h3_retention_markers,
    repair_h3_output,
    validate_h3_director_output,
)
from generation_studio.llm import InMemoryPromptStore


def _draft() -> H3DirectorDraft:
    speaker = H3DirectorSpeaker(stable_id="spk_test_000001", display_name="Girl")
    return H3DirectorDraft(
        mode="directed",
        h3_mode="FL2VA",
        brief_ja="雨の駅で振り返る",
        shots=(
            H3DirectorShot(
                shot_id="shot_test_000001",
                description_ja="A girl walks on the platform.",
                dialogues=(H3DirectorDialogue(dialogue_id="dlg_test_000001", speaker_stable_id=speaker.stable_id, language="Japanese", exact_text="Hello", voiceover=True),),
            ),
            H3DirectorShot(shot_id="shot_test_000002", start_time_ms=None, description_ja="She turns back.", transition="Cut"),
        ),
        references=(H3DirectorReference(reference_id="ref_test_000001", label="<Picture 1>", media_type="picture", role="Appearance reference", use="face", ignore="background"),),
        speaker_registry=(speaker,),
    )


def _motion_draft(*, brief: str = "AI革命", duration_ms: int = 5_000, **kwargs: object) -> H3DirectorDraft:
    return H3DirectorDraft(
        mode="quick",
        h3_mode="T2VA",
        brief_ja=brief,
        duration_ms=duration_ms,
        style="Motion graphics",
        shots=(
            H3DirectorShot(
                shot_id="shot_test_000001",
                description_ja=f"{brief} typography and geometric shapes resolve into a lockup.",
            ),
        ),
        **kwargs,
    )


def test_director_compiler_is_deterministic_and_input_coupled() -> None:
    draft = _draft()
    first = compile_h3_director_draft(draft)
    assert first == compile_h3_director_draft(draft)
    assert "[Shot 2] At 00:02.500" in first
    assert "(S1)" in first and "Hello" in first
    assert "<Picture 1>" in first
    assert validate_h3_director_output(draft, first) == []


def test_director_validator_and_repair_preserve_correct_fields() -> None:
    draft = _draft()
    candidate = compile_h3_director_draft(draft).replace("[Shot 2] At 00:02.500", "[Shot 2] At 00:02.000")
    violations = validate_h3_director_output(draft, candidate)
    assert any(item["code"] == "timestamp" for item in violations)

    def repair(previous: str, _violations: list[dict[str, object]]) -> str:
        return previous.replace("[Shot 2] At 00:02.000", "[Shot 2] At 00:02.500")

    result = repair_h3_output(draft, candidate, repair)
    assert result["valid"] is True
    assert len(result["attempts"]) == 2


def test_motion_graphics_compile_is_deterministic_100_times_and_ordered() -> None:
    draft = _motion_draft()
    outputs = {compile_h3_director_draft(draft) for _ in range(100)}
    assert len(outputs) == 1
    output = outputs.pop()
    assert f"creative_profile: {H3_MOTION_GRAPHICS_PROFILE_VERSION}" in output
    assert "target_beat_count: 3" in output
    assert 'primary_on_screen_text_exact: "AI革命"' in output
    assert output.index("director_brief: AI革命") < output.index("creative_profile:") < output.index("[Shot 1]")
    assert "Motion graphics contract:" in output


@pytest.mark.parametrize(
    ("duration_ms", "expected"),
    ((5_000, 3), (5_001, 4), (5_500, 4), (10_000, 4), (10_001, 5), (10_500, 5)),
)
def test_motion_graphics_beat_count_boundaries(duration_ms: int, expected: int) -> None:
    assert h3_motion_graphics_beat_count(duration_ms) == expected
    assert f"target_beat_count: {expected}" in compile_h3_director_draft(_motion_draft(duration_ms=duration_ms))


def test_motion_graphics_primary_title_is_exact_only_for_short_safe_briefs() -> None:
    assert h3_motion_graphics_primary_title("  AI革命  ") == "AI革命"
    assert h3_motion_graphics_primary_title("AIが世界を変える。") is None
    assert h3_motion_graphics_primary_title("line\nbreak") is None
    assert h3_motion_graphics_primary_title('quoted "title"') is None
    assert 'primary_on_screen_text_exact: "AI革命"' in compile_h3_director_draft(_motion_draft())
    assert "primary_on_screen_text_exact: none" in compile_h3_director_draft(_motion_draft(brief="AIが世界を変える。"))


@pytest.mark.parametrize("legacy_mode", ["I2VA", "FL2VA", "L2VA", "RF2VA"])
def test_motion_graphics_requires_effective_t2va_for_legacy_modes(legacy_mode: str) -> None:
    with pytest.raises(ValueError, match="effective H3 mode T2VA"):
        H3DirectorDraft(mode=legacy_mode, h3_mode="T2VA", style="Motion graphics")


def test_motion_graphics_requires_effective_t2va_for_quick_or_directed_surface() -> None:
    with pytest.raises(ValueError, match="effective H3 mode T2VA"):
        H3DirectorDraft(mode="quick", h3_mode="I2VA", style="Motion graphics")
    assert H3DirectorDraft(mode="directed", h3_mode="T2VA", style="Motion graphics").style == "Motion graphics"


def test_normal_style_compile_does_not_receive_motion_graphics_profile() -> None:
    output = compile_h3_director_draft(_draft())
    assert "creative_profile: motion_graphics_v1" not in output
    assert "Motion graphics contract:" not in output


def test_motion_graphics_validator_requires_exact_primary_title() -> None:
    draft = _motion_draft()
    output = compile_h3_director_draft(draft)
    assert validate_h3_director_output(draft, output) == []
    missing_title = output.replace("AI革命", "")
    violations = validate_h3_director_output(draft, missing_title)
    assert any(item["code"] == "motion_graphics_primary_title" for item in violations)


def test_motion_graphics_validator_does_not_accept_title_only_in_ambience() -> None:
    draft = _motion_draft()
    output = compile_h3_director_draft(draft)
    body_without_title = output.replace("AI革命 typography", "Typography", 1)
    body_without_title += "\nAmbience: AI革命"
    violations = validate_h3_director_output(draft, body_without_title)
    assert any(item["code"] == "motion_graphics_primary_title" for item in violations)


@pytest.mark.asyncio
async def test_motion_graphics_fake_process_preserves_exact_title_in_typed_content() -> None:
    scope = ScopeContext(
        principal_id="prn_motion_000001", session_id="ses_motion_000001",
        workspace_id="wsp_motion_000001", project_id="prj_motion_000001",
        role=MembershipRole.OWNER,
    )
    request = compile_h3_director_draft(_motion_draft())
    store = H3Store(prompt_store=InMemoryPromptStore())
    job = await store.create_job(
        scope,
        natural_request=request,
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="motion-process-0001",
    )
    processed = await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    assert processed.status == "succeeded"
    plan = await store.get_plan(scope, job.plan_id or "")
    assert isinstance(plan.content, H3BaseContent)
    assert "AI革命" in plan.content.integrated_multimodal_description


@pytest.mark.asyncio
async def test_motion_graphics_process_fails_when_provider_omits_exact_title(monkeypatch: pytest.MonkeyPatch) -> None:
    scope = ScopeContext(
        principal_id="prn_motion_000002", session_id="ses_motion_000002",
        workspace_id="wsp_motion_000002", project_id="prj_motion_000002",
        role=MembershipRole.OWNER,
    )
    request = compile_h3_director_draft(_motion_draft())
    store = H3Store(prompt_store=InMemoryPromptStore())
    job = await store.create_job(
        scope,
        natural_request=request,
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="motion-process-0002",
    )
    monkeypatch.setattr(
        h3_module,
        "_fake_content",
        lambda *_args, **_kwargs: H3BaseContent(
            mode="T2VA",
            integrated_multimodal_description="[Shot 1] A valid English motion design sequence.",
            overall_soundscape="Natural room ambience.",
            non_diegetic_music="A restrained instrumental score.",
        ),
    )
    processed = await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    assert processed.status == "failed"
    assert processed.error_code == "validation_error"


@pytest.mark.asyncio
async def test_motion_graphics_preview_and_revision_reject_title_removal() -> None:
    scope = ScopeContext(
        principal_id="prn_motion_000003", session_id="ses_motion_000003",
        workspace_id="wsp_motion_000003", project_id="prj_motion_000003",
        role=MembershipRole.OWNER,
    )
    request = compile_h3_director_draft(_motion_draft())
    store = H3Store(prompt_store=InMemoryPromptStore())
    job = await store.create_job(
        scope,
        natural_request=request,
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="motion-process-0003",
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    processed = await store.process_job(worker_scope, job.job_id)
    assert processed.status == "succeeded"
    plan = await store.get_plan(scope, job.plan_id or "")
    preview = await store.preview(scope, plan.plan_id, idempotency_key="motion-preview-0001")
    missing_title = {
        "kind": "h3_base",
        "mode": "T2VA",
        "integrated_multimodal_description": "[Shot 1] A cinematic camera moves through a motion design sequence.",
        "overall_soundscape": "Natural room ambience.",
        "non_diegetic_music": "A restrained instrumental score.",
    }
    validation = await store.validate_preview(
        scope,
        preview.preview_id,
        content=missing_title,
        expected_plan_checksum=plan.plan_checksum,
        idempotency_key="motion-validate-0001",
    )
    assert not validation.valid
    assert any(error.code == "motion_graphics_primary_title" for error in validation.errors)
    with pytest.raises(ValueError, match="motion_graphics_primary_title"):
        await store.create_revision(
            scope,
            plan.plan_id,
            missing_title,
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key="motion-revision-0001",
            preview_id=preview.preview_id,
        )


def test_reference_retention_parser_supports_official_appears_in_form() -> None:
    parsed = parse_h3_retention_markers("<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - identity stays.\n<Audio 1>: fully_copy - reuse audio.")
    assert parsed["<Subject 1>"]["marker"] == "fully_preserved"
    assert parsed["<Audio 1>"]["marker"] == "fully_copy"


async def test_fake_store_canonical_draft_autosave_reload_and_reset() -> None:
    scope = ScopeContext(principal_id="prn_test_000001", session_id="ses_test_000001", workspace_id="wsp_test_000001", project_id="prj_test_000001", role=MembershipRole.EDITOR)
    store = H3Store(prompt_store=object())
    snapshot = await store.save_director_draft(scope, _draft())
    assert snapshot.checksum
    reloaded = await store.get_director_draft(scope)
    assert reloaded is not None and reloaded.draft.brief_ja == "雨の駅で振り返る"
    await store.reset_director_draft(scope)
    assert await store.get_director_draft(scope) is None


def test_director_draft_http_canonical_autosave_reload_and_reset() -> None:
    scope = ScopeContext(
        principal_id="prn_test_000002", session_id="ses_test_000002",
        workspace_id="wsp_test_000002", project_id="prj_test_000002",
        role=MembershipRole.OWNER,
    )
    store = H3Store(prompt_store=InMemoryPromptStore())
    app = create_app(scope=scope, llm_store=store.prompt_store, h3_store=store)
    payload = _draft().model_dump(mode="json")
    with TestClient(app) as client:
        empty = client.get("/api/v1/h3/director-draft")
        assert empty.status_code == 200
        assert empty.json()["draft"] is None
        saved = client.put(
            "/api/v1/h3/director-draft",
            json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "draft": payload},
        )
        assert saved.status_code == 200, saved.text
        assert saved.json()["draft"]["brief_ja"] == "雨の駅で振り返る"
        reloaded = client.get("/api/v1/h3/director-draft")
        assert reloaded.status_code == 200
        assert reloaded.json()["checksum"] == saved.json()["checksum"]
        reset = client.delete("/api/v1/h3/director-draft")
        assert reset.status_code == 204
        assert client.get("/api/v1/h3/director-draft").json()["draft"] is None

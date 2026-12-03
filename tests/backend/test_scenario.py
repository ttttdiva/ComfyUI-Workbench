from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from generation_studio.scenario import (
    InMemoryScenarioStore,
    ModelUnavailableError,
    PromptRefreshError,
    ScenarioService,
    ScenarioStatus,
    SceneRunRecord,
    apply_prompt_refresh,
    fit_preset_story,
    normalize_story,
)
from generation_studio.scenario_postgres import PostgresScenarioService
import generation_studio.scenario_postgres as scenario_postgres_module


def _character() -> dict:
    return {"id": "char_test", "name": "葵", "positive_prompt": "1girl, blue hair", "negative_prompt": "blurry"}


class SelectionRegistry:
    def __init__(self) -> None:
        self.entries = {
            "ims_novelai": {
                "image_model_selection_id": "ims_novelai",
                "engine_id": "ien_novelai",
                "family_id": "ifm_v5_full",
                "model_id": "imd_nai_v5",
                "executor_kind": "remote_image",
                "provider_id": "novelai",
                "provider_model_id": "novelai-diffusion-v5-full",
                "external_model_id": "nai-diffusion-5-full",
            },
            "ims_sdxl": {
                "image_model_selection_id": "ims_sdxl",
                "engine_id": "ien_comfy",
                "family_id": "ifm_sdxl",
                "model_id": "imd_sdxl",
                "executor_kind": "comfy",
                "provider_model_id": "waiNSFWIllustrious_v150.safetensors",
                "workflow_binding": {"workflow": "builtin_sdxl"},
            },
            "ims_future": {
                "image_model_selection_id": "ims_future",
                "engine_id": "ien_comfy",
                "family_id": "ifm_anima_38b",
                "model_id": "imd_anima",
                "executor_kind": "comfy",
                "provider_model_id": "anima-3.8b.safetensors",
                "workflow_binding": {"workflow": "builtin_anima"},
            },
            "ims_missing": {
                "image_model_selection_id": "ims_missing",
                "engine_id": "ien_comfy",
                "family_id": "ifm_sdxl",
                "model_id": "imd_missing",
                "executor_kind": "comfy",
                "available": False,
                "issues": [{"code": "model_missing", "message": "checkpoint is missing", "action": "refresh"}],
            },
        }

    def resolve(self, selection_id: str):
        return self.entries.get(selection_id)


def _service(*, refresh=None, queue=None):
    store = InMemoryScenarioStore()
    store.save_character(_character())
    return ScenarioService(
        store=store,
        catalog=SelectionRegistry(),
        prompt_refresh_hook=refresh,
        run_queue_hook=queue,
    )


def test_production_scenario_adapter_is_postgres_canvas_revision_backed() -> None:
    source = __import__("generation_studio.scenario_postgres", fromlist=["__name__"])
    assert hasattr(source, "PostgresScenarioService")
    import inspect

    assert "import sqlite" not in inspect.getsource(source).lower()
    service = PostgresScenarioService.__new__(PostgresScenarioService)
    assert callable(getattr(service, "for_scope", None))


def test_production_scenario_scope_views_do_not_share_semantic_cache() -> None:
    service = PostgresScenarioService(lambda: None)
    first = service.for_scope(_scope("prj_scope_one"))
    second = service.for_scope(_scope("prj_scope_two"))
    assert first._service is not second._service
    downgraded = service.for_scope(_scope("prj_scope_one", role=__import__("generation_studio.domain", fromlist=["MembershipRole"]).MembershipRole.VIEWER, policy_version=2))
    assert first._service is not downgraded._service


@pytest.mark.asyncio
async def test_production_scenario_mutations_require_editor_scope() -> None:
    from generation_studio.domain import MembershipRole, ScopeViolation

    service = PostgresScenarioService(lambda: None).for_scope(_scope("prj_scope_viewer", MembershipRole.VIEWER))
    with pytest.raises(ScopeViolation):
        await service.save_situation({"title": "blocked", "story": {}})


@pytest.mark.asyncio
async def test_postgres_recovery_rechecks_fresh_intent_after_loaded_cache(monkeypatch) -> None:
    """A fresh queue intent must not be lost behind the hydration cache.

    The first write-capable hydration sees the normal Scenario -> Run handoff
    window and schedules recovery.  Once the stale boundary is crossed, a
    later request in the same process must revisit the intent even though the
    aggregate itself is already loaded.
    """
    semantic = _service()
    draft = semantic.create_draft(
        character=_character(),
        situation_id="quiet-cafe",
        scene_count=1,
        image_model_selection_id="ims_novelai",
    )
    queued = semantic.generate(draft.id)
    revision = SimpleNamespace(
        graph_json={
            "nodes": [
                {"payload": {"generation_scenario": queued.model_dump(mode="json")}},
            ],
        }
    )
    canvas = SimpleNamespace(id="cvs_recovery_test")
    scope = _scope("prj_recovery_pending")
    service = PostgresScenarioService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
    rows_calls = 0
    applied: list[list[dict[str, object]]] = []

    async def rows(_scope):
        nonlocal rows_calls
        rows_calls += 1
        return [(canvas, revision)]

    async def no_canonical(_scope, _idempotency_key):
        return None

    async def apply(_scope, _snapshot, records):
        applied.append([dict(item) for item in records])
        return _snapshot

    service._rows = rows
    service._canonical_run_for_key = no_canonical
    service._apply_reconciliation = apply

    await service._load_scope(scope)
    key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
    assert key in service._loaded
    assert key in service._recovery_pending
    assert applied == []

    monkeypatch.setattr(scenario_postgres_module, "PROVISIONAL_INTENT_STALE_SECONDS", 0.0)
    await service._load_scope(scope)
    assert applied == [[{"scene_ordinal": 1, "error": "run intent has not committed"}]]
    assert key not in service._recovery_pending
    # First hydration + first recovery + same-process retry recovery.
    assert rows_calls == 3


@pytest.mark.asyncio
async def test_postgres_scenario_projection_copies_run_output_and_preserves_regeneration_history() -> None:
    """Canonical Run/OutputVersion state is projected on Scenario re-fetch.

    The projection must be idempotent and must not replace the prior output
    when a later regeneration appends a new scene run.
    """

    semantic = _service()
    draft = semantic.create_draft(
        character=_character(),
        situation_id="quiet-cafe",
        scene_count=1,
        image_model_selection_id="ims_novelai",
    )
    queued = semantic.generate(draft.id)
    scope = _scope("prj_projection")
    service = PostgresScenarioService(lambda: None).for_scope(scope)
    service._service = semantic
    service._persist = lambda *args, **kwargs: None
    service._find = lambda *args, **kwargs: None
    service._attach_snapshot(queued)

    async def no_persist(*args, **kwargs):
        return None

    async def no_find(*args, **kwargs):
        return None

    service._persist = no_persist
    service._find = no_find
    projected = await service._apply_reconciliation(
        scope,
        queued,
        [
            {
                "scene_ordinal": 1,
                "run_id": "run_canonical_1",
                "run_status": "succeeded",
                "output_version_id": "outv_canonical_1",
                "asset_id": "ast_canonical_1",
                "output_metadata": {"checksum": "a" * 64, "version": 1},
            }
        ],
    )
    first = projected.scenes[0].latest_run
    assert projected.status == ScenarioStatus.COMPLETED
    assert first is not None
    assert first.run_id == "run_canonical_1"
    assert first.status == "succeeded"
    assert first.outputs[0].output_version_id == "outv_canonical_1"
    assert first.outputs[0].run_id == "run_canonical_1"
    assert first.outputs[0].asset_id == "ast_canonical_1"

    # Simulate an explicit regeneration: append a new queued run while
    # retaining the completed run/output as immutable history.
    state = service._service._states[draft.id]
    scene = state.snapshot.scenes[0]
    previous = scene.latest_run
    assert previous is not None
    request = previous.request.model_copy(update={"run_id": "run_provisional_2", "regeneration_of_run_id": previous.run_id})
    replacement = SceneRunRecord(
        run_id="run_provisional_2",
        scene_id=scene.scene_id,
        scene_ordinal=scene.ordinal,
        request=request,
        status="queued",
    )
    appended = state.snapshot.model_copy(
        update={"scenes": (scene.model_copy(update={"runs": (*scene.runs, replacement)}, deep=True),)},
        deep=True,
    )
    state.snapshot = appended
    service._service.store.save_scenario(appended)
    regenerated = await service._apply_reconciliation(
        scope,
        appended,
        [{"scene_ordinal": 1, "run_id": "run_canonical_2", "run_status": "queued"}],
    )
    assert regenerated.status == ScenarioStatus.QUEUED
    assert len(regenerated.scenes[0].runs) == 2
    assert regenerated.scenes[0].runs[0].outputs[0].output_version_id == "outv_canonical_1"
    assert regenerated.scenes[0].runs[1].run_id == "run_canonical_2"
    assert regenerated.scenes[0].runs[1].outputs == ()


@pytest.mark.asyncio
async def test_postgres_scenario_refresh_projects_worker_completion_after_pending_marker_clears() -> None:
    """A later GET must reconcile a worker completion even after handoff recovery is idle."""

    semantic = _service()
    draft = semantic.create_draft(
        character=_character(),
        situation_id="quiet-cafe",
        scene_count=1,
        image_model_selection_id="ims_novelai",
    )
    queued = semantic.generate(draft.id)
    scope = _scope("prj_refresh_projection")
    service = PostgresScenarioService(lambda: None, selection_resolver=SelectionRegistry()).for_scope(scope)
    canvas = SimpleNamespace(id="cvs_refresh_projection")
    revision = SimpleNamespace(graph_json={"nodes": [{"payload": {"generation_scenario": queued.model_dump(mode="json")}}]})
    canonical_visible = False

    async def rows(_scope):
        return [(canvas, revision)]

    async def canonical(_scope, _idempotency_key):
        return "run_canonical_refresh" if canonical_visible else None

    async def projection(_scope, _run_id):
        if not canonical_visible:
            return None
        return {
            "run_status": "succeeded",
            "output_version_id": "outv_refresh",
            "asset_id": "ast_refresh",
            "output_metadata": {"checksum": "b" * 64, "version": 1},
        }

    async def no_persist(*args, **kwargs):
        return None

    async def no_find(*args, **kwargs):
        return None

    service._rows = rows
    service._canonical_run_for_key = canonical
    service._canonical_run_projection = projection
    service._persist = no_persist
    service._find = no_find

    await service._load_scope(scope)
    assert service._service.get(draft.id).status == ScenarioStatus.QUEUED
    key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
    assert key in service._recovery_pending

    # The worker commits Run.succeeded + OutputVersion after the initial GET;
    # no new Canvas revision is written by the worker itself.
    canonical_visible = True
    await service._load_scope(scope)
    refreshed = service._service.get(draft.id)
    assert refreshed.status == ScenarioStatus.COMPLETED
    assert refreshed.scenes[0].latest_run.status == "succeeded"
    assert refreshed.scenes[0].latest_run.outputs[0].output_version_id == "outv_refresh"
    assert refreshed.scenes[0].latest_run.outputs[0].run_id == "run_canonical_refresh"


def _scope(project_id: str = "prj_scope", role=None, policy_version: int = 1):
    from generation_studio.domain import MembershipRole, ScopeContext

    return ScopeContext(
        principal_id="prn_scope_00000001",
        session_id="ses_scope_00000001",
        workspace_id="wsp_scope_00000001",
        project_id=project_id,
        role=role or MembershipRole.OWNER,
        policy_version=policy_version,
    )


def test_builtin_situation_expands_to_six_scenes_and_crud_rules():
    store = InMemoryScenarioStore()
    situation = store.get_situation("quiet-cafe")
    assert situation and len(situation["story"]["scenes"]) == 6
    edited = copy.deepcopy(situation)
    edited["title"] = "編集したカフェ"
    edited["story"]["title"] = "編集した構成"
    saved = store.save_situation(edited, "quiet-cafe")
    assert saved["source"] == "builtin_edited"
    with pytest.raises(ValueError):
        store.delete_situation("quiet-cafe")
    assert store.reset_situation("quiet-cafe")["source"] == "builtin"
    user = store.save_situation({"title": "ユーザー", "story": situation["story"]})
    assert store.set_situation_pinned(user["id"], True)["pinned"] is True
    assert store.delete_situation(user["id"]) is True


def test_typed_story_normalization_and_preset_fit():
    raw = {
        "title": "{{character}}の日",
        "summary": "summary",
        "scenes": [{"ordinal": 99, "title": "開始", "visual_prompt": "sunrise", "negative_prompt": "", "speaker": "{{character}}", "dialogue": "おはよう", "placement": "bottom"}],
    }
    story = normalize_story(raw)
    assert story.scenes[0].ordinal == 1
    assert story.scenes[0].description == "開始"
    fitted = fit_preset_story(story, 6, "葵")
    assert len(fitted.scenes) == 6
    assert fitted.title == "葵の日"


def test_review_draft_has_no_runs_until_generate_and_one_selection_propagates():
    service = _service()
    draft = service.create_draft(
        character=_character(),
        situation_id="quiet-cafe",
        scene_count=6,
        image_model_selection_id="ims_novelai",
        review_before_generation=True,
    )
    assert draft.status == ScenarioStatus.DRAFT
    assert all(not scene.runs for scene in draft.scenes)
    result = service.generate(draft.id)
    assert result.status == ScenarioStatus.QUEUED
    assert {scene.latest_run.request.image_model_selection_id for scene in result.scenes} == {"ims_novelai"}
    assert {scene.latest_run.request.executor_kind for scene in result.scenes} == {"remote_image"}


def test_prompt_refresh_only_runs_for_description_edits_and_preserves_human_prompt():
    calls: list[list[int]] = []

    def refresh(*, character, story, ordinals):
        calls.append(list(ordinals))
        return {"scenes": [{"ordinal": 2, "visual_prompt": "llm refresh", "negative_prompt": ""}]}

    service = _service(refresh=refresh)
    draft = service.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=2, image_model_selection_id="ims_sdxl")
    edited = draft.story.model_dump(mode="json")
    edited["scenes"][0]["description"] = "human description"
    edited["scenes"][0]["visual_prompt"] = "human prompt"
    edited["scenes"][1]["description"] = "description only"
    result = service.generate(draft.id, story=edited)
    assert calls == [[2]]
    assert result.scenes[0].latest_run.request.prompt.endswith("human prompt")
    assert result.scenes[1].latest_run.request.prompt.endswith("llm refresh")


def test_same_and_different_model_regeneration_keep_old_runs_and_outputs():
    service = _service(queue=lambda request: {"status": "succeeded", "output_version_id": f"outv_{request.run_id}"})
    draft = service.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=1, image_model_selection_id="ims_novelai")
    done = service.generate(draft.id)
    old = done.scenes[0].latest_run
    same = service.regenerate_scene(draft.id, 1)
    assert len(same.scenes[0].runs) == 2
    assert same.scenes[0].runs[0].request.image_model_selection_id == old.request.image_model_selection_id
    assert same.scenes[0].runs[-1].request.generation_settings == old.request.generation_settings
    different = service.regenerate_scene(draft.id, 1, image_model_selection_id="ims_sdxl")
    assert len(different.scenes[0].runs) == 3
    assert different.scenes[0].runs[-1].request.image_model_selection_id == "ims_sdxl"
    assert len(different.scenes[0].outputs) == 3


def test_regeneration_accepts_reviewed_story_edits_from_browser_payload():
    service = _service(queue=lambda request: {"status": "succeeded", "output_version_id": f"outv_{request.run_id}"})
    draft = service.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=1, image_model_selection_id="ims_novelai")
    service.generate(draft.id)
    edited = draft.story.model_dump(mode="json")
    edited["scenes"][0]["visual_prompt"] = "a clearly edited cafe composition"
    result = service.regenerate_scene(draft.id, 1, story=edited)
    assert result.scenes[0].story.visual_prompt == "a clearly edited cafe composition"
    assert result.scenes[0].latest_run.request.prompt.endswith("a clearly edited cafe composition")


def test_default_model_change_during_queue_does_not_rewrite_existing_scene_runs():
    holder: dict[str, ScenarioService] = {}
    calls = 0

    def queue(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            holder["service"].set_default_image_model(holder["scenario"], "ims_sdxl")
        return None

    service = _service(queue=queue)
    holder["service"] = service
    draft = service.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=2, image_model_selection_id="ims_novelai")
    holder["scenario"] = draft.id
    result = service.generate(draft.id)
    assert result.image_model_selection_id == "ims_sdxl"
    assert {scene.latest_run.request.image_model_selection_id for scene in result.scenes} == {"ims_novelai"}


def test_future_family_requires_no_scenario_switch_and_unavailable_rejected_before_queue():
    service = _service()
    draft = service.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=1, image_model_selection_id="ims_future")
    result = service.generate(draft.id)
    assert result.scenes[0].latest_run.request.executor_kind == "comfy"
    missing = _service()
    with pytest.raises(ModelUnavailableError, match="checkpoint is missing"):
        missing.create_draft(character=_character(), situation_id="quiet-cafe", scene_count=1, image_model_selection_id="ims_missing")

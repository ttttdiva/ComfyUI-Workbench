"""通常のSequence生成へ、採用済みの未登録主体の共通条件を渡す。"""
from __future__ import annotations

import copy
import pytest

from generation_studio.scenario import ImageSelectionSnapshot
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.storyboard_planner import StoryboardPlannerProposal


class _Selection:
    def resolve(self, selection_id):
        return ImageSelectionSnapshot(image_model_selection_id=selection_id,
            executor_kind="fake", provider_id="fake", provider_model_id="fake")


def _setup(*, character=None, context_extra=None):
    captured = []
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=_Selection(),
        run_queue_hook=lambda request: captured.append(request) or {"run_id": "run_context_review"})
    seq = service.create({"id": "seq_context_review", "image_model_selection_id": "ims_context_review",
        "character": character or {},
        "items": [{"item_id": "sqi_context_review", "title": "場面", "visual_prompt": "draft"}]})
    context = {"base_positive": "one red origami craft with angular folds",
        "base_negative": "birds, people", "global_style": "watercolor illustration",
        "invariant_outfit": "white painted stripe", "quality_constraints": "consistent folded shape"}
    context.update(context_extra or {})
    proposal = StoryboardPlannerProposal.model_validate({
        "proposal_id": "sbp_context_review", "contract_version": "storyboard-planner.v1",
        "storyboard_id": seq.id, "base_revision": seq.revision, "requested_scene_count": 1,
        "direction": "共通条件の実行伝達", "context": context,
        "scenes": [{"ordinal": 1, "title": "窓辺", "description": "窓辺で休む",
            "dynamic_tags": ["resting on windowsill"], "negative_delta": ["watermark"]}]})
    applied = service.apply_storyboard_proposal(seq.id, proposal, revision=seq.revision)
    return service, applied, captured


def _assert_context(request):
    for text in ["one red origami craft with angular folds", "watercolor illustration",
                 "white painted stripe", "consistent folded shape", "resting on windowsill"]:
        assert text in request.prompt
    assert "birds, people" in request.negative_prompt
    assert "watermark" in request.negative_prompt


def test_unregistered_context_reaches_normal_run_without_flattening_draft():
    service, applied, captured = _setup()
    before_character = copy.deepcopy(applied.character)
    before_prompt = applied.items[0].visual_prompt
    service.generate_item(applied.id, applied.items[0].item_id)
    _assert_context(captured[0])
    saved = service.get(applied.id)
    assert saved.character == before_character == {}
    assert saved.items[0].visual_prompt == before_prompt
    assert "angular folds" not in before_prompt


@pytest.mark.asyncio
async def test_unregistered_context_reaches_async_run_after_reload():
    service, applied, captured = _setup()
    service.save(applied.model_copy(deep=True))
    await service.generate_item_async(applied.id, applied.items[0].item_id)
    _assert_context(captured[0])


@pytest.mark.parametrize("character", [
    {"positive_prompt": "manual blue cube", "negative_prompt": "manual exclusion"},
    {"character_id": "chr_manual", "positive_prompt": "registered identity"},
    {"prompt_component_refs": [{"component_id": "cmp_manual", "component_revision_id": "cmpr_manual"}]},
])
def test_existing_character_is_authoritative_and_not_supplemented(character):
    service, applied, captured = _setup(character=character)
    service.generate_item(applied.id, applied.items[0].item_id)
    assert "angular folds" not in captured[0].prompt
    assert "birds, people" not in captured[0].negative_prompt
    assert service.get(applied.id).character == applied.character


def test_explicitly_cleared_character_does_not_restore_old_planner_context():
    service, applied, captured = _setup(character={"positive_prompt": "manual blue cube"})
    cleared = service.update(applied.id, {"revision": applied.revision, "character": {}})
    service.generate_item(cleared.id, cleared.items[0].item_id)
    assert "angular folds" not in captured[0].prompt
    assert "birds, people" not in captured[0].negative_prompt


@pytest.mark.parametrize("context_extra", [
    {"character_id": "chr_old"},
    {"identity_component_refs": [{"component_id": "cmp_old", "component_revision_id": "cmpr_old"}]},
])
def test_unbound_registered_context_is_not_used_as_inline_identity(context_extra):
    service, applied, captured = _setup(context_extra=context_extra)
    service.generate_item(applied.id, applied.items[0].item_id)
    assert "angular folds" not in captured[0].prompt

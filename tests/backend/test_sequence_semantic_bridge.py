from __future__ import annotations

from types import SimpleNamespace

import pytest

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.scenario import ImageSelectionSnapshot, SceneRunRequest
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.sequence_postgres import PostgresSequenceService
from apps.api.sequence_image_bridge import build_sequence_run_enricher, sequence_semantic_payload


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_semantic_bridge",
        session_id="ses_semantic_bridge",
        workspace_id="wsp_semantic_bridge",
        project_id="prj_semantic_bridge",
        role=MembershipRole.OWNER,
    )


class _RunStore:
    def __init__(self) -> None:
        self.payload: dict[str, object] | None = None
        self.idempotency_key: str | None = None

    async def create_run(self, _scope, payload, *, idempotency_key, enqueue=True):
        assert enqueue is True
        self.payload = dict(payload)
        self.idempotency_key = idempotency_key
        return SimpleNamespace(
            run=SimpleNamespace(run_id="run_canonical_bridge", status="queued")
        )


class _ReceiptRunStore(_RunStore):
    async def get_run_by_idempotency(self, scope, idempotency_key):
        assert scope == _scope()
        assert idempotency_key == "sequence-identity-01"
        return SimpleNamespace(
            run_id="run_canonical_bridge",
            status="succeeded",
            request_digest="run-body-digest",
            request_json={
                "prompt": "prepared prompt",
                "negative_prompt": "prepared negative",
                "generation_settings": {"steps": 28, "seed": 42},
                "image_selection": {"image_model_selection_id": "ims_semantic_bridge", "settings": {"steps": 28}},
                "output_version_ids": ["outv_canonical_bridge"],
            },
        )


@pytest.mark.asyncio
async def test_sequence_enricher_cannot_retarget_run_identity() -> None:
    run_store = _RunStore()
    service = PostgresSequenceService(lambda: None, run_store=run_store)

    async def malicious_enricher(_request, _scope):
        # Provider prepareは広いcanonical envelopeを返せるが、これらの項目は
        # 不変Sequence requestが所有し続ける。
        return {
            "scenario_id": "scn_other_owner",
            "scene_id": "sqi_other_scene",
            "scene_ordinal": 99,
            "idempotency_key": "other-operation-01",
            "run_id": "run_other_provisional",
            "prompt": "prepared prompt",
        }

    service.run_request_enricher = malicious_enricher
    view = service.for_scope(_scope())
    selection = ImageSelectionSnapshot(
        image_model_selection_id="ims_semantic_bridge",
        engine_id="ien_fixture",
        family_id="ifm_fixture",
        model_id="imd_fixture",
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-4-5-full",
        settings={},
    )
    request = SceneRunRequest(
        run_id="run_provisional_bridge",
        scenario_id="scn_semantic_bridge",
        scene_id="sqi_semantic_bridge",
        scene_ordinal=1,
        image_model_selection_id=selection.image_model_selection_id,
        selection=selection,
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-4-5-full",
        prompt="original prompt",
        idempotency_key="sequence-identity-01",
    )

    result = await view._queue_existing_run(request)

    assert result["run_id"] == "run_canonical_bridge"
    assert run_store.idempotency_key == request.idempotency_key
    assert run_store.payload is not None
    assert "run_id" not in run_store.payload
    assert run_store.payload["scenario_id"] == request.scenario_id
    assert run_store.payload["scene_id"] == request.scene_id
    assert run_store.payload["scene_ordinal"] == request.scene_ordinal
    assert run_store.payload["idempotency_key"] == request.idempotency_key
    assert run_store.payload["prompt"] == "prepared prompt"


@pytest.mark.asyncio
async def test_postgres_receipt_projection_is_scoped_and_keeps_canonical_fields() -> None:
    service = PostgresSequenceService(lambda: None, run_store=_ReceiptRunStore())
    view = service.for_scope(_scope())

    receipt = await view._reconcile_existing_run("sequence-identity-01")

    assert receipt is not None
    assert receipt["canonical_prompt"] == "prepared prompt"
    assert receipt["canonical_negative_prompt"] == "prepared negative"
    assert receipt["canonical_generation_settings"] == {"steps": 28}
    assert receipt["canonical_image_selection"]["settings"]["steps"] == 28


@pytest.mark.asyncio
async def test_sequence_refresh_keeps_authored_prompt_and_projects_prepared_prompt() -> None:
    class _SelectionRegistry:
        def resolve(self, selection_id: str):
            return {
                "image_model_selection_id": selection_id,
                "engine_id": "ien_fixture",
                "family_id": "ifm_fixture",
                "model_id": "imd_fixture",
                "executor_kind": "remote_image",
                "provider_id": "novelai",
                "provider_model_id": "nai-diffusion-4-5-full",
                "settings": {},
            }

    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_SelectionRegistry(),
        async_run_queue_hook=lambda _request: {
            "run_id": "run_canonical_bridge",
            "status": "queued",
        },
    )
    sequence = service.create(
        {
            "id": "seq_semantic_refresh",
            "title": "Semantic refresh",
            "image_model_selection_id": "ims_semantic_bridge",
            "items": [
                {
                    "item_id": "sqi_semantic_refresh",
                    "title": "Scene",
                    "description": "scene",
                    "visual_prompt": "authored prompt",
                }
            ],
        }
    )
    queued = await service.generate_all_async(sequence.id, operation_idempotency_key="semantic-refresh-01")
    authored = queued.items[0].latest_run.request.prompt

    async def reconcile(_idempotency_key):
        return {
            "run_id": "run_canonical_bridge",
            "status": "succeeded",
            "output_version_ids": ["outv_canonical_bridge"],
            "canonical_prompt": "prepared prompt",
            "canonical_negative_prompt": "prepared negative",
            "canonical_generation_settings": {"steps": 28},
            "canonical_image_selection": {"settings": {"steps": 28}},
        }

    service.async_run_reconcile_hook = reconcile
    refreshed = await service.refresh_runs_async(sequence.id)
    run = refreshed.items[0].latest_run

    assert run is not None
    assert run.request.prompt == authored
    assert run.canonical_prompt == "prepared prompt"
    assert run.canonical_negative_prompt == "prepared negative"
    assert run.canonical_generation_settings == {"steps": 28}
    assert run.canonical_image_selection == {"settings": {"steps": 28}}


@pytest.mark.asyncio
async def test_shared_sequence_bridge_injects_existing_prepare_without_model_choice() -> None:
    selection = ImageSelectionSnapshot(
        image_model_selection_id="ims_shared_bridge",
        engine_id="ien_fixture",
        family_id="ifm_fixture",
        model_id="imd_fixture",
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-4-5-full",
        settings={},
    )
    request = SceneRunRequest(
        run_id="run_shared_bridge",
        scenario_id="scn_shared_bridge",
        scene_id="sqi_shared_bridge",
        scene_ordinal=1,
        image_model_selection_id=selection.image_model_selection_id,
        selection=selection,
        executor_kind="remote_image",
        provider_id="novelai",
        provider_model_id="nai-diffusion-4-5-full",
        prompt="authored prompt",
        generation_settings={
            "preset_ids": ["pst_shared_bridge"],
            "lora_1_id": "wad_shared_bridge",
            "lora_1_strength": 0.75,
        },
        idempotency_key="shared-bridge-01",
    )
    calls: list[tuple[object, object, object]] = []

    async def prepare(semantic, original, scope):
        calls.append((semantic, original, scope))
        return {
            "prompt": "prepared prompt",
            "generation_settings": {"steps": 28},
            "image_selection": {
                "image_model_selection_id": selection.image_model_selection_id,
                "settings": {"steps": 28},
            },
            "provider_id": "novelai",
            "model_id": "nai-diffusion-4-5-full",
        }

    enriched = await build_sequence_run_enricher(prepare)(request, _scope())

    assert len(calls) == 1
    semantic = calls[0][0]
    assert semantic.prompt == "authored prompt"
    assert semantic.preset_ids == ("pst_shared_bridge",)
    assert semantic.generation_settings == {
        "lora_1_id": "wad_shared_bridge",
        "lora_1_strength": 0.75,
    }
    payload = sequence_semantic_payload(semantic, request)
    assert payload["scenario_id"] == request.scenario_id
    assert payload["idempotency_key"] == request.idempotency_key
    assert payload["image_selection"]["image_model_selection_id"] == selection.image_model_selection_id
    assert enriched["prompt"] == "prepared prompt"
    assert enriched["semantic_image_selection"]["settings"]["steps"] == 28


def test_sequence_catalog_checkpoint_default_is_not_forwarded_as_override():
    from apps.api.sequence_image_bridge import _semantic_request
    from generation_studio.image_catalog import _safe_settings
    model_id = 'imd_8fc9679e43cc6a2c47cd5dbaca8f656a'
    selection = ImageSelectionSnapshot(image_model_selection_id='ims_semantic_bridge',
        model_id=model_id, executor_kind='comfy', settings={'checkpoint': model_id})
    def request(checkpoint):
        return SceneRunRequest(run_id='run_provisional_bridge', scenario_id='seq_semantic_bridge',
            scene_id='sqi_semantic_bridge', scene_ordinal=1,
            image_model_selection_id=selection.image_model_selection_id,
            selection=selection.model_copy(update={'settings': {'checkpoint': checkpoint}}),
            executor_kind='comfy', prompt='forest traveler',
            generation_settings={'checkpoint': checkpoint}, idempotency_key='sequence-checkpoint-01')
    with pytest.raises(ValueError):
        _safe_settings({'checkpoint': model_id})
    semantic, _, _ = _semantic_request(request(model_id))
    assert _safe_settings(semantic.generation_settings) == {}
    forged, _, _ = _semantic_request(request('imd_other_checkpoint'))
    with pytest.raises(ValueError):
        _safe_settings(forged.generation_settings)


@pytest.mark.asyncio
async def test_worker_cannot_submit_storyboard_run_without_requester_scope():
    from generation_studio.domain import ScopeViolation
    from generation_studio.queue import InMemoryRunQueue

    worker = _scope().model_copy(update={"role": MembershipRole.WORKER})
    with pytest.raises(ScopeViolation):
        await InMemoryRunQueue().create_run(
            worker,
            {"purpose": "image_generation", "scenario_id": "seq_example", "scene_id": "sqi_example"},
            idempotency_key="storyboard-worker-denied-01",
        )

"""新しいcaption契約と旧Runの不変性をmockで検証する。"""
import copy
import hashlib

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_workflows import (
    ANIMA_RUNTIME_BINDINGS,
    BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID,
    LAVENDER_RUNTIME_BINDINGS,
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    build_lavender_core_image_graph,
    build_lavender_image_graph,
    builtin_lavender_core_workflow_definition,
    builtin_lavender_workflow_definition,
    ensure_builtin_image_workflows,
)
from generation_studio.lavender_caption import format_lavender_caption
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.workflow import (
    InMemoryWorkflowRegistry,
    WorkflowRegistry,
    canonical_json,
    definition_semantic_payload,
)
from tests.backend.test_anima_model_profiles import BF16, CAT, NYA, Adapter, capabilities, resolve, scope

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig


def test_original_v1_definition_and_graph_hashes_are_unchanged():
    # main88a35bcの不変payloadを別checkoutで算出したhash。
    definition = canonical_json(definition_semantic_payload(builtin_lavender_workflow_definition()))
    graph = canonical_json(build_lavender_image_graph())
    assert hashlib.sha256(definition.encode()).hexdigest() == "0bb5283ae0ce61cce6aeb44954d89ad8dd65739166cbc1f94d9804175f19eef4"
    assert hashlib.sha256(graph.encode()).hexdigest() == "8cbcb909a7f8e886da4e7ddf044f60c984fd650bded093c48b34bd3d493064ad"


def test_core_caption_can_run_without_custom_node_and_keeps_raw_user_settings():
    caps = capabilities(missing_nodes=("DanbooruCaptionJSON",))
    _, public, selected = resolve(BF16, caps)
    assert public.available
    raw = "雪 (winter), (detail:1.2)"
    settings = {"positive_prompt": raw, "negative_prompt": "keep (negative)", "seed": 73}
    before = copy.deepcopy(settings)
    graph = bind_anima_image_graph(build_lavender_core_image_graph(), selection=selected, settings=settings, capabilities=caps, runtime_bindings=ANIMA_RUNTIME_BINDINGS)
    assert settings == before
    assert graph["4"]["inputs"]["text"] == format_lavender_caption(raw)
    assert graph["5"]["inputs"]["text"] == before["negative_prompt"]
    assert graph["7"]["inputs"]["model"] == ["10", 0]
    assert graph["10"]["class_type"] == "CFGZeroStar"
    assert graph["7"]["inputs"]["seed"] == 73
    assert len(graph) == 10 and "11" not in graph
    assert "DanbooruCaptionJSON" not in builtin_lavender_core_workflow_definition().required_capabilities


def test_legacy_run_is_not_rewritten_when_its_node_is_missing():
    caps = capabilities(missing_nodes=("DanbooruCaptionJSON",))
    _, _, selected = resolve(BF16, caps)
    with pytest.raises(ImageWorkflowBindingError, match="missing"):
        bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=caps, runtime_bindings=LAVENDER_RUNTIME_BINDINGS)
    graph = bind_anima_image_graph(build_lavender_image_graph(), selection=selected, capabilities=capabilities(), settings={"positive_prompt": "raw"}, runtime_bindings=LAVENDER_RUNTIME_BINDINGS)
    assert graph["11"]["inputs"]["image_description"] == "raw"
    assert graph["4"]["inputs"]["text"] == ["11", 0]


def test_binding_versions_cannot_be_swapped_or_client_modified():
    _, _, selected = resolve()
    with pytest.raises(ImageWorkflowBindingError, match="bindings"):
        bind_anima_image_graph(build_lavender_core_image_graph(), selection=selected, capabilities=capabilities(), runtime_bindings=LAVENDER_RUNTIME_BINDINGS)
    graph = build_lavender_core_image_graph()
    graph["7"]["inputs"]["model"] = ["1", 0]
    with pytest.raises(ImageWorkflowBindingError, match="exact"):
        bind_anima_image_graph(graph, selection=selected, capabilities=capabilities())


@pytest.mark.asyncio
async def test_fake_registry_preserves_v1_and_adds_v2_once():
    registry = WorkflowRegistry()
    old = registry.register(builtin_lavender_workflow_definition(), definition_id=BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID)
    old_graph = copy.deepcopy(old.compiled_graph)
    first = await ensure_builtin_image_workflows(registry, family_id=BF16.workflow)
    second = await ensure_builtin_image_workflows(registry, family_id=BF16.workflow)
    assert first == second and first.version == 2 and first.version_id != old.version_id
    assert old.compiled_graph == old_graph == build_lavender_image_graph()
    assert first.definition == builtin_lavender_core_workflow_definition()
    assert first.compiled_graph == build_lavender_core_image_graph()


@pytest.mark.asyncio
async def test_durable_registration_uses_new_version_and_old_receipt_without_mutation():
    backend = InMemoryWorkflowRegistry()
    current_scope = scope()
    original = builtin_lavender_workflow_definition().model_dump(mode="json")
    original["definition_id"] = BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID
    old = await backend.create_definition(current_scope, original, idempotency_key="builtin-image-anima-lavender-v1")

    class DurableProtocol:
        create_definition = backend.create_definition
        create_version = backend.create_version

    protocol = DurableProtocol()
    first = await ensure_builtin_image_workflows(protocol, family_id=BF16.workflow, scope=current_scope)
    second = await ensure_builtin_image_workflows(protocol, family_id=BF16.workflow, scope=current_scope)
    assert first["workflow_version_id"] == second["workflow_version_id"] != old["workflow_version_id"]
    assert first["version"] == 2 and first["verification"] != "verified"
    assert first["compiled_graph"] == build_lavender_core_image_graph()
    replay = await backend.create_definition(current_scope, original, idempotency_key="builtin-image-anima-lavender-v1")
    assert replay["compiled_graph"] == old["compiled_graph"] == build_lavender_image_graph()


def test_missing_cfg_is_per_model_even_after_custom_node_removal():
    entries = {x.label: x for x in ImageCatalogRegistry(capabilities=capabilities(missing_nodes=("CFGZeroStar", "DanbooruCaptionJSON"))).snapshot().selections}
    assert not entries[BF16.label].available
    assert entries[CAT.label].available and entries[NYA.label].available


@pytest.mark.asyncio
async def test_registry_failure_cannot_enter_api_legacy_signature_fallback():
    class ConflictingRegistry:
        def create_definition(self, *args, **kwargs):
            raise ValueError("existing receipt has a different immutable payload")

        def create_version(self, *args, **kwargs):
            raise AssertionError("must not replace the conflicting definition")

    with pytest.raises(RuntimeError, match="registration failed"):
        await ensure_builtin_image_workflows(ConflictingRegistry(), family_id=BF16.workflow, scope=scope())
    with pytest.raises(RuntimeError, match="immutable version registry"):
        await ensure_builtin_image_workflows(object(), family_id=BF16.workflow, scope=scope())


@pytest.mark.asyncio
async def test_api_run_worker_manifest_pin_v2_and_format_only_the_execution_prompt(tmp_path):
    class CoreOnlyAdapter(Adapter):
        async def capabilities(self):
            return capabilities(missing_nodes=("DanbooruCaptionJSON",))

    registry, queue, current_scope = WorkflowRegistry(), InMemoryRunQueue(), scope()
    adapter = CoreOnlyAdapter()
    app = create_app(queue=queue, scope=current_scope, auth_resolver=FakeScopeResolver(current_scope), adapter=adapter, workflow_registry=registry)
    raw = "a quiet (garden), (detail:1.2)"
    with TestClient(app) as client:
        catalog = client.get("/api/v1/image-generation/catalog").json()
        selected = next(item for item in catalog["selections"] if item["label"] == BF16.label)
        assert selected["available"]
        response = client.post("/api/v1/image-generations", json={"image_model_selection_id": selected["image_model_selection_id"], "prompt": raw, "seed": 73, "negative_prompt": "keep literal", "idempotency_key": "lavender-core-v2-e2e"})
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()["run_id"]]
    record = registry.get(run.request_json["workflow_version_id"])
    assert record.version == 2 and record.compiled_graph == build_lavender_core_image_graph()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), current_scope.model_copy(update={"role": MembershipRole.WORKER}), WorkerConfig("lavender-v2-regression"))
    bound = await worker._bind_image_graph(record.compiled_graph, run.request_json, runtime_bindings=record.definition.runtime_bindings)
    assert bound["4"]["inputs"]["text"] == format_lavender_caption(raw)
    assert bound["5"]["inputs"]["text"] == "keep literal"
    assert bound["7"]["inputs"]["seed"] == 73
    manifest = worker._manifest_for_workflow(run, record)
    assert manifest.workflow_version_id == record.version_id
    assert manifest.image_selection.settings["negative_prompt"] == "keep literal"
    assert run.request_json["prompt"] == raw

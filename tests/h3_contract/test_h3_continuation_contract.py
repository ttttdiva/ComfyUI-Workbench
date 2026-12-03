from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from generation_studio.core import PostgresCoreStore
from generation_studio.domain import MembershipRole, RunStatus, ScopeContext, opaque_id
from generation_studio.h3 import (
    H3Application,
    H3_CONTINUATION_LINEAGE_KEY,
    H3AssetBinding,
    PostgresH3Store,
    H3Store,
    H3WorkflowControls,
    _named_inputs_for_persist,
    _strip_lineage_from_named_inputs,
)
from generation_studio.h3_execution import (
    H3ExecutionError,
    ensure_continuation_summary,
    inject_h3_ultimate_upscale,
    validate_native_h3_graph_contract,
)
from generation_studio.llm import InMemoryPromptStore
from generation_studio.queue import InMemoryRunQueue
from tests.h3_contract.h3_graph_fixtures import (
    h3_base_t2va_graph,
    h3_native_rf2va_graph,
    h3_native_t2va_graph,
    h3_reference_rf2va_graph,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_extend_request_uses_canonical_typed_workflow_controls() -> None:
    from apps.api.main import H3ExtendRequest

    request = H3ExtendRequest.model_validate({
        "workflow_selector_id": "wsl_aaaaaaaaaaaa",
        "workflow_controls": {"duration_seconds": 10.0},
        "idempotency_key": "extend-contract-001",
    })
    assert isinstance(request.workflow_controls, H3WorkflowControls)
    assert request.workflow_controls.duration_seconds == 10.0

    with pytest.raises(ValidationError):
        H3ExtendRequest.model_validate({
            "workflow_selector_id": "wsl_aaaaaaaaaaaa",
            "workflow_controls": {"legacy_duration_seconds": 10.0},
            "idempotency_key": "extend-contract-002",
        })


@pytest.mark.asyncio
async def test_extend_requires_successful_video_parent(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()

    async def selector_resolver(scope, selector_id):
        del scope
        if selector_id == "wsl_fake":
            return ("wfv_fake", "rpf_fake", h3_reference_rf2va_graph())
        return None

    store = H3Store(
        InMemoryPromptStore(allow_synthetic_confirm=True),
        verified_selectors={"wsl_fake": ("wfv_fake", "rpf_fake")},
        selector_resolver=selector_resolver,
        run_store=queue,
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_reference",
            "output_kind": "video",
            "h3_application_id": opaque_id("h3a"),
            "h3_revision_id": opaque_id("h3r"),
            "h3_plan_id": opaque_id("h3p"),
        },
        idempotency_key="extend-parent-fail",
    )
    run = queue._runs[created.run.run_id]
    run.transition(RunStatus.CLAIMED)
    run.transition(RunStatus.RUNNING)
    run.transition(RunStatus.FAILED)
    with pytest.raises(ValueError, match="succeeded"):
        await store.extend_run(scope, run.run_id, workflow_selector_id="wsl_fake", idempotency_key="extend-001")


def test_lineage_round_trips_through_named_inputs_json() -> None:
    lineage = {
        "parent_run_id": opaque_id("run"),
        "parent_output_version_id": opaque_id("outv"),
        "source_asset_id": opaque_id("ast"),
        "continuation_index": 2,
    }
    named_inputs = {"prompt": "[video continuation] Continue motion."}
    persisted = _named_inputs_for_persist(named_inputs, lineage)
    assert persisted[H3_CONTINUATION_LINEAGE_KEY] == lineage
    restored_inputs, restored_lineage = _strip_lineage_from_named_inputs(persisted)
    assert restored_inputs == named_inputs
    assert restored_lineage == lineage


def test_application_from_record_restores_continuation_lineage() -> None:
    lineage = {"parent_run_id": opaque_id("run"), "continuation_index": 1}
    record = type(
        "Record",
        (),
        {
            "id": opaque_id("h3a"),
            "principal_id": opaque_id("prn"),
            "revision_id": opaque_id("h3r"),
            "workspace_id": opaque_id("wsp"),
            "project_id": opaque_id("prj"),
            "workflow_selector_id": opaque_id("wsl"),
            "workflow_proposal_id": opaque_id("wfp"),
            "proposal_checksum": "a" * 64,
            "semantic_diff_json": {},
            "named_inputs_json": _named_inputs_for_persist({"prompt": "Continue"}, lineage),
            "reference_bindings_json": {},
            "asset_bindings_json": [],
            "workflow_controls_json": {},
            "status": "awaiting_confirmation",
            "run_id": None,
            "idempotency_key": "extend-application-001",
            "confirm_idempotency_key": None,
            "confirmed_at": None,
            "created_at": None,
        },
    )()
    application = PostgresH3Store._application_from_record(record)
    assert application.continuation_lineage == lineage
    assert H3_CONTINUATION_LINEAGE_KEY not in application.named_inputs


@pytest.mark.asyncio
async def test_confirm_application_uses_persisted_continuation_lineage() -> None:
    scope = _scope()
    prompt_store = InMemoryPromptStore(allow_synthetic_confirm=True)
    store = H3Store(prompt_store)
    lineage = {
        "parent_run_id": opaque_id("run"),
        "parent_output_version_id": opaque_id("outv"),
        "source_asset_id": opaque_id("ast"),
        "continuation_index": 1,
    }
    application = H3Application(
        application_id=opaque_id("h3a"),
        principal_id=scope.principal_id,
        revision_id=opaque_id("h3r"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        workflow_selector_id=opaque_id("wsl"),
        workflow_proposal_id=opaque_id("wfp"),
        proposal_checksum="a" * 64,
        named_inputs={"prompt": ensure_continuation_summary("Continue motion.")},
        continuation_lineage=lineage,
        idempotency_key="confirm-lineage-001",
    )
    store.applications[application.application_id] = application
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    plan_id = opaque_id("h3p")
    store.revisions[application.revision_id] = SimpleNamespace(plan_id=plan_id)
    mock_plan = MagicMock()
    mock_plan.model_copy.return_value = mock_plan
    store.plans[plan_id] = mock_plan
    captured: dict[str, object] = {}

    async def capture_confirm(scope, proposal_id, idempotency_key, callback=None, *, callback_context=None):
        del scope, proposal_id, idempotency_key, callback
        captured["context"] = dict(callback_context or {})
        return {"run_id": opaque_id("run")}

    prompt_store.confirm_proposal = capture_confirm  # type: ignore[method-assign]
    confirmed = await store.confirm_application(scope, application.application_id, idempotency_key="confirm-lineage-001")
    assert confirmed.status == "confirmed"
    assert captured["context"]["continuation_lineage"] == lineage


@pytest.mark.asyncio
async def test_extend_run_preserves_workflow_controls_duration() -> None:
    """Extend passes workflow_controls into create_job; apply_revision snapshots them on the application."""
    scope = _scope()
    output_version_id = opaque_id("outv")
    checksum = "b" * 64
    binding = H3AssetBinding(
        source_type="output_version",
        source_id=output_version_id,
        media_type="video",
        label="<Video 1>",
        role="reference",
        source_checksum=checksum,
    )

    async def resolve_metadata(scope, bindings):
        del scope
        return {bindings[0]["source_id"]: {"checksum": checksum, "mime_type": "video/mp4"}}

    store = H3Store(
        InMemoryPromptStore(
            allow_synthetic_confirm=True,
            verified_workflow_ids={"wfv_reference"},
            verified_profile_ids={"rpf_reference"},
            workflow_reference_bindings={"video_1": "video"},
        ),
        verified_selectors={"wsl_reference": ("wfv_reference", "rpf_reference")},
        run_store=InMemoryRunQueue(),
        asset_metadata_resolver=resolve_metadata,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    controls = H3WorkflowControls.model_validate({"duration_seconds": 10.0})
    job = await store.create_job(
        scope,
        natural_request=ensure_continuation_summary("Continue the scene with coherent motion and audio."),
        purpose="h3_reference",
        provider_id="fake",
        model_id="fake-v1",
        asset_bindings=[binding.model_dump(mode="json")],
        workflow_controls=controls,
        idempotency_key="extend-controls-job",
    )
    await store.process_job(worker_scope, job.job_id)
    plan = await store.get_plan(scope, job.plan_id or "")
    assert plan.workflow_controls.duration_seconds == 10.0
    preview = await store.preview(scope, plan.plan_id, idempotency_key="extend-controls-preview")
    await store.validate_preview(
        scope,
        preview.preview_id,
        idempotency_key="extend-controls-validate",
        expected_plan_checksum=plan.plan_checksum,
    )
    revision = await store.get_revision(scope, plan.current_revision_id or "")
    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id="wsl_reference",
        idempotency_key="extend-controls-apply",
        continuation_lineage={
            "parent_run_id": opaque_id("run"),
            "parent_output_version_id": output_version_id,
            "source_asset_id": opaque_id("ast"),
            "continuation_index": 1,
        },
    )
    assert application.workflow_controls.duration_seconds == 10.0


@pytest.mark.asyncio
async def test_extend_run_rejects_image_to_video_selector_graph() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    base_graph = h3_base_t2va_graph()

    async def selector_resolver(scope, selector_id):
        del scope
        if selector_id == "wsl_base_only":
            return ("wfv_base", "rpf_base", base_graph)
        return ("wfv_reference", "rpf_reference", h3_reference_rf2va_graph())

    store = H3Store(
        InMemoryPromptStore(allow_synthetic_confirm=True),
        verified_selectors={"wsl_base_only": ("wfv_base", "rpf_base"), "wsl_reference": ("wfv_reference", "rpf_reference")},
        selector_resolver=selector_resolver,
        run_store=queue,
        asset_metadata_resolver=lambda scope, bindings: {bindings[0]["source_id"]: {"checksum": "b" * 64}},
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_reference",
            "output_kind": "video",
            "provider_id": "fake",
            "model_id": "fake-v1",
            "h3_application_id": opaque_id("h3a"),
            "h3_revision_id": opaque_id("h3r"),
            "h3_plan_id": opaque_id("h3p"),
        },
        idempotency_key="extend-parent-graph",
    )
    run = queue._runs[created.run.run_id]
    run.transition(RunStatus.CLAIMED)
    run.transition(RunStatus.RUNNING)
    run.output_kind = "video"
    run.output_version_id = opaque_id("outv")
    run.output_asset_ids = (opaque_id("ast"),)
    run.transition(RunStatus.OUTPUT_PENDING)
    run.transition(RunStatus.SUCCEEDED)
    with pytest.raises(ValueError, match="MiniMaxH3ReferenceToVideo"):
        await store.extend_run(scope, run.run_id, workflow_selector_id="wsl_base_only", idempotency_key="extend-graph-001")


@pytest.mark.asyncio
async def test_extend_run_rejects_unresolved_selector_graph() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()

    async def selector_resolver(scope, selector_id):
        del scope
        if selector_id == "wsl_no_graph":
            return ("wfv_no_graph", "rpf_no_graph")
        return None

    store = H3Store(
        InMemoryPromptStore(allow_synthetic_confirm=True),
        verified_selectors={"wsl_no_graph": ("wfv_no_graph", "rpf_no_graph")},
        selector_resolver=selector_resolver,
        run_store=queue,
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_reference",
            "output_kind": "video",
            "h3_application_id": opaque_id("h3a"),
            "h3_revision_id": opaque_id("h3r"),
            "h3_plan_id": opaque_id("h3p"),
        },
        idempotency_key="extend-parent-no-graph",
    )
    run = queue._runs[created.run.run_id]
    run.transition(RunStatus.CLAIMED)
    run.transition(RunStatus.RUNNING)
    run.output_kind = "video"
    run.output_version_id = opaque_id("outv")
    run.output_asset_ids = (opaque_id("ast"),)
    run.transition(RunStatus.OUTPUT_PENDING)
    run.transition(RunStatus.SUCCEEDED)
    with pytest.raises(ValueError, match="verified Reference workflow graph"):
        await store.extend_run(scope, run.run_id, workflow_selector_id="wsl_no_graph", idempotency_key="extend-no-graph-001")


def test_supported_h3_purposes_uses_compiled_graph_not_declared() -> None:
    assert PostgresCoreStore._supported_h3_purposes(h3_base_t2va_graph(), {"h3_reference"}) == ["h3_base"]
    assert PostgresCoreStore._supported_h3_purposes({}, {"h3_reference"}) == ["h3_reference"]
    assert PostgresCoreStore._supported_h3_purposes(h3_reference_rf2va_graph(), {"h3_base"}) == ["h3_reference"]


def test_native_h3_graph_contract_probe_ignores_template_resolution_limit() -> None:
    # Registry templates commonly use 1344x768 defaults; the request-bound
    # worker later resolves the certified 768x768 envelope.
    assert PostgresCoreStore._native_h3_graph_contract(h3_native_t2va_graph()) == "generation_studio.h3.native.v1"
    assert PostgresCoreStore._native_h3_graph_contract({}) is None


def test_native_ref2va_contract_is_independent_from_upscale_profile() -> None:
    graph = h3_native_rf2va_graph()
    graph["6"]["inputs"].update(
        {
            # These are the flattened COMFY_DYNAMICCOMBO_V3 spellings used
            # by the canonical Ref2VA workflow.  Native attestation must not
            # interpret their presence as an upscale capability.
            "ref_images.ref_image_0": ["__reference_image", 0],
            "ref_videos.ref_video_0": ["__reference_video", 0],
            "ref_video_audios.ref_video_audio_0": ["__reference_video", 1],
            "ref_audios.ref_audio_0": ["__reference_audio", 0],
            "width": ["__runtime_width", 0],
            "height": ["__runtime_height", 0],
            "length": ["__runtime_length", 0],
        }
    )
    before = copy.deepcopy(graph)

    assert PostgresCoreStore._native_h3_graph_contract(graph) == "generation_studio.h3.native.v1"
    assert graph == before
    with pytest.raises(H3ExecutionError):
        # Ref2VA remains intentionally unavailable for the certified whole-
        # frame upscale transform even though its native marker is present.
        inject_h3_ultimate_upscale(graph)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda graph: graph.update({"extra_h3": copy.deepcopy(graph["6"])}),
        lambda graph: graph["11"]["inputs"].update(latent_image=["6", 0]),
        lambda graph: graph["10"]["inputs"].update(conditioning=["6", 1]),
        lambda graph: graph.pop("12"),
        lambda graph: graph.update({"director": {"class_type": "MiniMaxH3Director", "inputs": {}}}),
    ],
)
def test_native_h3_contract_rejects_malformed_or_dasiwa_graphs(mutate) -> None:
    graph = h3_native_t2va_graph()
    mutate(graph)

    assert validate_native_h3_graph_contract(graph)
    assert PostgresCoreStore._native_h3_graph_contract(graph) is None


@pytest.mark.asyncio
async def test_apply_revision_persists_continuation_lineage_on_first_insert() -> None:
    scope = _scope()
    workflow_id = opaque_id("wfv")
    profile_id = opaque_id("rpf")
    selector_id = opaque_id("wsl")
    prompt_store = InMemoryPromptStore(
        allow_synthetic_confirm=True,
        verified_workflow_ids={workflow_id},
        verified_profile_ids={profile_id},
    )
    store = H3Store(prompt_store, verified_selectors={selector_id: (workflow_id, profile_id)})
    job = await store.create_job(
        scope,
        natural_request="Create a safe cinematic bakery scene.",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="lineage-apply-job",
    )
    await store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), job.job_id)
    plan = await store.get_plan(scope, job.plan_id or "")
    preview = await store.preview(scope, plan.plan_id, idempotency_key="lineage-apply-preview")
    await store.validate_preview(scope, preview.preview_id, idempotency_key="lineage-apply-validate")
    revision = await store.get_revision(scope, plan.current_revision_id or "")
    lineage = {
        "parent_run_id": opaque_id("run"),
        "parent_output_version_id": opaque_id("outv"),
        "source_asset_id": opaque_id("ast"),
        "continuation_index": 1,
    }
    application = await store.apply_revision(
        scope,
        revision.revision_id,
        workflow_selector_id=selector_id,
        idempotency_key="lineage-apply-001",
        continuation_lineage=lineage,
    )
    assert application.continuation_lineage == lineage
    persisted = _named_inputs_for_persist(application.named_inputs, application.continuation_lineage)
    assert persisted[H3_CONTINUATION_LINEAGE_KEY] == lineage


def test_postgres_h3_store_overrides_extend_run() -> None:
    assert "extend_run" in PostgresH3Store.__dict__


def test_continuation_summary_is_server_owned() -> None:
    assert ensure_continuation_summary("Extend the scene.").startswith("[video continuation]")


@pytest.mark.asyncio
async def test_continuation_index_increments_for_grandchild(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    store = H3Store(InMemoryPromptStore(allow_synthetic_confirm=True), run_store=queue)
    parent = await queue.create_run(
        scope,
        {
            "continuation_lineage": {"continuation_index": 1},
            "purpose": "h3_reference",
            "output_kind": "video",
            "h3_application_id": opaque_id("h3a"),
            "h3_revision_id": opaque_id("h3r"),
            "h3_plan_id": opaque_id("h3p"),
        },
        idempotency_key="chain-parent",
    )
    parent_run = queue._runs[parent.run.run_id]
    parent_run.transition(RunStatus.CLAIMED)
    parent_run.transition(RunStatus.RUNNING)
    parent_run.output_kind = "video"
    parent_run.output_version_id = opaque_id("outv")
    parent_run.output_asset_ids = (opaque_id("ast"),)
    parent_run.transition(RunStatus.OUTPUT_PENDING)
    parent_run.transition(RunStatus.SUCCEEDED)
    index = await store._continuation_index_for_parent(scope, parent_run)
    assert index == 2

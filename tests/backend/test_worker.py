from __future__ import annotations

import asyncio
import inspect
from datetime import datetime, timedelta, timezone

import pytest

import apps.worker.main as worker_main
import apps.worker.runner as worker_runner
from apps.worker.main import build_worker_from_env
from apps.worker.runner import StudioWorker, WorkerConfig, _image_settings, _immutable_image_controls
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import ExecutionManifest, IdempotencyConflict, MembershipRole, ScopeContext, opaque_id
from generation_studio.models import OutputVersion, Run
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
import generation_studio.queue as queue_module


def test_worker_promotes_scenario_prompt_into_catalog_settings() -> None:
    settings = _image_settings({
        "prompt": "character, cafe",
        "negative_prompt": "blurry",
        "seed": 123,
        "image_selection": {"settings": {"steps": 4}},
    })
    assert settings["prompt"] == "character, cafe"
    assert settings["negative_prompt"] == "blurry"
    assert settings["seed"] == 123
    assert settings["steps"] == 4


def test_worker_prefers_canonical_top_level_size_and_billing_controls() -> None:
    assert _immutable_image_controls(
        {
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
            "image_selection": {
                "settings": {
                    "width": 64,
                    "height": 64,
                    "accept_metered_generation": True,
                }
            },
        }
    ) == (1024, 1024, False)
    assert _immutable_image_controls(
        {
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
            "image_selection": {"settings": {"width": 64, "height": 64, "accept_metered_generation": True}},
        }
    ) == (1024, 1024, False)
    # The canonical nested selection envelope remains readable.
    assert _immutable_image_controls(
        {"image_selection": {"settings": {"width": 64, "height": 64, "accept_metered_generation": True}}}
    ) == (64, 64, True)
    with pytest.raises(ValueError, match="provided together"):
        _immutable_image_controls(
            {
                "width": 1024,
                "image_selection": {"settings": {"height": 64}},
            }
        )


def test_production_worker_entrypoint_wires_durable_h3_store() -> None:
    """Production worker construction must claim durable H3 jobs after restart."""
    source = inspect.getsource(build_worker_from_env)
    assert "PostgresH3Store" in source
    assert "PostgresCanvasStore" in source
    assert "selector_resolver=core_store.resolve_assistant_selector" in source
    assert "asset_validator=core_store.validate_assistant_context" in source
    assert "h3_store=h3_store" in source
    assert "canvas_store=canvas_store" in source


def test_worker_entrypoint_once_argument_is_explicit_and_default_is_forever() -> None:
    assert worker_main._parse_args([]).once is False
    assert worker_main._parse_args(["--once"]).once is True


@pytest.mark.asyncio
async def test_worker_main_once_runs_one_run_without_maintenance() -> None:
    class FakeWorker:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def run_once(self) -> None:
            self.calls.append("run_once")

        async def run_forever(self) -> None:
            self.calls.append("run_forever")

    worker = FakeWorker()
    await worker_main.main(worker, once=True)
    assert worker.calls == ["run_once"]


@pytest.mark.asyncio
async def test_worker_main_default_runs_forever() -> None:
    class FakeWorker:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def run_once(self) -> None:
            self.calls.append("run_once")

        async def run_forever(self) -> None:
            self.calls.append("run_forever")

    worker = FakeWorker()
    await worker_main.main(worker)
    assert worker.calls == ["run_forever"]


@pytest.mark.asyncio
async def test_worker_main_once_closes_runtime_and_provider_after_failure() -> None:
    class Closeable:
        def __init__(self) -> None:
            self.closed = 0

        async def aclose(self) -> None:
            self.closed += 1

    class FailingWorker:
        def __init__(self) -> None:
            self.runtime = Closeable()
            self.provider = Closeable()
            self._local_llm_runtime = self.runtime
            self._remote_video_provider = self.provider

        async def run_once(self) -> None:
            raise RuntimeError("synthetic once failure")

    worker = FailingWorker()
    with pytest.raises(RuntimeError, match="synthetic once failure"):
        await worker_main.main(worker, once=True)
    assert worker.runtime.closed == 1
    assert worker.provider.closed == 1


@pytest.mark.parametrize("worker_project_id", ["prj_project01", "prj_target01"])
def test_build_worker_from_env_constructs_h3_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path, worker_project_id: str,
) -> None:
    """envの明示projectがworker全体の固定scopeへ渡ることを確認する。"""
    values = {
        "GENERATION_STUDIO_DATABASE_URL": "postgresql+asyncpg://test.invalid/db",
        "GENERATION_STUDIO_COMFY_URL": "http://127.0.0.1:8188",
        "GENERATION_STUDIO_CAS_ROOT": str(tmp_path),
        "GENERATION_STUDIO_WORKER_ID": "wrk_worker1234",
        "GENERATION_STUDIO_WORKER_PRINCIPAL_ID": "prn_worker1234",
        "GENERATION_STUDIO_WORKER_SESSION_ID": "ses_worker1234",
        "GENERATION_STUDIO_WORKSPACE_ID": "wsp_workspace1",
        "GENERATION_STUDIO_PROJECT_ID": worker_project_id,
    }
    # The production factory reads worker-scoped names for these IDs.
    values["GENERATION_STUDIO_WORKER_WORKSPACE_ID"] = values.pop("GENERATION_STUDIO_WORKSPACE_ID")
    values["GENERATION_STUDIO_WORKER_PROJECT_ID"] = values.pop("GENERATION_STUDIO_PROJECT_ID")
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED", "true")
    monkeypatch.setenv("GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID", "example")
    monkeypatch.delenv("GENERATION_STUDIO_OLLAMA_URL", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_VIDEO_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_VIDEO_LLM_MODEL", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_VERIFIED_WORKFLOW_IDS", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_VERIFIED_PROFILE_IDS", raising=False)

    class DummyWorker:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class DummyH3:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class DummyCanvas:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class DummyExecutor:
        def __init__(self, adapter, storage, registry):
            self.adapter = adapter
            self.storage = storage
            self.registry = registry

    class DummyPipelineStore:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class DummyCore:
        def __init__(self, *args, **kwargs):
            pass

        def resolve_assistant_selector(self, *args, **kwargs):
            return None

        def validate_assistant_context(self, *args, **kwargs):
            return None

        def resolve_h3_binding_metadata(self, *args, **kwargs):
            return None

    class DummyPrompt:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    factory = object()
    monkeypatch.setattr(worker_main, "create_engine", lambda value: object())
    monkeypatch.setattr(worker_main, "create_session_factory", lambda value: factory)
    monkeypatch.setattr(worker_main, "PostgresRunStore", DummyPrompt)
    monkeypatch.setattr(worker_main, "PostgresCoreStore", DummyCore)
    monkeypatch.setattr(worker_main, "PostgresPromptStore", DummyPrompt)
    monkeypatch.setattr(worker_main, "PostgresH3Store", DummyH3)
    monkeypatch.setattr(worker_main, "PostgresCanvasStore", DummyCanvas)
    monkeypatch.setattr(worker_main, "HttpComfyAdapter", lambda *args, **kwargs: object())
    monkeypatch.setattr(worker_main, "PostgresWorkflowRegistry", lambda *args, **kwargs: object())
    monkeypatch.setattr(worker_main, "CasStorage", lambda *args, **kwargs: object())
    monkeypatch.setattr(worker_main, "PipelineExecutor", DummyExecutor)
    monkeypatch.setattr(worker_main, "PostgresPipelineStore", DummyPipelineStore)
    monkeypatch.setattr(worker_main, "StudioWorker", DummyWorker)

    worker = worker_main.build_worker_from_env()
    scope = worker.args[3]
    assert scope == ScopeContext(
        principal_id="prn_worker1234",
        session_id="ses_worker1234",
        workspace_id="wsp_workspace1",
        project_id=worker_project_id,
        role=MembershipRole.WORKER,
    )
    assert worker.kwargs["body_repair_processor"].scope == scope
    assert worker.kwargs["body_repair_processor"].run_store is worker.args[0]
    assert isinstance(worker.kwargs["h3_store"], DummyH3)
    assert isinstance(worker.kwargs["canvas_store"], DummyCanvas)
    assert worker.kwargs["canvas_store"].args[0] is factory
    assert worker.kwargs["canvas_store"].kwargs["run_store"] is worker.args[0]
    assert worker.kwargs["h3_store"].kwargs["selector_resolver"].__self__ is worker.kwargs["core_store"]
    assert worker.kwargs["h3_store"].kwargs["asset_validator"].__self__ is worker.kwargs["core_store"]
    video_prompt_generator = worker.kwargs["video_store"].prompt_generator
    assert video_prompt_generator.default_provider_id == "llp_local_openai"
    assert video_prompt_generator.default_model_id == "lmd_qwen3_8_27b"

    providers = worker.kwargs["llm_store"].kwargs["providers"]
    assert providers.deepinfra is not None
    assert providers.local_openai is not None
    from generation_studio.llm import local_llm_capability_rows
    from generation_studio.shared_local_config import SharedLocalConfig
    worker_models = {row.model_id for row in providers.local_openai.capabilities()}
    api_models = {row.model_id for row in local_llm_capability_rows(None, SharedLocalConfig.from_env())}
    assert worker_models == api_models
    assert "shared:example" in worker_models
    assert providers.local_openai._shared_client is not None
    asyncio.run(providers.local_openai.close())
    assert providers.deepinfra._api_key_resolver is None  # uses the environment directly


def make_scope() -> ScopeContext:
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)


@pytest.mark.asyncio
async def test_remote_manifest_reconstructs_structured_image_semantics(tmp_path) -> None:
    scope = make_scope()
    queue = InMemoryRunQueue()
    semantics = {
        "characters": [
            {
                "prompt": "hero",
                "negative_prompt": "helmet",
                "position": {"x": 0.25, "y": 0.5},
            },
            {"prompt": "friend", "negative_prompt": "", "position": None},
        ],
        "preserve_character_order": True,
        "image_to_image": None,
        "inpaint": None,
        "vibes": [],
    }
    selection = {
        "image_model_selection_id": opaque_id("ims"),
        "engine_id": opaque_id("ien"),
        "family_id": opaque_id("ifm"),
        "model_id": opaque_id("imd"),
        "max_input_assets": 2,
        "max_reference_assets": 0,
        "settings": {},
    }
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "model_id": "novelai-diffusion-v5-full",
            "novelai_api_model_id": "nai-diffusion-5-full",
            "prompt": "immutable panel",
            "input_asset_ids": [],
            "width": 832,
            "height": 1216,
            "accept_metered_generation": False,
            "image_selection": selection,
            "image_semantics": semantics,
        },
        idempotency_key="worker-semantic-manifest-01",
    )
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("worker-semantic-manifest"),
    )
    manifest = worker._manifest(created.run)
    assert manifest.image_semantics.model_dump(mode="json") == semantics
    assert manifest.image_selection is not None
    assert manifest.image_selection.model_dump(mode="json") == selection


@pytest.mark.asyncio
async def test_image_semantics_changes_conflict_idempotency_even_without_other_changes() -> None:
    scope = make_scope()
    base = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "remote_image",
        "provider_id": "novelai",
        "model_id": "novelai-diffusion-v4.5-full",
        "novelai_api_model_id": "nai-diffusion-4-5-full",
        "prompt": "same prompt",
        "input_asset_ids": [],
        "image_semantics": {
            "characters": [
                {
                    "prompt": "hero",
                    "negative_prompt": "none",
                    "position": {"x": 0.2, "y": 0.5},
                }
            ],
            "preserve_character_order": True,
            "image_to_image": None,
            "inpaint": None,
            "vibes": [],
        },
    }
    queue = InMemoryRunQueue()
    await queue.create_run(scope, base, idempotency_key="worker-semantic-idempotency-01")
    variants = (
        {
            **base["image_semantics"],
            "characters": [
                {
                    "prompt": "villain",
                    "negative_prompt": "none",
                    "position": {"x": 0.2, "y": 0.5},
                }
            ],
        },
        {
            **base["image_semantics"],
            "characters": [
                {
                    "prompt": "hero",
                    "negative_prompt": "none",
                    "position": {"x": 0.8, "y": 0.5},
                }
            ],
        },
        {
            **base["image_semantics"],
            "inpaint": {
                "asset_id": "ast_source01",
                "mask_asset_id": "ast_mask0001",
                "add_original_image": True,
            },
        },
        {
            **base["image_semantics"],
            "vibes": [{"asset_id": "ast_vibe0001", "strength": 0.8}],
        },
    )
    for semantic_variant in variants:
        with pytest.raises(IdempotencyConflict):
            await queue.create_run(
                scope,
                {**base, "image_semantics": semantic_variant},
                idempotency_key="worker-semantic-idempotency-01",
            )


@pytest.mark.asyncio
async def test_fake_worker_ingests_and_completes(tmp_path) -> None:
    scope = make_scope()
    queue = InMemoryRunQueue()
    await queue.create_run(scope, {"prompt": "fake"}, idempotency_key="worker-test-1")
    adapter = FakeComfyAdapter()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope, WorkerConfig("worker-a"))
    run_id = await worker.run_once()
    run = await queue.get_run(scope, run_id)
    assert run.status.value == "succeeded"
    assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_worker_reconciles_canvas_only_after_durable_completion(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Canvas projection is invoked after the Run output transaction commits."""

    scope = make_scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "canvas projection"}, idempotency_key="worker-canvas-order-1")
    calls: list[tuple[str, str | None]] = []

    async def reconcile(reconcile_scope, *, run_id, store):
        assert store is canvas_store
        committed = await queue.get_run(reconcile_scope, run_id)
        calls.append((committed.status.value, committed.output_version_id))

    canvas_store = object()
    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope,
        WorkerConfig("worker-canvas-order"),
        canvas_store=canvas_store,
    )

    assert await worker.run_once() == created.run.run_id
    assert calls and calls[0][0] == "succeeded"
    assert isinstance(calls[0][1], str) and calls[0][1].startswith("outv_")
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert completed.output_version_id == calls[0][1]


@pytest.mark.asyncio
async def test_canvas_reconcile_failure_does_not_change_successful_run(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A projection outage leaves durable output rows and Run success intact."""

    scope = make_scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "canvas outage"}, idempotency_key="worker-canvas-failure-1")

    attempts = 0

    async def reconcile(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("simulated Canvas projection outage")

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope,
        WorkerConfig("worker-canvas-failure"),
        canvas_store=object(),
    )

    assert await worker.run_once() == created.run.run_id
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert completed.output_version_id is not None
    assert len(queue._assets) == 1
    assert len(queue._manifests) == 1
    assert len(queue._output_versions) == 1
    # The recovery slot retries the same completed Run after the transient
    # projection failure; the durable output rows are not duplicated.
    assert await worker.reconcile_canvas_completed_runs() == [created.run.run_id]
    assert attempts == 2
    assert len(queue._assets) == 1
    assert len(queue._output_versions) == 1


@pytest.mark.asyncio
async def test_canvas_reconcile_maintenance_recovers_committed_run(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """A restart-style maintenance pass retries a committed completion."""

    scope = make_scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "canvas restart"}, idempotency_key="worker-canvas-recovery-1")
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope,
        WorkerConfig("worker-canvas-recovery", storage_reconcile_seconds=1),
    )
    assert await worker.run_once() == created.run.run_id
    worker.canvas_store = object()
    calls: list[str] = []

    async def reconcile(_scope, *, run_id, store):
        assert store is worker.canvas_store
        calls.append(run_id)

    monkeypatch.setattr(worker_runner, "reconcile_canvas_bindings", reconcile)
    assert await worker.reconcile_canvas_completed_runs() == [created.run.run_id]
    assert calls == [created.run.run_id]


@pytest.mark.asyncio
async def test_worker_running_cancel_is_terminal_and_targeted(tmp_path) -> None:
    """A cancellation observed during Comfy polling must finish the Run."""

    scope = make_scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "cancel while running"}, idempotency_key="worker-cancel-running-1")
    adapter = FakeComfyAdapter(auto_complete=False)
    worker = StudioWorker(
        queue,
        adapter,
        CasStorage(tmp_path),
        scope,
        WorkerConfig("worker-cancel-running", poll_seconds=0.001, max_poll_seconds=2.0),
    )

    task = asyncio.create_task(worker.run_once())
    try:
        for _ in range(1000):
            current = await queue.get_run(scope, created.run.run_id)
            if current.status.value == "running" and current.prompt_id is not None:
                break
            await asyncio.sleep(0)
        else:
            raise AssertionError("worker did not submit a running Comfy prompt")

        await queue.cancel(scope, created.run.run_id)
        assert await asyncio.wait_for(task, timeout=2.0) == created.run.run_id
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    final = await queue.get_run(scope, created.run.run_id)
    assert final.status.value == "cancelled"
    assert final.cancel_requested is True
    assert final.output_version_id is None
    assert adapter.cancel_count == 1


@pytest.mark.asyncio
async def test_worker_reconcile_expired_lease(tmp_path) -> None:
    scope = make_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(scope, {"prompt": "restart"}, idempotency_key="restart-test-1")
    lease = await queue.claim_next(worker_scope, "dead-worker")
    assert lease is not None
    await queue.start(worker_scope, lease)
    # Simulate a process restart by making the lease stale before recovery.
    run = queue._runs[created.run.run_id]
    from datetime import datetime, timedelta, timezone
    run.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    worker = StudioWorker(queue, FakeComfyAdapter(), CasStorage(tmp_path), worker_scope, WorkerConfig("new-worker"))
    assert created.run.run_id in await worker.recover()
    assert (await queue.get_run(scope, created.run.run_id)).status.value == "queued"


@pytest.mark.asyncio
async def test_authorized_target_worker_reclaims_same_run_after_restart_and_rejects_other_project(tmp_path) -> None:
    """固定project workerが別projectを越境せず自身のstale Runを再開する。"""

    target_scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    default_scope = target_scope.model_copy(update={"project_id": opaque_id("prj")})
    default_worker_scope = default_scope.model_copy(update={"role": MembershipRole.WORKER})
    worker_scope = target_scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    target = await queue.create_run(target_scope, {"prompt": "target"}, idempotency_key="target-restart-1")
    assert await queue.claim_next(default_worker_scope, "worker-default") is None
    foreign = await queue.create_run(default_scope, {"prompt": "foreign"}, idempotency_key="foreign-restart-1")

    old_lease = await queue.claim_next(worker_scope, "worker-target-old")
    assert old_lease is not None and old_lease.run_id == target.run.run_id
    await queue.start(worker_scope, old_lease)
    queue._runs[target.run.run_id].lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)

    restarted = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("worker-target-restarted"),
    )
    assert target.run.run_id in await restarted.recover()
    assert (await queue.get_run(target_scope, target.run.run_id)).status.value == "queued"
    assert await restarted.run_once() == target.run.run_id
    assert (await queue.get_run(target_scope, target.run.run_id)).status.value == "succeeded"
    assert (await queue.get_run(default_scope, foreign.run.run_id)).status.value == "queued"
    assert queue._runs[target.run.run_id].fencing_token > old_lease.fencing_token


@pytest.mark.asyncio
async def test_worker_recover_terminalizes_exhausted_canvas_prompt_lease(tmp_path) -> None:
    """An exhausted Canvas PromptJob is failed/fenced instead of left running."""

    from generation_studio.llm import InMemoryPromptStore, PromptRequest

    scope = make_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    prompt_store = InMemoryPromptStore()
    prompt_job = await prompt_store.create_job(
        scope,
        PromptRequest(
            media="canvas",
            purpose="canvas_plan",
            request="Recover the exhausted Canvas lease",
            provider_id="fake",
            model_id="fake-v1",
            idempotency_key="worker-canvas-prompt-lease-expired-01",
        ),
    )
    claimed = await prompt_store.claim_job(scope, worker_id="wrk_dead_canvas")
    assert claimed is not None
    prompt_store.jobs[prompt_job.job_id] = claimed.model_copy(
        update={"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}
    )

    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("wrk_recovery_canvas"),
        llm_store=prompt_store,
    )

    recovered = await worker.recover()
    assert prompt_job.job_id in recovered
    terminal = await prompt_store.get_job(scope, prompt_job.job_id)
    assert terminal.status == "failed"
    assert terminal.error_code == "worker_lease_expired"
    assert terminal.fencing_token == claimed.fencing_token + 1
    assert terminal.lease_owner is None
    assert terminal.lease_expires_at is None


@pytest.mark.asyncio
async def test_fake_ingest_is_ordered_and_idempotent(tmp_path) -> None:
    scope = make_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "lineage"}, idempotency_key="lineage-test-1")
    lease = await queue.claim_next(worker_scope, "worker-lineage")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=scope,
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="test",
    )
    cas = CasStorage(tmp_path).ingest(b"lineage", mime_type="image/png", provenance={"checksum": "exact"})
    metadata = {
        "asset_id": cas.asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": cas.checksum,
        "mime_type": cas.mime_type,
        "byte_size": cas.byte_size,
        "storage_key": cas.storage_key,
        "source": "comfy",
        "provenance": cas.provenance or {},
    }
    done = await queue.ingest_output(worker_scope, lease, manifest, metadata)
    duplicate = await queue.ingest_output(worker_scope, lease, manifest, metadata)
    assert done.status.value == duplicate.status.value == "succeeded"
    assert done.output_version_id == duplicate.output_version_id
    assert len(queue._assets) == 1
    assert len(queue._manifests) == 1
    assert len(queue._output_versions) == 1
    for changed in (
        manifest.model_copy(update={"prompt": "different"}),
        manifest.model_copy(update={"seed": 42}),
        manifest.model_copy(update={"input_asset_ids": (opaque_id("ast"),)}),
        manifest.model_copy(update={"compiler_version": "different"}),
    ):
        with pytest.raises(IdempotencyConflict):
            await queue.ingest_output(worker_scope, lease, changed, metadata)


@pytest.mark.asyncio
async def test_partial_ingest_failure_quarantines_then_retries_with_cas_dedupe(tmp_path) -> None:
    scope = make_scope()

    class FlakyQueue(InMemoryRunQueue):
        fail_once = True

        async def ingest_output(self, *args, **kwargs):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("simulated output-version transaction failure")
            return await super().ingest_output(*args, **kwargs)

    queue = FlakyQueue()
    created = await queue.create_run(scope, {"prompt": "retry"}, idempotency_key="lineage-retry-1")
    adapter = FakeComfyAdapter()
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope, WorkerConfig("worker-retry"))
    assert await worker.run_once() == created.run.run_id
    quarantined = await queue.get_run(scope, created.run.run_id)
    assert quarantined.status.value == "quarantined"
    assert quarantined.output_pending is False
    retried = await queue.retry(scope, created.run.run_id)
    assert retried.status.value == "queued"
    assert await worker.run_once() == created.run.run_id
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert completed.output_version_id is not None
    assert len(queue._assets) == 1  # physical CAS and metadata are deduplicated


@pytest.mark.asyncio
async def test_fake_output_version_partial_failure_rolls_back_rows(monkeypatch, tmp_path) -> None:
    scope = make_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "rollback"}, idempotency_key="lineage-rollback-1")
    lease = await queue.claim_next(worker_scope, "worker-rollback")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=scope,
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="c" * 64,
        compiled_graph_hash="d" * 64,
        compiler_version="test",
    )
    cas = CasStorage(tmp_path).ingest(b"rollback", mime_type="image/png")
    metadata = {
        "asset_id": cas.asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": cas.checksum,
        "mime_type": cas.mime_type,
        "byte_size": cas.byte_size,
        "storage_key": cas.storage_key,
    }
    original = queue_module.OutputVersion

    def explode(**_kwargs):
        raise RuntimeError("output version insert failed")

    monkeypatch.setattr(queue_module, "OutputVersion", explode)
    with pytest.raises(RuntimeError):
        await queue.ingest_output(worker_scope, lease, manifest, metadata)
    assert queue._assets == {}
    assert queue._manifests == {}
    assert queue._output_versions == {}
    pending = await queue.get_run(scope, created.run.run_id)
    assert pending.status.value == "output_pending"

    monkeypatch.setattr(queue_module, "OutputVersion", original)
    done = await queue.ingest_output(worker_scope, lease, manifest, metadata)
    assert done.status.value == "succeeded"


def test_output_version_fk_is_composite_scope_bound() -> None:
    run_fks = {
        tuple(column.name for column in constraint.columns): tuple(element.target_fullname for element in constraint.elements)
        for constraint in Run.__table__.foreign_key_constraints
    }
    output_fks = {
        tuple(column.name for column in constraint.columns): tuple(element.target_fullname for element in constraint.elements)
        for constraint in OutputVersion.__table__.foreign_key_constraints
    }
    assert run_fks[("workspace_id", "project_id", "output_version_id")] == (
        "output_versions.workspace_id",
        "output_versions.project_id",
        "output_versions.id",
    )
    assert output_fks[("workspace_id", "project_id", "run_id")] == (
        "runs.workspace_id",
        "runs.project_id",
        "runs.id",
    )

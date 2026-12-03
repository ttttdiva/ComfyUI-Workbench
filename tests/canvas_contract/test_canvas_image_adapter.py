from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from apps.api.main import create_app
from generation_studio.canvas import (
    CanvasExecutionDispatcher,
    CanvasNode,
    InMemoryCanvasStore,
)
from generation_studio.domain import (
    AssetMetadata,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _scope(*, project_id: str = "prj_aaaaaaaaaaaa") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id=project_id,
        role=MembershipRole.OWNER,
    )


async def _register_image_asset(
    queue: InMemoryRunQueue,
    storage: CasStorage,
    scope: ScopeContext,
    *,
    asset_id: str,
    data: bytes,
) -> str:
    """Register a ready scoped Asset backed by the test CAS object."""

    cas_object = storage.ingest(
        data,
        mime_type="image/png",
        width=64,
        height=64,
        asset_id=asset_id,
    )
    await queue.create_asset(
        scope,
        AssetMetadata(
            asset_id=cas_object.asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            checksum=cas_object.checksum,
            mime_type=cas_object.mime_type,
            byte_size=cas_object.byte_size,
            width=cas_object.width,
            height=cas_object.height,
            storage_key=cas_object.storage_key,
        ),
    )
    return cas_object.asset_id


def test_image_dispatcher_only_intercepts_image_execution_binding() -> None:
    async def scenario() -> None:
        scope = _scope()
        image_calls: list[dict] = []

        async def image_dispatcher(_scope, _node, **payload):
            image_calls.append(payload)
            return {"run_id": "run_image_adapter_01"}

        class PromptStore:
            async def create_job(self, _scope, request):
                return {"job_id": "pgj_prompt_adapter_01", "request": request}

        dispatcher = CanvasExecutionDispatcher(
            prompt_store=PromptStore(),
            image_dispatcher=image_dispatcher,
        )
        store = InMemoryCanvasStore(dispatcher=dispatcher)
        canvas = await store.create_canvas(scope, title="Routing")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "adapter-routing-add",
                "payload": {
                    "node": {
                        "node_id": "cvn_adapter_prompt",
                        "kind": "image",
                        "title": "Prompt-routed image",
                        "instruction": "Keep prompt routing",
                        "execution": {
                            "kind": "prompt",
                            "provider_id": "llp_fake_local",
                            "model_id": "lmd_fake_local",
                        },
                    }
                },
            },
        )
        generated = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "adapter-routing-generate",
                "payload": {"node_id": "cvn_adapter_prompt"},
            },
        )
        assert image_calls == []
        assert generated.action.result_json is not None
        assert generated.action.result_json["dispatch"]["job_id"] == "pgj_prompt_adapter_01"

    asyncio.run(scenario())


def test_generate_dispatch_injects_canvas_action_idempotency_key() -> None:
    async def scenario() -> None:
        scope = _scope()
        calls: list[dict] = []

        async def image_dispatcher(_scope, _node, **payload):
            calls.append(payload)
            return {"run_id": "run_image_adapter_02"}

        store = InMemoryCanvasStore(
            dispatcher=CanvasExecutionDispatcher(image_dispatcher=image_dispatcher)
        )
        canvas = await store.create_canvas(scope, title="Idempotency")
        revision = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": revision.checksum,
                "idempotency_key": "adapter-idempotency-add",
                "payload": {
                    "node": {
                        "node_id": "cvn_adapter_image",
                        "kind": "image",
                        "title": "Image",
                        "execution": {"kind": "image"},
                    }
                },
            },
        )
        await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "generate_node",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "adapter-idempotency-generate",
                "payload": {
                    "node_id": "cvn_adapter_image",
                    # A caller-supplied value must not override the action key.
                    "idempotency_key": "spoofed-run-key",
                },
            },
        )
        assert len(calls) == 1
        assert calls[0]["payload"]["idempotency_key"] == "adapter-idempotency-generate"

    asyncio.run(scenario())


def test_production_image_adapter_prepares_and_enqueues_canonical_run() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
    selection_id = catalog.snapshot().selections[0].image_model_selection_id
    # Keep the RunStore deterministic while omitting ``scope=``/``queue=`` so
    # create_app follows its non-fake Canvas composition and late-binds the
    # production adapter onto the injected Canvas store.
    app = create_app(
        run_store=queue,
        image_catalog=catalog,
        canvas_store=InMemoryCanvasStore(),
    )
    dispatcher = app.state.studio.canvas_store.dispatcher
    callback = dispatcher.image_dispatcher
    assert callable(callback)
    node = CanvasNode(
        node_id="cvn_adapter_http",
        kind="image",
        title="Canonical image",
        instruction="A safe image request",
        execution={"kind": "image", "model_id": selection_id},
    )
    result = asyncio.run(
        callback(
            scope,
            node,
            payload={
                "request": "A safe image request",
                "idempotency_key": "adapter-http-generate",
                # Provider/model values in the action payload are ignored.
                "provider_id": "untrusted-provider",
                "image_model_selection_id": "ims_untrusted_payload",
            },
        )
    )
    dispatch = result.model_dump(mode="json")
    assert dispatch["run_id"].startswith("run_")
    run = asyncio.run(queue.get_run(scope, dispatch["run_id"]))
    assert run.idempotency_key == "adapter-http-generate"
    assert run.request_json["prompt"] == "A safe image request"
    assert run.request_json["image_model_selection_id"] == selection_id
    assert run.request_json["executor_kind"] == "remote_image"


def test_production_image_adapter_fails_closed_without_selection_or_request() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
    app = create_app(
        run_store=queue,
        image_catalog=catalog,
        canvas_store=InMemoryCanvasStore(),
    )
    callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
    node = CanvasNode(
        node_id="cvn_adapter_fail",
        kind="image",
        title="Invalid image",
        instruction="",
        execution={"kind": "image", "model_id": "novelai-diffusion-v4.5-full"},
    )
    try:
        asyncio.run(
            callback(
                scope,
                node,
                payload={"idempotency_key": "adapter-fail-generate"},
            )
        )
    except ValueError:
        pass
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("invalid Canvas image dispatch unexpectedly succeeded")
    assert queue._runs == {}

    valid_selection = catalog.snapshot().selections[0].image_model_selection_id
    empty_request_node = CanvasNode(
        node_id="cvn_adapter_empty_request",
        kind="image",
        title="Empty request",
        instruction="",
        execution={"kind": "image", "model_id": valid_selection},
    )
    try:
        asyncio.run(
            callback(
                scope,
                empty_request_node,
                payload={"idempotency_key": "adapter-empty-request"},
            )
        )
    except ValueError:
        pass
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("empty Canvas image request unexpectedly succeeded")
    assert queue._runs == {}


def test_production_image_adapter_preserves_inpaint_semantics_and_action_override(tmp_path: Path) -> None:
    async def scenario() -> None:
        scope = _scope()
        queue = InMemoryRunQueue()
        storage = CasStorage(tmp_path)
        source_asset_id = await _register_image_asset(
            queue,
            storage,
            scope,
            asset_id="ast_canvas_inpaint_source",
            data=b"canvas-inpaint-source",
        )
        mask_asset_id = await _register_image_asset(
            queue,
            storage,
            scope,
            asset_id="ast_canvas_inpaint_mask",
            data=b"canvas-inpaint-mask",
        )
        catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
        selection = next(
            item
            for item in catalog.snapshot().selections
            if item.structured_capabilities.inpaint_mode != "unsupported"
        )
        app = create_app(
            run_store=queue,
            image_catalog=catalog,
            canvas_store=InMemoryCanvasStore(),
        )
        callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
        assert callable(callback)
        node = CanvasNode(
            node_id="cvn_adapter_inpaint",
            kind="image",
            title="Inpaint",
            instruction="A safe inpaint request",
            # ノード既定値のImg2Imgはaction側のInpaintで上書きされる。
            payload={
                "image_semantics": {
                    "image_to_image": {
                        "asset_id": source_asset_id,
                        "strength": 0.31,
                    }
                }
            },
            execution={"kind": "image", "model_id": selection.image_model_selection_id},
        )
        result = await callback(
            scope,
            node,
            payload={
                "request": "A safe inpaint request",
                "idempotency_key": "adapter-inpaint-generate",
                "image_semantics": {
                    "inpaint": {
                        "asset_id": source_asset_id,
                        "mask_asset_id": mask_asset_id,
                        "add_original_image": True,
                    }
                },
                # provider/model identityはexecution bindingから解決され、action値は無視される。
                "provider_id": "untrusted-provider",
                "model_id": "untrusted-model",
            },
        )
        run = await queue.get_run(scope, result.run_id)
        semantics = run.request_json["image_semantics"]
        assert semantics["image_to_image"] is None
        assert semantics["inpaint"] == {
            "asset_id": source_asset_id,
            "mask_asset_id": mask_asset_id,
            "add_original_image": True,
        }
        assert run.request_json["input_asset_ids"] == [source_asset_id, mask_asset_id]
        assert run.request_json["image_model_selection_id"] == selection.image_model_selection_id
        assert run.request_json["provider_id"] != "untrusted-provider"

    asyncio.run(scenario())


def test_production_image_adapter_rejects_same_inpaint_source_and_mask(tmp_path: Path) -> None:
    async def scenario() -> None:
        scope = _scope()
        queue = InMemoryRunQueue()
        storage = CasStorage(tmp_path)
        asset_id = await _register_image_asset(
            queue,
            storage,
            scope,
            asset_id="ast_canvas_inpaint_same",
            data=b"canvas-inpaint-same",
        )
        catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
        selection_id = catalog.snapshot().selections[0].image_model_selection_id
        app = create_app(
            run_store=queue,
            image_catalog=catalog,
            canvas_store=InMemoryCanvasStore(),
        )
        callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
        assert callable(callback)
        node = CanvasNode(
            node_id="cvn_adapter_same_asset",
            kind="image",
            title="Invalid inpaint",
            instruction="A safe request",
            execution={"kind": "image", "model_id": selection_id},
        )
        with pytest.raises(ValueError, match="different assets"):
            await callback(
                scope,
                node,
                payload={
                    "request": "A safe request",
                    "idempotency_key": "adapter-inpaint-same",
                    "image_semantics": {
                        "inpaint": {
                            "asset_id": asset_id,
                            "mask_asset_id": asset_id,
                        }
                    },
                },
            )
        assert queue._runs == {}

    asyncio.run(scenario())


def test_production_image_adapter_rejects_unknown_typed_semantics_without_queueing() -> None:
    async def scenario() -> None:
        scope = _scope()
        queue = InMemoryRunQueue()
        catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
        selection_id = catalog.snapshot().selections[0].image_model_selection_id
        app = create_app(
            run_store=queue,
            image_catalog=catalog,
            canvas_store=InMemoryCanvasStore(),
        )
        callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
        assert callable(callback)
        node = CanvasNode(
            node_id="cvn_adapter_unknown_semantics",
            kind="image",
            title="Unknown semantics",
            instruction="A safe request",
            execution={"kind": "image", "model_id": selection_id},
        )
        with pytest.raises(ValueError, match="Extra inputs|extra|unknown|forbidden"):
            await callback(
                scope,
                node,
                payload={
                    "request": "A safe request",
                    "idempotency_key": "adapter-inpaint-unknown",
                    "image_semantics": {
                        "inpaint": {
                            "asset_id": "ast_canvas_unknown_source",
                            "mask_asset_id": "ast_canvas_unknown_mask",
                            "unexpected_control": True,
                        }
                    },
                },
            )
        assert queue._runs == {}

    asyncio.run(scenario())


def test_production_image_adapter_rejects_mutually_exclusive_typed_semantics_without_queueing() -> None:
    async def scenario() -> None:
        scope = _scope()
        queue = InMemoryRunQueue()
        catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
        selection_id = catalog.snapshot().selections[0].image_model_selection_id
        app = create_app(
            run_store=queue,
            image_catalog=catalog,
            canvas_store=InMemoryCanvasStore(),
        )
        callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
        assert callable(callback)
        node = CanvasNode(
            node_id="cvn_adapter_exclusive_semantics",
            kind="image",
            title="Exclusive semantics",
            instruction="A safe request",
            execution={"kind": "image", "model_id": selection_id},
        )
        with pytest.raises(ValueError, match="mutually exclusive"):
            await callback(
                scope,
                node,
                payload={
                    "request": "A safe request",
                    "idempotency_key": "adapter-inpaint-exclusive",
                    "image_semantics": {
                        "image_to_image": {
                            "asset_id": "ast_canvas_img2img",
                            "strength": 0.7,
                        },
                        "inpaint": {
                            "asset_id": "ast_canvas_inpaint_source",
                            "mask_asset_id": "ast_canvas_inpaint_mask",
                        },
                    },
                },
            )
        assert queue._runs == {}

    asyncio.run(scenario())


def test_production_image_adapter_rejects_cross_scope_inpaint_asset(tmp_path: Path) -> None:
    async def scenario() -> None:
        scope = _scope()
        foreign_scope = _scope(project_id="prj_bbbbbbbbbbbb")
        queue = InMemoryRunQueue()
        storage = CasStorage(tmp_path)
        foreign_source_id = await _register_image_asset(
            queue,
            storage,
            foreign_scope,
            asset_id="ast_canvas_foreign_source",
            data=b"canvas-foreign-source",
        )
        mask_asset_id = await _register_image_asset(
            queue,
            storage,
            scope,
            asset_id="ast_canvas_scoped_mask",
            data=b"canvas-scoped-mask",
        )
        catalog = ImageCatalogRegistry(novelai_credential_configured=True, include_comfy=False)
        selection_id = catalog.snapshot().selections[0].image_model_selection_id
        app = create_app(
            run_store=queue,
            image_catalog=catalog,
            canvas_store=InMemoryCanvasStore(),
        )
        callback = app.state.studio.canvas_store.dispatcher.image_dispatcher
        assert callable(callback)
        node = CanvasNode(
            node_id="cvn_adapter_scope",
            kind="image",
            title="Cross scope inpaint",
            instruction="A safe request",
            execution={"kind": "image", "model_id": selection_id},
        )
        with pytest.raises(ScopeViolation):
            await callback(
                scope,
                node,
                payload={
                    "request": "A safe request",
                    "idempotency_key": "adapter-inpaint-scope",
                    "image_semantics": {
                        "inpaint": {
                            "asset_id": foreign_source_id,
                            "mask_asset_id": mask_asset_id,
                        }
                    },
                },
            )
        assert queue._runs == {}

    asyncio.run(scenario())

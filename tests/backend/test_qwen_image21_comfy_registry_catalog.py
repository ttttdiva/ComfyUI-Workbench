"""Qwen-Image-2.1 Comfy catalog / workflow dispatch / readiness regression.

CPU fakes only: no real ComfyUI, database, GPU, or network.  The catalog
selections must round-trip into the core profile resolver/binder, the
eight workflow keys must dispatch strictly, and readiness must stay a
scoped read-only hash contract.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import (
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    opaque_id,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_workflows import (
    QWEN_IMAGE21_COMFY_WORKFLOW_KEYS,
    ensure_builtin_image_workflows,
)
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_FILENAME,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_LORA_FILENAME,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE,
    QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE,
    QWEN_IMAGE21_COMFY_NORMAL_PROFILE,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE,
    QWEN_IMAGE21_COMFY_VAE_FILENAME,
    qwen_image21_comfy_workflow_key,
    resolve_qwen_image21_comfy_profile,
)
from generation_studio.qwen_image21_comfy_readiness import (
    QwenImage21ComfyReadinessError,
    all_expectations,
    expectation_for_profile,
    expectation_for_selection,
    read_registered,
    validate_refs,
)
from generation_studio.qwen_image21_comfy_workflows import (
    QwenImage21ComfyWorkflowError,
    bind_qwen_image21_comfy_graph,
    build_qwen_image21_comfy_graph,
    qwen_image21_comfy_workflow_definition,
)
from generation_studio.qwen_image21_provider import (
    QWEN_IMAGE21_ANYANGLE_MODEL_ID,
    QWEN_IMAGE21_MODEL_ID,
)
from generation_studio.workflow import (
    WorkflowDefinitionInput,
    WorkflowRegistry,
    canonical_json,
    definition_semantic_payload,
)

_ALL_NODE_CLASSES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "LoraLoaderModelOnly",
    "LoadImage",
)

_NODE_INPUTS = {
    "UNETLoader": ("unet_name", "weight_dtype"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "VAELoader": ("vae_name",),
    "TextEncodeQwenImage21": ("clip", "prompt", "negative_prompt", "resolution", "vae"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "KSampler": (
        "model",
        "positive",
        "negative",
        "latent_image",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    ),
    "VAEDecode": ("samples", "vae"),
    "SaveImage": ("filename_prefix", "images"),
    "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
    "LoadImage": ("image",),
}


def _capabilities(**overrides) -> ComfyCapabilities:
    kwargs: dict[str, object] = {
        "server_version": "0.41.0",
        "object_info_hash": "q" * 64,
        "available": True,
        "node_classes": _ALL_NODE_CLASSES,
        "node_inputs": _NODE_INPUTS,
        "node_input_enums": {
            "UNETLoader": {
                "unet_name": (
                    "qwen_image_2.1_int8_convrot.safetensors",
                    "NoctQ_V4_int8_convrot.safetensors",
                    "NoctQA_V1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE, "stable_diffusion"),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {
                "sampler_name": ("euler", "dpmpp_2m"),
                "scheduler": ("simple", "normal"),
            },
            "LoraLoaderModelOnly": {"lora_name": (QWEN_IMAGE21_COMFY_LORA_FILENAME,)},
        },
    }
    kwargs.update(overrides)
    return ComfyCapabilities(**kwargs)  # type: ignore[arg-type]


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


def _qwen_selections(registry: ImageCatalogRegistry) -> dict[str, object]:
    snapshot = registry.snapshot()
    family_id = QWEN_IMAGE21_COMFY_NORMAL_PROFILE.family_id
    return {
        item.model_id: item
        for item in snapshot.selections
        if item.family_id == family_id
    }


class _FakeRegistry:
    """Scoped durable-registry fake used by dispatch and readiness tests."""

    compiler_version = "studio-compiler/1"
    is_fake = False

    def __init__(self) -> None:
        self.records: dict[str, dict[str, object]] = {}
        self._idempotency: dict[str, str] = {}
        self.create_calls = 0

    # -- helpers for tests -------------------------------------------------
    def seed(self, record: dict[str, object]) -> None:
        self.records[str(record["workflow_version_id"])] = dict(record)

    def _rows(self, scope: ScopeContext) -> list[dict[str, object]]:
        grouped: dict[str, list[dict[str, object]]] = {}
        for record in self.records.values():
            grouped.setdefault(str(record["workflow_definition_id"]), []).append(
                {
                    "workflow_version_id": record["workflow_version_id"],
                    "definition_hash": record["definition_hash"],
                    "immutable": record["immutable"],
                }
            )
        return [
            {
                "workflow_definition_id": definition_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "versions": versions,
            }
            for definition_id, versions in grouped.items()
        ]

    # -- registry surface --------------------------------------------------
    async def list_definitions(self, scope: ScopeContext) -> list[dict[str, object]]:
        return self._rows(scope)

    async def get_version(
        self, scope: ScopeContext, version_id: str
    ) -> dict[str, object]:
        return dict(self.records[version_id])

    async def create_definition(
        self,
        scope: ScopeContext,
        payload: dict[str, object],
        *,
        idempotency_key: str | None = None,
        adapter: object | None = None,
    ) -> dict[str, object]:
        del adapter
        if idempotency_key is not None and idempotency_key in self._idempotency:
            existing = self.records[self._idempotency[idempotency_key]]
            if existing["definition_hash"] != self._semantic_hash(payload):
                raise IdempotencyConflict("idempotency digest mismatch")
            return dict(existing)
        self.create_calls += 1
        definition = WorkflowDefinitionInput.model_validate(payload)
        graph = WorkflowRegistry()._compile(definition, server_values={})
        record: dict[str, object] = {
            "workflow_definition_id": opaque_id("wfd"),
            "workflow_version_id": opaque_id("wfv"),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "definition_hash": self._semantic_hash(payload),
            "compiled_graph_hash": hashlib.sha256(
                json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            "compiler_version": self.compiler_version,
            "immutable": True,
            "active": True,
            "verification": "unverified",
            "studio_definition": payload,
            "compiled_graph": graph,
        }
        self.records[str(record["workflow_version_id"])] = record
        if idempotency_key is not None:
            self._idempotency[idempotency_key] = str(record["workflow_version_id"])
        return dict(record)

    @staticmethod
    def _semantic_hash(payload: dict[str, object]) -> str:
        definition = WorkflowDefinitionInput.model_validate(payload)
        return hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest()


def _verified_record(
    expectation, scope: ScopeContext, **overrides
) -> dict[str, object]:
    record: dict[str, object] = {
        "workflow_definition_id": expectation.definition_id,
        "workflow_version_id": f"wfv_{expectation.profile_key}_{expectation.operation}",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "definition_hash": expectation.definition_hash,
        "compiled_graph_hash": expectation.compiled_graph_hash,
        "compiler_version": "studio-compiler/1",
        "immutable": True,
        "active": True,
        "verification": "verified",
    }
    record.update(overrides)
    return record


# --------------------------------------------------------------- catalog


def test_catalog_registers_four_profiles_with_core_opaque_ids() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    selections = _qwen_selections(registry)
    assert len(selections) == 4
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        selection = selections[profile.model_id]
        assert selection.image_model_selection_id == profile.image_model_selection_id
        assert selection.engine_id == profile.engine_id
        assert selection.family_id == profile.family_id
        assert selection.executor_kind == "comfy"
        assert selection.transport == "local"
        assert selection.provider_family == "qwen"
        assert selection.max_input_assets == 10
        assert selection.max_reference_assets == 10
        assert tuple(
            role.role if not isinstance(role, str) else role
            for role in selection.supported_attachment_roles
        ) == ("reference",)
        assert selection.defaults["width"] == profile.default_width
        assert selection.defaults["height"] == profile.default_height
        assert selection.defaults["steps"] == profile.default_steps
        assert selection.defaults["cfg"] == profile.default_cfg
        assert "seed" not in selection.defaults
        assert selection.operation_defaults == {"image_edit": {"cfg": 1.0}}
        assert next(control for control in selection.controls if control.control_id == "seed").default is None
        assert selection.available is True
        assert selection.issues == ()
    entries = [
        entry
        for entry in registry._entries
        if entry.family_key == "qwen-image-21-comfy"
    ]
    assert len(entries) == 4
    assert all(entry.kind == "comfy_qwen_image21" for entry in entries)
    assert all(
        entry.workflow_binding == {"workflow": entry_profile.workflow}
        for entry, entry_profile in zip(
            sorted(entries, key=lambda item: item.model_key),
            sorted(QWEN_IMAGE21_COMFY_PROFILES.values(), key=lambda item: item.key),
        )
    )


def test_catalog_controls_defaults_and_license_labels() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    selections = _qwen_selections(registry)
    noct = selections[QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE.model_id]
    noct_controls = {control.control_id: control for control in noct.controls}
    assert noct_controls["steps"].default == 25
    assert noct_controls["cfg"].default == 3.0
    assert noct_controls["width"].default == 1024
    assert noct_controls["height"].default == 1536
    assert "lora_strength" not in noct_controls
    lora = selections[QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE.model_id]
    lora_controls = {control.control_id: control for control in lora.controls}
    assert lora_controls["lora_strength"].default == 0.8
    assert lora_controls["lora_strength"].minimum == 0.0
    assert lora_controls["lora_strength"].maximum == 2.0
    for selection in selections.values():
        assert "Qwen Research License" in selection.label
        assert selection.lora_options == ()
        assert selection.max_loras == 0
        capabilities = selection.structured_capabilities
        assert capabilities.image_to_image is False
        assert capabilities.inpaint_mode == "unsupported"
        assert capabilities.vibe_transfer is False
        assert capabilities.alpha_output is False
        assert capabilities.multi_character is False
    assert "LoRA: Civitai作者許諾" in lora.label


def test_catalog_roundtrip_resolve_and_bind() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    capabilities = _capabilities()
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        resolved = registry.resolve(profile.image_model_selection_id)
        assert resolve_qwen_image21_comfy_profile(resolved) is profile
        assert resolved.provider_model_id == profile.provider_model_id
        assert resolved.workflow_binding == {"workflow": profile.workflow}
        assert resolved.settings["steps"] == profile.default_steps
        assert "cfg" not in resolved.settings
        assert "seed" not in resolved.settings
        explicit = registry.resolve({"image_model_selection_id": profile.image_model_selection_id, "generation_settings": {"seed": 0, "cfg": 2.0}})
        assert explicit.settings["seed"] == 0
        assert explicit.settings["cfg"] == 2.0
        # The executor consumes the outer auto_mosaic control itself; the
        # core graph binder only accepts graph settings.
        bind_settings = {
            key: value
            for key, value in resolved.settings.items()
            if key != "auto_mosaic_enabled"
        }
        graph = build_qwen_image21_comfy_graph(profile)
        bound = bind_qwen_image21_comfy_graph(
            graph,
            selection=resolved,
            settings=bind_settings,
            capabilities=capabilities,
        )
        assert bound["6"]["inputs"]["steps"] == profile.default_steps
        assert bound["1"]["inputs"]["unet_name"] == profile.unet_filename
        edit_selection = resolved.model_copy(
            update={"workflow_binding": {"workflow": profile.workflow_edit}}
        )
        edit_settings = {
            key: value
            for key, value in bind_settings.items()
            if key not in ("width", "height")
        }
        edit_graph = build_qwen_image21_comfy_graph(
            profile,
            operation="image_edit",
            reference_image_names=("*studio_qwen_image21_reference_1*.png",),
        )
        bound_edit = bind_qwen_image21_comfy_graph(
            edit_graph,
            selection=edit_selection,
            settings=edit_settings,
            capabilities=capabilities,
            reference_image_names=("reference.png",),
            reference_dimensions={"width": 1536, "height": 1024},
        )
        assert bound_edit["100"]["inputs"]["image"] == "reference.png"


def test_catalog_preserves_diffusers_qwen_and_anyangle() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    snapshot = registry.snapshot()
    provider_ids = {
        entry.provider_model_id for entry in registry._entries
    }
    assert QWEN_IMAGE21_MODEL_ID in provider_ids
    assert QWEN_IMAGE21_ANYANGLE_MODEL_ID in provider_ids
    comfy_family_id = QWEN_IMAGE21_COMFY_NORMAL_PROFILE.family_id
    diffusers = [
        item
        for item in snapshot.selections
        if item.provider_family == "qwen" and item.family_id != comfy_family_id
    ]
    assert len(diffusers) == 2


def test_catalog_lora_missing_blocks_only_lora_profile() -> None:
    enums = {
        "UNETLoader": {
            "unet_name": (
                "qwen_image_2.1_int8_convrot.safetensors",
                "NoctQ_V4_int8_convrot.safetensors",
                "NoctQA_V1_int8_convrot.safetensors",
            )
        },
        "CLIPLoader": {
            "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
            "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
        },
        "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
        "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        "LoraLoaderModelOnly": {"lora_name": ()},
    }
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(node_input_enums=enums)
    )
    selections = _qwen_selections(registry)
    lora = selections[QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE.model_id]
    assert lora.available is False
    assert lora.issues[0].code == "lora_missing"
    for key, selection in selections.items():
        if key != lora.model_id:
            assert selection.available is True
    with pytest.raises(ValueError) as caught:
        registry.resolve(lora.image_model_selection_id)
    assert str(caught.value) == "lora_missing"


def test_catalog_ambiguous_unet_blocks_only_profiles_using_it() -> None:
    enums = {
        "UNETLoader": {
            "unet_name": (
                "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
                "archive/qwen_image_2.1_int8_convrot.safetensors",
                "NoctQ_V4_int8_convrot.safetensors",
                "NoctQA_V1_int8_convrot.safetensors",
            )
        },
        "CLIPLoader": {
            "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
            "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
        },
        "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
        "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        "LoraLoaderModelOnly": {"lora_name": (QWEN_IMAGE21_COMFY_LORA_FILENAME,)},
    }
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(node_input_enums=enums)
    )
    selections = _qwen_selections(registry)
    for profile in (
        QWEN_IMAGE21_COMFY_NORMAL_PROFILE,
        QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE,
    ):
        selection = selections[profile.model_id]
        assert selection.available is False
        assert selection.issues[0].code == "workflow_unavailable"
    for profile in (
        QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE,
        QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE,
    ):
        assert selections[profile.model_id].available is True


def test_catalog_unavailable_without_comfy_or_missing_node() -> None:
    registry = ImageCatalogRegistry()
    selections = _qwen_selections(registry)
    assert selections
    for selection in selections.values():
        assert selection.available is False
        assert selection.issues[0].code == "comfy_unavailable"
    node_classes = tuple(
        name for name in _ALL_NODE_CLASSES if name != "LoadImage"
    )
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(node_classes=node_classes)
    )
    selections = _qwen_selections(registry)
    for selection in selections.values():
        assert selection.available is False
        assert selection.issues[0].code == "required_node_missing"


def test_catalog_resolve_rejects_unsupported_settings() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    with pytest.raises(ValueError):
        registry.resolve(
            {
                "image_model_selection_id": profile.image_model_selection_id,
                "generation_settings": {"lora_strength": 1.0},
            }
        )
    with pytest.raises(ValueError):
        registry.resolve(
            {
                "image_model_selection_id": profile.image_model_selection_id,
                "generation_settings": {"steps": 0},
            }
        )
    resolved = registry.resolve(
        {
            "image_model_selection_id": profile.image_model_selection_id,
            "generation_settings": {"steps": 30, "cfg": 2.5},
        }
    )
    assert resolved.settings["steps"] == 30
    assert resolved.settings["cfg"] == 2.5


# -------------------------------------------------------------- workflows


async def test_ensure_dispatches_all_eight_workflow_keys() -> None:
    assert len(QWEN_IMAGE21_COMFY_WORKFLOW_KEYS) == 8
    registry = WorkflowRegistry()
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in ("t2i", "image_edit"):
            key = qwen_image21_comfy_workflow_key(profile, operation)
            assert key in QWEN_IMAGE21_COMFY_WORKFLOW_KEYS
            record = await ensure_builtin_image_workflows(
                registry, family_id=key, scope=None
            )
            assert record.definition_id == f"wfd_{profile.key}_{operation}"
            assert record.definition == qwen_image21_comfy_workflow_definition(
                profile, operation
            )
            again = await ensure_builtin_image_workflows(
                registry, family_id=key, scope=None
            )
            assert again.version_id == record.version_id
            assert len(registry._definitions[record.definition_id]) == 1


async def test_ensure_rejects_unknown_qwen_like_keys_without_sdxl_fallback() -> None:
    registry = WorkflowRegistry()
    for key in (
        "builtin_qwen_image21_comfy_noct_v5",
        "builtin_qwen_image21_comfy_normal_extra",
        "qwen-image-21-comfy",
    ):
        with pytest.raises(QwenImage21ComfyWorkflowError) as caught:
            await ensure_builtin_image_workflows(registry, family_id=key, scope=None)
        assert caught.value.code == "workflow_unavailable"
    assert registry._definitions == {}


async def test_ensure_scoped_registry_admin_creates_nonadmin_reads() -> None:
    registry = _FakeRegistry()
    admin = _scope(MembershipRole.OWNER)
    viewer = admin.model_copy(update={"role": MembershipRole.VIEWER})
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    key = qwen_image21_comfy_workflow_key(profile, "t2i")
    with pytest.raises(ScopeViolation):
        await ensure_builtin_image_workflows(registry, family_id=key, scope=viewer)
    created = await ensure_builtin_image_workflows(
        registry, family_id=key, scope=admin
    )
    assert registry.create_calls == 1
    assert created["verification"] == "unverified"
    again = await ensure_builtin_image_workflows(
        registry, family_id=key, scope=admin
    )
    assert registry.create_calls == 1
    assert again["workflow_version_id"] == created["workflow_version_id"]
    read_back = await ensure_builtin_image_workflows(
        registry, family_id=key, scope=viewer
    )
    assert read_back["workflow_version_id"] == created["workflow_version_id"]


# -------------------------------------------------------------- readiness


def test_all_expectations_cover_eight_modes_with_stable_hashes() -> None:
    expectations = all_expectations()
    assert len(expectations) == 8
    assert set(expectations) == {
        f"{profile.key}:{operation}"
        for profile in QWEN_IMAGE21_COMFY_PROFILES.values()
        for operation in ("t2i", "image_edit")
    }
    for expectation in expectations.values():
        definition = qwen_image21_comfy_workflow_definition(
            expectation.profile_key, expectation.operation
        )
        assert expectation.definition_hash == hashlib.sha256(
            canonical_json(definition_semantic_payload(definition)).encode()
        ).hexdigest()
        assert expectation.compiled_graph_hash == hashlib.sha256(
            canonical_json(definition.graph_template).encode()
        ).hexdigest()
        assert expectation.definition_id == (
            f"wfd_{expectation.profile_key}_{expectation.operation}"
        )
        assert expectation.workflow_key == qwen_image21_comfy_workflow_key(
            expectation.profile_key, expectation.operation
        )
        # Every runtime binding targets a node that exists in the graph.
        for binding in definition.runtime_bindings.values():
            assert binding["node_id"] in definition.graph_template
    assert all_expectations() == expectations


def test_expectation_for_selection_resolves_modes() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    profile = QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE
    resolved = registry.resolve(profile.image_model_selection_id)
    selection = resolved.model_dump(mode="json")
    t2i = expectation_for_selection(selection)
    assert t2i is not None
    assert t2i.key == f"{profile.key}:t2i"
    edit = expectation_for_selection(selection, "image_edit")
    assert edit is not None
    assert edit.key == f"{profile.key}:image_edit"
    edit_selection = dict(selection)
    edit_selection["workflow_binding"] = {"workflow": profile.workflow_edit}
    assert expectation_for_selection(edit_selection) == edit
    assert expectation_for_selection({"workflow_binding": {}}) is None
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(selection, "video")


async def test_read_registered_and_validate_refs_roundtrip() -> None:
    scope = _scope(MembershipRole.VIEWER)
    registry = _FakeRegistry()
    expectations = all_expectations()
    for expectation in expectations.values():
        registry.seed(_verified_record(expectation, scope))
    ready, durable = await read_registered(registry, scope)
    assert durable is True
    assert ready is not None
    assert set(ready) == set(expectations)
    for expectation in expectations.values():
        refs = ready[expectation.key]
        assert refs["workflow_key"] == expectation.workflow_key
        assert refs["workflow_definition_id"] == expectation.definition_id
        validated = await validate_refs(registry, scope, expectation, refs)
        assert validated == refs
    assert registry.create_calls == 0


async def test_validate_refs_rejects_unverified_inactive_wrong_profile_and_old_hash() -> None:
    scope = _scope()
    registry = _FakeRegistry()
    normal = expectation_for_profile(QWEN_IMAGE21_COMFY_NORMAL_PROFILE, "t2i")
    unverified = _verified_record(normal, scope, verification="unverified")
    registry.seed(unverified)
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(
            registry,
            scope,
            normal,
            {"workflow_version_id": unverified["workflow_version_id"]},
        )
    inactive = _verified_record(
        normal,
        scope,
        workflow_version_id="wfv_normal_t2i_inactive",
        active=False,
    )
    registry.seed(inactive)
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(
            registry,
            scope,
            normal,
            {"workflow_version_id": inactive["workflow_version_id"]},
        )
    noct = expectation_for_profile(QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE, "t2i")
    noct_record = _verified_record(noct, scope)
    registry.seed(noct_record)
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(
            registry,
            scope,
            normal,
            {"workflow_version_id": noct_record["workflow_version_id"]},
        )
    old = _verified_record(
        normal,
        scope,
        workflow_version_id="wfv_normal_t2i_old",
        definition_hash="0" * 64,
    )
    registry.seed(old)
    ready, _ = await read_registered(registry, scope)
    assert ready is not None
    assert normal.key not in ready
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(
            registry,
            scope,
            normal,
            {"workflow_version_id": old["workflow_version_id"]},
        )
    good = _verified_record(normal, scope)
    registry.seed(good)
    refs = {
        "workflow_version_id": good["workflow_version_id"],
        "workflow_definition_hash": "f" * 64,
    }
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(registry, scope, normal, refs)
    assert registry.create_calls == 0


async def test_validate_refs_rejects_mismatched_workflow_key() -> None:
    scope = _scope()
    registry = _FakeRegistry()
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    t2i = expectation_for_profile(profile, "t2i")
    good = _verified_record(t2i, scope)
    registry.seed(good)
    edit_key = qwen_image21_comfy_workflow_key(profile, "image_edit")
    # Correct t2i id/hash with an edit workflow key: reject, never overwrite.
    refs = {
        "workflow_version_id": good["workflow_version_id"],
        "workflow_definition_id": good["workflow_definition_id"],
        "workflow_definition_hash": good["definition_hash"],
        "workflow_key": edit_key,
    }
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(registry, scope, t2i, refs)
    with pytest.raises(QwenImage21ComfyReadinessError):
        await validate_refs(
            registry,
            scope,
            t2i,
            {**refs, "workflow_key": "builtin_qwen_image21_comfy_unknown"},
        )
    # The matching key still validates and round-trips unchanged.
    matched = dict(refs)
    matched["workflow_key"] = t2i.workflow_key
    validated = await validate_refs(registry, scope, t2i, matched)
    assert validated["workflow_key"] == t2i.workflow_key
    assert registry.create_calls == 0


def test_expectation_for_selection_rejects_unknown_operation() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    profile = QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE
    resolved = registry.resolve(profile.image_model_selection_id)
    selection = resolved.model_dump(mode="json")
    video = dict(selection)
    video["operation"] = "video"
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(video)
    bare = {
        "engine_id": profile.engine_id,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "image_model_selection_id": profile.image_model_selection_id,
        "operation": "video",
    }
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(bare)


def test_expectation_for_selection_rejects_operation_workflow_contradiction() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    profile = QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE
    resolved = registry.resolve(profile.image_model_selection_id)
    selection = resolved.model_dump(mode="json")
    t2i = expectation_for_selection(selection)
    assert t2i is not None
    assert t2i.key == f"{profile.key}:t2i"
    edit = expectation_for_selection(selection, "image_edit")
    assert edit is not None
    assert edit.key == f"{profile.key}:image_edit"
    # Declared operation and workflow binding disagree: reject, never reinterpret.
    t2i_with_edit_workflow = dict(selection)
    t2i_with_edit_workflow["operation"] = "t2i"
    t2i_with_edit_workflow["workflow_binding"] = {"workflow": profile.workflow_edit}
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(t2i_with_edit_workflow)
    edit_with_t2i_workflow = dict(selection)
    edit_with_t2i_workflow["operation"] = "image_edit"
    edit_with_t2i_workflow["workflow_binding"] = {"workflow": profile.workflow}
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(edit_with_t2i_workflow)
    # Agreeing pairs still resolve, and an explicit caller override keeps
    # the API mode switch (initial t2i binding, edit by reference presence).
    agreeing_edit = dict(selection)
    agreeing_edit["operation"] = "image_edit"
    agreeing_edit["workflow_binding"] = {"workflow": profile.workflow_edit}
    assert expectation_for_selection(agreeing_edit) == edit
    agreeing_t2i = dict(selection)
    agreeing_t2i["operation"] = "t2i"
    assert expectation_for_selection(agreeing_t2i) == t2i
    assert expectation_for_selection(selection, "image_edit") == edit


def test_expectation_for_selection_rejects_unknown_operation_even_with_explicit_override() -> None:
    # Dots read-only review (TS 1794010325.079259): the explicit-operation
    # override branch returned early, so selection.operation="video" plus
    # operation="image_edit" never inspected the unknown input.
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    profile = QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE
    resolved = registry.resolve(profile.image_model_selection_id)
    selection = resolved.model_dump(mode="json")
    video = dict(selection)
    video["operation"] = "video"
    with pytest.raises(QwenImage21ComfyReadinessError):
        expectation_for_selection(video, "image_edit")
    # The legitimate known t2i -> image_edit override still works.
    t2i_selection = dict(selection)
    t2i_selection["operation"] = "t2i"
    edit = expectation_for_selection(t2i_selection, "image_edit")
    assert edit is not None
    assert edit.key == f"{profile.key}:image_edit"


def test_lora_license_note_changes_only_two_definition_hashes(monkeypatch) -> None:
    import generation_studio.qwen_image21_comfy_profiles as profiles

    current = all_expectations()
    monkeypatch.setattr(
        profiles,
        "QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE",
        "LoRA license is undeclared on Hugging Face and Civitai metadata is "
        "unreachable (403); the license is unconfirmed and is not guessed.",
    )
    previous = all_expectations()
    assert current.keys() == previous.keys()
    changed = {key for key in current if current[key].definition_hash != previous[key].definition_hash}
    assert changed == {key for key in current if "thesealpacas" in key}
    assert len(changed) == 2
    assert all(current[key].compiled_graph_hash == previous[key].compiled_graph_hash for key in current)

import pytest
from fastapi import HTTPException

from apps.api.main import _validate_image_attachment_roles


@pytest.mark.parametrize(
    ("mode", "roles", "valid"),
    [
        ("anima_role_ref_kv_v2", {"a": "reference"}, True),
        ("anima_role_ref_kv_v2", {"a": "reference", "b": "pose_structure"}, False),
        ("anima_role_ref_kv_v3", {"a": "reference"}, True),
        ("anima_role_ref_kv_v3", {"a": "reference", "b": "pose_structure"}, True),
        ("anima_role_ref_kv_sdpose", {"a": "reference"}, False),
        ("anima_role_ref_kv_sdpose", {"a": "reference", "b": "pose_structure"}, True),
        ("anima_role_ref_kv_v3", {"a": "reference", "b": "unknown"}, False),
        ("anima_role_ref_kv_v3", {}, False),
    ],
)
def test_role_ref_kv_requires_explicit_valid_roles(mode, roles, valid):
    kwargs = {
        "selection": {},
        "attachment_roles": roles,
        "max_reference_assets": 2,
        "reference_mode": mode,
        "input_asset_ids": tuple(roles),
    }
    if valid:
        _validate_image_attachment_roles(**kwargs)
    else:
        with pytest.raises(HTTPException):
            _validate_image_attachment_roles(**kwargs)


def test_role_ref_kv_rejects_unlabelled_input_and_controlnet():
    kwargs = {
        "selection": {},
        "attachment_roles": {"a": "reference"},
        "max_reference_assets": 2,
        "reference_mode": "anima_role_ref_kv_v3",
    }
    with pytest.raises(HTTPException):
        _validate_image_attachment_roles(**kwargs, input_asset_ids=("a", "b"))
    with pytest.raises(HTTPException):
        _validate_image_attachment_roles(
            **kwargs, input_asset_ids=("a",), pose_structure_enabled=True
        )


@pytest.mark.asyncio
async def test_canonical_boundary_checks_roles_readiness_and_pins(monkeypatch):
    from types import SimpleNamespace

    import apps.api.main as api

    class Store:
        mime_type = "image/png"

        async def resolve_asset_metadata(self, scope, asset_id):
            return SimpleNamespace(
                workspace_id="w",
                project_id="p",
                state=SimpleNamespace(value="ready"),
                mime_type=self.mime_type,
                checksum="a" * 64,
            )

    async def capabilities(_state):
        return object()

    async def workflow(*args, **kwargs):
        return {}

    async def forbidden_attestation(*args, **kwargs):
        raise AssertionError("Role Ref KV must not attest Kawai")

    monkeypatch.setattr(api, "_catalog_runtime_capabilities", capabilities)
    monkeypatch.setattr(api, "_ensure_image_workflow_refs", workflow)
    monkeypatch.setattr(api, "_attested_kawai_reference_identity", forbidden_attestation)
    monkeypatch.setattr(api, "inspect_role_ref_kv", lambda *args: SimpleNamespace(ready=True))
    scope = SimpleNamespace(workspace_id="w", project_id="p")
    state = SimpleNamespace(run_store=Store(), adapter=None)
    asset = "ast_abcdefgh"
    payload = {
        "executor_kind": "comfy",
        "provider_model_id": "anima-base-v1.0.safetensors",
        "image_selection": {
            "provider_model_id": "anima-base-v1.0.safetensors",
            "workflow_binding": {"workflow": "builtin_anima"},
        },
        "generation_settings": {
            "reference_mode": "anima_role_ref_kv_v3",
            "reference_patch_id": api.INPAINT_ID,
        },
        "input_asset_ids": [asset],
        "attachment_roles": {asset: "reference"},
    }
    result = await api.prepare_canonical_image_run(state, scope, payload)
    assert result["input_asset_checksums"] == {asset: "a" * 64}
    for mime_type in ("image/jpeg", "image/webp", "IMAGE/PNG"):
        state.run_store.mime_type = mime_type
        assert (await api.prepare_canonical_image_run(state, scope, payload))[
            "input_asset_checksums"
        ] == {asset: "a" * 64}
    state.run_store.mime_type = "image/gif"
    with pytest.raises(ValueError, match="ready scoped image assets"):
        await api.prepare_canonical_image_run(state, scope, payload)
    state.run_store.mime_type = "image/png"
    with pytest.raises(ValueError, match="checksum mismatch"):
        await api.prepare_canonical_image_run(
            state, scope, {**payload, "input_asset_checksums": {asset: "b" * 64}}
        )
    with pytest.raises(ValueError, match="requires exactly one reference"):
        await api.prepare_canonical_image_run(state, scope, {**payload, "attachment_roles": {}})
    monkeypatch.setattr(
        api, "inspect_role_ref_kv", lambda *args: SimpleNamespace(ready=False, message="not ready")
    )
    with pytest.raises(ValueError, match="not ready"):
        await api.prepare_canonical_image_run(state, scope, payload)


def test_history_projects_only_valid_role_ref_checksum_pins():
    from types import SimpleNamespace

    from apps.api.main import _safe_image_generation_snapshot

    asset = "ast_abcdefgh"
    selection = {
        "image_model_selection_id": "ims_abcdefgh",
        "settings": {"reference_mode": "anima_role_ref_kv_v3"},
    }
    request = {
        "image_selection": selection,
        "input_asset_ids": [asset],
        "attachment_roles": {asset: "reference"},
        "input_asset_checksums": {asset: "a" * 64, "ast_otherasset": "b" * 64},
    }
    run = SimpleNamespace(
        status="succeeded",
        purpose="image_generation",
        output_kind="image",
        manifest_id="man_1",
        run_id="run_1",
        workspace_id="w",
        project_id="p",
        request_json=request,
    )
    manifest = {
        "manifest_id": "man_1",
        "run_id": "run_1",
        "scope": {"workspace_id": "w", "project_id": "p"},
        "image_selection": selection,
    }
    snapshot = _safe_image_generation_snapshot(run, manifest)
    assert snapshot.input_asset_checksums == {asset: "a" * 64}
    request["input_asset_checksums"][asset] = "invalid"
    assert _safe_image_generation_snapshot(run, manifest).input_asset_checksums is None


def test_catalog_hides_unready_variants_and_does_not_claim_pose_for_v2(monkeypatch):
    from types import SimpleNamespace

    import generation_studio.image_catalog as catalog

    monkeypatch.setattr(
        catalog,
        "inspect_role_ref_kv",
        lambda _caps, mode, _checkpoint: SimpleNamespace(
            ready=mode.endswith("_v2"), message="unavailable"
        ),
    )
    registry = catalog.ImageCatalogRegistry(capabilities=None)
    base = next(
        entry for entry in registry._entries if entry.model_key == "anima-base-v1.0.safetensors"
    )
    control = next(control for control in base.controls if control.control_id == "reference_mode")
    options = {option.option_id for option in control.options}
    assert "anima_role_ref_kv_v2" in options
    assert "anima_role_ref_kv_v3" not in options
    assert "anima_role_ref_kv_sdpose" not in options
    assert base.max_input_assets == 1
    assert "pose_structure" not in base.supported_attachment_roles


@pytest.mark.parametrize(
    "mode", ["none", "anima_lllite", "anima_snapref_char", "anima_ref_adapter_v2"]
)
def test_legacy_anima_reference_limit_excludes_semantic_edit_inputs(mode):
    from apps.api.main import _validate_anima_legacy_references

    _validate_anima_legacy_references(
        mode, ("reference", "source", "mask"), {"reference": "reference"}, ("source", "mask")
    )
    with pytest.raises(ValueError, match="one generic reference"):
        _validate_anima_legacy_references(mode, ("a", "b"), {"a": "reference", "b": "reference"})
    with pytest.raises(ValueError, match="pose_structure requires"):
        _validate_anima_legacy_references(mode, ("a",), {"a": "pose_structure"})


def test_role_ref_kv_does_not_inherit_legacy_reference_ceiling():
    from apps.api.main import _validate_anima_legacy_references

    _validate_anima_legacy_references(
        "anima_role_ref_kv_v3", ("a", "b"), {"a": "reference", "b": "pose_structure"}
    )


@pytest.mark.asyncio
async def test_canonical_anima_legacy_rejects_two_references_before_workflow(monkeypatch):
    from types import SimpleNamespace

    import apps.api.main as api

    async def capabilities(_state):
        return object()

    monkeypatch.setattr(api, "_catalog_runtime_capabilities", capabilities)
    state = SimpleNamespace()
    selection = {
        "provider_model_id": "anima-base-v1.0.safetensors",
        "workflow_binding": {"workflow": "builtin_anima"},
    }
    payload = {
        "executor_kind": "comfy",
        "image_selection": selection,
        "generation_settings": {"reference_mode": "anima_ref_adapter_v2"},
        "input_asset_ids": ["ast_abcdefgh", "ast_ijklmnop"],
        "attachment_roles": {"ast_abcdefgh": "reference", "ast_ijklmnop": "reference"},
    }
    with pytest.raises(ValueError, match="one generic reference"):
        await api.prepare_canonical_image_run(state, SimpleNamespace(), payload)


@pytest.mark.parametrize("snapref_moss", (False, True), ids=("role-ref-kv", "snapref-moss"))
def test_reference_direct_compose_flattens_single_character(snapref_moss):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from generation_studio.creative_prompt import GenerationPromptPin, ImageCreativePrompt
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.moss_image_profiles import MOSS_IMAGE_ENGINE_ID, MOSS_SNAPREF_PROFILE
    from generation_studio.variation_program import PromptCharacterPlacement

    from apps.api.variation_program_routes import create_variation_program_router
    from tests.backend.test_variation_character_scene_v2 import _CharacterSceneStore

    class Store(_CharacterSceneStore):
        def __init__(self):
            super().__init__()
            self.combination["party_size"] = 1
            self.combination["structured"]["slots"] = self.combination["structured"]["slots"][:1]
            self.combination["structured"]["slots"][0]["placement"] = (
                PromptCharacterPlacement.fallback(0, 1).model_dump(mode="json")
            )
            self.combination["members"] = self.combination["members"][:1]
            self.provider_model_id = MOSS_SNAPREF_PROFILE.unet_name if snapref_moss else "anima-base-v1.0.safetensors"
            self.prompt_pin = GenerationPromptPin(
                artifact_id="pdr_role_ref_fixture",
                revision_id="prv_role_ref_fixture",
                revision_checksum="a" * 64,
                media="image",
                canonical_prompt=ImageCreativePrompt(positive="base scene"),
                compiled_prompt="base scene",
                settings={"negative_prompt": "old negative"},
            )

        async def get_program_revision(self, scope, revision_id):
            return {"program_revision_id": revision_id, "program_kind": "direct_compose"}

        async def get_preview(self, scope, preview_id):
            preview = await super().get_preview(scope, preview_id)
            preview["public_image_request"]["image_semantics"] = {}
            preview["canonical_image_request"]["generation_settings"] = {
                "reference_mode": "anima_role_ref_kv_v3"
            }
            preview["canonical_image_request"]["structured_capabilities"] = {}
            preview["canonical_image_request"]["executor_kind"] = "comfy"
            preview["canonical_image_request"]["provider_model_id"] = self.provider_model_id
            preview["canonical_image_request"]["prompt_pin"] = self.prompt_pin.model_dump(mode="json")
            preview["canonical_image_request"]["prompt_profile_provenance"] = {"provider_prompt": "base scene"}
            preview["canonical_image_request"]["image_selection"] = {
                "settings": {"negative_prompt": "old negative"}
            }
            if snapref_moss:
                profile = MOSS_SNAPREF_PROFILE
                preview["canonical_image_request"]["generation_settings"] = {"moss_ref_fidelity": 0.65}
                preview["canonical_image_request"]["image_selection"].update(
                    engine_id=MOSS_IMAGE_ENGINE_ID, family_id=profile.family_id,
                    model_id=profile.model_id, image_model_selection_id=profile.selection_id,
                )
            return preview

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = Store()
    captured = []

    async def prepare(payload, current_scope, **kwargs):
        captured.append(payload)
        return {"prompt": payload.prompt, "negative_prompt": payload.negative_prompt}

    async def enqueue(payload, **kwargs):
        store.runs.append(payload)
        return {"run_id": "run_character_scene"}

    async def auth():
        return scope

    app = FastAPI()
    app.include_router(
        create_variation_program_router(
            store, auth, prepare_image_request=prepare, enqueue_image_request=enqueue
        )
    )
    client = TestClient(app)

    def submit():
        return client.post(
            "/api/v1/variation-program-previews/vpre_character_scene/submit",
            json={"combination_ids": ["vcom_character_scene"], "idempotency_key": "role-ref-test"},
        )

    response = submit()
    assert response.status_code == 202, response.text
    assert captured[0].prompt == "base scene, model overlay, common light, first"
    assert captured[0].negative_prompt == "base negative, model negative, common bad, no first"
    assert not captured[0].image_semantics.characters
    assert store.runs[0]["generation_settings"]["positive_prompt"] == captured[0].prompt
    assert (
        store.runs[0]["image_selection"]["settings"]["negative_prompt"]
        == captured[0].negative_prompt
    )
    pin = GenerationPromptPin.model_validate(store.runs[0]["prompt_pin"])
    assert pin.revision_checksum == store.prompt_pin.revision_checksum
    assert pin.compiled_prompt_checksum != store.prompt_pin.compiled_prompt_checksum
    assert pin.compiled_prompt == captured[0].prompt
    assert pin.compiled_negative_prompt == captured[0].negative_prompt
    assert store.runs[0]["prompt_profile_provenance"]["provider_prompt"] == captured[0].prompt
    store.bound.clear()
    if not snapref_moss:
        store.provider_model_id = "another-checkpoint.safetensors"
        assert submit().status_code == 422
        store.provider_model_id = "anima-base-v1.0.safetensors"
    store.combination["structured"]["slots"][0]["region"] = {
        "x": 0,
        "y": 0,
        "width": 1,
        "height": 1,
    }
    assert submit().status_code == 422

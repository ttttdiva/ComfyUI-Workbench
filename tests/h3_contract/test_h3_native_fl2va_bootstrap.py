import pytest

from generation_studio.workflow import _normalize_initial_proof_binding
from generation_studio.h3_native_fl2va_bootstrap import create_native_fl2va_technical_run


def binding():
    return {"kind": "native_fl2va_technical", "run_key": "key_12345678",
            "render_profile_id": "rpf_12345678", "video_profile_id": "vpf_12345678",
            "selector_id": "selector_12345678", "model_id": "model_12345678",
            "request_digest": "a" * 64, "first_asset_id": "ast_12345678", "first_checksum": "b" * 64,
            "last_asset_id": "ast_87654321", "last_checksum": "c" * 64}


def test_technical_binding_is_exact_and_typed():
    assert _normalize_initial_proof_binding(binding()) == binding()
    for mutate in ({"kind": "other"}, {"request_digest": "bad"}, {"first_asset_id": "x/y"}, {"extra": True}):
        with pytest.raises(Exception):
            _normalize_initial_proof_binding(binding() | mutate)


@pytest.mark.asyncio
async def test_non_admin_cannot_create_technical_run():
    class Scope:
        project_id = "prj_12345678"
        def can_admin(self):
            return False
    with pytest.raises(ValueError, match="administrator"):
        await create_native_fl2va_technical_run(None, Scope(), workflow_id="", render_id="", video_id="",
            model_id="", asset_bindings=[], prompt="", seed=0, media_settings={}, idempotency_key="",
            asset_store=None, storage=None)


def test_technical_run_is_typed_and_cannot_exempt_video_prompt():
    from generation_studio.domain import RunSnapshot
    request = {"purpose": "h3_native_fl2va_proof", "h3_mode": "FL2VA", "h3_video_vae": "seamless_anime",
               "h3_native_fl2va_technical": {"proof_id": "h3proof_12345678", "run_key": "key_12345678"}}
    args = {"principal_id": "prn_12345678", "workspace_id": "wsp_12345678", "project_id": "prj_12345678",
            "idempotency_key": "key_12345678", "request_digest": "a" * 64, "output_kind": "video"}
    RunSnapshot(**args, purpose="h3_native_fl2va_proof", request_json=request)
    with pytest.raises(ValueError):
        RunSnapshot(**args, purpose="video_prompt", request_json=request)
    with pytest.raises(ValueError):
        RunSnapshot(**args, purpose="h3_native_fl2va_proof", request_json=request | {"h3_mode": "I2VA"})

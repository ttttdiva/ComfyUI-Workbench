import pytest

from generation_studio.domain import DomainError, RunSnapshot
from generation_studio.workflow import _normalize_initial_proof_binding


@pytest.mark.parametrize("mode,assets", [
    ("T2VA", []),
    ("I2VA", [{"role": "first_frame", "asset_id": "ast_12345678", "checksum": "b" * 64}]),
])
def test_typed_native_technical_binding_and_run(mode, assets):
    binding = {"kind": "native_h3_technical", "mode": mode, "run_key": "key_12345678",
               "render_profile_id": "rpf_12345678", "video_profile_id": "vpf_12345678",
               "selector_id": "selector_12345678", "model_id": "model_12345678",
               "request_digest": "a" * 64, "assets": assets}
    assert _normalize_initial_proof_binding(binding) == binding
    for update in ({"assets": assets + [{"role": "last_frame", "asset_id": "ast_12345678", "checksum": "b" * 64}]},
                   {"mode": "FL2VA"}, {"request_digest": "bad"}, {"extra": True}):
        with pytest.raises(DomainError):
            _normalize_initial_proof_binding(binding | update)
    request = {"purpose": "h3_native_vae_proof", "h3_mode": mode, "h3_video_vae": "seamless_anime",
               "h3_native_technical": {"proof_id": "h3proof_12345678", "run_key": "key_12345678"}}
    args = {"principal_id": "prn_12345678", "workspace_id": "wsp_12345678", "project_id": "prj_12345678",
            "idempotency_key": "key_12345678", "request_digest": "a" * 64, "output_kind": "video"}
    RunSnapshot(**args, purpose="h3_native_vae_proof", request_json=request)
    for update in ({"h3_mode": "FL2VA"}, {"h3_video_vae": "official"},
                   {"h3_native_fl2va_technical": request["h3_native_technical"]}):
        with pytest.raises(ValueError):
            RunSnapshot(**args, purpose="h3_native_vae_proof", request_json=request | update)

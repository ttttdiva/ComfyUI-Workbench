from types import SimpleNamespace
from copy import deepcopy
import pytest
from generation_studio.domain import DomainError
from generation_studio.h3_video_vae import resolve_official_native_source
from generation_studio.h3_turbo_registry import validate_turbo_registry_contract
from tests.h3_contract.test_h3_turbo_registry_contract import contract

class Session:
    def __init__(self, *rows): self.rows = iter(rows)
    async def scalar(self, statement): return next(self.rows)

@pytest.mark.asyncio
async def test_alias_native_source_must_be_recognized_before_turbo_and_cannot_be_substituted():
    args = contract()
    source = args['source']
    render = SimpleNamespace(workflow_version_id=source.id, enabled=True, verification='verified')
    smoke = SimpleNamespace(available=True, evidence_json={'status':'verified', 'source_hash':source.compiled_graph_hash, 'compiled_graph_hash':source.compiled_graph_hash})
    scope = SimpleNamespace(workspace_id='workspace', project_id='project')
    resolved = await resolve_official_native_source(Session(source, render, smoke), scope, workflow_version_id=source.id, render_profile_id=args['source_render_profile_id'], expected_hash=source.compiled_graph_hash)
    assert resolved is source
    assert validate_turbo_registry_contract(**args)['turbo_registry']['source_graph_hash'] == source.compiled_graph_hash
    altered = deepcopy(args)
    altered['source'].compiled_graph_json['1']['inputs']['unet_name'] = 'minimax_h3_fl2va_pruned_int8_convrot.safetensors'
    with pytest.raises(DomainError, match="immutable source") as exc:
        await resolve_official_native_source(Session(altered['source'], render, smoke), scope, workflow_version_id=source.id, render_profile_id=args['source_render_profile_id'], expected_hash=source.compiled_graph_hash)
    assert exc.value is not None
    with pytest.raises(ValueError): validate_turbo_registry_contract(**altered)
    render.verification = 'unverified'
    with pytest.raises(ValueError):
        await resolve_official_native_source(Session(source, render, smoke), scope, workflow_version_id=source.id, render_profile_id=args['source_render_profile_id'], expected_hash=source.compiled_graph_hash)



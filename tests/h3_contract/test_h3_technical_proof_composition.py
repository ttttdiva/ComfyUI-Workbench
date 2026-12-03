"""PH3・公式 alias・Turbo の proof 予約境界を同時に維持する。"""
import unittest

import pytest

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.workflow import DomainError, PostgresWorkflowRegistry, _normalize_initial_proof_binding
from tests.h3_contract.turbo_alias_fixture import h3_native_t2va_graph


def binding(kind):
    result = {"kind": kind, "run_key": "run_key_test", "request_digest": "a" * 64, "manifest_digest": "b" * 64}
    if kind == "turbo_technical":
        result.update(mode="T2VA", render_profile_id="render_test", video_profile_id="video_test",
                      selector_id="selector_test", model_id="model_test", assets=[])
    return result


@pytest.mark.parametrize("kind", ["ph3_image_technical", "official_alias_technical", "turbo_technical"])
async def test_technical_proofs_require_atomic_run_reservation(kind):
    data = binding(kind)
    assert _normalize_initial_proof_binding(data) == data
    scope = ScopeContext(principal_id="prn_testproof01", session_id="ses_testproof01", workspace_id="wsp_testproof01",
                         project_id="prj_testproof01", role=MembershipRole.OWNER)
    registry = PostgresWorkflowRegistry(None)
    with pytest.raises(DomainError, match="reserved atomically"):
        await registry.reserve_initial_proof(scope, "workflow_test", "c" * 64, proof_id="proof_test",
                                             binding=data, idempotency_key="key_test")
    data["manifest_digest"] = "invalid"
    with pytest.raises(DomainError):
        _normalize_initial_proof_binding(data)


class HistoryTests(unittest.TestCase):
    def test_transformed_history_and_wrong_history_rejected(self):
        from copy import deepcopy
        from generation_studio.h3_turbo import build_h3_turbo_graph
        from generation_studio.h3_turbo_proof import validate_turbo_history_graph
        from generation_studio.h3_video_vae import native_graph_hash
        from generation_studio.comfy import _history_provider_graph_hash
        source=h3_native_t2va_graph(); source_hash=native_graph_hash(source)
        bindings={'turbo_mode':'T2VA','turbo_source_workflow_version_id':'wfv_source0001','turbo_source_render_profile_id':'rpf_source0001','turbo_source_graph_hash':source_hash}
        native=deepcopy(source); native['6']['inputs'].update(prompt='synthetic',width=768,height=768,length=124)
        transformed=build_h3_turbo_graph(native,h3_mode='T2VA',generation_method='h3_turbo',relay_hires=False,runtime_bindings=bindings,steps=6)
        history={'status':{'completed':True,'status_str':'success'},'prompt':[0,'p1',transformed,{},['14']]}
        history['provider_graph_hash']=_history_provider_graph_hash(history)
        args=dict(source_graph=source,source_hash=source_hash,history=history,provider_hash=history['provider_graph_hash'],mode='T2VA',steps=6,runtime_bindings=bindings)
        self.assertEqual(validate_turbo_history_graph(**args),transformed)
        for change in ('status','graph','source','hash','steps'):
            bad=deepcopy(args)
            if change=='status': bad['history']['status']['status_str']='error'
            elif change=='graph':
                bad['history']['prompt'][2]['9']['inputs']['steps']=8
                bad['history']['provider_graph_hash']=_history_provider_graph_hash(bad['history']); bad['provider_hash']=bad['history']['provider_graph_hash']
            elif change=='source': bad['source_graph']['1']['inputs']['unet_name']='other'
            elif change=='hash': bad['provider_hash']='a'*64
            else: bad['steps']=8
            with self.subTest(change=change),self.assertRaises(Exception): validate_turbo_history_graph(**bad)

@pytest.mark.parametrize("role,workflow_id", [(MembershipRole.EDITOR, "wfv_validtest01"),
                                                (MembershipRole.OWNER, "invalid")])
async def test_bridge_rejects_untrusted_scope_or_identity_before_database(role, workflow_id):
    from unittest.mock import AsyncMock
    from generation_studio.h3_official_alias_profiles import bridge_official_alias_profiles

    scope = ScopeContext(principal_id="prn_testproof01", session_id="ses_testproof01",
                         workspace_id="wsp_testproof01", project_id="prj_testproof01", role=role)
    session = AsyncMock()
    with pytest.raises(ValueError):
        await bridge_official_alias_profiles(session, scope, workflow_id=workflow_id,
            render_id="rpf_validtest01", video_id="vpf_validtest01", adapter=object(), storage=object())
    session.scalar.assert_not_awaited()

from copy import deepcopy

import pytest
from generation_studio.assistant_editing import AssistantEditingService, InMemoryAssistantStore, InvalidPatch
from generation_studio.local_edit import masked_edit_issue, requests_masked_edit
from test_assistant_editing import scope

def fixture():
    refs = [{"source_type": "asset", "reference_id": "ast_source_123", "checksum": "a" * 64, "role": "inpaint"}, {"source_type": "asset", "reference_id": "ast_mask_12345", "checksum": "b" * 64, "role": "mask"}]
    settings = {"preview_conversation_context": {"kind": "image", "edit_scope": "masked", "target_reference": refs[0]}, "image_semantics": {"inpaint": {"assetId": refs[0]["reference_id"], "maskAssetId": refs[1]["reference_id"], "addOriginalImage": True}}}
    return settings, refs

@pytest.mark.parametrize("text", ["目だけ開いて、口と胴体はそのまま", "目を開けて他を保持", "目を開けて、他はそのまま", "この部分を修正", "Change only the eyes; keep the mouth unchanged", "Change only the selected area"])
def test_explicit_local_instruction(text):
    assert requests_masked_edit(text)

def test_masked_edit_rejects_missing_wrong_source_pin_or_request():
    settings, refs = fixture()
    assert masked_edit_issue(settings, refs) is None
    assert masked_edit_issue(settings, refs[:1])
    changed = deepcopy(settings)
    changed["image_semantics"]["inpaint"]["assetId"] = "ast_other_1234"
    assert masked_edit_issue(changed, refs)
    assert masked_edit_issue(settings, refs, submitted_semantics={})
    assert masked_edit_issue(settings, refs, submitted_semantics=settings["image_semantics"]) is None
    settings["image_semantics"]["inpaint"]["addOriginalImage"] = False
    assert masked_edit_issue(settings, refs)

def test_whole_image_generation_without_local_context_is_unchanged():
    assert not requests_masked_edit("Make another illustration with warm lighting")
    assert masked_edit_issue({}, [], "目だけ開いて") is None

@pytest.mark.asyncio
async def test_local_instruction_without_mask_makes_no_provider_call_or_proposal():
    class NeverProvider:
        async def generate_patch(self, *args, **kwargs):
            raise AssertionError("局所指示をマスクなしでproviderへ送信してはいけない")
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store, patch_generator=NeverProvider())
    s = scope()
    artifact = await service.create_artifact(s, "image", {"positive": "Synthetic yellow circle"}, settings={"preview_conversation_context": {"kind": "image", "target_reference": {"reference_id": "ast_source_123"}}})
    session = await service.create_session(s, artifact.artifact_id)
    with pytest.raises(InvalidPatch, match="マスク"):
        await service.propose_edit(s, session.session_id, "目だけ開いて", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="local-no-mask-12345678")
    assert not store.proposals
    artifact = await service.create_artifact(s, "image", {"positive": "Synthetic yellow circle"}, settings={"preview_conversation_context": {"kind": "image", "edit_scope": "masked", "target_reference": {"reference_id": "ast_source_123"}}})
    with pytest.raises(InvalidPatch, match="マスク"):
        await service.prepare_generate(s, artifact.artifact_id)

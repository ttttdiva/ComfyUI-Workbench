from __future__ import annotations

import pytest
from pydantic import ValidationError

from generation_studio.assistant_editing import (
    AssistantEditingService,
    InMemoryAssistantStore,
    PromptStoreAssistantPatchGenerator,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    InMemoryPromptStore,
    OpenAICompatibleProvider,
    PromptAssetLoader,
    PromptCompiler,
    PromptRequest,
    prompt_request_digest,
)

HEAD_REQUEST_DIGEST = "8deb14e350e373d020a605baca6fa7eb9041ebfe7d6f11480c2049e9f69a6be7"
HEAD_COMPILATION_DIGEST = "518b6ac98cce0c20063f8d200c378a8290e05f90fabd8c1a5cba600f4a718c0d"


def _request(**extra) -> PromptRequest:
    return PromptRequest(
        media="image",
        purpose="image_prompt",
        request="森の中の旅人",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="profile-target-01",
        **extra,
    )


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_12345678",
        session_id="ses_12345678",
        workspace_id="wsp_12345678",
        project_id="prj_12345678",
        role=MembershipRole.OWNER,
    )


def test_unspecified_target_keeps_request_and_compilation_digest() -> None:
    request = _request()
    dumped = request.model_dump(mode="json")
    assert "target_prompt_profile_id" not in dumped
    # 変更前HEAD（6e7b3f70）で同じ入力から計算したdigest。保存済みrequest_jsonの復元後も一致する。
    assert prompt_request_digest(request) == HEAD_REQUEST_DIGEST
    assert prompt_request_digest(PromptRequest.model_validate(dumped)) == HEAD_REQUEST_DIGEST
    assets = PromptAssetLoader().load("image", purpose="image_prompt")
    plain = PromptCompiler.compile(request, assets)
    assert plain.digest == HEAD_COMPILATION_DIGEST
    targeted = PromptCompiler.compile(_request(target_prompt_profile_id="sdxl"), assets)
    assert plain.user_request == request.request
    assert plain.digest != targeted.digest


def test_target_is_persisted_restored_and_changes_digest() -> None:
    request = _request(target_prompt_profile_id="anima")
    dumped = request.model_dump(mode="json")
    assert dumped["target_prompt_profile_id"] == "anima"
    assert PromptRequest.model_validate(dumped) == request
    assert prompt_request_digest(request) != prompt_request_digest(_request())


@pytest.mark.parametrize(
    ("profile_id", "media", "purpose"),
    [("sdxl_v9", "image", "image_prompt"), ("wan", "image", "image_prompt"), ("sdxl", "video", "video_prompt")],
)
def test_unknown_or_mismatched_target_is_rejected(profile_id: str, media: str, purpose: str) -> None:
    with pytest.raises(ValidationError):
        PromptRequest(
            media=media, purpose=purpose, request="x", idempotency_key="profile-target-02",
            target_prompt_profile_id=profile_id,
        )


def test_target_hint_reaches_llm_user_message() -> None:
    assets = PromptAssetLoader().load("image", purpose="image_prompt", system_version=2)
    compiled = PromptCompiler.compile(_request(target_prompt_profile_id="novelai"), assets)
    messages = OpenAICompatibleProvider._messages(compiled)
    user = messages[-1]
    assert user["role"] == "user"
    assert "森の中の旅人" in user["content"]
    assert "Target image model prompt profile" in user["content"]
    assert "NovelAI" in user["content"]
    assert "1.2::tag::" in user["content"]
    assert "Target image model prompt profile" not in messages[0]["content"]


def test_sdxl_hint_names_artist_and_weight_syntax() -> None:
    assets = PromptAssetLoader().load("image", purpose="image_prompt")
    compiled = PromptCompiler.compile(_request(target_prompt_profile_id="sdxl"), assets)
    assert "SDXL / Illustrious" in compiled.user_request
    assert "(tag:1.2)" in compiled.user_request
    assert "artist:name" in compiled.user_request


async def test_assistant_proposal_forwards_target_to_prompt_request(monkeypatch: pytest.MonkeyPatch) -> None:
    prompt_store = InMemoryPromptStore()
    seen: list[PromptRequest] = []
    original = prompt_store.providers.validate_request

    def capture(request: PromptRequest):
        seen.append(request)
        return original(request)

    monkeypatch.setattr(prompt_store.providers, "validate_request", capture)
    assistant_store = InMemoryAssistantStore()
    service = AssistantEditingService(
        assistant_store,
        prompt_store=prompt_store,
        patch_generator=PromptStoreAssistantPatchGenerator(prompt_store, provider_id="fake", model_id="fake-v1"),
    )
    s = _scope()
    artifact = await assistant_store.create_artifact(s, "image", {"positive": "portrait", "negative": "blur"})
    session = await service.create_session(s, artifact.artifact_id)
    await service.propose_edit(
        s, session.session_id, "in a forest",
        base_revision_id=artifact.current_revision_id,
        base_revision_checksum=artifact.current_revision_checksum,
        idempotency_key="profile-proposal-01",
        target_prompt_profile_id="anima",
    )
    await service.propose_edit(
        s, session.session_id, "in a forest",
        base_revision_id=artifact.current_revision_id,
        base_revision_checksum=artifact.current_revision_checksum,
        idempotency_key="profile-proposal-02",
    )
    assert [request.target_prompt_profile_id for request in seen] == ["anima", None]


def test_proposal_route_rejects_unknown_profile() -> None:
    from apps.api.assistant_routes import AssistantProposalCreateRequest

    base = {
        "session_id": "ses_12345678",
        "instruction": "x",
        "base_revision_id": "rev",
        "base_revision_checksum": "a" * 64,
        "idempotency_key": "profile-route-01",
    }
    assert AssistantProposalCreateRequest.model_validate({**base, "target_prompt_profile_id": "flux"}).target_prompt_profile_id == "flux"
    with pytest.raises(ValidationError):
        AssistantProposalCreateRequest.model_validate({**base, "target_prompt_profile_id": "midjourney"})


def test_natural_profiles_ask_for_english_text():
    from generation_studio.prompt_profiles import prompt_profile_target_hint

    assert "English natural-language sentences" in prompt_profile_target_hint("flux")
    assert "English natural-language phrases" in prompt_profile_target_hint("anima")
    assert "English" not in prompt_profile_target_hint("sdxl")

from __future__ import annotations

import pytest
from pydantic import ValidationError

from apps.api.main import _assistant_content
from generation_studio.creative_prompt import ImageCreativePrompt
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import _fake_content, render_h3_plain
from generation_studio.llm import InMemoryPromptStore, PromptOutput, PromptRequest


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _request(key: str = "prompt-output-fields-01") -> PromptRequest:
    return PromptRequest(
        media="image",
        purpose="image_prompt",
        request="a portrait in soft morning light",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key=key,
    )


def test_prompt_output_has_exact_user_visible_fields_and_rejects_provider_extras() -> None:
    output = PromptOutput(
        positive="portrait, soft morning light",
        negative="watermark",
        notes=["Review before confirming"],
        suggestions=["Try a tighter crop"],
    )
    assert output.model_dump(mode="json") == {
        "positive": "portrait, soft morning light",
        "negative": "watermark",
        "notes": ["Review before confirming"],
        "suggestions": ["Try a tighter crop"],
        "structured_content": None,
    }
    with pytest.raises(ValidationError):
        PromptOutput(positive="ok", provider_reasoning="must not cross the typed boundary")


@pytest.mark.asyncio
async def test_prompt_output_survives_preview_edit_revision_and_history() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    job = await store.create_job(scope, _request())
    processed = await store.process_job(scope, job.job_id)
    assert processed.status == "succeeded"
    assert processed.draft_id is not None

    draft = await store.get_draft(scope, processed.draft_id)
    assert draft.status == "preview"
    original = draft.revisions[-1]
    assert set(original.output.model_dump(mode="json")) == {
        "positive", "negative", "notes", "suggestions", "structured_content"
    }
    assert original.output.positive

    edited = await store.edit_draft(
        scope,
        draft.draft_id,
        PromptOutput(
            positive="portrait, soft morning light, tighter crop",
            negative="watermark, text",
            notes=["Edited in Preview"],
            suggestions=["Compare against the original revision"],
        ),
        idempotency_key="prompt-output-edit-01",
    )
    assert edited.immutable is True
    assert edited.edited is True
    assert edited.parent_revision_id == original.revision_id
    assert edited.output.positive.endswith("tighter crop")
    assert edited.output.negative == "watermark, text"
    assert edited.output.notes == ["Edited in Preview"]
    assert edited.output.suggestions == ["Compare against the original revision"]

    history = await store.list_revisions(scope, draft.draft_id)
    assert [item.revision for item in history] == [1, 2]
    assert history[0].output.positive != history[1].output.positive
    assert history[0].immutable is True and history[1].immutable is True


def test_public_image_content_uses_the_canonical_creative_prompt_shape() -> None:
    request = _request("prompt-output-public-01")
    output = PromptOutput(
        positive="subject in a quiet scene",
        negative="watermark, text",
        notes=["safe note"],
        suggestions=["try a wider frame"],
    )
    content = _assistant_content(output, request)
    assert content["media"] == "image"
    assert content["subject"] == request.request
    assert content["positive"] == output.positive
    assert content["negative"] == output.negative
    assert content["constraints"] == []
    assert "kind" not in content
    assert "scene" not in content
    ImageCreativePrompt.model_validate(content)


def _h3_request(purpose: str, key: str) -> PromptRequest:
    return PromptRequest(
        media="video",
        purpose=purpose,
        request="a safe cinematic bakery scene",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key=key,
    )


def test_h3_base_projection_roundtrips_typed_structured_content() -> None:
    request = _h3_request("h3_base", "h3-base-projection-01")
    typed = _fake_content("base", "T2VA", request.request, ())
    output = PromptOutput(
        positive=render_h3_plain(typed),
        structured_content=typed.model_dump(mode="json"),
        notes=["typed"],
        suggestions=["review"],
    )
    public = _assistant_content(output, request)
    assert public["kind"] == "h3_base"
    assert "integrated_multimodal_description" in public


def test_h3_reference_projection_hides_internal_section_order_and_roundtrips() -> None:
    request = _h3_request("h3_reference", "h3-reference-projection-01")
    typed = _fake_content("reference", None, request.request, ())
    output = PromptOutput(
        positive=render_h3_plain(typed),
        structured_content=typed.model_dump(mode="json"),
    )
    public = _assistant_content(output, request)
    assert public["kind"] == "h3_reference"
    assert "section_order" not in public


def test_h3_projection_fails_closed_for_missing_or_mismatched_structure() -> None:
    request = _h3_request("h3_base", "h3-missing-structure-01")
    with pytest.raises(ValueError):
        _assistant_content(PromptOutput(positive="plain H3 output"), request)


def test_image_creative_prompt_rejects_the_removed_typed_image_envelope() -> None:
    legacy = {
        "kind": "image",
        "subject": "subject",
        "scene": "scene",
        "style": "style",
        "composition": "composition",
        "lighting": "lighting",
        "negative_constraints": [],
        "reference_bindings": [],
    }
    with pytest.raises(ValueError):
        ImageCreativePrompt.model_validate(legacy)

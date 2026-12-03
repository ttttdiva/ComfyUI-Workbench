"""OpenAI Responses API の input part 型（役割ごと）の契約。

実環境（2026-11-04）で few-shot の assistant turn を ``input_text`` で送ると
Responses API が ``Invalid value: 'input_text'. Supported values are:
'output_text' and 'refusal'`` を返し、OpenAI 経由の全 Prompt job が
provider_unavailable になった。assistant 役の part は ``output_text`` に固定する。
"""

from generation_studio.llm import PromptAssetLoader, PromptCompiler, PromptRequest
from generation_studio.openai_provider import OpenAIProvider


def _payload(purpose: str, request_text: str) -> dict:
    assets = PromptAssetLoader().load("image", purpose=purpose)
    request = PromptRequest(
        media="image",
        purpose=purpose,
        request=request_text,
        provider_id="openai",
        model_id="gpt-5.6-sol",
        external_egress_approved=True,
        timeout_ms=120_000,
        idempotency_key=f"responses-payload-{purpose}",
        context_asset_ids=(),
    )
    return OpenAIProvider._payload(request, PromptCompiler.compile(request, assets))


def test_assistant_turns_use_output_text_parts() -> None:
    payload = _payload(
        "material_title",
        "素材タイトル候補を作成してください。\n素材カテゴリ: character\nTaggerタグ（character / copyright groupを優先）: 1girl\n日本語タイトルを最大5件返してください。",
    )
    roles = {message["role"] for message in payload["input"]}
    assert "assistant" in roles, "few-shot の assistant turn が含まれる前提"
    for message in payload["input"]:
        for part in message["content"]:
            if part["type"] == "input_image":
                assert message["role"] == "user"
                continue
            expected = "output_text" if message["role"] == "assistant" else "input_text"
            assert part["type"] == expected, (message["role"], part["type"])


def test_image_prompt_payload_has_no_input_text_in_assistant_turns() -> None:
    payload = _payload("image_prompt", "夕暮れの屋上で風に髪をなびかせる少女")
    assert all(
        part["type"] == "output_text"
        for message in payload["input"]
        if message["role"] == "assistant"
        for part in message["content"]
    )

from __future__ import annotations

import pytest
from generation_studio.security import reject_prompt_source


@pytest.mark.parametrize(
    "value",
    (
        "https://example.invalid/private",
        "file:///C:/private/prompt.txt",
        "ftp://user:password@example.invalid/private",
        "s3://private-bucket/prompt.json",
        "custom+preview://asset/reference",
        "mailto:user@example.invalid",
        "data:text/plain,do-not-persist",
        "javascript:alert(1)",
        "tel:+15551234567",
        "urn:example:private-asset",
        "use (hf_ABCDEFGHIJKLMNOPQRSTUVWXYZ12345678) as reference",
        "use 'ghp_abcdefghijklmnopqrstuvwxyz1234567890' as reference",
        "github_pat_12345678abcdef",
        "xoxb-12345678abcdef",
        "sk-live-12345678",
        "rk_test_12345678",
        "gho_12345678",
        "sta_1234567890abcdefghij",
        "str_1234567890abcdefghij",
        "eyJabcdefghij.payload.signature",
        "AKIA1234567890ABCDEF",
        "AIza1234567890abcdefghij",
        "Bearer do-not-persist",
        "sk-1234567890abcdef",
        "api_key=do-not-persist",
        "access_token: do-not-persist",
        "refresh-token=do-not-persist",
        "token=do-not-persist",
        "authorization: do-not-persist",
        "credential=do-not-persist",
        "cookie: do-not-persist",
        "private_key=do-not-persist",
        "password=do-not-persist",
        "secret: do-not-persist",
        r"C:\private\prompt.txt",
        "../private/prompt.json",
    ),
)
def test_prompt_source_rejects_urls_credentials_and_paths(value: str) -> None:
    with pytest.raises(ValueError, match="unsafe prompt source"):
        reject_prompt_source(value, "test.prompt")


@pytest.mark.parametrize(
    "value",
    (
        "A courier carries a token through a credential ceremony",
        "authorization lighting, password motif, secret garden",
        "video/mp4",
        "artist/name namespace/tag:value",
        "ftp-inspired scene custom+preview:asset/reference camera::dolly",
        "custom:tag metadata: descriptive 00:05-00:10: camera move",
        "hf_model_tag ghp_style github_pat_demo xoxb-theme",
        "hf_shortvalue sta_preview str_scene tag/hf_character",
        "AKIA-inspired lighting and AIza-style color",
        "camera follows the subject from 0.00 to 5.00 seconds",
    ),
)
def test_prompt_source_allows_semantic_words_without_secret_assignment(
    value: str,
) -> None:
    reject_prompt_source(value, "test.prompt")

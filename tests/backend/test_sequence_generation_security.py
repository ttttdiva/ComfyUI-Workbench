from __future__ import annotations

import pytest

from apps.api.sequence_routes import SequenceGenerateRequest


@pytest.mark.parametrize(
    "reserved",
    [
        "image_semantics",
        "variation_frame_provenance",
        "variation_lineage",
        "compiled_frame",
        "compiled_plan",
        "assistant_revision_checksum",
        "compiled_plan_checksum",
        "prompt_fragment_provenance",
        "pinned_fragment_revisions",
    ],
)
def test_sequence_generate_request_rejects_server_owned_generation_settings(reserved: str) -> None:
    with pytest.raises(ValueError, match="server-owned"):
        SequenceGenerateRequest.model_validate(
            {"generation_settings": {reserved: {"injected": True}}}
        )


def test_sequence_generate_request_keeps_operation_scoped_consent_public() -> None:
    request = SequenceGenerateRequest.model_validate(
        {"generation_settings": {"accept_metered_generation": True}}
    )
    assert request.generation_settings == {"accept_metered_generation": True}

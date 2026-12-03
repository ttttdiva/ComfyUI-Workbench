"""Suite-wide isolation from operator runtime configuration."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_image_tool_operator_profiles(monkeypatch, tmp_path_factory):
    """Keep the Git-ignored Image Tools profile file out of every test.

    ``generation_studio.image_tool_runtime`` reads
    ``runtime/generation-studio/image-tool-profiles.json`` when no explicit
    configuration is set. Tests must only see builtins unless they opt in.
    """

    monkeypatch.delenv("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_JSON", raising=False)
    missing = tmp_path_factory.getbasetemp() / "no-image-tool-profiles.json"
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_FILE", str(missing))

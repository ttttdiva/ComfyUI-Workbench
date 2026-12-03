from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_api_and_generation_studio_modules_share_scope_context_identity() -> None:
    child_code = """
import generation_studio.domain as domain
import generation_studio.preset as preset
import generation_studio.video as video
import apps.api.main as api_main
import apps.api.preset_routes as preset_routes

scope_context_types = (
    domain.ScopeContext,
    api_main.ScopeContext,
    preset_routes.ScopeContext,
    video.ScopeContext,
    preset.ScopeContext,
)
assert len({id(scope_type) for scope_type in scope_context_types}) == 1
assert api_main.ScopeContext is domain.ScopeContext
assert preset_routes.ScopeContext is domain.ScopeContext
""".strip()
    result = subprocess.run(
        [sys.executable, "-c", child_code],
        cwd=ROOT,
        env={key: value for key, value in os.environ.items() if not key.startswith("GENERATION_STUDIO_")},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_wheel_mapping_keeps_canonical_package_and_apps_entrypoints() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert config["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "packages/generation_studio",
        "packages/openai_compatible",
        "apps",
    ]

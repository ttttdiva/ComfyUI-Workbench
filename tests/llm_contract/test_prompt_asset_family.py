from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from generation_studio.llm import (
    PromptAssetBundle,
    PromptAssetError,
    PromptAssetLoader,
    _prompt_asset_family,
    _prompt_asset_storage_purpose,
)
from generation_studio.models import (
    FewShotSetRecord,
    OutputFormatRecord,
    SystemInstructionRecord,
)
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "db/migrations/versions/0055_prompt_asset_family.py"


def _offline_asset_migration(*args: str) -> str:
    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", *args, "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.lower()


def test_immutable_prompt_asset_uniques_are_scoped_by_family_and_version() -> None:
    tables = (
        (SystemInstructionRecord, "uq_llm_system_instruction_version"),
        (FewShotSetRecord, "uq_llm_few_shot_version"),
        (OutputFormatRecord, "uq_llm_output_format_version"),
    )
    for model, name in tables:
        constraint = next(item for item in model.__table__.constraints if item.name == name)
        assert tuple(column.name for column in constraint.columns) == (
            "workspace_id",
            "project_id",
            "asset_family",
            "version",
        )
        assert model.__table__.c.asset_family.nullable is False
        assert model.__table__.c.purpose.nullable is False
        assert model.__table__.c.asset_family.default is None
        assert model.__table__.c.purpose.default is None


def test_h3_prompt_packs_have_distinct_families_but_video_storage() -> None:
    loader = PromptAssetLoader()
    base = loader.load("video", purpose="h3_base")
    reference = loader.load("video", purpose="h3_reference")

    assert base.storage_media == reference.storage_media == "video"
    assert base.asset_family == "h3_base"
    assert reference.asset_family == "h3_reference"
    assert base.system_instruction_id != reference.system_instruction_id
    assert base.purpose == "h3_base"
    assert reference.purpose == "h3_reference"


def test_prompt_asset_bundle_requires_family_and_purpose() -> None:
    bundle = PromptAssetLoader().load("image", purpose="image_prompt")
    values = bundle.model_dump()

    missing_family = dict(values)
    missing_family.pop("asset_family")
    with pytest.raises(ValidationError):
        PromptAssetBundle.model_validate(missing_family)

    missing_purpose = dict(values)
    missing_purpose.pop("purpose")
    with pytest.raises(ValidationError):
        PromptAssetBundle.model_validate(missing_purpose)


def test_prompt_asset_family_and_storage_purpose_fail_closed() -> None:
    bundle = PromptAssetLoader().load("image", purpose="image_prompt")
    missing_family = PromptAssetBundle.model_construct(**{key: value for key, value in bundle.model_dump().items() if key != "asset_family"})
    with pytest.raises(PromptAssetError):
        _prompt_asset_family(missing_family)

    invalid_family = bundle.model_copy(update={"asset_family": "legacy"})
    with pytest.raises(PromptAssetError):
        _prompt_asset_family(invalid_family)

    missing_purpose = PromptAssetBundle.model_construct(**{key: value for key, value in bundle.model_dump().items() if key != "purpose"})
    with pytest.raises(PromptAssetError):
        _prompt_asset_storage_purpose(missing_purpose, "image")

    invalid_purpose = bundle.model_copy(update={"purpose": "video_prompt"})
    with pytest.raises(PromptAssetError):
        _prompt_asset_storage_purpose(invalid_purpose, "image")


def test_current_prompt_asset_loaders_provide_valid_family_and_purpose() -> None:
    loader = PromptAssetLoader()
    cases = (
        ("image", ("image_prompt", "manga_plan")),
        ("video", ("video_prompt", "h3_base", "h3_reference")),
        ("improve", ("improve_prompt",)),
        ("canvas", ("canvas_plan", "text", "image", "video", "audio")),
    )
    for media, purposes in cases:
        for purpose in purposes:
            bundle = loader.load(media, purpose=purpose)
            family = _prompt_asset_family(bundle)
            assert _prompt_asset_storage_purpose(bundle, family)


def test_prompt_asset_loader_rejects_unknown_media() -> None:
    with pytest.raises(PromptAssetError):
        PromptAssetLoader().load("audio", purpose="audio")


def test_prompt_asset_family_migration_is_postgres_only_and_replay_safe() -> None:
    source = MIGRATION.read_text(encoding="utf-8")
    assert 'revision: str = "0055_prompt_asset_family"' in source
    assert 'down_revision: str | None = "0054_tag_dictionary"' in source
    for table in (
        "llm_system_instructions",
        "llm_few_shot_sets",
        "llm_output_formats",
    ):
        assert table in source
    assert "ADD COLUMN IF NOT EXISTS asset_family VARCHAR(32)" in source
    assert "ADD COLUMN IF NOT EXISTS purpose VARCHAR(32)" in source
    assert "ALTER COLUMN asset_family SET NOT NULL" in source
    assert "ALTER COLUMN purpose SET NOT NULL" in source
    assert "h3_base" in source and "h3_reference" in source
    assert "media/version prompt assets are ambiguous" in source
    assert "unknown prompt asset media" in source
    assert "_validate_backfill_rows" in source
    assert "ELSE 'video_prompt'" not in source
    assert "DROP CONSTRAINT IF EXISTS" in source
    assert "DROP COLUMN IF EXISTS" in source


def test_prompt_asset_family_migration_rejects_unknown_ids_in_offline_sql() -> None:
    sql = _offline_asset_migration(
        "upgrade",
        "0054_tag_dictionary:0055_prompt_asset_family",
    )
    forward = sql.rsplit("-- running upgrade 0054_tag_dictionary -> 0055_prompt_asset_family", 1)[-1]
    assert "unknown or malformed prompt asset id" in forward
    assert "where id is null or not (" in forward
    for pattern in (
        "_h3_base_v[0-9]+_[0-9a-f]{12}",
        "_h3_reference_v[0-9]+_[0-9a-f]{12}",
        "_manga_v[0-9]+_[0-9a-f]{12}",
        "_image_v[0-9]+_[0-9a-f]{12}",
        "_video_v[0-9]+_[0-9a-f]{12}",
        "_improve_v[0-9]+_[0-9a-f]{12}",
    ):
        assert pattern in forward
    # A known media value is not a classification fallback.  A malformed
    # or custom ID reaches the guarded exception above and rolls back.
    assert "when media = 'image' then 'image'" not in forward
    assert "when media = 'video' then 'video'" not in forward
    assert "when media = 'improve' then 'improve'" not in forward

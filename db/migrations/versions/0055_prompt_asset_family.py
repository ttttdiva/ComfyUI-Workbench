"""Prompt asset family/purpose discriminator for same-medium packs.

The original prompt asset keys were unique by ``(scope, media, version)``.
That is insufficient for H3: ``h3_base`` and ``h3_reference`` are both video
storage, but are immutable, purpose-specific packs that must coexist at v1.
This revision keeps ``media`` as the storage/query field and moves the
version uniqueness boundary to ``(scope, asset_family, version)`` for every
immutable prompt asset table.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0055_prompt_asset_family"
down_revision: str | None = "0054_tag_dictionary"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_ASSET_TABLES = (
    ("llm_system_instructions", "uq_llm_system_instruction_version", "siv"),
    ("llm_few_shot_sets", "uq_llm_few_shot_version", "fsv"),
    ("llm_output_formats", "uq_llm_output_format_version", "ofv"),
)
_DOWNGRADE_AMBIGUOUS_MESSAGE = "media/version prompt assets are ambiguous"
_KNOWN_MEDIA = ("image", "video", "improve")
_KNOWN_FAMILIES = ("image", "manga", "video", "improve", "h3_base", "h3_reference")
_KNOWN_PURPOSES = ("image_prompt", "manga_plan", "video_prompt", "improve_prompt", "h3_base", "h3_reference")


def _family_case(prefix: str) -> str:
    """Return a guarded family backfill for one asset table.

    The checked-in loader emits IDs containing the family name.  Only a
    storage-compatible canonical ID is accepted; media alone is never enough
    to classify an immutable prompt asset.
    """

    return f"""
        CASE
            WHEN media = 'video'
                 AND id ~ '^{prefix}_h3_base_v[0-9]+_[0-9a-f]{{12}}$' THEN 'h3_base'
            WHEN media = 'video'
                 AND id ~ '^{prefix}_h3_reference_v[0-9]+_[0-9a-f]{{12}}$'
                THEN 'h3_reference'
            WHEN media = 'image'
                 AND id ~ '^{prefix}_manga_v[0-9]+_[0-9a-f]{{12}}$' THEN 'manga'
            WHEN media = 'image'
                 AND id ~ '^{prefix}_image_v[0-9]+_[0-9a-f]{{12}}$' THEN 'image'
            WHEN media = 'video'
                 AND id ~ '^{prefix}_video_v[0-9]+_[0-9a-f]{{12}}$' THEN 'video'
            WHEN media = 'improve'
                 AND id ~ '^{prefix}_improve_v[0-9]+_[0-9a-f]{{12}}$' THEN 'improve'
            -- Unknown/malformed IDs are rejected before this expression runs.
            -- NULL keeps a future/invalid value from being guessed if that
            -- guard is ever weakened.
            ELSE NULL
        END
    """


def _purpose_case() -> str:
    return """
        CASE
            WHEN asset_family = 'h3_base' THEN 'h3_base'
            WHEN asset_family = 'h3_reference' THEN 'h3_reference'
            WHEN asset_family = 'manga' THEN 'manga_plan'
            WHEN asset_family = 'image' THEN 'image_prompt'
            WHEN asset_family = 'improve' THEN 'improve_prompt'
            WHEN asset_family = 'video' THEN 'video_prompt'
            ELSE NULL
        END
    """


def _canonical_id_sql(prefix: str) -> str:
    patterns = (
        f"^{prefix}_h3_base_v[0-9]+_[0-9a-f]{{12}}$",
        f"^{prefix}_h3_reference_v[0-9]+_[0-9a-f]{{12}}$",
        f"^{prefix}_manga_v[0-9]+_[0-9a-f]{{12}}$",
        f"^{prefix}_image_v[0-9]+_[0-9a-f]{{12}}$",
        f"^{prefix}_video_v[0-9]+_[0-9a-f]{{12}}$",
        f"^{prefix}_improve_v[0-9]+_[0-9a-f]{{12}}$",
    )
    return " OR ".join(f"id ~ '{pattern}'" for pattern in patterns)


def _validate_backfill_rows(table: str, prefix: str) -> None:
    """Reject rows that cannot be classified without guessing.

    ``0055`` is the compatibility boundary for immutable prompt assets.  A
    migration that silently turns an unknown medium into ``video_prompt``
    would make replay provenance unverifiable, so all guards run before any
    row in the table is rewritten.  PostgreSQL migrations are transactional;
    a failure therefore leaves the prior schema/data intact.
    """

    media_sql = ", ".join(f"'{value}'" for value in _KNOWN_MEDIA)
    family_sql = ", ".join(f"'{value}'" for value in _KNOWN_FAMILIES)
    purpose_sql = ", ".join(f"'{value}'" for value in _KNOWN_PURPOSES)
    canonical_id_sql = _canonical_id_sql(prefix)
    op.execute(
        f"""DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE media IS NULL OR media NOT IN ({media_sql})
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: unknown prompt asset media';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE id IS NULL OR NOT ({canonical_id_sql})
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: unknown or malformed prompt asset id';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE (asset_family IS NOT NULL AND btrim(asset_family) <> '')
                  AND asset_family NOT IN ({family_sql})
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: unknown prompt asset family';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE (purpose IS NOT NULL AND btrim(purpose) <> '')
                  AND purpose NOT IN ({purpose_sql})
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: unknown prompt asset purpose';
            END IF;

            -- H3 packs are video storage.  Do not accept an ID that claims
            -- to be canonical H3 while carrying image/improve metadata.
            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE media <> 'video'
                  AND (
                      id ~ '^{prefix}_h3_base_v[0-9]+_[0-9a-f]{{12}}$'
                      OR id ~ '^{prefix}_h3_reference_v[0-9]+_[0-9a-f]{{12}}$'
                  )
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: canonical H3 asset is not video media';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE media <> 'image'
                  AND (
                      id ~ '^{prefix}_manga_v[0-9]+_[0-9a-f]{{12}}$'
                      OR id ~ '^{prefix}_image_v[0-9]+_[0-9a-f]{{12}}$'
                  )
            ) OR EXISTS (
                SELECT 1
                FROM {table}
                WHERE media <> 'video'
                  AND id ~ '^{prefix}_video_v[0-9]+_[0-9a-f]{{12}}$'
            ) OR EXISTS (
                SELECT 1
                FROM {table}
                WHERE media <> 'improve'
                  AND id ~ '^{prefix}_improve_v[0-9]+_[0-9a-f]{{12}}$'
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: canonical prompt asset media mismatch';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE id ~ '^{prefix}_h3_base_v[0-9]+_[0-9a-f]{{12}}$'
                  AND asset_family IS NOT NULL
                  AND btrim(asset_family) <> ''
                  AND asset_family <> 'h3_base'
            ) OR EXISTS (
                SELECT 1
                FROM {table}
                WHERE id ~ '^{prefix}_h3_reference_v[0-9]+_[0-9a-f]{{12}}$'
                  AND asset_family IS NOT NULL
                  AND btrim(asset_family) <> ''
                  AND asset_family <> 'h3_reference'
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: canonical H3 asset family mismatch';
            END IF;

            -- Existing values are immutable metadata, so a contradictory
            -- family/media pair must fail instead of being repaired by the
            -- old media-derived fallback.
            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE asset_family IN ('h3_base', 'h3_reference', 'video')
                  AND media <> 'video'
            ) OR EXISTS (
                SELECT 1
                FROM {table}
                WHERE asset_family IN ('image', 'manga')
                  AND media <> 'image'
            ) OR EXISTS (
                SELECT 1
                FROM {table}
                WHERE asset_family = 'improve'
                  AND media <> 'improve'
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: prompt asset family/media mismatch';
            END IF;
        END $$"""
    )


def _validate_classified_rows(table: str) -> None:
    """Verify the complete family/purpose matrix after nullable backfill."""

    op.execute(
        f"""DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM {table}
                WHERE (asset_family = 'image' AND (media <> 'image' OR purpose <> 'image_prompt'))
                   OR (asset_family = 'manga' AND (media <> 'image' OR purpose <> 'manga_plan'))
                   OR (asset_family = 'video' AND (media <> 'video' OR purpose <> 'video_prompt'))
                   OR (asset_family = 'improve' AND (media <> 'improve' OR purpose <> 'improve_prompt'))
                   OR (asset_family = 'h3_base' AND (media <> 'video' OR purpose <> 'h3_base'))
                   OR (asset_family = 'h3_reference' AND (media <> 'video' OR purpose <> 'h3_reference'))
            ) THEN
                RAISE EXCEPTION
                    'cannot backfill {table}: prompt asset family/purpose mismatch';
            END IF;
        END $$"""
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt asset family migration requires PostgreSQL 16")

    # Add nullable first so this remains safe for existing rows and for a
    # process restarted after only part of the DDL completed.
    for table, _constraint, _prefix in _ASSET_TABLES:
        op.execute(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS asset_family VARCHAR(32)"
        )
        op.execute(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS purpose VARCHAR(32)"
        )

    # Validate every existing row before writing any discriminator.  Unknown
    # media and contradictory values fail the migration instead of being
    # projected into ``video_prompt``.
    for table, _constraint, prefix in _ASSET_TABLES:
        _validate_backfill_rows(table, prefix)
        op.execute(
            f"UPDATE {table} SET asset_family = {_family_case(prefix)} "
            "WHERE asset_family IS NULL OR btrim(asset_family) = ''"
        )
        op.execute(
            f"UPDATE {table} SET purpose = {_purpose_case()} "
            "WHERE purpose IS NULL OR btrim(purpose) = ''"
        )
        _validate_classified_rows(table)
        op.execute(f"ALTER TABLE {table} ALTER COLUMN asset_family SET NOT NULL")
        op.execute(f"ALTER TABLE {table} ALTER COLUMN purpose SET NOT NULL")

    # Retain the historical constraint names for operational compatibility;
    # only their discriminator columns change from media to asset_family.
    for table, constraint, _prefix in _ASSET_TABLES:
        op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint}")
        op.execute(
            f"ALTER TABLE {table} ADD CONSTRAINT {constraint} "
            "UNIQUE (workspace_id, project_id, asset_family, version)"
        )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt asset family migration requires PostgreSQL 16")

    # A downgrade cannot represent two purpose-specific packs that share a
    # medium/version.  Refuse that lossy operation instead of deleting one
    # immutable row or silently changing replay semantics.
    for table, _constraint, _prefix in _ASSET_TABLES:
        op.execute(
            f"""DO $$ BEGIN
            IF EXISTS (
                SELECT 1 FROM {table}
                GROUP BY workspace_id, project_id, media, version
                HAVING count(*) > 1
            ) THEN
                RAISE EXCEPTION 'cannot downgrade {table}: {_DOWNGRADE_AMBIGUOUS_MESSAGE}';
            END IF;
            END $$"""
        )

    for table, constraint, _prefix in _ASSET_TABLES:
        op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {constraint}")
        op.execute(
            f"ALTER TABLE {table} ADD CONSTRAINT {constraint} "
            "UNIQUE (workspace_id, project_id, media, version)"
        )
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS purpose")
        op.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS asset_family")

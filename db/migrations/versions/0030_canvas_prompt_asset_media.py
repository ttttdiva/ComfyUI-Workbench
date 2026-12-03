"""Classify legacy Canvas Prompt assets without rewriting their identity.

The first Canvas implementation stored its PromptStore assets with
``media='canvas'`` even though the provider-facing asset pack is the existing
image or video pack.  A Canvas prompt-generation job carries the authoritative
purpose discriminator, so this repair projects only the three asset-table
``media`` columns from the jobs that reference them:

* ``canvas_plan``, ``text`` and ``image`` -> ``image``;
* ``video`` and ``audio`` -> ``video``.

This is intentionally a data-only migration.  Asset IDs, checksums, version,
body/examples/schema, and all foreign keys remain untouched.  Classification
is fail-closed: an unreferenced/unknown asset, a purpose that requests both
families, or an occupied target ``(scope, media, version)`` slot aborts the
transaction rather than guessing, merging, deleting, or repointing rows.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0030_canvas_prompt_asset_media"
down_revision: str | None = "0029_h3_prompt_draft_revision_pin"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_ASSET_TABLES = (
    ("llm_system_instructions", "system_instruction_id"),
    ("llm_few_shot_sets", "few_shot_set_id"),
    ("llm_output_formats", "output_format_id"),
)

_IMAGE_PURPOSES = ("canvas_plan", "text", "image")
_VIDEO_PURPOSES = ("video", "audio")
_ALL_CANVAS_PURPOSES = _IMAGE_PURPOSES + _VIDEO_PURPOSES


def _require_postgres() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Canvas Prompt asset media migration requires PostgreSQL 16")


def _classify_table(table: str, job_column: str) -> None:
    """Classify one legacy asset table inside the current transaction.

    The preflight and update happen in one PL/pgSQL block.  Any ambiguity or
    target collision raises before the block commits, so a failed migration
    cannot leave a partially converted asset family behind.
    """

    image_sql = ", ".join(f"'{value}'" for value in _IMAGE_PURPOSES)
    video_sql = ", ".join(f"'{value}'" for value in _VIDEO_PURPOSES)
    all_sql = ", ".join(f"'{value}'" for value in _ALL_CANVAS_PURPOSES)
    # The prospective-collision query is itself an SQL string passed to
    # PL/pgSQL ``format``.  Escape the purpose literals for that nested string
    # before interpolating them; passing Python variable names as ``%s``
    # arguments would make PostgreSQL look for undeclared PL/pgSQL variables.
    image_format_sql = image_sql.replace("'", "''")
    video_format_sql = video_sql.replace("'", "''")
    op.execute(
        f"""DO $$
        DECLARE
            asset_row RECORD;
            image_count INTEGER;
            video_count INTEGER;
            unknown_count INTEGER;
            reference_count INTEGER;
            target_media TEXT;
            collision_count INTEGER;
        BEGIN
            -- First classify every row while it is still media='canvas'.
            -- A missing reference has no authoritative family and therefore
            -- fails closed instead of guessing from the opaque asset ID.
            FOR asset_row IN
                SELECT workspace_id, project_id, id, version
                FROM {table}
                WHERE media = 'canvas'
                FOR UPDATE
            LOOP
                SELECT
                    COUNT(*) FILTER (WHERE purpose IN ({image_sql})),
                    COUNT(*) FILTER (WHERE purpose IN ({video_sql})),
                    COUNT(*) FILTER (WHERE purpose NOT IN ({all_sql})),
                    COUNT(*)
                INTO image_count, video_count, unknown_count, reference_count
                FROM llm_prompt_generation_jobs
                WHERE workspace_id = asset_row.workspace_id
                  AND project_id = asset_row.project_id
                  AND media = 'canvas'
                  AND {job_column} = asset_row.id;

                IF reference_count = 0 THEN
                    RAISE EXCEPTION
                        'cannot classify unreferenced legacy Canvas Prompt asset %.%',
                        asset_row.workspace_id, asset_row.id;
                ELSIF unknown_count > 0 OR (image_count > 0 AND video_count > 0) THEN
                    RAISE EXCEPTION
                        'ambiguous legacy Canvas Prompt asset %.% has conflicting job purposes',
                        asset_row.workspace_id, asset_row.id;
                ELSIF image_count > 0 THEN
                    target_media := 'image';
                ELSIF video_count > 0 THEN
                    target_media := 'video';
                ELSE
                    -- Defensive guard for a future purpose added to the
                    -- Canvas matrix without updating this migration.
                    RAISE EXCEPTION
                        'cannot classify legacy Canvas Prompt asset %.% from job purpose',
                        asset_row.workspace_id, asset_row.id;
                END IF;

                -- The unique (scope, media, version) key means conversion
                -- cannot overwrite a pre-existing target asset.  There is no
                -- merge/delete/repoint fallback: preserve both identities and
                -- require an operator to resolve the collision explicitly.
                EXECUTE format(
                    'SELECT COUNT(*) FROM %I WHERE workspace_id = $1 AND project_id = $2 AND media = $3 AND version = $4 AND id <> $5',
                    '{table}'
                )
                INTO collision_count
                USING asset_row.workspace_id, asset_row.project_id, target_media,
                      asset_row.version, asset_row.id;
                IF collision_count > 0 THEN
                    RAISE EXCEPTION
                        'cannot classify legacy Canvas Prompt asset %.%: target % version % is occupied',
                        asset_row.workspace_id, asset_row.id, target_media, asset_row.version;
                END IF;

                -- Two legacy canvas rows can coexist at the old
                -- ``media='canvas'`` slot while independently referencing the
                -- same version.  They would collide once both are projected
                -- into the target family, so detect that prospective
                -- collision before issuing either UPDATE.
                EXECUTE format(
                    'SELECT COUNT(*) FROM %I AS other
                     WHERE other.workspace_id = $1
                       AND other.project_id = $2
                       AND other.media = ''canvas''
                       AND other.version = $3
                       AND other.id <> $4
                       AND EXISTS (
                           SELECT 1
                           FROM llm_prompt_generation_jobs AS j
                           WHERE j.workspace_id = other.workspace_id
                             AND j.project_id = other.project_id
                             AND j.media = ''canvas''
                             AND j.%I = other.id
                             AND (($5 = ''image'' AND j.purpose IN ({image_format_sql}))
                               OR ($5 = ''video'' AND j.purpose IN ({video_format_sql})))
                       )',
                    '{table}', '{job_column}'
                )
                INTO collision_count
                USING asset_row.workspace_id, asset_row.project_id,
                      asset_row.version, asset_row.id, target_media;
                IF collision_count > 0 THEN
                    RAISE EXCEPTION
                        'cannot classify legacy Canvas Prompt asset %.%: another legacy asset occupies target % version %',
                        asset_row.workspace_id, asset_row.id, target_media, asset_row.version;
                END IF;
            END LOOP;

            -- Only the discriminator is mutable.  IDs, checksums, versions,
            -- bodies/examples/schema, timestamps, and foreign-key references
            -- are intentionally not selected or rewritten.
            FOR asset_row IN
                SELECT workspace_id, project_id, id, version
                FROM {table}
                WHERE media = 'canvas'
                FOR UPDATE
            LOOP
                SELECT CASE
                    WHEN COUNT(*) FILTER (WHERE purpose IN ({image_sql})) > 0 THEN 'image'
                    WHEN COUNT(*) FILTER (WHERE purpose IN ({video_sql})) > 0 THEN 'video'
                    ELSE NULL
                END
                INTO target_media
                FROM llm_prompt_generation_jobs
                WHERE workspace_id = asset_row.workspace_id
                  AND project_id = asset_row.project_id
                  AND media = 'canvas'
                  AND {job_column} = asset_row.id;

                EXECUTE format(
                    'UPDATE %I SET media = $1 WHERE workspace_id = $2 AND project_id = $3 AND id = $4 AND media = ''canvas''',
                    '{table}'
                )
                USING target_media, asset_row.workspace_id, asset_row.project_id, asset_row.id;
            END LOOP;
        END $$"""
    )


def upgrade() -> None:
    _require_postgres()
    for table, job_column in _ASSET_TABLES:
        _classify_table(table, job_column)


def downgrade() -> None:
    """Intentionally do nothing: the original media cannot be inferred safely.

    Reversing ``image``/``video`` to ``canvas`` would destroy the authoritative
    post-migration classification and could collide with assets created after
    this repair.  The documented downgrade is therefore a safe no-op.
    """

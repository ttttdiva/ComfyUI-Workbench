"""Repair durable prompt-job purpose persistence and its value guard.

The prompt domain treats ``purpose`` as part of the immutable request
contract.  Older databases can reach this revision with a job table created
before the ORM mapped that field (or with the legacy 0004 default applied to
video/H3 rows), so the repair is deliberately additive and idempotent.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0016_prompt_generation_purpose"
down_revision: str | None = "0015_asset_scope_key"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_PURPOSE_VALUES = tuple(
    sorted(("image_prompt", "video_prompt", "improve_prompt", "h3_base", "h3_reference"))
)
_PURPOSES = ", ".join(f"'{value}'" for value in _PURPOSE_VALUES)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt-generation purpose migration requires PostgreSQL 16")

    # 0003 is metadata-driven and fresh databases may already have this
    # column from the current ORM.  IF NOT EXISTS also repairs databases that
    # were stamped/applied before the purpose field was mapped.
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs "
        "ADD COLUMN IF NOT EXISTS purpose VARCHAR(32) DEFAULT 'image_prompt'"
    )

    # The 0004 default was necessarily generic.  Rebuild the discriminator
    # from the immutable, sanitized request snapshot so video/H3 jobs retain
    # their lineage after restart.  Media is the safe fallback when an old
    # snapshot predates the explicit purpose field.
    op.execute(
        """
        UPDATE llm_prompt_generation_jobs
        SET purpose = CASE
            WHEN media = 'image' THEN 'image_prompt'
            WHEN media = 'improve' THEN 'improve_prompt'
            WHEN media = 'video'
                 AND request_json->>'purpose' IN ('h3_base','h3_reference','video_prompt')
                THEN request_json->>'purpose'
            WHEN media = 'video' THEN 'video_prompt'
            WHEN request_json->>'purpose' IN (
                'image_prompt','video_prompt','improve_prompt','h3_base','h3_reference'
            )
                THEN request_json->>'purpose'
            ELSE 'image_prompt'
        END
        WHERE purpose IS NULL
           OR purpose NOT IN (
                'image_prompt','video_prompt','improve_prompt','h3_base','h3_reference'
              )
           OR (media = 'image' AND purpose <> 'image_prompt')
           OR (media = 'improve' AND purpose <> 'improve_prompt')
           OR (
                media = 'video'
                AND purpose NOT IN ('video_prompt','h3_base','h3_reference')
              )
        """
    )
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs "
        "ALTER COLUMN purpose SET DEFAULT 'image_prompt', "
        "ALTER COLUMN purpose SET NOT NULL"
    )

    # This repair touches only the discriminator on an already tenant-scoped
    # row; the existing ``(workspace_id, project_id, id)`` and principal
    # idempotency keys remain authoritative and no cross-scope lookup is done.

    # Keep the discriminator closed over the server-owned prompt contract.
    # Fresh metadata-created tables already carry this name, while the catalog
    # guard makes the repair safe for both schema histories.  A same-name
    # stale check from an early development schema is replaced rather than
    # silently trusted.
    expected_values_sql = ", ".join(f"'{value}'" for value in _PURPOSE_VALUES)
    op.execute(
        f"""DO $$
        DECLARE existing_oid OID;
            definition TEXT;
            actual_values TEXT[];
            expected_values CONSTANT TEXT[] := ARRAY[{expected_values_sql}];
        BEGIN
            SELECT c.oid INTO existing_oid
            FROM pg_constraint AS c
            WHERE c.conname = 'ck_llm_job_purpose'
              AND c.conrelid = format(
                  '%I.%I', current_schema(), 'llm_prompt_generation_jobs'
              )::regclass;
            IF existing_oid IS NULL THEN
                ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_purpose
                    CHECK (purpose IN ({_PURPOSES}));
            ELSE
                definition := pg_get_constraintdef(existing_oid, true);
                SELECT COALESCE(
                    array_agg(DISTINCT captures[1] ORDER BY captures[1]),
                    ARRAY[]::TEXT[]
                )
                INTO actual_values
                FROM regexp_matches(definition, '''([^'']+)''', 'g') AS captures;
                -- PostgreSQL 16 renders an IN list as ``= ANY (ARRAY[..])``;
                -- compare the semantic literal set instead of that spelling.
                IF position('purpose' IN lower(definition)) = 0
                   OR actual_values <> expected_values THEN
                    ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT ck_llm_job_purpose;
                    ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_purpose
                        CHECK (purpose IN ({_PURPOSES}));
                END IF;
            END IF;
        END $$"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt-generation purpose migration requires PostgreSQL 16")

    # ``purpose`` was introduced by the earlier durability lineage revision
    # for normal upgrade paths, and fresh 0003 schemas can already contain the
    # same enum guard from the current ORM metadata.  Retaining both on
    # downgrade avoids deleting a constraint that predates this repair and
    # keeps a database at 0015 compatible with H3 lineage.

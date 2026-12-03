"""Make prompt snapshots self-describing and reset the pre-contract H3 swap lineage.

``request_json`` and ``input_json`` are durable snapshots.  Their purpose is
therefore part of the stored contract, not a value that a reader may infer
after a restart.  This migration validates the stored purpose against the
authoritative row/job and rejects any absent, null, or contradictory value.
It never rewrites an immutable snapshot.

The Character Swap source-ownership contract changed before that feature was
shipped.  Existing rows for its old preset are intentionally discarded as a
clean break.  Generic Prompt jobs/drafts, Runs, and Assets are not lineage
owned by an H3 plan and are left in place for audit.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0056_strict_prompt_snapshots_and_character_swap_reset"
down_revision: str | None = "0055_prompt_asset_family"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_PLAN_TARGETS = "_0056_character_swap_plan_targets"
_REVISION_TARGETS = "_0056_character_swap_revision_targets"
_PREVIEW_TARGETS = "_0056_character_swap_preview_targets"


def _validate_prompt_snapshots() -> None:
    """Validate immutable snapshot purpose discriminators without rewriting."""

    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM llm_prompt_generation_jobs
                WHERE purpose IS NULL OR btrim(purpose) = ''
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: prompt job row purpose is null or blank';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_generation_jobs
                WHERE request_json IS NULL
                   OR jsonb_typeof(request_json) <> 'object'
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: request_json must be a JSON object';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_generation_jobs
                WHERE request_json->>'purpose' IS NULL
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: request_json purpose is missing or null';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_generation_jobs
                WHERE request_json->>'purpose' IS DISTINCT FROM purpose
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: request_json purpose disagrees with row purpose';
            END IF;
        END $$"""
    )

    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM llm_prompt_drafts AS d
                LEFT JOIN llm_prompt_generation_jobs AS j
                  ON j.workspace_id = d.workspace_id
                 AND j.project_id = d.project_id
                 AND j.id = d.job_id
                WHERE j.id IS NULL
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: draft has no scoped prompt job';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_drafts AS d
                WHERE d.input_json IS NULL
                   OR jsonb_typeof(d.input_json) <> 'object'
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: input_json must be a JSON object';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_drafts AS d
                JOIN llm_prompt_generation_jobs AS j
                  ON j.workspace_id = d.workspace_id
                 AND j.project_id = d.project_id
                 AND j.id = d.job_id
                WHERE j.purpose IS NULL OR btrim(j.purpose) = ''
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: scoped prompt job purpose is null or blank';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_drafts AS d
                JOIN llm_prompt_generation_jobs AS j
                  ON j.workspace_id = d.workspace_id
                 AND j.project_id = d.project_id
                 AND j.id = d.job_id
                WHERE d.input_json->>'purpose' IS NULL
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: input_json purpose is missing or null';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM llm_prompt_drafts AS d
                JOIN llm_prompt_generation_jobs AS j
                  ON j.workspace_id = d.workspace_id
                 AND j.project_id = d.project_id
                 AND j.id = d.job_id
                WHERE d.input_json->>'purpose' IS DISTINCT FROM j.purpose
            ) THEN
                RAISE EXCEPTION
                    'strict prompt snapshots: input_json purpose disagrees with scoped prompt job';
            END IF;
        END $$"""
    )


def _prepare_character_swap_targets() -> None:
    """Materialize scoped H3 rows before clearing their FK lineage."""

    op.execute(
        f"""CREATE TEMP TABLE {_PLAN_TARGETS} (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            plan_id VARCHAR(64) NOT NULL,
            PRIMARY KEY (workspace_id, project_id, plan_id)
        ) ON COMMIT DROP"""
    )
    op.execute(
        f"""INSERT INTO {_PLAN_TARGETS} (workspace_id, project_id, plan_id)
        SELECT workspace_id, project_id, id
        FROM h3_plans
        WHERE jsonb_typeof(workflow_controls_json) = 'object'
          AND workflow_controls_json->>'pipeline_preset_id' = 'ppl_h3_character_swap_v1'"""
    )
    op.execute(
        f"""CREATE TEMP TABLE {_REVISION_TARGETS} (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            revision_id VARCHAR(64) NOT NULL,
            PRIMARY KEY (workspace_id, project_id, revision_id)
        ) ON COMMIT DROP"""
    )
    op.execute(
        f"""INSERT INTO {_REVISION_TARGETS} (workspace_id, project_id, revision_id)
        SELECT r.workspace_id, r.project_id, r.id
        FROM h3_revisions AS r
        JOIN {_PLAN_TARGETS} AS p
          ON p.workspace_id = r.workspace_id
         AND p.project_id = r.project_id
         AND p.plan_id = r.plan_id"""
    )
    op.execute(
        f"""CREATE TEMP TABLE {_PREVIEW_TARGETS} (
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            preview_id VARCHAR(64) NOT NULL,
            PRIMARY KEY (workspace_id, project_id, preview_id)
        ) ON COMMIT DROP"""
    )
    op.execute(
        f"""INSERT INTO {_PREVIEW_TARGETS} (workspace_id, project_id, preview_id)
        SELECT v.workspace_id, v.project_id, v.id
        FROM h3_previews AS v
        JOIN {_PLAN_TARGETS} AS p
          ON p.workspace_id = v.workspace_id
         AND p.project_id = v.project_id
         AND p.plan_id = v.plan_id"""
    )


def _purge_character_swap_lineage() -> None:
    """Delete only the old Character Swap H3 lineage in FK order."""

    # A plan's deferred current-revision FK must be cleared before its
    # revision rows can be removed.  The target tables retain exact scope and
    # IDs for every subsequent statement.
    op.execute(
        f"""UPDATE h3_plans AS p
        SET current_revision_id = NULL
        FROM {_PLAN_TARGETS} AS target
        WHERE p.workspace_id = target.workspace_id
          AND p.project_id = target.project_id
          AND p.id = target.plan_id
          AND p.current_revision_id IS NOT NULL"""
    )

    # Reuse/parent and preview pointers may legally point across plans.  Do
    # not silently rewrite a surviving plan's history; reject such an
    # unexpected cross-lineage reference instead of leaving an invalid FK.
    op.execute(
        f"""DO $$
        BEGIN
            IF EXISTS (
                SELECT 1
                FROM h3_plans AS p
                JOIN {_REVISION_TARGETS} AS r
                  ON r.workspace_id = p.workspace_id
                 AND r.project_id = p.project_id
                 AND r.revision_id = p.current_revision_id
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {_PLAN_TARGETS} AS target
                    WHERE target.workspace_id = p.workspace_id
                      AND target.project_id = p.project_id
                      AND target.plan_id = p.id
                )
            ) THEN
                RAISE EXCEPTION
                    'cannot purge Character Swap lineage: surviving plan points to target revision';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM h3_plan_jobs AS j
                JOIN {_REVISION_TARGETS} AS r
                  ON r.workspace_id = j.workspace_id
                 AND r.project_id = j.project_id
                 AND r.revision_id = j.reuse_source_revision_id
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {_PLAN_TARGETS} AS target
                    WHERE target.workspace_id = j.workspace_id
                      AND target.project_id = j.project_id
                      AND target.plan_id = j.plan_id
                )
            ) THEN
                RAISE EXCEPTION
                    'cannot purge Character Swap lineage: surviving H3 job reuses target revision';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM h3_plan_jobs AS j
                JOIN {_REVISION_TARGETS} AS r
                  ON r.workspace_id = j.workspace_id
                 AND r.project_id = j.project_id
                 AND r.revision_id = j.base_revision_id
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {_PLAN_TARGETS} AS target
                    WHERE target.workspace_id = j.workspace_id
                      AND target.project_id = j.project_id
                      AND target.plan_id = j.plan_id
                )
            ) THEN
                RAISE EXCEPTION
                    'cannot purge Character Swap lineage: surviving H3 job uses target base revision';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM h3_revisions AS r
                JOIN {_REVISION_TARGETS} AS target
                  ON target.workspace_id = r.workspace_id
                 AND target.project_id = r.project_id
                 AND (target.revision_id = r.parent_revision_id
                      OR target.revision_id = r.reuse_source_revision_id)
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {_REVISION_TARGETS} AS own
                    WHERE own.workspace_id = r.workspace_id
                      AND own.project_id = r.project_id
                      AND own.revision_id = r.id
                )
            ) THEN
                RAISE EXCEPTION
                    'cannot purge Character Swap lineage: surviving revision references target revision';
            END IF;

            IF EXISTS (
                SELECT 1
                FROM h3_revisions AS r
                JOIN {_PREVIEW_TARGETS} AS target
                  ON target.workspace_id = r.workspace_id
                 AND target.project_id = r.project_id
                 AND target.preview_id = r.preview_id
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM {_REVISION_TARGETS} AS own
                    WHERE own.workspace_id = r.workspace_id
                      AND own.project_id = r.project_id
                      AND own.revision_id = r.id
                )
            ) THEN
                RAISE EXCEPTION
                    'cannot purge Character Swap lineage: surviving revision references target preview';
            END IF;
        END $$"""
    )

    # Applications own the first downstream reference to a revision.  Jobs
    # are removed next so their deferred plan/reuse FKs cannot block the
    # revision delete.  Generic Prompt jobs referenced by these rows remain.
    op.execute(
        f"""DELETE FROM h3_applications AS a
        USING {_REVISION_TARGETS} AS target
        WHERE a.workspace_id = target.workspace_id
          AND a.project_id = target.project_id
          AND a.revision_id = target.revision_id"""
    )
    op.execute(
        f"""DELETE FROM h3_plan_jobs AS j
        USING {_PLAN_TARGETS} AS target
        WHERE j.workspace_id = target.workspace_id
          AND j.project_id = target.project_id
          AND j.plan_id = target.plan_id"""
    )

    # Clear all outbound references from target revisions.  In particular,
    # the self-FKs must be nulled before deleting a set of mutually linked
    # revisions; preview_id is cleared before the preview rows are removed.
    op.execute(
        f"""UPDATE h3_revisions AS r
        SET parent_revision_id = NULL,
            reuse_source_revision_id = NULL,
            preview_id = NULL
        FROM {_REVISION_TARGETS} AS target
        WHERE r.workspace_id = target.workspace_id
          AND r.project_id = target.project_id
          AND r.id = target.revision_id"""
    )
    op.execute(
        f"""DELETE FROM h3_validations AS v
        USING {_PREVIEW_TARGETS} AS target
        WHERE v.workspace_id = target.workspace_id
          AND v.project_id = target.project_id
          AND v.preview_id = target.preview_id"""
    )
    op.execute(
        f"""DELETE FROM h3_revisions AS r
        USING {_REVISION_TARGETS} AS target
        WHERE r.workspace_id = target.workspace_id
          AND r.project_id = target.project_id
          AND r.id = target.revision_id"""
    )
    op.execute(
        f"""DELETE FROM h3_previews AS v
        USING {_PREVIEW_TARGETS} AS target
        WHERE v.workspace_id = target.workspace_id
          AND v.project_id = target.project_id
          AND v.id = target.preview_id"""
    )
    op.execute(
        f"""DELETE FROM h3_plans AS p
        USING {_PLAN_TARGETS} AS target
        WHERE p.workspace_id = target.workspace_id
          AND p.project_id = target.project_id
          AND p.id = target.plan_id"""
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Strict prompt snapshot migration requires PostgreSQL 16")

    _validate_prompt_snapshots()
    _prepare_character_swap_targets()
    _purge_character_swap_lineage()


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Strict prompt snapshot migration requires PostgreSQL 16")

    # The upgrade intentionally destroys unshipped Character Swap lineage and
    # changes immutable snapshot meaning.  There is no truthful inverse.
    op.execute(
        """DO $$
        BEGIN
            RAISE EXCEPTION
                '0056 downgrade is unsupported: strict snapshots and purged Character Swap lineage cannot be restored';
        END $$"""
    )

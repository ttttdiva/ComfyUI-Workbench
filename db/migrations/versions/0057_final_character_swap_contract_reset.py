"""旧 Character Swap の H3 lineage を最終契約に合わせて破棄する。

0056 はすでに適用済みの環境があるため、0056 のソースを編集しても
既存の行は再処理されない。この revision は Character Swap の旧契約だけを
明示的に削除し、その他の Prompt/Core の監査データは変更しない。

対象は ``workflow_controls_json.pipeline_preset_id`` が完全一致する H3 plan
と、その plan にスコープされた applications/jobs/revisions/validations/
previews だけである。削除不能な外部参照は先に検査し、PostgreSQL の
トランザクションによるロールバックで既存データを保護する。
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0057_final_character_swap_contract_reset"
down_revision: str | None = "0056_strict_prompt_snapshots_and_character_swap_reset"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_PLAN_TARGETS = "_0057_character_swap_plan_targets"
_REVISION_TARGETS = "_0057_character_swap_revision_targets"
_PREVIEW_TARGETS = "_0057_character_swap_preview_targets"


def _prepare_character_swap_targets() -> None:
    """削除対象をスコープ付き一時表へ固定する。"""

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
    """H3 の外部キー順で旧 Character Swap lineage だけを削除する。"""

    # current_revision は target revision の削除前に解除する。
    op.execute(
        f"""UPDATE h3_plans AS p
        SET current_revision_id = NULL
        FROM {_PLAN_TARGETS} AS target
        WHERE p.workspace_id = target.workspace_id
          AND p.project_id = target.project_id
          AND p.id = target.plan_id
          AND p.current_revision_id IS NOT NULL"""
    )

    # 旧 lineage の revision を生存側が参照している場合は、黙って
    # 書き換えずに停止する。PostgreSQL の migration transaction が戻す。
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

    # revision の直下にある applications/jobs を先に除去する。target
    # の generic job、run、asset などはここでは削除しない。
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

    # target revision 間の self-FK と preview FK を解除してから rows を
    # 消す。これにより相互参照した revision 集合も安全に処理できる。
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
        raise RuntimeError("Final Character Swap contract reset requires PostgreSQL 16")

    _prepare_character_swap_targets()
    _purge_character_swap_lineage()


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Final Character Swap contract reset requires PostgreSQL 16")

    # lineage は upgrade で意図的に破棄されるため、復元を偽装しない。
    op.execute(
        """DO $$
        BEGIN
            RAISE EXCEPTION
                '0057 downgrade is unsupported: purged Character Swap lineage cannot be restored';
        END $$"""
    )

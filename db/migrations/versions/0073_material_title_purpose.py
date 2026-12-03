"""素材タイトル生成を画像用途の制約に追加する。"""

from collections.abc import Sequence

from alembic import op


revision: str = "0073_material_title_purpose"
down_revision: str | None = "0072_material_reference_assets"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_PURPOSES = (
    "image_prompt",
    "manga_plan",
    "material_title",
    "video_prompt",
    "improve_prompt",
    "h3_base",
    "h3_reference",
    "canvas_plan",
    "text",
    "image",
    "video",
    "audio",
)


def _replace_constraints(*, include_material: bool) -> None:
    purposes = _PURPOSES if include_material else tuple(value for value in _PURPOSES if value != "material_title")
    purpose_sql = ",".join(f"'{value}'" for value in purposes)
    image_sql = "'image_prompt','manga_plan','material_title'" if include_material else "'image_prompt','manga_plan'"
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media_purpose")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_media")
    op.execute("ALTER TABLE llm_prompt_generation_jobs DROP CONSTRAINT IF EXISTS ck_llm_job_purpose")
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_purpose "
        f"CHECK (purpose IN ({purpose_sql}))"
    )
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_media "
        "CHECK (media IN ('image','video','improve','canvas'))"
    )
    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs ADD CONSTRAINT ck_llm_job_media_purpose "
        f"CHECK ((media = 'image' AND purpose IN ({image_sql})) OR "
        "(media = 'improve' AND purpose = 'improve_prompt') OR "
        "(media = 'video' AND purpose IN ('video_prompt','h3_base','h3_reference')) OR "
        "(media = 'canvas' AND purpose IN ('canvas_plan','text','image','video','audio')))"
    )


def upgrade() -> None:
    _replace_constraints(include_material=True)


def downgrade() -> None:
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM llm_prompt_generation_jobs WHERE purpose = 'material_title'
            ) THEN
                RAISE EXCEPTION 'cannot downgrade material title jobs to revision 0072';
            END IF;
        END $$"""
    )
    _replace_constraints(include_material=False)

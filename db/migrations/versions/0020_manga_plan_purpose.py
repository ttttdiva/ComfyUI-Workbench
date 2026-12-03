"""Add the typed NovelAI manga planning purpose to the shared PromptStore.

The manga plan remains an image-media planning contract.  It does not change
the existing image provider or enable NovelAI V5 external generation; the
external model and payload remain an explicit, separately verified gate.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0020_manga_plan_purpose"
down_revision: str | None = "0019_canvas_workspace"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_PURPOSES = (
    "image_prompt",
    "manga_plan",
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


def _replace_constraints(*, include_manga: bool) -> None:
    purposes = _PURPOSES if include_manga else tuple(value for value in _PURPOSES if value != "manga_plan")
    purpose_sql = ",".join(f"'{value}'" for value in purposes)
    image_sql = "'image_prompt','manga_plan'" if include_manga else "'image_prompt'"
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
    _replace_constraints(include_manga=True)


def downgrade() -> None:
    op.execute(
        """DO $$
        BEGIN
            IF EXISTS (
                SELECT 1 FROM llm_prompt_generation_jobs WHERE purpose = 'manga_plan'
            ) THEN
                RAISE EXCEPTION 'cannot downgrade Manga Prompt jobs to revision 0019';
            END IF;
        END $$"""
    )
    _replace_constraints(include_manga=False)

"""Durable Prompt Assistant tables (PostgreSQL only)."""

from collections.abc import Sequence

from alembic import op

from packages.generation_studio.models import Base

revision: str = "0003_llm_prompt_assistant"
down_revision: str | None = "0002_core_image"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_LLM_TABLES = (
    "llm_system_instructions",
    "llm_few_shot_sets",
    "llm_output_formats",
    "llm_prompt_generation_jobs",
    "llm_prompt_drafts",
    "llm_prompt_revisions",
    "llm_workflow_proposals",
    "llm_provider_models",
    "llm_events",
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant schema is PostgreSQL 16 only")
    Base.metadata.create_all(bind=bind, tables=[Base.metadata.tables[name] for name in _LLM_TABLES], checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant schema is PostgreSQL 16 only")
    Base.metadata.drop_all(bind=bind, tables=[Base.metadata.tables[name] for name in reversed(_LLM_TABLES)], checkfirst=True)

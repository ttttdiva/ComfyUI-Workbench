from __future__ import annotations

import os
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from generation_studio.creative_memory import (
    AttemptInput,
    CreativeMemoryNotFound,
    FacetInput,
    FeedbackInput,
    GoalInput,
    InterventionInput,
    LessonStatus,
    PairwiseFacetInput,
    PairwiseInput,
    ParsedClaimInput,
    Preference,
    RetrievalContext,
    Verdict,
)
from generation_studio.creative_memory_postgres import PostgresCreativeMemoryStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import Principal, Project, Workspace
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


@pytest.mark.asyncio
async def test_postgres_creative_memory_migration_restart_scope_and_retrieval() -> None:
    url = os.environ.get("CREATIVE_MEMORY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("dedicated PostgreSQL URL not configured")
    pytest.importorskip("asyncpg")
    schema = "cm_ci_" + uuid4().hex
    admin = create_async_engine(url)
    async with admin.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with engine.begin() as connection:
            def migrate(sync_connection):
                context = MigrationContext.configure(sync_connection)
                with Operations.context(context):
                    revisions = list(ScriptDirectory.from_config(Config("db/migrations/alembic.ini")).walk_revisions())
                    for revision in reversed(revisions):
                        revision.module.upgrade()
            await connection.run_sync(migrate)

        factory = async_sessionmaker(engine, expire_on_commit=False)
        scope = ScopeContext(
            principal_id="prn_creativememorypg01",
            session_id="ses_creativememorypg01",
            workspace_id="wsp_creativememorypg01",
            project_id="prj_creativememorypg01",
            role=MembershipRole.EDITOR,
        )
        async with factory() as session, session.begin():
            session.add(Principal(id=scope.principal_id, display_name="Creative Memory PG"))
            session.add(Workspace(id=scope.workspace_id, name="Creative Memory PG"))
            await session.flush()
            session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Creative Memory PG"))

        store = PostgresCreativeMemoryStore(factory)
        goal_a = await store.create_goal(scope, GoalInput(
            title="Tokyo rain",
            modality="video",
            facets=(
                FacetInput(label="Identity similarity", canonical="identity_similarity"),
                FacetInput(label="Camera push-in", canonical="camera_push_in"),
            ),
        ))
        # Reusing the same active facets is a normal Goal revision and must not
        # collide with inactive historical GoalFacet rows.
        goal_a = await store.update_goal(scope, goal_a["goal_id"], GoalInput(
            title="Tokyo rain",
            modality="video",
            status="rejected",
            facets=(
                FacetInput(label="Identity similarity", canonical="identity_similarity"),
                FacetInput(label="Camera push-in", canonical="camera_push_in"),
            ),
        ))
        assert goal_a["revision"] == 2 and goal_a["status"] == "rejected"

        push = await store.create_intervention(scope, InterventionInput(
            kind="positive_prompt_fragment",
            semantic_concept="camera_push_in",
            exact_text="slow cinematic push-in",
        ))
        identity = await store.create_intervention(scope, InterventionInput(
            kind="positive_prompt_fragment",
            semantic_concept="identity_similarity",
            exact_text="consistent facial identity",
        ))
        explore = await store.create_intervention(scope, InterventionInput(
            kind="positive_prompt_fragment",
            semantic_concept="camera_push_in",
            exact_text="subtle lateral parallax during the approach",
            snapshot={"source": "prompt_candidate", "candidate_kind": "explore"},
        ))
        attempt = await store.link_attempt(scope, AttemptInput(
            goal_id=goal_a["goal_id"],
            modality="video",
            intervention_ids=(push["intervention_id"], identity["intervention_id"], explore["intervention_id"]),
            intervention_sources={
                push["intervention_id"]: "memory",
                identity["intervention_id"]: "assistant",
                explore["intervention_id"]: "exploration",
            },
            exploration_intervention_ids=(explore["intervention_id"],),
            context={"model": "h3", "workflow": "cinematic"},
        ))
        assert attempt["intervention_sources"][push["intervention_id"]] == "memory"
        async with factory() as session:
            source_rows = (await session.execute(text(
                "SELECT intervention_id, source FROM creative_memory_attempt_interventions WHERE attempt_id=:attempt_id"
            ), {"attempt_id": attempt["attempt_id"]})).all()
        assert dict(source_rows) == {
            push["intervention_id"]: "memory",
            identity["intervention_id"]: "assistant",
            explore["intervention_id"]: "exploration",
        }
        feedback = await store.record_feedback(scope, FeedbackInput(
            goal_id=goal_a["goal_id"],
            attempt_id=attempt["attempt_id"],
            raw_text="顔は違う。でも寄り方は良い。",
            claims=(
                ParsedClaimInput(
                    facet=FacetInput(label="Identity similarity", canonical="identity_similarity"),
                    verdict=Verdict.NEGATIVE,
                    intervention_ids=(identity["intervention_id"],),
                ),
                ParsedClaimInput(
                    facet=FacetInput(label="Camera push-in", canonical="camera_push_in"),
                    verdict=Verdict.POSITIVE,
                    intervention_ids=(push["intervention_id"],),
                ),
            ),
        ))
        assert feedback["status"] == "active"

        goal_b = await store.create_goal(scope, GoalInput(
            title="Robot push-in",
            modality="video",
            facets=(FacetInput(label="Camera push-in", canonical="camera_push_in"),),
        ))
        retrieved = await store.retrieve(scope, RetrievalContext(goal_id=goal_b["goal_id"], modality="video", model="h3"))
        assert [item["intervention_id"] for item in retrieved["positive"]] == [push["intervention_id"]]
        assert not any(item["facet"] == "identity_similarity" for item in retrieved["negative"])

        # Store recreation is the durability boundary; no process-local cache
        # is allowed to be necessary for retrieval.
        reopened = PostgresCreativeMemoryStore(factory)
        retrieved_after_restart = await reopened.retrieve(scope, RetrievalContext(facets=("camera_push_in",)))
        assert retrieved_after_restart["positive"][0]["intervention_id"] == push["intervention_id"]

        detail = await reopened.memory_detail(scope, push["intervention_id"])
        attribution = detail["attributions"][0]
        evidence_id = attribution["evidence_id"]
        lesson = await reopened.create_lesson(
            scope,
            statement="Slow push-in may help this facet",
            facet_canonicals=("camera_push_in",),
            supporting_evidence_ids=(evidence_id,),
        )
        await reopened.update_attribution(scope, attribution["attribution_id"], status="rejected", confidence=0.2)
        after_reject = await reopened.retrieve(scope, RetrievalContext(facets=("camera_push_in",)))
        assert after_reject["positive"] and all(item.get("intervention_id") is None for item in after_reject["positive"])
        lessons = await reopened.list_lessons(scope)
        saved_lesson = next(row for row in lessons if row["lesson_id"] == lesson["lesson_id"])
        assert saved_lesson["status"] == LessonStatus.STALE.value

        # Pairwise keeps Overall and each Goal facet independently.
        attempt_b = await reopened.link_attempt(scope, AttemptInput(goal_id=goal_b["goal_id"], modality="video"))
        pairwise = await reopened.record_pairwise(scope, PairwiseInput(
            goal_id=goal_b["goal_id"],
            attempt_a_id=attempt["attempt_id"],
            attempt_b_id=attempt_b["attempt_id"],
            overall=Preference.B,
            facets=(
                PairwiseFacetInput(facet=FacetInput(label="Camera push-in", canonical="camera_push_in"), preference=Preference.B),
                PairwiseFacetInput(facet=FacetInput(label="Background", canonical="background"), preference=Preference.A),
            ),
        ))
        assert pairwise["overall_preference"] == "b"
        assert {row["canonical"]: row["preference"] for row in pairwise["facets"]} == {"camera_push_in": "b", "background": "a"}

        with pytest.raises(CreativeMemoryNotFound):
            await reopened.link_attempt(scope, AttemptInput(goal_id=goal_b["goal_id"], run_id="run_missing00000000", modality="video"))

        other = scope.model_copy(update={"project_id": "prj_creativememorypg02"})
        assert await reopened.list_goals(other) == []

        async with engine.connect() as connection:
            tables = (await connection.execute(text(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=:schema AND table_name LIKE 'creative_memory%'"
            ), {"schema": schema})).scalars().all()
            assert "creative_memory_evidence" in tables
            assert "creative_memory_lessons" in tables
            assert "creative_memory_pairwise_facets" in tables
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()

"""Creative Memory: facet-level evidence and derived reusable lessons.

Existing generation objects remain authoritative.  This migration stores only
Creative Memory concepts, lineage and projections, with scoped foreign keys to
canonical Run / OutputVersion where applicable.
"""
from alembic import op

revision = "0048_creative_memory"
down_revision = "0047_h3_production"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Creative Memory requires the dedicated PostgreSQL database")
    op.execute("""CREATE TABLE creative_memory_facet_concepts (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        canonical VARCHAR(160) NOT NULL, label VARCHAR(160) NOT NULL, description TEXT NOT NULL DEFAULT '',
        synonyms JSONB NOT NULL DEFAULT '[]'::jsonb, related JSONB NOT NULL DEFAULT '[]'::jsonb,
        category VARCHAR(120), created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id), UNIQUE(workspace_id,project_id,canonical),
        FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id) ON DELETE CASCADE,
        CHECK(jsonb_typeof(synonyms)='array'), CHECK(jsonb_typeof(related)='array')
    )""")
    op.execute("CREATE INDEX ix_cm_facet_search ON creative_memory_facet_concepts(workspace_id,project_id,canonical)")
    op.execute("""CREATE TABLE creative_memory_goals (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL, title VARCHAR(240) NOT NULL, description TEXT NOT NULL DEFAULT '',
        modality VARCHAR(16) NOT NULL CHECK(modality IN ('image','video','mixed')),
        status VARCHAR(16) NOT NULL DEFAULT 'active' CHECK(status IN ('active','accepted','rejected','archived')),
        revision INTEGER NOT NULL DEFAULT 1 CHECK(revision>0), created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id) ON DELETE CASCADE,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT
    )""")
    op.execute("CREATE INDEX ix_cm_goals_scope_updated ON creative_memory_goals(workspace_id,project_id,updated_at DESC)")
    op.execute("""CREATE TABLE creative_memory_goal_facets (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        goal_id VARCHAR(64) NOT NULL, concept_id VARCHAR(64) NOT NULL, raw_label VARCHAR(160) NOT NULL,
        description TEXT NOT NULL DEFAULT '', position INTEGER NOT NULL DEFAULT 0, active BOOLEAN NOT NULL DEFAULT TRUE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")
    op.execute("CREATE INDEX ix_cm_goal_facets_concept ON creative_memory_goal_facets(workspace_id,project_id,concept_id,active)")
    op.execute("CREATE UNIQUE INDEX uq_cm_goal_facets_active_concept ON creative_memory_goal_facets(goal_id,concept_id) WHERE active")
    op.execute("""CREATE TABLE creative_memory_interventions (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL, kind VARCHAR(48) NOT NULL, semantic_concept VARCHAR(160) NOT NULL,
        exact_text TEXT, canonical_ref_type VARCHAR(80), canonical_ref_id VARCHAR(176), snapshot_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        deprecated BOOLEAN NOT NULL DEFAULT FALSE, do_not_use BOOLEAN NOT NULL DEFAULT FALSE,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id), FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id) ON DELETE CASCADE,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT,
        CHECK((canonical_ref_type IS NULL)=(canonical_ref_id IS NULL)), CHECK(jsonb_typeof(snapshot_json)='object')
    )""")
    op.execute("CREATE INDEX ix_cm_interventions_search ON creative_memory_interventions(workspace_id,project_id,semantic_concept,deprecated,do_not_use)")
    op.execute("CREATE INDEX ix_cm_interventions_ref ON creative_memory_interventions(workspace_id,project_id,canonical_ref_type,canonical_ref_id)")
    op.execute("""CREATE TABLE creative_memory_attempts (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL, goal_id VARCHAR(64) NOT NULL, parent_attempt_id VARCHAR(64),
        run_id VARCHAR(64), output_version_id VARCHAR(64), modality VARCHAR(16) NOT NULL CHECK(modality IN ('image','video')),
        final_prompt_snapshot TEXT NOT NULL DEFAULT '', negative_prompt_snapshot TEXT NOT NULL DEFAULT '',
        context_json JSONB NOT NULL DEFAULT '{}'::jsonb, used_memory_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
        exploration_intervention_ids JSONB NOT NULL DEFAULT '[]'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id), FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,parent_attempt_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,run_id) REFERENCES runs(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,output_version_id) REFERENCES output_versions(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT,
        CHECK(jsonb_typeof(context_json)='object'), CHECK(jsonb_typeof(used_memory_ids)='array'), CHECK(jsonb_typeof(exploration_intervention_ids)='array')
    )""")
    op.execute("CREATE INDEX ix_cm_attempt_goal ON creative_memory_attempts(workspace_id,project_id,goal_id,created_at DESC)")
    op.execute("CREATE INDEX ix_cm_attempt_run ON creative_memory_attempts(workspace_id,project_id,run_id,output_version_id)")
    op.execute("""CREATE TABLE creative_memory_attempt_interventions (
        attempt_id VARCHAR(64) NOT NULL, intervention_id VARCHAR(64) NOT NULL, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        source VARCHAR(24) NOT NULL DEFAULT 'user' CHECK(source IN ('user','memory','assistant','preset','prompt_library','exploration')),
        position INTEGER NOT NULL DEFAULT 0, PRIMARY KEY(attempt_id,intervention_id,source),
        FOREIGN KEY(workspace_id,project_id,attempt_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,intervention_id) REFERENCES creative_memory_interventions(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")
    op.execute("""CREATE TABLE creative_memory_feedback_events (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL, goal_id VARCHAR(64) NOT NULL, attempt_id VARCHAR(64), raw_text TEXT NOT NULL,
        evaluator_type VARCHAR(24) NOT NULL, parser_provider VARCHAR(80), parser_model VARCHAR(160), parser_revision VARCHAR(160), parser_confidence DOUBLE PRECISION,
        evidence_quality VARCHAR(40) NOT NULL, supersedes_id VARCHAR(64), status VARCHAR(20) NOT NULL DEFAULT 'active' CHECK(status IN ('active','superseded','deleted')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), superseded_at TIMESTAMPTZ,
        UNIQUE(workspace_id,project_id,id), FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,attempt_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,supersedes_id) REFERENCES creative_memory_feedback_events(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT,
        CHECK(parser_confidence IS NULL OR (parser_confidence>=0 AND parser_confidence<=1))
    )""")
    op.execute("CREATE INDEX ix_cm_feedback_goal ON creative_memory_feedback_events(workspace_id,project_id,goal_id,created_at DESC)")
    op.execute("""CREATE TABLE creative_memory_feedback_claims (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        feedback_id VARCHAR(64) NOT NULL, concept_id VARCHAR(64) NOT NULL, verdict VARCHAR(16) NOT NULL,
        text TEXT NOT NULL DEFAULT '', desired_change TEXT, confidence DOUBLE PRECISION NOT NULL,
        scope_json JSONB NOT NULL DEFAULT '{\"kind\":\"whole_output\"}'::jsonb, status VARCHAR(20) NOT NULL DEFAULT 'active' CHECK(status IN ('active','superseded','deleted')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,feedback_id) REFERENCES creative_memory_feedback_events(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT,
        CHECK(confidence>=0 AND confidence<=1), CHECK(jsonb_typeof(scope_json)='object')
    )""")
    op.execute("""CREATE TABLE creative_memory_claim_interventions (
        claim_id VARCHAR(64) NOT NULL, intervention_id VARCHAR(64) NOT NULL, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        PRIMARY KEY(claim_id,intervention_id), FOREIGN KEY(workspace_id,project_id,claim_id) REFERENCES creative_memory_feedback_claims(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,intervention_id) REFERENCES creative_memory_interventions(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")
    op.execute("""CREATE TABLE creative_memory_facet_evaluations (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        goal_id VARCHAR(64) NOT NULL, attempt_id VARCHAR(64), feedback_id VARCHAR(64), claim_id VARCHAR(64), pairwise_id VARCHAR(64), concept_id VARCHAR(64) NOT NULL,
        evaluator_type VARCHAR(24) NOT NULL, verdict VARCHAR(16) NOT NULL, score DOUBLE PRECISION, preference VARCHAR(8), text TEXT NOT NULL DEFAULT '',
        confidence DOUBLE PRECISION NOT NULL, scope_json JSONB NOT NULL, status VARCHAR(20) NOT NULL DEFAULT 'active' CHECK(status IN ('active','superseded','deprecated')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,attempt_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,feedback_id) REFERENCES creative_memory_feedback_events(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,claim_id) REFERENCES creative_memory_feedback_claims(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT,
        CHECK(confidence>=0 AND confidence<=1), CHECK(score IS NULL OR (score>=0 AND score<=1)), CHECK(preference IS NULL OR preference IN ('a','b','tie'))
    )""")
    op.execute("CREATE INDEX ix_cm_eval_facet ON creative_memory_facet_evaluations(workspace_id,project_id,concept_id,evaluator_type,status,created_at DESC)")
    op.execute("CREATE INDEX ix_cm_eval_pairwise ON creative_memory_facet_evaluations(workspace_id,project_id,pairwise_id) WHERE pairwise_id IS NOT NULL")
    op.execute("""CREATE TABLE creative_memory_evidence (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        goal_id VARCHAR(64) NOT NULL, attempt_id VARCHAR(64), feedback_id VARCHAR(64), claim_id VARCHAR(64), pairwise_id VARCHAR(64), evaluation_id VARCHAR(64) NOT NULL,
        concept_id VARCHAR(64) NOT NULL, verdict VARCHAR(16) NOT NULL, evaluator_type VARCHAR(24) NOT NULL,
        quality VARCHAR(40) NOT NULL, confidence DOUBLE PRECISION NOT NULL, status VARCHAR(20) NOT NULL DEFAULT 'active' CHECK(status IN ('active','superseded','deprecated')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,attempt_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,feedback_id) REFERENCES creative_memory_feedback_events(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,claim_id) REFERENCES creative_memory_feedback_claims(workspace_id,project_id,id) ON DELETE SET NULL,
        FOREIGN KEY(workspace_id,project_id,evaluation_id) REFERENCES creative_memory_facet_evaluations(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT,
        CHECK(confidence>=0 AND confidence<=1)
    )""")
    op.execute("CREATE INDEX ix_cm_evidence_retrieval ON creative_memory_evidence(workspace_id,project_id,concept_id,status,verdict,created_at DESC)")
    op.execute("CREATE INDEX ix_cm_evidence_pairwise ON creative_memory_evidence(workspace_id,project_id,pairwise_id) WHERE pairwise_id IS NOT NULL")
    op.execute("""CREATE TABLE creative_memory_attributions (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        evidence_id VARCHAR(64) NOT NULL, intervention_id VARCHAR(64) NOT NULL, concept_id VARCHAR(64) NOT NULL,
        direction VARCHAR(16) NOT NULL, confidence DOUBLE PRECISION NOT NULL, status VARCHAR(20) NOT NULL DEFAULT 'hypothesis' CHECK(status IN ('hypothesis','confirmed','rejected','deprecated')),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,evidence_id) REFERENCES creative_memory_evidence(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,intervention_id) REFERENCES creative_memory_interventions(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT,
        CHECK(confidence>=0 AND confidence<=1)
    )""")
    op.execute("CREATE INDEX ix_cm_attr_intervention ON creative_memory_attributions(workspace_id,project_id,intervention_id,concept_id,status)")
    op.execute("""CREATE TABLE creative_memory_lessons (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        principal_id VARCHAR(64) NOT NULL, statement TEXT NOT NULL, scope_kind VARCHAR(24) NOT NULL DEFAULT 'general', scope_ref_id VARCHAR(176),
        applicable_context JSONB NOT NULL DEFAULT '{}'::jsonb, provenance_json JSONB NOT NULL DEFAULT '{}'::jsonb, confidence DOUBLE PRECISION NOT NULL DEFAULT 0,
        status VARCHAR(20) NOT NULL DEFAULT 'active' CHECK(status IN ('active','stale','deprecated')), pinned BOOLEAN NOT NULL DEFAULT FALSE,
        do_not_use BOOLEAN NOT NULL DEFAULT FALSE, revision INTEGER NOT NULL DEFAULT 1 CHECK(revision>0),
        created_by VARCHAR(24) NOT NULL DEFAULT 'human', updated_by VARCHAR(24) NOT NULL DEFAULT 'human',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(), last_recomputed_at TIMESTAMPTZ,
        UNIQUE(workspace_id,project_id,id), FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id) ON DELETE CASCADE,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT,
        CHECK(confidence>=0 AND confidence<=1), CHECK(jsonb_typeof(applicable_context)='object'), CHECK(jsonb_typeof(provenance_json)='object'), CHECK((scope_kind='general' AND scope_ref_id IS NULL) OR (scope_kind<>'general' AND scope_ref_id IS NOT NULL))
    )""")
    op.execute("CREATE INDEX ix_cm_lesson_retrieval ON creative_memory_lessons(workspace_id,project_id,status,do_not_use,pinned,updated_at DESC)")
    op.execute("""CREATE TABLE creative_memory_lesson_facets (
        lesson_id VARCHAR(64) NOT NULL, concept_id VARCHAR(64) NOT NULL, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        PRIMARY KEY(lesson_id,concept_id), FOREIGN KEY(workspace_id,project_id,lesson_id) REFERENCES creative_memory_lessons(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")
    op.execute("""CREATE TABLE creative_memory_lesson_evidence (
        lesson_id VARCHAR(64) NOT NULL, evidence_id VARCHAR(64) NOT NULL, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        relation VARCHAR(16) NOT NULL CHECK(relation IN ('supporting','contradictory')), PRIMARY KEY(lesson_id,evidence_id,relation),
        FOREIGN KEY(workspace_id,project_id,lesson_id) REFERENCES creative_memory_lessons(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,evidence_id) REFERENCES creative_memory_evidence(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")
    op.execute("""CREATE TABLE creative_memory_pairwise (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL, principal_id VARCHAR(64) NOT NULL,
        goal_id VARCHAR(64) NOT NULL, attempt_a_id VARCHAR(64) NOT NULL, attempt_b_id VARCHAR(64) NOT NULL,
        output_a_version_id VARCHAR(64), output_b_version_id VARCHAR(64), overall_preference VARCHAR(8), free_text TEXT NOT NULL DEFAULT '',
        quality VARCHAR(40) NOT NULL, controlled_conditions JSONB NOT NULL DEFAULT '{}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id), FOREIGN KEY(workspace_id,project_id,goal_id) REFERENCES creative_memory_goals(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,attempt_a_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,attempt_b_id) REFERENCES creative_memory_attempts(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,output_a_version_id) REFERENCES output_versions(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(workspace_id,project_id,output_b_version_id) REFERENCES output_versions(workspace_id,project_id,id) ON DELETE RESTRICT,
        FOREIGN KEY(principal_id) REFERENCES principals(id) ON DELETE RESTRICT,
        CHECK(overall_preference IS NULL OR overall_preference IN ('a','b','tie')), CHECK(jsonb_typeof(controlled_conditions)='object')
    )""")
    op.execute("""CREATE TABLE creative_memory_pairwise_facets (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL, pairwise_id VARCHAR(64) NOT NULL,
        concept_id VARCHAR(64) NOT NULL, preference VARCHAR(8) NOT NULL CHECK(preference IN ('a','b','tie')), note TEXT NOT NULL DEFAULT '',
        UNIQUE(pairwise_id,concept_id), FOREIGN KEY(workspace_id,project_id,pairwise_id) REFERENCES creative_memory_pairwise(workspace_id,project_id,id) ON DELETE CASCADE,
        FOREIGN KEY(workspace_id,project_id,concept_id) REFERENCES creative_memory_facet_concepts(workspace_id,project_id,id) ON DELETE RESTRICT
    )""")


def downgrade():
    for table in (
        'creative_memory_pairwise_facets','creative_memory_pairwise','creative_memory_lesson_evidence','creative_memory_lesson_facets',
        'creative_memory_lessons','creative_memory_attributions','creative_memory_evidence','creative_memory_facet_evaluations',
        'creative_memory_claim_interventions','creative_memory_feedback_claims','creative_memory_feedback_events',
        'creative_memory_attempt_interventions','creative_memory_attempts','creative_memory_interventions','creative_memory_goal_facets',
        'creative_memory_goals','creative_memory_facet_concepts'):
        op.drop_table(table)

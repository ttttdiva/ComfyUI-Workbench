from generation_studio.variation_program import (
    PromptComponentRevisionInput,
    compute_prompt_component_revision_checksum,
    _sha,
)


def test_natural_text_checksum_preserves_empty_legacy_payload():
    legacy = PromptComponentRevisionInput(label="sample", template_source="tag", default_category="subject")
    empty = legacy.model_copy(update={"natural_text": ""})
    text = legacy.model_copy(update={"natural_text": "A person stands."})
    old_payload = legacy.model_dump(mode="json", exclude={"natural_text", "reference_assets", "provenance"})
    assert compute_prompt_component_revision_checksum(legacy) == _sha(old_payload)
    assert compute_prompt_component_revision_checksum(legacy) == compute_prompt_component_revision_checksum(empty)
    assert compute_prompt_component_revision_checksum(text) != compute_prompt_component_revision_checksum(legacy)


def test_natural_text_round_trips_create_payload():
    from apps.api.variation_program_routes import PromptComponentCreateRequest, _component_payload

    request = PromptComponentCreateRequest(
        label="sample", template_source="tag", default_category="subject",
        natural_text="A person stands.", component_kind="fragment",
        namespace_path="snippets/sample", idempotency_key="request01",
    )
    payload = _component_payload(request)
    assert payload["natural_text"] == "A person stands."
    assert payload["revision"]["natural_text"] == "A person stands."


def test_postgres_revision_checksum_and_sql_projection_preserve_natural_text(monkeypatch):
    from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, select
    from generation_studio.models import VariationPromptComponentRevisionRecord
    from generation_studio import variation_program_postgres as persistence

    args = dict(revision_id="vpcr_natural01", parent_id="vpc_natural01", workspace_id="wsp_test", project_id="prj_test", principal_id="prn_test", revision=1)
    base = {"label": "sample", "template_source": "tag", "default_category": "subject"}
    empty = persistence._revision_input(base, **args)
    blank = persistence._revision_input({**base, "natural_text": ""}, **args)
    natural = persistence._revision_input({**base, "natural_text": "A person stands."}, **args)
    assert empty["checksum"] == blank["checksum"]
    assert natural["checksum"] != empty["checksum"]

    # The real ORM mapping is filtered through the PostgreSQL store's insert path.
    row = persistence.PostgresPromptProgramStore._row(VariationPromptComponentRevisionRecord, natural)
    assert row.natural_text == "A person stands."
    table = Table("revision", MetaData(), Column("id", String, primary_key=True),
                  Column("natural_text", Text, nullable=True), Column("checksum", String))
    engine = create_engine("sqlite://")
    table.create(engine)
    with engine.begin() as connection:
        connection.execute(table.insert().values(id=row.id, natural_text=row.natural_text, checksum=row.checksum))
        stored = dict(connection.execute(select(table)).mappings().one())
    projection = persistence._stable_component_payload({"latest_revision_id": row.id}, [stored])
    assert projection["latest_revision"]["natural_text"] == "A person stands."
    assert projection["latest_revision"]["checksum"] == natural["checksum"]

    # The optional-domain fallback must preserve the same empty/nonempty distinction.
    monkeypatch.setattr(persistence, "_domain_class", lambda *names: None)
    fallback_empty = persistence._revision_input(base, **args)
    fallback_blank = persistence._revision_input({**base, "natural_text": ""}, **args)
    fallback_natural = persistence._revision_input({**base, "natural_text": "A person stands."}, **args)
    assert fallback_empty["checksum"] == fallback_blank["checksum"]
    assert fallback_natural["checksum"] != fallback_empty["checksum"]


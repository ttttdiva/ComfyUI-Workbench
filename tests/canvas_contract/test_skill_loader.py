from __future__ import annotations

import pytest

from generation_studio.skills import (
    InMemorySkillStore,
    SkillCompatibilityError,
    SkillLoader,
    PostgresSkillStore,
    SkillParseError,
    SkillResourceNotFound,
    discover_skill_roots,
    parse_skill_markdown,
)


def _write_skill(root, *, body: str = "# Instructions\n", tools: str = ""):
    root.mkdir(parents=True, exist_ok=True)
    (root / "SKILL.md").write_text(
        "---\n"
        "name: sample-skill\n"
        "description: A sample production skill.\n"
        f"allowed-tools: {tools}\n"
        "metadata:\n"
        "  source: fixture\n"
        "---\n"
        + body,
        encoding="utf-8",
    )
    (root / "references").mkdir(exist_ok=True)
    (root / "references" / "guide.md").write_text("reference", encoding="utf-8")
    (root / "assets").mkdir(exist_ok=True)
    (root / "assets" / "preview.txt").write_text("asset", encoding="utf-8")


def test_progressive_disclosure_and_resource_uri(tmp_path):
    root = tmp_path / "skills" / "sample"
    _write_skill(root, tools="canvas_action generate_video")
    loader = SkillLoader()
    definition, version = loader.import_skill(root)

    level1 = loader.list_skills()
    assert len(level1) == 1
    assert level1[0].name == "sample-skill"
    assert not hasattr(level1[0], "body_text")

    level2 = loader.get_skill("sample-skill")
    assert level2.body_text.splitlines() == ["# Instructions"]
    assert all(item.uri.startswith(f"skill://{version.skill_version_id}/") for item in level2.resource_manifest)

    resource = loader.get_resource(version.skill_version_id, "references/guide.md")
    assert resource.resource.path == "references/guide.md"
    assert resource.content == b"reference"
    assert resource.text == "reference"
    assert str(root) not in resource.uri
    with pytest.raises(SkillResourceNotFound):
        loader.get_resource(version.skill_version_id, "references/../SKILL.md")


def test_recursive_discovery(tmp_path):
    first = tmp_path / "one"
    second = tmp_path / "nested" / "two"
    _write_skill(first)
    _write_skill(second)
    assert discover_skill_roots(tmp_path) == tuple(sorted((first, second), key=lambda path: path.as_posix()))


@pytest.mark.parametrize(
    "document",
    [
        "# no frontmatter\n",
        "---\ndescription: missing name\n---\nbody\n",
        "---\nname: missing-description\n---\nbody\n",
        "---\nname: bad name\ndescription: x\n---\nbody\n",
    ],
)
def test_frontmatter_required(document):
    with pytest.raises((SkillParseError, ValueError)):
        parse_skill_markdown(document)


def test_unknown_tool_is_blocked_and_not_disclosed(tmp_path):
    root = tmp_path / "blocked"
    _write_skill(root, tools="canvas_action shell_exec")
    loader = SkillLoader()
    _, version = loader.import_skill(root)
    assert version.compatible is False
    assert version.blocked_reason and "shell_exec" in version.blocked_reason
    assert loader.list_skills() == ()
    with pytest.raises(SkillCompatibilityError):
        loader.get_skill("sample-skill")


def test_duplicate_content_hash_is_rejected(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    _write_skill(first)
    _write_skill(second)
    loader = SkillLoader()
    loader.import_skill(first)
    with pytest.raises(SkillParseError, match="duplicate"):
        loader.import_skill(second)


def test_scripts_are_inventory_only(tmp_path):
    root = tmp_path / "script"
    _write_skill(root)
    (root / "scripts").mkdir()
    script = root / "scripts" / "do_not_execute.py"
    script.write_text("raise RuntimeError('must not execute')", encoding="utf-8")
    loader = SkillLoader()
    _, version = loader.import_skill(root)
    resource = loader.get_resource(version.skill_version_id, "scripts/do_not_execute.py")
    assert "must not execute" in resource.text


def test_skill_resource_payload_does_not_define_tuple_unpacking_compatibility():
    from generation_studio.skills import SkillResourcePayload

    assert "__iter__" not in SkillResourcePayload.__dict__


def test_postgres_store_requires_explicit_session_factory():
    with pytest.raises(TypeError, match="session_factory"):
        PostgresSkillStore()
    with pytest.raises(TypeError, match="session_factory"):
        PostgresSkillStore(None)


def test_inmemory_store_is_explicit_fixture_store(tmp_path):
    root = tmp_path / "fallback"
    _write_skill(root)
    store = InMemorySkillStore()
    store.import_directory(root)
    metadata = store.list_skills()
    assert metadata[0].name == "sample-skill"

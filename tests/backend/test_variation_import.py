from __future__ import annotations

from pathlib import Path

import pytest

from generation_studio.variation_import import (
    VariationImportSyntaxError,
    VariationLibraryImporter,
    normalize_namespace_path,
)

FIXTURE = Path(__file__).parents[1] / "fixtures" / "variation_v2_generic"


def test_legacy_clean_room_bundle_is_safe_and_namespaced() -> None:
    importer = VariationLibraryImporter(FIXTURE, format="legacy-toml")
    plan = importer.plan()

    assert plan.syntax_errors == ()
    assert plan.source_kind == "legacy-toml"
    assert {item.role_id for item in plan.components if item.role_id} >= {
        "character",
        "outfit",
        "pose",
    }
    archivist_outfit = next(item for item in plan.components if item.namespace_path == "outfit/archivist_coat")
    assert "character:archivist" in archivist_outfit.compatibility["requires_any"]
    uniform = next(item for item in plan.components if item.namespace_path == "outfit/generic_uniform")
    assert uniform.metadata["wearables"]["blouse"]["states"]["open"]["suppress_atom_keys"] == ("white_blouse",)
    report = importer.dry_run(plan).to_dict()
    assert report["applied"] is False
    # Reports contain only counts/opaque digests, never source body or labels.
    encoded = str(report)
    assert "dark blue hair" not in encoded
    assert str(FIXTURE) not in encoded


def test_generic_fragment_hierarchy_and_duplicate_leaf(tmp_path: Path) -> None:
    fragments = tmp_path / "fragments" / "palette.yaml"
    fragments.parent.mkdir(parents=True)
    fragments.write_text("colors:\n  cool: [blue, cyan]\n  warm: [red, orange]\n", encoding="utf-8")
    plan = VariationLibraryImporter(tmp_path, format="generic").plan()
    assert {item.namespace_path for item in plan.components} == {
        "fragments/palette/colors/cool",
        "fragments/palette/colors/warm",
    }
    assert next(item for item in plan.components if item.namespace_path.endswith("cool")).template_source == "{blue|cyan}"


def test_yaml_custom_tags_are_rejected_in_strict_mode(tmp_path: Path) -> None:
    source = tmp_path / "fragments" / "unsafe.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("value: !!python/object/apply:os.system ['echo bad']\n", encoding="utf-8")
    with pytest.raises(VariationImportSyntaxError):
        VariationLibraryImporter(tmp_path, format="generic", strict=True).plan()


def test_character_file_is_data_only_operation() -> None:
    gamma = FIXTURE / "components" / "characters" / "original" / "character_gamma.toml"
    plan = VariationLibraryImporter(gamma, format="generic").plan()
    assert len(plan.components) == 1
    assert plan.components[0].role_id == "character"
    assert plan.programs == ()
    assert plan.schemas == ()


def test_namespace_validation_rejects_filesystem_paths() -> None:
    assert normalize_namespace_path("Characters/Original/Alpha") == "characters/original/alpha"
    for value in ("../alpha", "/absolute", "a\\b", "a//b", "a/./b"):
        with pytest.raises(ValueError):
            normalize_namespace_path(value)


def test_situation_and_composition_are_canonical_import_roles(tmp_path: Path) -> None:
    from generation_studio.variation_import import (
        _ROLE_DIRS,
        _ROLE_NAMES,
        _SCHEMA_ROLE_ORDER,
        ROLE_COMPOSITION,
        ROLE_SITUATION,
        VariationLibraryImporter,
    )

    assert ROLE_SITUATION in _ROLE_NAMES
    assert ROLE_COMPOSITION in _ROLE_NAMES
    assert _ROLE_DIRS["situations"] == ROLE_SITUATION
    assert _ROLE_DIRS["compositions"] == ROLE_COMPOSITION
    assert _SCHEMA_ROLE_ORDER.index(ROLE_SITUATION) < _SCHEMA_ROLE_ORDER.index(ROLE_COMPOSITION)
    situation = tmp_path / "components" / "situations" / "quiet.toml"
    composition = tmp_path / "components" / "compositions" / "center.toml"
    situation.parent.mkdir(parents=True)
    composition.parent.mkdir(parents=True)
    situation.write_text('role_id = "situations"\ntemplate_source = "quiet everyday moment"\nlabel = "Quiet"\n', encoding="utf-8")
    composition.write_text('role_id = "compositions"\ntemplate_source = "centered composition"\nlabel = "Center"\n', encoding="utf-8")
    plan = VariationLibraryImporter(tmp_path, format="generic").plan()
    roles = {item.role_id for item in plan.components}
    assert ROLE_SITUATION in roles
    assert ROLE_COMPOSITION in roles


def test_schema_category_order_uses_canonical_component_roles(tmp_path: Path) -> None:
    character = tmp_path / "scene" / "components" / "characters" / "alpha.toml"
    expression = tmp_path / "scene" / "components" / "expressions" / "smile.toml"
    tags = tmp_path / "scene" / "tags" / "catalog.toml"
    character.parent.mkdir(parents=True)
    expression.parent.mkdir(parents=True)
    tags.parent.mkdir(parents=True)
    character.write_text('collection_key = "character"\ntemplate_source = "1girl"\n', encoding="utf-8")
    expression.write_text('collection_key = "expression"\ntemplate_source = "smile"\n', encoding="utf-8")
    tags.write_text('category_order = ["character_name", "facial_expression", "positive"]\n', encoding="utf-8")

    plan = VariationLibraryImporter(tmp_path, format="legacy-toml").plan()
    order = tuple(plan.schemas[0].payload_data["category_order"])
    assert "character" in order
    assert "expression" in order
    assert order.index("character_name") < order.index("character")
    assert order.index("facial_expression") < order.index("expression")


@pytest.mark.asyncio
async def test_apply_uses_injected_store_and_does_not_fallback() -> None:
    class FakeStore:
        def __init__(self) -> None:
            self.payloads: list[dict[str, object]] = []

        async def create_component(self, scope: object, payload: dict[str, object], *, idempotency_key: str) -> dict[str, object]:
            self.payloads.append(payload)
            return {"component_id": f"component-{len(self.payloads)}", "created": True}

    gamma = FIXTURE / "components" / "characters" / "original" / "character_gamma.toml"
    store = FakeStore()
    report = await VariationLibraryImporter(gamma, format="generic", store=store).apply_plan()
    assert report.applied is True
    assert report.component_created == 1
    assert len(store.payloads) == 1

import pytest
from fastapi import HTTPException

from apps.api.main import build_core_image_execution_binding
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_FILENAME,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_FILENAME,
    FLUX3_KLEIN_SD_SELECTION_ID,
)
from generation_studio.flux3_klein_workflows import (
    BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID,
    builtin_flux3_klein_workflow_definition,
)
from generation_studio.image_workflows import build_anima_image_graph, build_sdxl_image_graph
from generation_studio.workflow import WorkflowRegistry


def _selection(*, variant: str) -> dict[str, object]:
    distilled = variant == "distilled"
    return {
        "image_model_selection_id": FLUX3_KLEIN_SD_SELECTION_ID if distilled else FLUX3_KLEIN_BASE_SELECTION_ID,
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": FLUX3_KLEIN_SD_MODEL_ID if distilled else FLUX3_KLEIN_BASE_MODEL_ID,
        "provider_model_id": FLUX3_KLEIN_SD_FILENAME if distilled else FLUX3_KLEIN_BASE_FILENAME,
        "executor_kind": "comfy",
        "workflow_binding": {"workflow": "builtin_flux3_klein"},
        "settings": {},
    }


def _workflow_payload(*, variant: str, mode: str = "t2i") -> dict[str, object]:
    registry = WorkflowRegistry()
    record = registry.register(
        builtin_flux3_klein_workflow_definition(variant=variant, mode=mode),
        definition_id=BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID,
    )
    return {
        "definition_id": record.definition_id,
        "workflow_version_id": record.version_id,
        "definition_hash": record.definition_hash,
        "compiled_graph_hash": record.compiled_graph_hash,
        "compiler_version": record.compiler_version,
        "compiled_graph": record.compiled_graph,
        "name": record.definition.name,
    }


@pytest.mark.parametrize("variant", ("distilled", "base"))
def test_exact_klein_catalog_pin_binds_each_compiled_variant(variant: str) -> None:
    binding = build_core_image_execution_binding(_selection(variant=variant), _workflow_payload(variant=variant))
    assert binding.workflow_definition_id == BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID
    assert binding.image_selection.image_model_selection_id == _selection(variant=variant)["image_model_selection_id"]


@pytest.mark.parametrize("foreign_graph", (build_sdxl_image_graph(), build_anima_image_graph()))
def test_klein_pin_rejects_a_foreign_compiled_graph(foreign_graph: dict[str, object]) -> None:
    workflow = _workflow_payload(variant="base")
    workflow["compiled_graph"] = foreign_graph
    with pytest.raises(HTTPException, match="workflow family"):
        build_core_image_execution_binding(_selection(variant="base"), workflow)


@pytest.mark.parametrize(
    ("selection_variant", "workflow_variant"),
    (("base", "distilled"), ("distilled", "base")),
)
def test_klein_pin_rejects_cross_variant_compiled_graph(selection_variant: str, workflow_variant: str) -> None:
    with pytest.raises(HTTPException, match="graph"):
        build_core_image_execution_binding(
            _selection(variant=selection_variant),
            _workflow_payload(variant=workflow_variant),
        )


def test_klein_pin_accepts_mode_omitted_edit_graph_for_exact_variant() -> None:
    binding = build_core_image_execution_binding(
        _selection(variant="base"),
        _workflow_payload(variant="base", mode="image_edit"),
    )
    assert binding.image_selection.model_id == FLUX3_KLEIN_BASE_MODEL_ID


def test_klein_pin_rejects_declared_mode_that_conflicts_with_graph() -> None:
    selection = _selection(variant="base")
    selection["workflow_binding"] = {"workflow": "builtin_flux3_klein", "mode": "t2i"}
    with pytest.raises(HTTPException, match="mode"):
        build_core_image_execution_binding(selection, _workflow_payload(variant="base", mode="image_edit"))

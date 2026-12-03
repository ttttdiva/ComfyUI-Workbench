"""Prepared repository integration gates. Run AFTER applying all integration edits.

These import the actual V2 and worker contracts, not a replacement/stub.
"""
import pytest
from generation_studio.variation_program import (
    GenericComponentMetadata, PromptComponent, PromptComponentRevision,
    PromptComponentRevisionInput,
)
from generation_studio.variation_style import StyleBinding
from apps.api.variation_program_routes import PromptComponentRevisionWire


def test_old_generic_metadata_has_no_new_serialized_field():
    assert GenericComponentMetadata().model_dump(mode="json") == {
        "kind":"generic","mode":"literal","allow_duplicate":False,"identity_version_id":None,
    }


def test_resource_only_style_is_real_v2_component():
    binding=StyleBinding(image_model_selection_id="ims_testmodel123")
    payload=PromptComponentRevisionInput(label="Model recipe",metadata={"kind":"generic","style_binding":binding})
    component=PromptComponent(component_id="vpc_stylecomponent123",role_id="style",namespace_path="styles/test/model")
    revision=PromptComponentRevision.from_input(component=component,revision_id="vpcr_stylerevision123",revision=1,input=payload)
    assert revision.metadata.style_binding.executable
    assert len(revision.checksum)==64
    assert revision.role_id=="style"


def test_style_binding_cannot_leak_to_another_role():
    payload=PromptComponentRevisionInput(label="Forbidden",template_source="some content",default_category="positive",metadata={"kind":"generic","style_binding":{"image_model_selection_id":"ims_testmodel123"}})
    component=PromptComponent(component_id="vpc_component1234",role_id="background",namespace_path="background/test")
    with pytest.raises(ValueError):
        PromptComponentRevision.from_input(component=component,revision_id="vpcr_revision1234",revision=1,input=payload)


def test_empty_style_binding_does_not_bypass_empty_prompt_gate():
    with pytest.raises(ValueError):
        PromptComponentRevisionInput(label="Empty",metadata={"kind":"generic","style_binding":{}})
    with pytest.raises(ValueError):
        PromptComponentRevisionWire(label="Empty",metadata={"kind":"generic","style_binding":{}})


def test_wire_accepts_closed_resource_only_style_metadata():
    row=PromptComponentRevisionWire(label="Model recipe",metadata={"kind":"generic","style_binding":{"image_model_selection_id":"ims_testmodel123"}})
    assert row.template_source==""


def test_unknown_style_resource_fields_rejected():
    with pytest.raises(ValueError):
        PromptComponentRevisionInput(label="Unsafe",metadata={"kind":"generic","style_binding":{"runtime_path":"any"}})

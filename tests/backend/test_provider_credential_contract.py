from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from apps.api.main import ProviderCredentialUpdate
from packages.contracts.validate import _check_no_forbidden_properties

PROVIDER_PATH = "/api/v1/settings/llm/providers/{provider_id}/credential"
PROVIDER_REF = "#/components/schemas/ProviderCredentialUpdate"
REQUEST_SCHEMA_REF = (
    "#/paths/" + PROVIDER_PATH.replace("~", "~0").replace("/", "~1")
    + "/put/requestBody/content/application~1json/schema"
)


@pytest.fixture
def credential_contract() -> dict:
    return {
        "components": {"schemas": {
            "ProviderCredentialUpdate": {
                "type": "object",
                "properties": {"credential": {"type": "string", "writeOnly": True}},
            },
        }},
        "paths": {PROVIDER_PATH: {"put": {
            "requestBody": {"content": {"application/json": {"schema": {"$ref": PROVIDER_REF}}}},
            "responses": {"200": {"content": {"application/json": {
                "schema": {"type": "object", "properties": {"configured": {"type": "boolean"}}},
            }}}},
        }}},
    }


def test_provider_credential_annotation_matches_backend_and_published_contract() -> None:
    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / "packages/contracts/openapi.yaml").read_text(encoding="utf-8"))
    published = document["components"]["schemas"]["ProviderCredentialUpdate"]["properties"]["credential"]
    backend = ProviderCredentialUpdate.model_json_schema()["properties"]["credential"]
    assert published["writeOnly"] is backend["writeOnly"] is True
    assert _check_no_forbidden_properties(document, "openapi.yaml") == []


def test_provider_credential_exception_accepts_only_its_write_only_input(credential_contract: dict) -> None:
    assert _check_no_forbidden_properties(credential_contract, "openapi.yaml") == []
    assert _check_no_forbidden_properties(credential_contract, "other.yaml")


@pytest.mark.parametrize("annotation", [None, False, "true", 1])
def test_provider_credential_exception_requires_true_write_only(credential_contract: dict, annotation: object) -> None:
    credential = credential_contract["components"]["schemas"]["ProviderCredentialUpdate"]["properties"]["credential"]
    if annotation is None:
        credential.pop("writeOnly")
    else:
        credential["writeOnly"] = annotation
    assert any("forbidden public property" in error for error in _check_no_forbidden_properties(credential_contract, "openapi.yaml"))


def test_provider_credential_exception_rejects_read_only(credential_contract: dict) -> None:
    credential_contract["components"]["schemas"]["ProviderCredentialUpdate"]["properties"]["credential"]["readOnly"] = True
    assert _check_no_forbidden_properties(credential_contract, "openapi.yaml")


@pytest.mark.parametrize("placement", ["other_schema", "nested", "other_field", "dotted_key"])
def test_provider_credential_exception_cannot_widen_to_other_properties(credential_contract: dict, placement: str) -> None:
    schemas = credential_contract["components"]["schemas"]
    field = {"type": "string", "writeOnly": True}
    if placement == "other_schema":
        schemas["OtherInput"] = {"type": "object", "properties": {"credential": field}}
    elif placement == "nested":
        schemas["ProviderCredentialUpdate"]["properties"]["nested"] = {"properties": {"credential": field}}
    elif placement == "other_field":
        schemas["ProviderCredentialUpdate"]["properties"]["token"] = field
    else:
        credential_contract["components.schemas.ProviderCredentialUpdate"] = {"properties": {"credential": field}}
    assert any("forbidden public property" in error for error in _check_no_forbidden_properties(credential_contract, "openapi.yaml"))


@pytest.mark.parametrize("response_shape", [
    "reference", "nested_reference", "alias", "inline", "property_reference",
    "request_reference", "request_alias_cycle", "dynamic_reference",
    "encoded_reference", "encoded_dynamic_reference", "encoded_request_reference",
    "dynamic_anchor", "static_anchor",
])
def test_provider_credential_schema_cannot_be_used_in_responses(credential_contract: dict, response_shape: str) -> None:
    schemas = credential_contract["components"]["schemas"]
    response = credential_contract["paths"][PROVIDER_PATH]["put"]["responses"]["200"]["content"]["application/json"]
    if response_shape == "inline":
        response["schema"] = deepcopy(schemas["ProviderCredentialUpdate"])
    elif response_shape == "alias":
        schemas["CredentialAlias"] = {"allOf": [{"$ref": PROVIDER_REF}]}
        response["schema"] = {"$ref": "#/components/schemas/CredentialAlias"}
    elif response_shape == "nested_reference":
        response["schema"] = {"type": "array", "items": {"$ref": PROVIDER_REF}}
    elif response_shape == "request_reference":
        response["schema"] = {"$ref": REQUEST_SCHEMA_REF}
    elif response_shape == "request_alias_cycle":
        schemas["AliasA"] = {"allOf": [{"$ref": "#/components/schemas/AliasB"}, {"$ref": REQUEST_SCHEMA_REF}]}
        schemas["AliasB"] = {"$ref": "#/components/schemas/AliasA"}
        response["schema"] = {"$ref": "#/components/schemas/AliasB"}
    elif response_shape == "dynamic_reference":
        response["schema"] = {"$dynamicRef": PROVIDER_REF}
    elif response_shape == "encoded_reference":
        response["schema"] = {"$ref": PROVIDER_REF.replace("Provider", "%50rovider")}
    elif response_shape == "encoded_dynamic_reference":
        response["schema"] = {"$dynamicRef": PROVIDER_REF.replace("Provider", "%50rovider")}
    elif response_shape == "encoded_request_reference":
        response["schema"] = {"$dynamicRef": REQUEST_SCHEMA_REF.replace("requestBody", "%72equestBody")}
    elif response_shape == "dynamic_anchor":
        schemas["ProviderCredentialUpdate"]["$dynamicAnchor"] = "credential_input"
        response["schema"] = {"$dynamicRef": "#credential_input"}
    elif response_shape == "static_anchor":
        schemas["ProviderCredentialUpdate"]["$anchor"] = "credential_input"
        response["schema"] = {"$ref": "#credential_input"}
    else:
        target = PROVIDER_REF + ("/properties/credential" if response_shape == "property_reference" else "")
        response["schema"] = {"$ref": target}
    assert _check_no_forbidden_properties(credential_contract, "openapi.yaml")


def test_provider_credential_schema_cannot_be_used_by_another_request(credential_contract: dict) -> None:
    credential_contract["paths"]["/api/v1/other"] = deepcopy(credential_contract["paths"][PROVIDER_PATH])
    assert any("request-only" in error for error in _check_no_forbidden_properties(credential_contract, "openapi.yaml"))

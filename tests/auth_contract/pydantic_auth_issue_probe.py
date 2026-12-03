from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

repository_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repository_root / "packages"))
sys.path.insert(0, str(repository_root))
from apps.api.main import AuthSessionRequest


def inspect_request(payload: Any) -> dict[str, Any]:
    expected_fields = set(AuthSessionRequest.model_fields)
    field_names = sorted(payload) if isinstance(payload, dict) else []
    field_types = {
        name: type(payload[name]).__name__
        for name in field_names
        if name in expected_fields
    }
    bootstrap = payload.get("bootstrap_token") if isinstance(payload, dict) else None
    schema_version = payload.get("schema_version") if isinstance(payload, dict) else None
    grant_type = payload.get("grant_type") if isinstance(payload, dict) else None

    try:
        AuthSessionRequest.model_validate(payload)
        pydantic_model_valid = True
    except (ValidationError, TypeError, ValueError):
        pydantic_model_valid = False

    try:
        AuthSessionRequest.model_validate(
            {
                "schema_version": "1.0",
                "grant_type": "bootstrap_token",
                "bootstrap_token": bootstrap,
            }
        )
        bootstrap_token_valid = True
    except (ValidationError, TypeError, ValueError):
        bootstrap_token_valid = False

    return {
        "field_names": field_names,
        "model_field_names": sorted(expected_fields),
        "field_types": field_types,
        "unexpected_field_names": sorted(set(field_names) - expected_fields),
        "schema_version_valid": type(schema_version) is str and schema_version == "1.0",
        "grant_type_valid": type(grant_type) is str and grant_type == "bootstrap_token",
        "bootstrap_token_is_string": isinstance(bootstrap, str),
        "bootstrap_token_valid": bootstrap_token_valid,
        "pydantic_model_valid": pydantic_model_valid,
    }


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, UnicodeDecodeError):
        payload = None
    print(json.dumps(inspect_request(payload), separators=(",", ":")))


if __name__ == "__main__":
    main()

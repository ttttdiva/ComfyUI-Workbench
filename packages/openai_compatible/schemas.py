"""Helpers for OpenAI JSON-schema response formats."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any


def build_json_schema_response_format(
    schema: Mapping[str, Any],
    schema_name: str = "response",
) -> dict[str, Any]:
    """Build an OpenAI Chat Completions ``response_format`` value.

    A defensive deep copy is returned so a caller cannot mutate the payload
    after it has been passed to a transport.  Providers expect the strict
    schema shape nested under ``json_schema``; this helper deliberately does
    not rewrite or silently weaken the caller's schema.
    """

    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping")
    name = str(schema_name).strip()
    if not name or len(name) > 64:
        raise ValueError("schema_name must be 1-64 characters")
    # OpenAI names are conservative identifiers.  Keep the helper portable to
    # providers that enforce the same contract while avoiding a regex import.
    if not all(ch.isalnum() or ch in "_-" for ch in name):
        raise ValueError("schema_name contains unsupported characters")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": name,
            "strict": True,
            "schema": deepcopy(dict(schema)),
        },
    }

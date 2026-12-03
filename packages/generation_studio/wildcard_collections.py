"""Wildcard collections on top of Prompt Library fragments.

A wildcard is an ordinary Prompt Library *fragment* component whose template
is a bounded choice (``{a|b|c}``).  This module only converts TXT / YAML /
JSON wildcard sources into fragment drafts and expands templates for preview;
persistence, revisions and archive/restore stay in the existing Variation
component store.  Nothing here reads files, imports code, evaluates Jinja or
performs network access: YAML is parsed with ``yaml.safe_load`` from the
request body only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import yaml

from .security import reject_prompt_source
from .variation_dynamic_prompt import (
    MAX_SOURCE_LENGTH,
    PromptTemplateSyntaxError,
    VariationProgramError,
    evaluate_prompt_template,
    parse_prompt_template,
)

MAX_WILDCARD_SOURCE_BYTES = 1024 * 1024
MAX_WILDCARD_ENTRIES = 500
MAX_WILDCARD_OPTIONS = 4096
MAX_EXPANSION_COUNT = 100
_SEGMENT_RE = re.compile(r"[^a-z0-9_.-]+")


class WildcardCollectionError(VariationProgramError):
    code = "wildcard_collection_invalid"


@dataclass(frozen=True)
class WildcardDraft:
    namespace_path: str
    label: str
    template_source: str
    option_count: int

    def as_payload(self) -> dict[str, Any]:
        return {
            "namespace_path": self.namespace_path,
            "label": self.label,
            "template_source": self.template_source,
            "option_count": self.option_count,
        }


def _segment(value: Any) -> str:
    text = _SEGMENT_RE.sub("-", str(value).strip().casefold()).strip("-.")
    if not text or not text[0].isalnum():
        raise WildcardCollectionError(f"invalid wildcard key: {str(value)[:40]}")
    return text[:80]


def normalize_wildcard_namespace(value: str) -> str:
    parts = [part for part in str(value).strip().strip("/").split("/") if part.strip()]
    if not parts:
        raise WildcardCollectionError("wildcard namespace is required")
    return "/".join(_segment(part) for part in parts)


def _escape_option(value: str) -> str:
    """Options are prompt text; a bare ``|`` would split the choice."""

    depth = 0
    out: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == "\\" and index + 1 < len(value):
            out.append(value[index : index + 2])
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}" and depth:
            depth -= 1
        if char == "|" and depth == 0:
            out.append("\\|")
        else:
            out.append(char)
        index += 1
    return "".join(out)


def _option(value: Any, weight: Any = None) -> str:
    if isinstance(value, Mapping):
        return _option(value.get("value", value.get("text", "")), value.get("weight"))
    if isinstance(value, bool) or value is None:
        raise WildcardCollectionError("wildcard option must be text")
    text = str(value).strip()
    if not text or "\n" in text:
        raise WildcardCollectionError("wildcard option must be a non-empty single line")
    reject_prompt_source(text, "wildcard.option")
    text = _escape_option(text)
    if weight is not None:
        try:
            numeric = float(weight)
        except (TypeError, ValueError) as exc:
            raise WildcardCollectionError("wildcard weight must be numeric") from exc
        if not numeric > 0 or numeric > 1_000_000:
            raise WildcardCollectionError("wildcard weight must be positive")
        text = f"{numeric:g}::{text}"
    return text


def build_choice_template(options: Iterable[str]) -> tuple[str, int]:
    values = [item for item in options if item]
    if not values:
        raise WildcardCollectionError("wildcard has no options")
    if len(values) > MAX_WILDCARD_OPTIONS:
        raise WildcardCollectionError(f"wildcard has more than {MAX_WILDCARD_OPTIONS} options")
    template = values[0] if len(values) == 1 else "{" + "|".join(values) + "}"
    if len(template) > MAX_SOURCE_LENGTH:
        raise WildcardCollectionError("wildcard template exceeds the size limit")
    try:
        parse_prompt_template(template)
    except PromptTemplateSyntaxError as exc:
        raise WildcardCollectionError(f"wildcard syntax error at column {exc.column}: {exc}") from exc
    return template, len(values)


def _txt_options(content: str) -> list[str]:
    options: list[str] = []
    for line in content.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        options.append(_option(stripped))
    return options


def parse_wildcard_source(content: str, fmt: Literal["txt", "yaml", "json"], namespace_path: str) -> tuple[list[WildcardDraft], list[str]]:
    """Convert one wildcard file into fragment drafts (nothing is persisted)."""

    if len(content.encode("utf-8")) > MAX_WILDCARD_SOURCE_BYTES:
        raise WildcardCollectionError("wildcard source is too large")
    base = normalize_wildcard_namespace(namespace_path)
    drafts: list[WildcardDraft] = []
    errors: list[str] = []
    if fmt == "txt":
        template, count = build_choice_template(_txt_options(content))
        return [WildcardDraft(base, base.rsplit("/", 1)[-1], template, count)], errors
    try:
        data = yaml.safe_load(content) if fmt == "yaml" else json.loads(content)
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise WildcardCollectionError(f"{fmt.upper()} could not be parsed") from exc

    def visit(value: Any, path: list[str]) -> None:
        if len(drafts) >= MAX_WILDCARD_ENTRIES:
            raise WildcardCollectionError(f"wildcard source has more than {MAX_WILDCARD_ENTRIES} entries")
        namespace = "/".join(path)
        try:
            if isinstance(value, Mapping) and not ({"value", "weight"} >= set(value) and "value" in value):
                if not value:
                    raise WildcardCollectionError("empty mapping")
                for key, child in value.items():
                    visit(child, [*path, _segment(key)])
                return
            items = value if isinstance(value, list) else [value]
            if isinstance(value, str) and "\n" in value:
                items = [line for line in value.splitlines() if line.strip() and not line.strip().startswith("#")]
            template, count = build_choice_template(_option(item) for item in items)
            drafts.append(WildcardDraft(namespace, path[-1], template, count))
        except (WildcardCollectionError, ValueError) as exc:
            if len(errors) < 50:
                errors.append(f"{namespace}: {str(exc).splitlines()[0][:160]}")

    if not isinstance(data, (Mapping, list, str)):
        raise WildcardCollectionError("wildcard source must be a mapping, list or text")
    visit(data, base.split("/"))
    return drafts, errors


def fragment_resolver(components: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Resolver map from canonical Prompt Component responses (active fragments)."""

    resolver: dict[str, dict[str, Any]] = {}
    for component in components:
        if component.get("component_kind") != "fragment" or component.get("status", "active") != "active":
            continue
        latest = component.get("latest_revision") or {}
        segments = latest.get("positive_segments") or ()
        source = " ".join(str(segment.get("template_source", "")) for segment in segments if isinstance(segment, Mapping)) or str(latest.get("template_source", ""))
        path = str(component.get("namespace_path", "")).casefold()
        if path and source:
            resolver[path] = {"revision_id": latest.get("component_revision_id"), "template_source": source}
    return resolver


def expand_template(
    template_source: str,
    *,
    resolver: Mapping[str, Any],
    mode: Literal["random", "sequential"],
    count: int,
    master_seed: int = 0,
    offset: int = 0,
) -> dict[str, Any]:
    """Render ``count`` concrete prompts for preview / batch submission.

    Sequential mode walks combination ordinals ``offset..`` and stops at the
    product of sequential choice sizes; random mode varies the ordinal under a
    fixed master seed so the preview is reproducible.
    """

    count = max(1, min(int(count), MAX_EXPANSION_COUNT))
    parsed = parse_prompt_template(template_source)
    first = evaluate_prompt_template(parsed, resolver=resolver, master_seed=master_seed, combination_ordinal=offset)
    total = first.sequential_cardinality if mode == "sequential" else None
    items: list[dict[str, Any]] = []
    for step in range(count):
        ordinal = offset + step
        if total is not None and ordinal >= total:
            break
        result = first if step == 0 else evaluate_prompt_template(parsed, resolver=resolver, master_seed=master_seed, combination_ordinal=ordinal)
        items.append(
            {
                "ordinal": ordinal,
                "prompt": " ".join(result.rendered_text.split()) if "\n" not in result.rendered_text else result.rendered_text.strip(),
                "references": sorted({trace.namespace_path for trace in result.reference_traces}),
            }
        )
    return {
        "items": items,
        "sequential_total": total,
        "has_sequential": bool(total and total > 1),
        "truncated": total is not None and offset + count < total,
    }


__all__ = [
    "MAX_EXPANSION_COUNT",
    "MAX_WILDCARD_OPTIONS",
    "WildcardCollectionError",
    "WildcardDraft",
    "build_choice_template",
    "expand_template",
    "fragment_resolver",
    "normalize_wildcard_namespace",
    "parse_wildcard_source",
]

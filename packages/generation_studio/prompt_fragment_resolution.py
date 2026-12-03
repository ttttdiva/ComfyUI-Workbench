"""Server-side resolution of identity-only Prompt Library fragments.

The browser keeps only component/revision identities in an image request.
Every selected or transitively referenced fragment is resolved from the
server-owned immutable Prompt Component store and checksum-pinned in
provenance. Browser-expanded prompt text is never accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any

from .variation_dynamic_prompt import evaluate_prompt_template
from .security import reject_prompt_source


MAX_PROMPT_FRAGMENT_PROVENANCE = 64


class PromptFragmentResolutionError(ValueError):
    """A fragment identity is stale, out of scope, or cannot be compiled."""


def _value(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _enum_value(value: Any, default: str = "") -> str:
    return str(
        getattr(
            value,
            "value",
            value if value is not None else default,
        )
    ).casefold()


def _sources(revision: Any, field: str) -> tuple[str, ...]:
    if field == "positive":
        segments = _value(revision, "positive_segments", ()) or ()
        values = tuple(
            str(_value(segment, "template_source", ""))
            for segment in segments
            if str(_value(segment, "template_source", ""))
        )
        if values:
            return values
        source = str(_value(revision, "template_source", ""))
        return (source,) if source else ()
    source = str(_value(revision, "negative_template_source", ""))
    return (source,) if source else ()


def _checksum_matches(revision: Any) -> bool:
    """Recompute the immutable semantic checksum before rendering a row."""

    provided = str(_value(revision, "checksum", ""))
    if not provided or len(provided) != 64:
        return False
    try:
        from .variation_program import (
            PromptComponentRevisionInput,
            compute_prompt_component_revision_checksum,
            _sha,
        )

        fields = {
            "label": _value(revision, "label", ""),
            "template_source": _value(revision, "template_source", ""),
            "natural_text": _value(revision, "natural_text", None),
            "default_category": _value(revision, "default_category"),
            "positive_segments": _value(revision, "positive_segments", ()),
            "negative_template_source": _value(
                revision, "negative_template_source", ""
            ),
            "parameters": _value(revision, "parameters", {}) or {},
            "exports": _value(revision, "exports", {}) or {},
            "compatibility": _value(revision, "compatibility", {}) or {},
            "metadata": _value(revision, "metadata", {}) or {},
            "base_weight": _value(revision, "base_weight", 1.0),
            "quality_score": _value(revision, "quality_score", 0.5),
        }
        # Current PromptComponentRevision checksums are computed from the
        # complete immutable revision projection (with the additive
        # ``material_category`` field explicitly excluded by the domain
        # checksum helper).  Validate that canonical form first; reducing a
        # revision to PromptComponentRevisionInput would drop compiled ASTs
        # and identity fields and falsely reject otherwise valid rows.
        if hasattr(revision, "model_dump"):
            if compute_prompt_component_revision_checksum(revision) == provided:
                return True
        if hasattr(revision, "model_dump"):
            payload = revision.model_dump(
                mode="json",
                exclude={"checksum", "created_at"},
            )
        elif isinstance(revision, Mapping):
            # Store/API projections are plain mappings. Their persisted
            # checksum is metadata about the immutable snapshot and was not
            # part of the original checksum input; hashing it back into the
            # payload would make validation self-referential.
            #
            # `created_at` is likewise excluded by the domain compatibility
            # checksum used for model objects. Keep Mapping and model
            # projections byte-semantically equivalent here.
            payload = {
                key: value
                for key, value in revision.items()
                if key not in {"checksum", "created_at"}
            }
        else:
            payload = {
                key: value
                for key, value in dict(revision).items()
                if key not in {"checksum", "created_at"}
            }
        if _sha(payload) == provided:
            return True
        canonical_payload = dict(payload)
        canonical_payload.pop("material_category", None)
        for key in ("natural_text", "reference_assets", "provenance"):
            if not canonical_payload.get(key):
                canonical_payload.pop(key, None)
        if _sha(canonical_payload) == provided:
            return True
        # SQL/API projections may carry the additive material category even
        # though it is intentionally outside the historical checksum input.
        # Accept the canonical projection after removing that field while
        # retaining the full mapping attempt above for legacy rows whose
        # checksum included it.
        if "material_category" in payload:
            material_payload = dict(payload)
            material_payload.pop("material_category", None)
            if _sha(material_payload) == provided:
                return True
            if not material_payload.get("natural_text"):
                material_payload.pop("natural_text", None)
            for key in ("reference_assets", "provenance"):
                if not material_payload.get(key):
                    material_payload.pop(key, None)
            if _sha(material_payload) == provided:
                return True
        if not payload.get("natural_text"):
            payload_without_natural_text = dict(payload)
            payload_without_natural_text.pop("natural_text", None)
        else:
            payload_without_natural_text = dict(payload)
        if _sha(payload_without_natural_text) == provided:
            return True

        # Only use the older PromptComponentRevisionInput checksum shape when
        # the revision has no additive reference metadata.  Otherwise an old
        # checksum could validate a mapping whose non-empty assets/provenance
        # were never covered by that legacy input shape.
        has_reference_metadata = bool(
            _value(revision, "reference_assets", ())
            or _value(revision, "provenance", {})
        )
        if not has_reference_metadata:
            semantic = PromptComponentRevisionInput.model_validate(fields)
            if compute_prompt_component_revision_checksum(semantic) == provided:
                return True
        else:
            return False

        # Compatibility with revisions created before Prompt Library
        # mode/duplicate hints were introduced.
        legacy = dict(fields)
        if not legacy.get("natural_text"):
            legacy.pop("natural_text", None)
        metadata = legacy.get("metadata")
        if hasattr(metadata, "model_dump"):
            metadata = metadata.model_dump(mode="json")
        elif isinstance(metadata, Mapping):
            metadata = dict(metadata)
        else:
            metadata = {}
        for key in ("mode", "allow_duplicate", "identity_version_id"):
            if key in metadata and metadata[key] in ("literal", False, None):
                metadata.pop(key, None)
        legacy["metadata"] = metadata

        def plain(value: Any) -> Any:
            if hasattr(value, "model_dump"):
                return value.model_dump(mode="json")
            if isinstance(value, (tuple, list)):
                return [plain(item) for item in value]
            if isinstance(value, Mapping):
                return {
                    str(key): plain(child)
                    for key, child in value.items()
                }
            return value

        return _sha(
            {key: plain(value) for key, value in legacy.items()}
        ) == provided
    except Exception:
        return False


def _revision_key(revision: Any) -> str:
    return str(
        _value(
            revision,
            "component_revision_id",
            _value(revision, "id", ""),
        )
    )


def _component_key(component: Any) -> str:
    return str(
        _value(
            component,
            "component_id",
            _value(component, "id", ""),
        )
    )


def _component_revisions(component: Any) -> tuple[Any, ...]:
    latest = _value(component, "latest_revision")
    revisions = _value(component, "revisions", ()) or ()
    values: list[Any] = []
    if latest is not None:
        values.append(latest)
    if isinstance(revisions, Sequence) and not isinstance(
        revisions, (str, bytes, bytearray)
    ):
        values.extend(revisions)
    return tuple(values)


def _namespace(component: Any, revision: Any) -> str:
    return str(
        _value(
            component,
            "namespace_path",
            _value(revision, "namespace_path", ""),
        )
    ).casefold()


def _validate_fragment_revision(
    revision: Any,
    component: Any | None,
    *,
    workspace_id: str | None,
    project_id: str | None,
) -> None:
    revision_workspace = str(_value(revision, "workspace_id", ""))
    revision_project = str(_value(revision, "project_id", ""))

    if (
        workspace_id is not None
        and revision_workspace
        and revision_workspace != workspace_id
    ):
        raise PromptFragmentResolutionError(
            "Prompt Library fragment is outside the requested workspace"
        )
    if (
        project_id is not None
        and revision_project
        and revision_project != project_id
    ):
        raise PromptFragmentResolutionError(
            "Prompt Library fragment is outside the requested project"
        )

    component_kind = _enum_value(
        _value(revision, "component_kind"), ""
    )
    component_status = _enum_value(
        _value(revision, "status"), "active"
    )

    if component is not None:
        if (
            workspace_id is not None
            and str(_value(component, "workspace_id", ""))
            != workspace_id
        ):
            raise PromptFragmentResolutionError(
                "Prompt Library fragment is outside the requested workspace"
            )
        if (
            project_id is not None
            and str(_value(component, "project_id", ""))
            != project_id
        ):
            raise PromptFragmentResolutionError(
                "Prompt Library fragment is outside the requested project"
            )
        component_status = _enum_value(
            _value(component, "status"), ""
        )
        component_kind = _enum_value(
            _value(component, "component_kind"), ""
        )

    if component_status != "active":
        raise PromptFragmentResolutionError(
            "Prompt Library fragment is not active"
        )
    if component_kind != "fragment":
        raise PromptFragmentResolutionError(
            "Prompt Library identity is not a fragment"
        )
    if not _checksum_matches(revision):
        raise PromptFragmentResolutionError(
            "Prompt Library fragment checksum is invalid"
        )


def _pin(
    revision: Any,
    component: Any | None,
    *,
    selection_order: int,
) -> dict[str, Any]:
    component_id = str(_value(revision, "component_id", ""))
    if not component_id and component is not None:
        component_id = _component_key(component)
    namespace = _namespace(component, revision)
    if not component_id or not namespace:
        raise PromptFragmentResolutionError(
            "Prompt Library fragment provenance is incomplete"
        )
    return {
        "component_id": component_id,
        "component_revision_id": _revision_key(revision),
        "revision": int(_value(revision, "revision", 1)),
        "checksum": str(_value(revision, "checksum", "")),
        "namespace": namespace,
        "selection_order": selection_order,
    }


@dataclass(frozen=True)
class PromptFragmentResolution:
    positive: str
    negative: str
    provenance: tuple[dict[str, Any], ...]


def resolve_prompt_fragments(
    references: Sequence[Any],
    revisions: Sequence[Any],
    *,
    components: Sequence[Any] = (),
    workspace_id: str | None = None,
    project_id: str | None = None,
    master_seed: int | str = 0,
    combination_ordinal: int = 0,
    resolver: Mapping[str, Any] | None = None,
    pinned_revisions: Sequence[Mapping[str, Any]] = (),
) -> PromptFragmentResolution:
    """Resolve selected fragments and transitively pin every nested revision.

    `pinned_revisions` is used by reroll/replay. Each row is the persisted
    preview pin shape:
      namespace_path|namespace,
      component_id,
      component_revision_id,
      component_checksum|checksum.

    A reroll therefore resolves nested __namespace__ references through the
    exact historical immutable revision rather than the component's new head.
    """

    revision_by_id = {
        _revision_key(item): item
        for item in revisions
        if _revision_key(item)
    }
    component_by_id = {
        _component_key(item): item
        for item in components
        if _component_key(item)
    }

    # Component projections may contain historical revisions that were not
    # supplied separately. Include them in the immutable revision index.
    for component in components:
        for revision in _component_revisions(component):
            revision_id = _revision_key(revision)
            if revision_id:
                revision_by_id.setdefault(revision_id, revision)

    selected: list[tuple[Any, Any, Any | None]] = []
    seen_components: set[str] = set()

    for reference in references:
        component_id = str(_value(reference, "component_id", ""))
        revision_id = str(
            _value(reference, "component_revision_id", "")
        )
        revision = revision_by_id.get(revision_id)
        component = component_by_id.get(component_id)

        if (
            not component_id
            or revision is None
            or str(_value(revision, "component_id", ""))
            != component_id
        ):
            raise PromptFragmentResolutionError(
                "Prompt Library fragment identity does not match its revision"
            )

        _validate_fragment_revision(
            revision,
            component,
            workspace_id=workspace_id,
            project_id=project_id,
        )

        if component_id in seen_components:
            metadata = _value(revision, "metadata", {})
            allow_duplicate = bool(
                _value(
                    metadata,
                    "allow_duplicate",
                    _value(metadata, "allowDuplicate", False),
                )
                or _value(
                    metadata,
                    "allow_duplicate_in_scene",
                    _value(metadata, "allowDuplicateInScene", False),
                )
            )
            if not allow_duplicate:
                raise PromptFragmentResolutionError(
                    "Prompt Library fragment does not allow duplicate selection"
                )
        seen_components.add(component_id)
        selected.append((reference, revision, component))

    # Build current active resolver from each component's authoritative latest
    # revision, not from arbitrary sequence ordering.
    resolver_map: dict[str, Any] = dict(resolver or {})
    for component_id, component in component_by_id.items():
        if _enum_value(_value(component, "status"), "") != "active":
            continue
        if _enum_value(
            _value(component, "component_kind"), ""
        ) != "fragment":
            continue

        latest = _value(component, "latest_revision")
        latest_id = str(_value(component, "latest_revision_id", ""))
        if latest is None and latest_id:
            latest = revision_by_id.get(latest_id)
        if latest is None:
            candidates = _component_revisions(component)
            latest = candidates[0] if candidates else None
        if latest is None:
            continue

        _validate_fragment_revision(
            latest,
            component,
            workspace_id=workspace_id,
            project_id=project_id,
        )
        namespace = _namespace(component, latest)
        sources = _sources(latest, "positive")
        if namespace and sources:
            resolver_map[namespace] = {
                "template_source": ", ".join(sources),
                "component_revision_id": _revision_key(latest),
            }

    # Preview/reroll pins override the current namespace head.
    for raw_pin in pinned_revisions:
        namespace = str(
            _value(
                raw_pin,
                "namespace_path",
                _value(raw_pin, "namespace", ""),
            )
        ).casefold()
        revision_id = str(
            _value(raw_pin, "component_revision_id", "")
        )
        component_id = str(_value(raw_pin, "component_id", ""))
        revision = revision_by_id.get(revision_id)
        component = component_by_id.get(component_id)
        if not namespace or revision is None:
            raise PromptFragmentResolutionError(
                "pinned Prompt Library fragment revision is unavailable"
            )
        if str(_value(revision, "component_id", "")) != component_id:
            raise PromptFragmentResolutionError(
                "pinned Prompt Library fragment identity is invalid"
            )
        _validate_fragment_revision(
            revision,
            component,
            workspace_id=workspace_id,
            project_id=project_id,
        )
        if _namespace(component, revision) != namespace:
            raise PromptFragmentResolutionError(
                "pinned Prompt Library fragment namespace is invalid"
            )
        expected_checksum = str(
            _value(
                raw_pin,
                "component_checksum",
                _value(raw_pin, "checksum", ""),
            )
        )
        if (
            expected_checksum
            and expected_checksum != str(_value(revision, "checksum", ""))
        ):
            raise PromptFragmentResolutionError(
                "pinned Prompt Library fragment checksum is stale"
            )
        sources = _sources(revision, "positive")
        if sources:
            resolver_map[namespace] = {
                "template_source": ", ".join(sources),
                "component_revision_id": revision_id,
            }

    positive_values: list[str] = []
    negative_values: list[str] = []
    provenance: list[dict[str, Any]] = []
    top_level_revision_ids: set[str] = set()
    nested_revision_ids: list[str] = []
    seen_nested: set[str] = set()

    for order, (_reference, revision, component) in enumerate(selected):
        revision_id = _revision_key(revision)
        top_level_revision_ids.add(revision_id)

        for channel, target in (
            ("positive", positive_values),
            ("negative", negative_values),
        ):
            for source in _sources(revision, channel):
                try:
                    reject_prompt_source(
                        source,
                        f"Prompt Library {channel} fragment",
                    )
                    result = evaluate_prompt_template(
                        source,
                        resolver=resolver_map,
                        master_seed=master_seed,
                        combination_ordinal=combination_ordinal,
                        stage_id="image-fragment",
                        component_revision_id=revision_id,
                        source_component_revision_id=revision_id,
                    )
                except Exception as exc:
                    raise PromptFragmentResolutionError(
                        "Prompt Library fragment template could not be compiled"
                    ) from exc

                rendered = result.rendered_text.strip()
                if rendered:
                    target.append(rendered)

                # The evaluator records every nested reference reached while
                # recursively rendering the source. Preserve first-encounter
                # order and dedupe by immutable revision identity.
                for trace in result.reference_traces:
                    nested_id = str(
                        _value(
                            trace,
                            "resolved_component_revision_id",
                            "",
                        )
                        or ""
                    )
                    if (
                        not nested_id
                        or nested_id in top_level_revision_ids
                        or nested_id in seen_nested
                    ):
                        continue
                    seen_nested.add(nested_id)
                    nested_revision_ids.append(nested_id)

        provenance.append(
            _pin(
                revision,
                component,
                selection_order=order,
            )
        )

    # Append transitively reached revisions after the explicitly selected
    # entries so top-level selection order remains stable.
    for nested_id in nested_revision_ids:
        nested_revision = revision_by_id.get(nested_id)
        if nested_revision is None:
            raise PromptFragmentResolutionError(
                "nested Prompt Library revision is unavailable"
            )
        nested_component_id = str(
            _value(nested_revision, "component_id", "")
        )
        nested_component = component_by_id.get(nested_component_id)
        _validate_fragment_revision(
            nested_revision,
            nested_component,
            workspace_id=workspace_id,
            project_id=project_id,
        )
        provenance.append(
            _pin(
                nested_revision,
                nested_component,
                selection_order=len(provenance),
            )
        )

    if len(provenance) > MAX_PROMPT_FRAGMENT_PROVENANCE:
        raise PromptFragmentResolutionError(
            "Prompt Library provenance exceeds the supported limit"
        )

    return PromptFragmentResolution(
        positive=", ".join(positive_values),
        negative=", ".join(negative_values),
        provenance=tuple(provenance),
    )


__all__ = [
    "MAX_PROMPT_FRAGMENT_PROVENANCE",
    "PromptFragmentResolution",
    "PromptFragmentResolutionError",
    "resolve_prompt_fragments",
]

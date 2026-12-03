"""Small profile resolver shared by the local LLM worker/router.

The profile registry and public model-ID projection remain owned by their
existing modules.  This helper only joins a request model ID to a canonical
profile; it does not duplicate labels, paths, capability rows, or availability
claims and it never downloads or discovers model files.
"""

from __future__ import annotations

from collections.abc import Mapping

from .local_llm_profiles import LocalLLMProfile, get_local_llm_profile


def resolve_local_llm_model_id(
    model_id: str,
    *,
    public_model_ids: Mapping[str, str] | None = None,
) -> str:
    """Return the canonical internal profile ID for a server-owned model ID.

    ``public_model_ids`` is supplied by the existing provider/API mapping so
    this module does not become a second public-ID registry.  Internal profile
    IDs are accepted directly; unknown IDs fail closed.
    """

    if not isinstance(model_id, str):
        raise KeyError("unknown local LLM model")
    try:
        get_local_llm_profile(model_id)
    except KeyError:
        pass
    else:
        return model_id
    if public_model_ids is not None:
        for internal_id, public_id in public_model_ids.items():
            if public_id == model_id:
                # Validate the mapping target against the canonical registry;
                # a stale/forged mapping must not select an arbitrary profile.
                try:
                    get_local_llm_profile(internal_id)
                except (KeyError, TypeError):
                    break
                return internal_id
    raise KeyError("unknown local LLM model")


def resolve_local_llm_profile(
    model_id: str,
    *,
    public_model_ids: Mapping[str, str] | None = None,
) -> LocalLLMProfile:
    """Resolve an internal/public ID to the immutable server-owned profile."""

    return get_local_llm_profile(
        resolve_local_llm_model_id(model_id, public_model_ids=public_model_ids)
    )


# Descriptive alias keeps call sites readable without adding another catalog.
profile_for_model_id = resolve_local_llm_profile


__all__ = [
    "LocalLLMProfile",
    "profile_for_model_id",
    "resolve_local_llm_model_id",
    "resolve_local_llm_profile",
]

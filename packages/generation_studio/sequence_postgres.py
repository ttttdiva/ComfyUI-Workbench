"""Canvas-backed durable adapter for :mod:`generation_studio.sequence`.

No sequence-specific table is introduced.  A sequence/template is an
immutable, scoped Canvas revision just like the existing Scenario facade;
canonical Runs, OutputVersions, CAS assets, and Gallery rows remain owned by
their current repositories.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import re
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from .domain import ScopeContext, ScopeViolation, opaque_id
from .sequence import (
    SequenceService,
    SequenceSnapshot,
    SequenceTemplate,
    SequenceConflict,
    SequenceError,
    _sequence_creation_digest,
    _template_creation_digest,
    _template_instantiation_digest,
    _stable_create_identity,
    normalize_sequence,
)


def _checksum(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _json(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


_CANVAS_SERVER_ONLY_KEYS = frozenset(
    {
        "provider_id",
        "provider_model_id",
        "external_model_id",
        "novelai_api_model_id",
        "workflow_binding",
        "workflow_definition_id",
        "workflow_version_id",
        "workflow_hash",
        "compiled_graph_hash",
        "compiler_version",
        "graph",
        "nodes",
        "edges",
        "workflow",
        "path",
        "url",
    }
)

_SEQUENCE_CREATION_RECEIPT_KEY = "_sequence_creation_receipt"



class _SequenceCreateReplay(Exception):
    """Internal signal used when a concurrent idempotent create already won."""

    def __init__(self, sequence: SequenceSnapshot) -> None:
        super().__init__("sequence create replay")
        self.sequence = sequence


class _TemplateCreateReplay(Exception):
    """Internal signal used when a concurrent keyed template save already won."""

    def __init__(self, template: SequenceTemplate) -> None:
        super().__init__("template create replay")
        self.template = template


def _canvas_payload(value: Any, *, kind: str = "", _path: tuple[str, ...] = ()) -> Any:
    """Keep semantic Sequence state safe for Canvas JSON persistence."""

    if isinstance(value, Mapping):
        result = {
            str(key): _canvas_payload(child, kind=kind, _path=(*_path, str(key)))
            for key, child in value.items()
            if str(key) not in _CANVAS_SERVER_ONLY_KEYS
        }
        if kind == "generation_sequence" and _path == ("provenance", "storyboard_automation", "planning", "proposal"):
            from pydantic import ValidationError

            from .storyboard_planner import StoryboardPlannerProposal

            try:
                proposal = StoryboardPlannerProposal.model_validate(value)
            except ValidationError:
                pass
            else:
                if (
                    proposal.source is not None
                    and proposal.source.provider_id is not None
                    and isinstance(result.get("source"), dict)
                ):
                    result["source"]["provider_id"] = proposal.source.provider_id
        if kind == "generation_sequence" and _path == ("provenance", "storyboard_automation", "planning", "request") and "provider_id" in value:
            from pydantic import ValidationError

            from .storyboard_planner import StoryboardPlannerRequest

            try:
                request = StoryboardPlannerRequest.model_validate(value)
            except ValidationError:
                pass
            else:
                result["provider_id"] = request.provider_id
        return result
    if isinstance(value, (list, tuple)):
        return [_canvas_payload(child, kind=kind, _path=(*_path, "[]")) for child in value]
    return value


def _run_output_version_ids(run: Any) -> tuple[str, ...]:
    """Normalize RunSnapshot's singular field and test-double plural shape."""

    plural = tuple(value for value in (getattr(run, "output_version_ids", ()) or ()) if isinstance(value, str))
    if plural:
        return plural
    single = getattr(run, "output_version_id", None)
    return (str(single),) if isinstance(single, str) and single else ()


def _canonical_run_projection(payload: Any) -> dict[str, Any]:
    """Project only server-prepared prompt/settings from a scoped Run receipt.

    Sequence's ``SceneRunRequest`` is the authored/source layer.  The shared
    Image Generate boundary may resolve Preset/LoRA/provider defaults before
    the Run row is written, so the receipt's prompt/settings are the only
    durable evidence of what was actually queued.  Keep this projection
    bounded to the existing semantic fields and never copy the full Run JSON
    into the Sequence aggregate.
    """

    if not isinstance(payload, Mapping):
        return {}
    result: dict[str, Any] = {}
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        result["canonical_prompt"] = prompt
    negative_prompt = payload.get("negative_prompt")
    if isinstance(negative_prompt, str):
        result["canonical_negative_prompt"] = negative_prompt
    image_selection = payload.get("image_selection")
    if not isinstance(image_selection, Mapping):
        image_selection = payload.get("semantic_image_selection")
    if isinstance(image_selection, Mapping):
        result["canonical_image_selection"] = copy.deepcopy(dict(image_selection))
        selected_settings = image_selection.get("settings")
        if isinstance(selected_settings, Mapping):
            # ImageExecutionSelection.settings is the provider-facing
            # canonical layer (BFL keeps a compatibility envelope in the
            # top-level generation_settings field).
            result["canonical_generation_settings"] = copy.deepcopy(
                dict(selected_settings)
            )
    if "canonical_generation_settings" not in result:
        generation_settings = payload.get("generation_settings")
        if isinstance(generation_settings, Mapping):
            result["canonical_generation_settings"] = copy.deepcopy(
                dict(generation_settings)
            )
    return result


async def _list_sequence_runs(run_store: Any, scope: Any, scenario: str, item_ids: set[str]) -> list[Any]:
    """Fetch a sequence's Runs through the narrowest store boundary.

    Module-level (not a method) so the discovery entry point keeps
    working for duck-typed adapters that only carry ``run_store``.
    """

    scoped = getattr(run_store, "list_runs_for_sequence", None)
    if callable(scoped):
        listed = scoped(scope, scenario, sorted(item_ids))
        if inspect.isawaitable(listed):
            listed = await listed
        return list(listed or [])
    if not callable(getattr(run_store, "list_runs", None)):
        return []
    runs: list[Any] = []
    cursor: str | None = None
    while True:
        listed = run_store.list_runs(scope, limit=100, cursor=cursor)
        if inspect.isawaitable(listed):
            listed = await listed
        if not isinstance(listed, tuple) or len(listed) != 2:
            return runs
        page, cursor = listed
        runs.extend(page or [])
        if cursor is None:
            return runs


class PostgresSequenceService:
    """Async scoped adapter over existing Canvas rows."""

    is_fake = False

    def __init__(
        self,
        session_factory: Any,
        *,
        selection_resolver: Any = None,
        run_queue_hook: Any = None,
        run_store: Any = None,
        core_store: Any = None,
        run_request_enricher: Any = None,
        prompt_component_store: Any = None,
    ) -> None:
        if session_factory is None:
            raise ValueError("PostgresSequenceService requires a session factory")
        self.session_factory = session_factory
        self.run_store = run_store
        # Core owns the generic scoped Asset catalog.  Keep the dependency
        # optional so older fixtures can continue using the image-only Run
        # resolver below.
        self.core_store = core_store
        self.run_request_enricher = run_request_enricher
        # Prompt Components are a separate durable identity store.  Sequence
        # persists only component/revision identities and resolves their
        # template source at compile/generate time through this optional
        # scoped adapter; no resolved text is written back into a scene.
        self._prompt_component_store = prompt_component_store
        self.async_selection_resolver: Any = None
        self._scope: ScopeContext | None = None
        self._services: dict[tuple[str, str, str, str, int], SequenceService] = {}
        self._scope_contexts: dict[tuple[str, str, str, str, int], ScopeContext] = {}
        self._scope_locks: dict[tuple[str, str, str, str, int], asyncio.Lock] = {}
        self._scope_lock = asyncio.Lock()
        self._service = SequenceService(
            selection_resolver=selection_resolver,
            run_queue_hook=run_queue_hook,
            async_run_queue_hook=self._queue_existing_run if run_store is not None and run_queue_hook is None else None,
            async_run_reconcile_hook=self._reconcile_existing_run if run_store is not None else None,
            async_run_discovery_hook=self._discover_missing_runs if run_store is not None else None,
            async_prompt_component_resolver=self._resolve_prompt_component_binding if prompt_component_store is not None else None,
        )
        self._loaded: set[tuple[str, str, str, str, int]] = set()

    @property
    def selection_resolver(self) -> Any:
        return self._service.selection_resolver

    @selection_resolver.setter
    def selection_resolver(self, value: Any) -> None:
        self._service.selection_resolver = value
        for service in self._services.values():
            service.selection_resolver = value

    @property
    def run_queue_hook(self) -> Any:
        return self._service.run_queue_hook

    @run_queue_hook.setter
    def run_queue_hook(self, value: Any) -> None:
        self._service.run_queue_hook = value
        for service in self._services.values():
            service.run_queue_hook = value

    @property
    def selection_resolver_async(self) -> Any:
        return self.async_selection_resolver

    @selection_resolver_async.setter
    def selection_resolver_async(self, value: Any) -> None:
        self.async_selection_resolver = value
        self._service.async_selection_resolver = value
        for service in self._services.values():
            service.async_selection_resolver = value

    @property
    def prompt_component_store(self) -> Any:
        """Optional scoped Prompt Component identity/revision store."""

        return self._prompt_component_store

    @prompt_component_store.setter
    def prompt_component_store(self, value: Any) -> None:
        self._prompt_component_store = value
        # Existing scope views are uncommon before application startup, but
        # updating them here keeps tests/long-lived hosts correct when the
        # optional Prompt Program store is attached after construction.
        for key, service in self._services.items():
            scope = self._scope_contexts.get(key)
            if scope is not None:
                service.async_prompt_component_resolver = self._scoped_prompt_component_resolver(scope) if value is not None else None

    def _scoped_prompt_component_resolver(self, scope: ScopeContext):
        """Build a resolver closure for one authenticated Sequence scope."""

        async def resolve(binding: Mapping[str, Any]) -> Any:
            store = self._prompt_component_store
            if store is None:
                return None
            source = dict(binding or {})
            revision_id = str(
                source.get("component_revision_id")
                or source.get("componentRevisionId")
                or source.get("revision_id")
                or source.get("revisionId")
                or ""
            ).strip()
            component_id = str(source.get("component_id") or source.get("componentId") or "").strip()
            try:
                if revision_id:
                    getter = getattr(store, "get_component_revision", None)
                    if callable(getter):
                        result = getter(scope, revision_id)
                        result = await result if inspect.isawaitable(result) else result
                        if result is not None and component_id:
                            resolved_id = getattr(result, "component_id", None)
                            if resolved_id is None and isinstance(result, Mapping):
                                resolved_id = result.get("component_id") or result.get("componentId")
                            if resolved_id and str(resolved_id) != component_id:
                                return None
                        return result
                if component_id:
                    getter = getattr(store, "get_latest_component_revision", None)
                    if callable(getter):
                        result = getter(scope, component_id)
                        return await result if inspect.isawaitable(result) else result
            except LookupError:
                return None
            return None

        return resolve

    async def _resolve_prompt_component_binding(self, binding: Mapping[str, Any]) -> Any:
        """Resolve a binding for the currently scope-bound facade."""

        if self._scope is None:
            return None
        return await self._scoped_prompt_component_resolver(self._scope)(binding)

    def for_scope(self, scope: ScopeContext) -> "PostgresSequenceService":
        view = PostgresSequenceService.__new__(PostgresSequenceService)
        view.session_factory = self.session_factory
        view.run_store = self.run_store
        view.core_store = self.core_store
        view.run_request_enricher = self.run_request_enricher
        view._prompt_component_store = self._prompt_component_store
        view.async_selection_resolver = self.async_selection_resolver
        view._scope = scope
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
        service = self._services.get(key)
        if service is None:
            service = SequenceService(
                selection_resolver=self.selection_resolver,
                run_queue_hook=self.run_queue_hook,
                async_run_queue_hook=view._queue_existing_run if self.run_store is not None and self.run_queue_hook is None else None,
                async_selection_resolver=self.async_selection_resolver,
                async_run_reconcile_hook=view._reconcile_existing_run if self.run_store is not None else None,
                async_run_discovery_hook=view._discover_missing_runs if self.run_store is not None else None,
                async_prompt_component_resolver=view._resolve_prompt_component_binding if self._prompt_component_store is not None else None,
            )
            self._services[key] = service
        view._service = service
        view._services = self._services
        view._scope_contexts = self._scope_contexts
        view._loaded = self._loaded
        view._scope_locks = self._scope_locks
        view._scope_lock = self._scope_locks.setdefault(key, asyncio.Lock())
        self._scope_contexts[key] = scope
        return view

    with_scope = for_scope
    bind_scope = for_scope

    async def _queue_existing_run(self, request: Any) -> Mapping[str, Any]:
        """Queue a Sequence Run on the caller's async event loop.

        The canonical Run store owns the durable ID.  The provisional
        ``SceneRunRequest.run_id`` is intentionally removed from the request
        digest so a retry after a Canvas-persist crash can replay the same
        operation without an idempotency conflict.
        """
        if self.run_store is None:
            return {"run_id": request.run_id, "status": "queued"}
        scope = self._require_scope()
        payload = request.to_request_dict() if hasattr(request, "to_request_dict") else dict(request)
        # 下のenricherはImage Generateのcanonical projection
        # （解決済みprompt/settings/selection）を追加できるが、既存Sequenceの
        # receiptを別対象へ向けてはいけない。aggregate/run identityは不変の
        # SceneRunRequestから固定し、enrichmentはsemantic/provider項目だけに
        # 適用する。
        sequence_identity = {
            key: getattr(request, key, payload.get(key))
            for key in (
                "scenario_id",
                "scene_id",
                "scene_ordinal",
                "idempotency_key",
                "regeneration_of_run_id",
            )
            if getattr(request, key, payload.get(key)) is not None
        }
        payload.pop("run_id", None)
        payload.update({"output_kind": "image", "purpose": "image_generation", "scenario_id": request.scenario_id, "scene_id": request.scene_id})
        if getattr(request, "executor_kind", None) == "remote_image":
            payload.setdefault("provider_id", request.provider_id)
            payload.setdefault("model_id", request.provider_model_id)
            if request.external_model_id:
                payload.setdefault("novelai_api_model_id", request.external_model_id)
        if self.run_request_enricher is not None:
            enriched = self.run_request_enricher(request, scope)
            if inspect.isawaitable(enriched):
                enriched = await enriched
            if isinstance(enriched, Mapping):
                payload.update(dict(enriched))
        # 任意adapter hookの後にidentityを復元する。特に
        # ``idempotency_key``をSequenceのcanonical operation keyへ揃え続け、
        # provider固有prepareが広いenvelopeを返してもRunStoreのreplay/receipt
        # lookupを同じ対象に保つ。
        payload.update(sequence_identity)
        # An enricher is allowed to add canonical fields, but never to restore
        # a provisional request ID to the idempotency digest.
        payload.pop("run_id", None)
        result = await self.run_store.create_run(scope, payload, idempotency_key=request.idempotency_key, enqueue=True)
        run = result.run if hasattr(result, "run") else result
        status = getattr(getattr(run, "status", None), "value", getattr(run, "status", "queued"))
        output_version_ids = _run_output_version_ids(run)
        return {
            "run_id": getattr(run, "run_id", request.run_id),
            "status": str(status),
            **_canonical_run_projection(payload),
            **({"output_version_ids": list(output_version_ids)} if output_version_ids else {}),
        }

    async def _reconcile_existing_run(self, idempotency_key: str, *, saved_run: Any = None) -> Mapping[str, Any] | None:
        """Return a durable Run receipt before live catalog resolution.

        This is the restart seam: when Canvas persistence was interrupted
        after Run commit, a later retry can reattach the canonical Run even if
        live model/workflow capability discovery has changed meanwhile.
        """
        if self.run_store is None:
            return None
        scope = self._require_scope()
        if saved_run is not None:
            value = self.run_store.get_run(scope, saved_run.run_id)
        else:
            method = getattr(self.run_store, "get_run_by_idempotency", None)
            if not callable(method):
                return None
            value = method(scope, idempotency_key)
        if inspect.isawaitable(value):
            value = await value
        run = getattr(value, "run", value)
        if run is None:
            if saved_run is not None:
                raise ScopeViolation("saved sequence Run not found")
            return None
        status = getattr(getattr(run, "status", None), "value", getattr(run, "status", "queued"))
        request_payload = getattr(run, "request_json", None)
        return {
            "run_id": getattr(run, "run_id", None),
            "status": str(status),
            "request_digest": getattr(run, "request_digest", None),
            "request_json": request_payload,
            **_canonical_run_projection(request_payload),
            "output_version_ids": list(_run_output_version_ids(run)),
            "output_asset_ids": list(getattr(run, "output_asset_ids", ()) or ()),
        }

    async def _discover_missing_runs(self, sequence_id: str) -> list[dict[str, Any]]:
        """List canonical Runs of this sequence that item history may miss.

        The Run store is the durable authority for queued Runs.  A Run
        committed there but never projected into ``item.runs`` (for example
        when the projection save failed after the Run commit) is returned
        here so the refresh path can reattach it through the formal
        Sequence update.  Only Runs whose stored request names this
        sequence and one of its items are returned; a Run queued to a
        bare page id never becomes item history.

        The scan goes through the store's sequence-scoped boundary
        (``list_runs_for_sequence``) so the database filters by scope,
        scenario and item inside the query instead of streaming the
        whole project.  Stores without that boundary fall back to
        cursor pagination over ``list_runs``; the fallback walks every
        page (bounded page size, no total cap) so a Run older than any
        fixed scan window is still found.
        """

        if self.run_store is None:
            return []
        scope = self._require_scope()
        sequence = self._service.get(str(sequence_id))
        if sequence is None:
            return []
        item_ids = {str(item.item_id) for item in getattr(sequence, "items", None) or []}
        if not item_ids:
            return []
        scenario = str(getattr(sequence, "scenario_id", None) or sequence.id)
        candidates: list[dict[str, Any]] = []
        for run in await _list_sequence_runs(self.run_store, scope, scenario, item_ids):
            request_json = getattr(run, "request_json", None)
            if not isinstance(request_json, Mapping):
                continue
            if str(request_json.get("scenario_id") or "") != scenario:
                continue
            if str(request_json.get("scene_id") or "") not in item_ids:
                continue
            status = getattr(getattr(run, "status", None), "value", getattr(run, "status", "queued"))
            candidates.append(
                {
                    "run_id": getattr(run, "run_id", None),
                    "status": str(status),
                    "request_digest": getattr(run, "request_digest", None),
                    "request_json": request_json,
                    **_canonical_run_projection(request_json),
                    "output_version_ids": list(_run_output_version_ids(run)),
                    "output_asset_ids": list(getattr(run, "output_asset_ids", ()) or ()),
                }
            )
        return candidates

    async def _validate_reference_payload(self, scope: ScopeContext, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve and canonicalize typed Storyboard references before writing.

        Resolvers are the authority for checksums and OutputVersion→Asset
        links.  The returned copy fills omitted canonical fields so later
        generation can derive input assets without re-querying mutable legacy
        payloads; the caller's Mapping is never mutated in place.
        """

        candidate: dict[str, Any] = copy.deepcopy(dict(payload))
        item_key = "items" if isinstance(candidate.get("items"), (list, tuple)) else None
        if item_key is None:
            return candidate
        items = list(candidate[item_key])
        normalized_items: list[Any] = []
        for raw_item in items:
            if not isinstance(raw_item, Mapping):
                normalized_items.append(raw_item)
                continue
            item_copy = copy.deepcopy(dict(raw_item))
            if not any(key in item_copy for key in ("overrides", "item_overrides", "itemOverrides")):
                # A sparse PATCH must not synthesize empty overrides: the
                # domain merge preserves existing adoption and scene controls.
                normalized_items.append(item_copy)
                continue
            overrides_value = item_copy.get("overrides") or item_copy.get("item_overrides") or item_copy.get("itemOverrides") or {}
            if not isinstance(overrides_value, Mapping):
                normalized_items.append(item_copy)
                continue
            overrides = copy.deepcopy(dict(overrides_value))
            bindings = overrides.get("storyboard_reference_bindings") or ()
            if not isinstance(bindings, (list, tuple)):
                normalized_items.append(item_copy)
                continue
            normalized_bindings: list[dict[str, Any]] = []
            for binding in bindings:
                if not isinstance(binding, Mapping):
                    raise ScopeViolation("Storyboard references must be typed objects")
                binding_copy = copy.deepcopy(dict(binding))
                source_type = str(binding.get("source_type") or binding.get("sourceType") or "").strip()
                source_id = str(binding.get("source_id") or binding.get("sourceId") or "").strip()
                # Generic Core assets include video/audio as well as images.
                # Prefer that scoped catalog whenever it is injected; the
                # legacy Run resolver remains the compatibility path only for
                # callers that do not provide Core.
                if source_type == "asset" and self.core_store is not None:
                    resolver = getattr(self.core_store, "get_asset", None)
                    require_scope_metadata = True
                else:
                    resolver_name = "resolve_asset_metadata" if source_type == "asset" else "resolve_output_version_reference" if source_type == "output_version" else ""
                    resolver = getattr(self.run_store, resolver_name, None) if self.run_store is not None and resolver_name else None
                    require_scope_metadata = False
                if not callable(resolver):
                    raise ScopeViolation("Storyboard reference resolver is unavailable")
                resolved = resolver(scope, source_id)
                if inspect.isawaitable(resolved):
                    resolved = await resolved
                if resolved is None:
                    raise ScopeViolation("Storyboard reference is outside current scope")
                if isinstance(resolved, Mapping):
                    actual_checksum_value = resolved.get("checksum") or resolved.get("asset_checksum") or resolved.get("source_checksum") or resolved.get("sourceChecksum")
                    actual_asset_id_value = resolved.get("asset_id") or resolved.get("assetId")
                    actual_workspace_id = resolved.get("workspace_id") or resolved.get("workspaceId")
                    actual_project_id = resolved.get("project_id") or resolved.get("projectId")
                    actual_state_value = resolved.get("state")
                    actual_mime_value = resolved.get("mime_type") or resolved.get("mimeType")
                    actual_output_version_value = resolved.get("output_version_id") or resolved.get("outputVersionId")
                else:
                    actual_checksum_value = getattr(resolved, "checksum", None) or getattr(resolved, "asset_checksum", None) or getattr(resolved, "source_checksum", None) or getattr(resolved, "sourceChecksum", None)
                    actual_asset_id_value = getattr(resolved, "asset_id", None) or getattr(resolved, "assetId", None)
                    actual_workspace_id = getattr(resolved, "workspace_id", None) or getattr(resolved, "workspaceId", None)
                    actual_project_id = getattr(resolved, "project_id", None) or getattr(resolved, "projectId", None)
                    actual_state_value = getattr(resolved, "state", None)
                    actual_mime_value = getattr(resolved, "mime_type", None) or getattr(resolved, "mimeType", None)
                    actual_output_version_value = getattr(resolved, "output_version_id", None) or getattr(resolved, "outputVersionId", None)
                actual_checksum = str(actual_checksum_value or "").strip()
                actual_asset_id = str(actual_asset_id_value or "").strip()
                if not actual_checksum:
                    raise ScopeViolation("Storyboard reference checksum is unavailable")
                if source_type == "asset":
                    if actual_asset_id != source_id:
                        raise ScopeViolation("Storyboard reference asset identity does not match the scoped source")
                    if require_scope_metadata and not re.fullmatch(r"[0-9a-f]{64}", actual_checksum):
                        raise ScopeViolation("Storyboard reference checksum is unavailable")
                    actual_state = getattr(actual_state_value, "value", actual_state_value)
                    if actual_state is not None and str(actual_state) != "ready":
                        raise ValueError("Storyboard reference asset is not ready")
                    # Generic Core references may point at image, video, or
                    # audio assets only.  Unknown/application MIME values are
                    # rejected before they can enter durable Storyboard state.
                    if require_scope_metadata:
                        actual_mime = str(actual_mime_value or "").strip().lower()
                        if not re.fullmatch(r"(?:image|video|audio)/[A-Za-z0-9][A-Za-z0-9.+_-]*", actual_mime):
                            raise ValueError("Storyboard reference asset MIME type is unsupported")
                    if require_scope_metadata and (
                        not isinstance(actual_workspace_id, str)
                        or not isinstance(actual_project_id, str)
                    ):
                        raise ScopeViolation("Storyboard reference asset scope is unavailable")
                    if actual_workspace_id is not None and str(actual_workspace_id) != str(scope.workspace_id):
                        raise ScopeViolation("Storyboard reference is outside current scope")
                    if actual_project_id is not None and str(actual_project_id) != str(scope.project_id):
                        raise ScopeViolation("Storyboard reference is outside current scope")
                elif source_type == "output_version" and not actual_asset_id:
                    raise ScopeViolation("Storyboard output binding asset identity is unavailable")
                elif source_type == "output_version" and actual_output_version_value is not None and str(actual_output_version_value) != source_id:
                    raise ScopeViolation("Storyboard output binding identity does not match the scoped source")
                elif source_type not in {"asset", "output_version"}:
                    raise ScopeViolation("Storyboard reference type is unsupported")
                pinned_checksum = str(binding.get("source_checksum") or binding.get("sourceChecksum") or "").strip()
                pinned_asset_id = str(binding.get("asset_id") or binding.get("assetId") or "").strip()
                if pinned_checksum and actual_checksum != pinned_checksum:
                    raise ScopeViolation("Storyboard reference checksum does not match the scoped source")
                if pinned_asset_id and actual_asset_id != pinned_asset_id:
                    raise ScopeViolation("Storyboard output binding does not match the scoped asset")
                # Canonical snake_case fields are deliberately written even
                # when the browser supplied camelCase aliases.
                binding_copy["source_type"] = source_type
                binding_copy["source_id"] = source_id
                binding_copy["source_checksum"] = pinned_checksum or actual_checksum
                if actual_asset_id:
                    binding_copy["asset_id"] = pinned_asset_id or actual_asset_id
                normalized_bindings.append(binding_copy)
            overrides["storyboard_reference_bindings"] = normalized_bindings
            item_copy["overrides"] = overrides
            normalized_items.append(item_copy)
        candidate[item_key] = normalized_items
        return candidate

    def _require_scope(self, scope: ScopeContext | None = None) -> ScopeContext:
        current = scope or self._scope
        if current is None or current.project_id is None:
            raise ScopeViolation("Sequence requires a project scope")
        return current

    def _require_write(self, scope: ScopeContext | None = None) -> ScopeContext:
        current = self._require_scope(scope)
        if not current.can_write() and current.role.value != "worker":
            raise ScopeViolation("Sequence mutation requires editor access")
        return current

    @staticmethod
    def _marker(graph_json: Any) -> tuple[str, str, dict[str, Any]] | None:
        if not isinstance(graph_json, Mapping):
            return None
        for raw_node in graph_json.get("nodes", ()):
            if not isinstance(raw_node, Mapping):
                continue
            payload = raw_node.get("payload")
            if not isinstance(payload, Mapping):
                continue
            for kind, key in (
                ("generation_sequence", "id"),
                ("generation_sequence_template", "id"),
            ):
                value = payload.get(kind)
                if isinstance(value, Mapping) and isinstance(value.get(key), str):
                    return kind, str(value[key]), dict(value)
        return None

    @staticmethod
    def _projection_rank(kind: str, canvas: Any, revision: Any) -> tuple[int, str, int, str]:
        """Choose the newest canonical projection without row-order reliance."""

        priority = 0
        updated_at = getattr(canvas, "updated_at", None)
        if isinstance(updated_at, datetime):
            updated = updated_at.isoformat()
        else:
            updated = str(updated_at or "")
        return (
            priority,
            updated,
            int(getattr(revision, "revision", 0) or 0),
            str(getattr(canvas, "id", "") or ""),
        )

    @staticmethod
    def _sequence_projection(kind: str, marker_id: str, payload: Mapping[str, Any]) -> SequenceSnapshot:
        if kind != "generation_sequence":
            raise SequenceError("unsupported Sequence marker")
        source = dict(payload)
        # The creation receipt is server-owned Canvas metadata, not part of
        # the public Sequence snapshot.
        source.pop(_SEQUENCE_CREATION_RECEIPT_KEY, None)
        source.pop("operation_idempotency_key", None)
        return normalize_sequence(source)

    @staticmethod
    def _template_projection(payload: Mapping[str, Any]) -> SequenceTemplate:
        source = dict(payload)
        # Receipts live only in the server-owned Canvas envelope.  Strip the
        # marker before validating the public template model.
        source.pop(_SEQUENCE_CREATION_RECEIPT_KEY, None)
        source.pop("operation_idempotency_key", None)
        return SequenceTemplate.model_validate(source)

    async def _rows(self, scope: ScopeContext) -> list[tuple[Any, Any]]:
        from sqlalchemy import and_, func, select

        from .models import Canvas, CanvasRevision

        # Canvasごとの最新revisionだけを1クエリで読む。(canvas_id, revision) は
        # 一意なので、以前のCanvas単位 ORDER BY revision DESC の先頭と同じ行になる。
        # Canvas単位に全revisionを取得するN+1は、大きな graph_json を数千行読んでいた。
        latest = (
            select(CanvasRevision.canvas_id, func.max(CanvasRevision.revision).label("revision"))
            .where(CanvasRevision.workspace_id == scope.workspace_id, CanvasRevision.project_id == scope.project_id)
            .group_by(CanvasRevision.canvas_id)
            .subquery()
        )
        predicates = [Canvas.workspace_id == scope.workspace_id, Canvas.project_id == scope.project_id]
        if scope.role.value not in {"owner", "admin", "worker"}:
            predicates.append(Canvas.principal_id == scope.principal_id)
        statement = (
            select(Canvas, CanvasRevision)
            .join(latest, latest.c.canvas_id == Canvas.id)
            .join(CanvasRevision, and_(
                CanvasRevision.canvas_id == Canvas.id,
                CanvasRevision.revision == latest.c.revision,
                CanvasRevision.workspace_id == scope.workspace_id,
                CanvasRevision.project_id == scope.project_id,
            ))
            .where(*predicates)
            .order_by(Canvas.updated_at, Canvas.id)
        )
        async with self.session_factory() as session:
            return [(canvas, revision) for canvas, revision in (await session.execute(statement)).all()]

    async def _load_scope(self, scope: ScopeContext) -> None:
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", scope.role.value, int(scope.policy_version))
        rows = await self._rows(scope)
        sequence_candidates: dict[str, tuple[tuple[int, str, int, str], str, SequenceSnapshot]] = {}
        template_candidates: dict[str, tuple[tuple[int, str, int, str], SequenceTemplate]] = {}
        for canvas, revision in rows:
            marker = self._marker(getattr(revision, "graph_json", {}))
            if marker is None:
                continue
            kind, marker_id, payload = marker
            if kind == "generation_sequence":
                try:
                    projected = self._sequence_projection(kind, marker_id, payload)
                    rank = self._projection_rank(kind, canvas, revision)
                    current = sequence_candidates.get(projected.id)
                    if current is None or rank > current[0]:
                        sequence_candidates[projected.id] = (rank, kind, projected)
                except (TypeError, ValueError):
                    continue
            elif kind == "generation_sequence_template":
                try:
                    # Creation receipts are server-owned envelope metadata,
                    # never part of the public SequenceTemplate DTO.
                    template_payload = dict(payload)
                    template_payload.pop(_SEQUENCE_CREATION_RECEIPT_KEY, None)
                    template_payload.pop("operation_idempotency_key", None)
                    template = SequenceTemplate.model_validate(template_payload)
                    rank = self._projection_rank(kind, canvas, revision)
                    current = template_candidates.get(template.id)
                    if current is None or rank > current[0]:
                        template_candidates[template.id] = (rank, template)
                except (TypeError, ValueError):
                    continue

        for _rank, _kind, projected in sequence_candidates.values():
            loaded = self._service.store.save_sequence(projected)
            try:
                refreshed = await self._service.refresh_runs_async(loaded.id)
                if refreshed.revision != loaded.revision:
                    await self._persist(
                        scope,
                        "generation_sequence",
                        refreshed.id,
                        refreshed.title or "Sequence",
                        refreshed.model_dump(mode="json"),
                        await self._find(scope, "generation_sequence", refreshed.id),
                        **self._persist_kwargs(expected_sequence_revision=loaded.revision),
                    )
            except Exception as exc:
                # Refresh writes are best-effort projections.  If another
                # process advanced the canonical Canvas meanwhile, do not
                # leave a stale revision in the cache: the next mutation must
                # receive a typed CAS conflict rather than overwrite it.
                self._service.store.save_sequence(loaded)
                if isinstance(exc, (TypeError, ValueError)):
                    continue
                raise
        for _rank, template in template_candidates.values():
            self._service.store.save_template(template)
        self._loaded.add(key)

    async def _find(self, scope: ScopeContext, kind: str, marker_id: str) -> tuple[Any, Any] | None:
        match: tuple[tuple[int, str, int, str], Any, Any] | None = None
        for canvas, revision in await self._rows(scope):
            marker = self._marker(getattr(revision, "graph_json", {}))
            if marker and marker[0] == kind and marker[1] == marker_id:
                rank = self._projection_rank(kind, canvas, revision)
                if match is None or rank > match[0]:
                    match = (rank, canvas, revision)
        return (match[1], match[2]) if match is not None else None

    @staticmethod
    def _scope_salt(scope: ScopeContext) -> str:
        return ":".join((str(scope.principal_id), str(scope.workspace_id), str(scope.project_id or "")))

    async def _lock_creation_identity(
        self,
        session: Any,
        scope: ScopeContext,
        marker_id: str,
        creation_receipt: Mapping[str, str] | None,
        *,
        kind: str | None = None,
        lock_namespace: str | None = None,
    ) -> None:
        """Serialize one marker identity even before its canonical row exists."""
        try:
            bind = session.get_bind()
            dialect_name = str(getattr(getattr(bind, "dialect", None), "name", ""))
        except Exception:
            dialect_name = ""
        if dialect_name != "postgresql":
            return
        from sqlalchemy import text

        lock_identity = marker_id
        if creation_receipt is not None and lock_namespace is not None:
            lock_identity = f"{lock_namespace}:{creation_receipt.get('operation_idempotency_key', '')}"
        elif creation_receipt is not None and kind == "generation_sequence_template":
            lock_identity = f"{kind}:{creation_receipt.get('operation_idempotency_key', '')}"
        lock_key = f"sequence-create:{self._scope_salt(scope)}:{lock_identity}"
        # ``hashtextextended`` maps the bounded textual scope/key identity to
        # a signed bigint and is held until this transaction commits/rolls
        # back.  Unlike a row lock it also closes the empty-scope gap.
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"),
            {"lock_key": lock_key},
        )

    @staticmethod
    def _creation_receipt(revision: Any) -> Mapping[str, str] | None:
        marker = PostgresSequenceService._marker(getattr(revision, "graph_json", {}))
        if marker is None:
            return None
        raw = marker[2].get(_SEQUENCE_CREATION_RECEIPT_KEY)
        if not isinstance(raw, Mapping):
            return None
        key = str(raw.get("operation_idempotency_key") or "")
        digest = str(raw.get("request_digest") or "")
        if not key or not digest:
            return None
        return {"operation_idempotency_key": key, "request_digest": digest}

    async def _persist(
        self,
        scope: ScopeContext,
        kind: str,
        marker_id: str,
        title: str,
        payload: Mapping[str, Any],
        existing: tuple[Any, Any] | None = None,
        *,
        creation_receipt: Mapping[str, str] | None = None,
        expected_sequence_revision: int | None = None,
        creation_lock_namespace: str | None = None,
        session: Any = None,
    ) -> None:
        """Append one revision under a database-authoritative row lock.

        The semantic ``SequenceService`` cache is only an optimisation.  A
        process can race another API worker after both loaded the same
        revision, so this method locks the scoped Canvas headers, reloads the
        current pointer, and compares the revision that the caller edited
        before inserting a new immutable revision.  A stale writer receives a
        typed ``SequenceConflict`` rather than a unique-constraint 500.
        """

        from sqlalchemy import select

        from .canvas import CanvasGraph, CanvasNode
        from .models import Canvas, CanvasRevision

        safe_payload = _canvas_payload(copy.deepcopy(dict(payload)), kind=kind)

        async def write(active_session: Any) -> None:
            await self._lock_creation_identity(
                active_session,
                scope,
                marker_id,
                creation_receipt,
                kind=kind,
                lock_namespace=creation_lock_namespace,
            )
            # Lock every visible header in this scope in a stable order.  This
            # is intentionally stronger than the process-local asyncio lock:
            # independent API processes share the same PostgreSQL authority.
            predicates = [Canvas.workspace_id == scope.workspace_id, Canvas.project_id == scope.project_id]
            if scope.role.value not in {"owner", "admin", "worker"}:
                predicates.append(Canvas.principal_id == scope.principal_id)
            locked = (
                await active_session.scalars(
                    select(Canvas).where(*predicates).order_by(Canvas.id).with_for_update()
                )
            ).all()

            canvas = None
            previous = None
            if existing is not None:
                candidate = next((item for item in locked if str(getattr(item, "id", "")) == str(getattr(existing[0], "id", ""))), None)
                if candidate is None:
                    raise ScopeViolation("Sequence aggregate is outside the current scope")
                canvas = candidate
            else:
                # A deterministic idempotent create may have gained its
                # canonical Canvas after the caller's initial read. Resolve
                # it while the scope rows are locked instead of creating a
                # second marker.
                for candidate in locked:
                    current_id = getattr(candidate, "current_revision_id", None)
                    if not current_id:
                        continue
                    candidate_revision = await active_session.get(CanvasRevision, current_id)
                    if candidate_revision is None:
                        continue
                    marker = self._marker(getattr(candidate_revision, "graph_json", {}))
                    if creation_receipt is not None and kind == "generation_sequence_template":
                        stored_receipt = self._creation_receipt(candidate_revision)
                        if (
                            marker is not None
                            and marker[0] == kind
                            and stored_receipt is not None
                            and stored_receipt.get("operation_idempotency_key") == creation_receipt.get("operation_idempotency_key")
                            and marker[1] != marker_id
                        ):
                            conflict = SequenceConflict("template save idempotency key was reused with different content")
                            setattr(conflict, "code", "idempotency_conflict")
                            raise conflict
                    if marker and marker[0] == kind and marker[1] == marker_id:
                        if creation_receipt is not None:
                            stored_receipt = self._creation_receipt(candidate_revision)
                            if stored_receipt is not None:
                                if dict(stored_receipt) != dict(creation_receipt):
                                    conflict = SequenceConflict("sequence create idempotency key was reused with different content")
                                    setattr(conflict, "code", "idempotency_conflict")
                                    raise conflict
                                try:
                                    if kind == "generation_sequence_template":
                                        replay_template = self._template_projection(marker[2])
                                        raise _TemplateCreateReplay(replay_template)
                                    replay = self._sequence_projection(kind, marker_id, marker[2])
                                except _TemplateCreateReplay:
                                    raise
                                except (TypeError, ValueError) as exc:
                                    raise ScopeViolation("Sequence create receipt is invalid") from exc
                                raise _SequenceCreateReplay(replay)
                        canvas = candidate
                        break

            if canvas is None:
                canvas = Canvas(
                    id=opaque_id("cvs"),
                    principal_id=scope.principal_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    title=title[:240] or "Sequence",
                    brief="Generation Studio Sequence",
                    status="active",
                )
                active_session.add(canvas)
                await active_session.flush()
                previous = None
                revision_number = 0
            else:
                current_id = getattr(canvas, "current_revision_id", None)
                if current_id:
                    previous = await active_session.get(CanvasRevision, current_id)
                # A row may predate the mutable pointer. Fall back to the
                # caller's exact row only when it is still attached to the
                # locked header; otherwise the aggregate is corrupt.
                if previous is None and existing is not None:
                    previous = await active_session.get(CanvasRevision, existing[1].id)
                if previous is None:
                    raise ScopeViolation("Sequence current revision is missing")
                revision_number = int(getattr(previous, "revision", 0) or 0)
                marker = self._marker(getattr(previous, "graph_json", {}))
                stored_sequence_revision = revision_number
                if marker is not None and isinstance(marker[2].get("revision"), (int, str)):
                    try:
                        stored_sequence_revision = int(marker[2].get("revision"))
                    except (TypeError, ValueError):
                        stored_sequence_revision = revision_number
                if creation_receipt is not None:
                    stored_receipt = self._creation_receipt(previous)
                    if stored_receipt is not None:
                        if dict(stored_receipt) != dict(creation_receipt):
                            conflict = SequenceConflict("sequence create idempotency key was reused with different content")
                            setattr(conflict, "code", "idempotency_conflict")
                            raise conflict
                        try:
                            if kind == "generation_sequence_template":
                                replay_template = self._template_projection(marker[2] if marker is not None else {})
                                raise _TemplateCreateReplay(replay_template)
                            replay = self._sequence_projection(kind, marker_id, marker[2] if marker is not None else {})
                        except _TemplateCreateReplay:
                            raise
                        except (TypeError, ValueError) as exc:
                            raise ScopeViolation("Sequence create receipt is invalid") from exc
                        raise _SequenceCreateReplay(replay)
                if expected_sequence_revision is not None and expected_sequence_revision != stored_sequence_revision:
                    conflict = SequenceConflict("sequence changed; reload before saving")
                    setattr(conflict, "code", "sequence_revision_conflict")
                    raise conflict

            receipt = creation_receipt or self._creation_receipt(previous)
            if receipt is not None:
                safe_payload[_SEQUENCE_CREATION_RECEIPT_KEY] = dict(receipt)
            graph = CanvasGraph(
                nodes=(CanvasNode(
                    kind="storyboard",
                    title=title[:240] or "Sequence",
                    instruction="server-owned generation sequence",
                    payload={kind: safe_payload},
                ),),
                edges=(),
                groups=(),
            )
            graph_json = graph.model_dump(mode="json")
            revision = CanvasRevision(
                id=opaque_id("cvr"),
                principal_id=scope.principal_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                canvas_id=canvas.id,
                revision=revision_number + 1,
                parent_revision_id=getattr(previous, "id", None),
                graph_json=graph_json,
                change_summary_json=[kind],
                checksum=_checksum(graph_json),
                created_by="system",
                immutable=True,
            )
            active_session.add(revision)
            # The current-revision FK is immediate on PostgreSQL; flush the
            # immutable row before advancing the header pointer.
            await active_session.flush()
            canvas.title = title[:240] or "Sequence"
            canvas.status = "archived" if kind == "generation_sequence" and str(safe_payload.get("status")) == "archived" else "active"
            canvas.current_revision_id = revision.id
            canvas.current_revision_checksum = revision.checksum
            canvas.updated_at = datetime.now(timezone.utc)
            await active_session.flush()

        if session is None:
            async with self.session_factory() as active_session:
                try:
                    await write(active_session)
                    await active_session.commit()
                except BaseException:
                    rollback = getattr(active_session, "rollback", None)
                    if callable(rollback):
                        result = rollback()
                        if inspect.isawaitable(result):
                            await result
                    raise
        else:
            await write(session)

    async def list_sequences(self, *, include_archived: bool = False) -> list[SequenceSnapshot]:
        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.list_sequences(include_archived=include_archived)

    async def get(self, sequence_id: str) -> SequenceSnapshot | None:
        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.get(sequence_id)

    get_sequence = get

    async def has_schedule_child_history(self, parent_id: str, child_id: str, operation_key: str) -> bool:
        """同一scopeの親不変revisionに保存されたchild関係だけを照合する。"""
        from sqlalchemy import text

        scope = self._require_scope()
        query = text("""
            WITH parent AS (
                SELECT c.id, c.workspace_id, c.project_id
                FROM canvases c
                JOIN LATERAL (
                    SELECT graph_json, revision FROM canvas_revisions
                    WHERE canvas_id = c.id AND workspace_id = c.workspace_id
                      AND project_id = c.project_id ORDER BY revision DESC LIMIT 1
                ) latest ON TRUE
                CROSS JOIN LATERAL jsonb_array_elements(latest.graph_json->'nodes') n
                WHERE c.workspace_id = :workspace_id AND c.project_id = :project_id
                  AND (:privileged OR c.principal_id = :principal_id)
                  AND n#>>'{payload,generation_sequence,id}' = :parent_id
                ORDER BY c.updated_at DESC, latest.revision DESC, c.id DESC LIMIT 1
            )
            SELECT EXISTS (
                SELECT 1 FROM parent c
                JOIN canvas_revisions r ON r.canvas_id = c.id
                  AND r.workspace_id = c.workspace_id AND r.project_id = c.project_id
                CROSS JOIN LATERAL jsonb_array_elements(r.graph_json->'nodes') n
                WHERE r.immutable IS TRUE
                  AND n#>>'{payload,generation_sequence,id}' = :parent_id
                  AND n#>>'{payload,generation_sequence,provenance,storyboard_automation,schedule,child_sequence_id}' = :child_id
                  AND n#>>'{payload,generation_sequence,provenance,storyboard_automation,schedule,child_operation_idempotency_key}' = :operation_key
            )
        """)
        async with self.session_factory() as session:
            return bool(await session.scalar(query, {
                "workspace_id": scope.workspace_id, "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "privileged": scope.role.value in {"owner", "admin", "worker"},
                "parent_id": parent_id, "child_id": child_id, "operation_key": operation_key,
            }))

    async def get_sequence_origin(self, sequence_id: str) -> dict[str, Any] | None:
        """Sequenceの不変creator、workspace、project、creation_receiptを取得する。"""
        scope = self._require_scope()
        pair = await self._find(scope, "generation_sequence", sequence_id)
        if pair is None:
            return None
        canvas, revision = pair
        from sqlalchemy import select
        from .models import CanvasRevision

        async with self.session_factory() as session:
            initial = await session.scalar(
                select(CanvasRevision).where(
                    CanvasRevision.canvas_id == canvas.id,
                    CanvasRevision.workspace_id == scope.workspace_id,
                    CanvasRevision.project_id == scope.project_id,
                    CanvasRevision.immutable.is_(True),
                ).order_by(CanvasRevision.revision.asc()).limit(1)
            )
        marker = self._marker(getattr(initial, "graph_json", {}))
        receipt = None
        if marker and marker[0] == "generation_sequence" and marker[1] == sequence_id:
            receipt = self._creation_receipt(initial)
        return {
            "creator_principal_id": getattr(canvas, "principal_id", None),
            "workspace_id": getattr(canvas, "workspace_id", None),
            "project_id": getattr(canvas, "project_id", None),
            "creation_receipt": receipt,
        }

    @staticmethod
    def _sequence_materially_changed(before: SequenceSnapshot | None, after: SequenceSnapshot | None) -> bool:
        """Detect a durable mutation before attempting partial persistence.

        A failed stale-CAS mutation can leave a projected legacy sequence in
        the in-memory store even though no edit was accepted.  Persisting that
        unchanged projection would create a misleading canonical marker and
        hide subsequent legacy changes.  Compare both the revision and the
        complete semantic payload so only an accepted (or partially accepted)
        mutation is copied on write.
        """

        if before is None or after is None:
            return False
        return before.revision != after.revision or before.model_dump(mode="json") != after.model_dump(mode="json")

    def _persist_kwargs(
        self,
        *,
        creation_receipt: Mapping[str, str] | None = None,
        expected_sequence_revision: int | None = None,
        creation_lock_namespace: str | None = None,
    ) -> dict[str, Any]:
        """Keep lightweight test doubles compatible with the persistence seam."""

        kwargs: dict[str, Any] = {}
        try:
            parameters = inspect.signature(self._persist).parameters.values()
            accepts_var_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters)
            names = {parameter.name for parameter in parameters}
        except (TypeError, ValueError):
            accepts_var_kwargs = True
            names = set()
        if accepts_var_kwargs or "creation_receipt" in names:
            if creation_receipt is not None:
                kwargs["creation_receipt"] = creation_receipt
        if accepts_var_kwargs or "expected_sequence_revision" in names:
            if expected_sequence_revision is not None:
                kwargs["expected_sequence_revision"] = expected_sequence_revision
        if accepts_var_kwargs or "creation_lock_namespace" in names:
            if creation_lock_namespace is not None:
                kwargs["creation_lock_namespace"] = creation_lock_namespace
        return kwargs

    async def _mutate(self, scope: ScopeContext, method: str, *args: Any, **kwargs: Any) -> SequenceSnapshot:
        creation_receipt = kwargs.pop("_creation_receipt", None)
        resolved_create_selection = kwargs.pop("_resolved_create_selection", None)
        creation_lock_namespace: str | None = None
        async with self._scope_lock:
            await self._load_scope(scope)
            sequence_id = str(args[0]) if args and method != "create" else ""
            before = self._service.get(sequence_id) if sequence_id else None
            store = self._service.store
            known_sequence_ids = set(getattr(store, "sequences", {}))
            known_sequences = {
                sequence_id: sequence.model_copy(deep=True)
                for sequence_id, sequence in getattr(store, "sequences", {}).items()
            }
            known_creation_receipts = dict(getattr(store, "creation_receipts", {}) or {})
            known_template_receipts = dict(getattr(store, "template_creation_receipts", {}) or {})
            known_instantiation_receipts = dict(getattr(store, "template_instantiation_receipts", {}) or {})

            def restore_local_cache() -> None:
                """Undo an uncommitted domain projection after Canvas failure."""

                sequences = getattr(store, "sequences", None)
                if isinstance(sequences, dict):
                    for aggregate_id in tuple(sequences):
                        if aggregate_id not in known_sequence_ids:
                            sequences.pop(aggregate_id, None)
                    for aggregate_id, snapshot in known_sequences.items():
                        sequences[aggregate_id] = snapshot.model_copy(deep=True)
                receipts = getattr(store, "creation_receipts", None)
                if isinstance(receipts, dict):
                    receipts.clear()
                    receipts.update(known_creation_receipts)
                template_receipts = getattr(store, "template_creation_receipts", None)
                if isinstance(template_receipts, dict):
                    template_receipts.clear()
                    template_receipts.update(known_template_receipts)
                instantiation_receipts = getattr(store, "template_instantiation_receipts", None)
                if isinstance(instantiation_receipts, dict):
                    instantiation_receipts.clear()
                    instantiation_receipts.update(known_instantiation_receipts)

            try:
                original_resolver = self._service.selection_resolver
                if resolved_create_selection is not None:
                    self._service.selection_resolver = {
                        str(args[0].get("image_model_selection_id") or ""): resolved_create_selection
                    }
                try:
                    result = getattr(self._service, method)(*args, **kwargs)
                    if inspect.isawaitable(result):
                        result = await result
                finally:
                    self._service.selection_resolver = original_resolver
            except _SequenceCreateReplay as replay:
                self._service.store.save_sequence(replay.sequence)
                return replay.sequence
            except _TemplateCreateReplay as replay:
                self._service.store.save_template(replay.template)
                # This branch is only reachable if a future mutation routes
                # template persistence through _mutate; keep the signal typed
                # rather than leaking receipt metadata through a Sequence DTO.
                return replay.template  # type: ignore[return-value]
            except Exception:
                # generate_all commits each successful item into the scoped cache
                # before queueing the next one. Persist that partial receipt when
                # a later item fails, then re-raise the original error.
                partial = self._service.get(sequence_id) if sequence_id else None
                if method in {"generate_all", "generate_all_async"} and self._sequence_materially_changed(before, partial):
                    try:
                        await self._persist(
                            scope,
                            "generation_sequence",
                            partial.id,
                            partial.title or "Sequence",
                            partial.model_dump(mode="json"),
                            await self._find(scope, "generation_sequence", partial.id),
                            **self._persist_kwargs(expected_sequence_revision=before.revision if before is not None else None),
                        )
                    except Exception:
                        restore_local_cache()
                        raise
                raise
            # A no-op lifecycle call (archive an already archived Storyboard,
            # restore an active one) must not append a synthetic revision.
            if before is not None and result.revision == before.revision and result.model_dump(mode="json") == before.model_dump(mode="json"):
                return result
            # ``duplicate_sequence`` returns the durable winner directly when
            # its operation key is replayed.  That is a read of an existing
            # aggregate, not a new revision to append to the duplicate.
            if method == "duplicate_sequence" and result.id in known_sequence_ids:
                return result
            if method == "instantiate_template" and kwargs.get("operation_idempotency_key"):
                operation_key = str(kwargs["operation_idempotency_key"])
                template_id = str(args[0]) if args else ""
                creation_lock_namespace = "template-instantiate"
                creation_receipt = {
                    "operation_idempotency_key": operation_key,
                    "request_digest": _template_instantiation_digest(template_id, result),
                }
                # A retry in a fresh process can already have a committed
                # Canvas revision while this adapter's in-memory cache was
                # rebuilt.  Replay it without appending a duplicate revision;
                # _persist repeats the same check under its advisory lock for
                # the concurrent empty-scope race.
                existing_ref = await self._find(scope, "generation_sequence", result.id)
                if existing_ref is not None:
                    stored_receipt = self._creation_receipt(existing_ref[1])
                    if stored_receipt is not None:
                        if dict(stored_receipt) != creation_receipt:
                            conflict = SequenceConflict("template instantiate idempotency key was reused with different content")
                            setattr(conflict, "code", "idempotency_conflict")
                            restore_local_cache()
                            raise conflict
                        marker = self._marker(getattr(existing_ref[1], "graph_json", {}))
                        if marker is not None:
                            replay = self._sequence_projection(marker[0], marker[1], marker[2])
                            self._service.store.save_sequence(replay)
                            return replay
            if method == "duplicate_sequence" and kwargs.get("operation_idempotency_key"):
                creation_receipt = {
                    "operation_idempotency_key": str(kwargs["operation_idempotency_key"]),
                    "request_digest": _sequence_creation_digest(result),
                }
            persist_args = (
                scope,
                "generation_sequence",
                result.id,
                result.title or "Sequence",
                result.model_dump(mode="json"),
                await self._find(scope, "generation_sequence", result.id),
            )
            if creation_receipt is None:
                try:
                    await self._persist(
                        *persist_args,
                        **self._persist_kwargs(expected_sequence_revision=before.revision if before is not None else 0),
                    )
                except _SequenceCreateReplay as replay:
                    self._service.store.save_sequence(replay.sequence)
                    return replay.sequence
                except Exception:
                    restore_local_cache()
                    raise
            else:
                try:
                    await self._persist(
                        *persist_args,
                        **self._persist_kwargs(
                            creation_receipt=creation_receipt,
                            expected_sequence_revision=before.revision if before is not None else 0,
                            creation_lock_namespace=creation_lock_namespace,
                        ),
                    )
                except _SequenceCreateReplay as replay:
                    self._service.store.save_sequence(replay.sequence)
                    return replay.sequence
                except Exception:
                    restore_local_cache()
                    raise
            return result

    async def create(self, payload: Mapping[str, Any], *, operation_idempotency_key: str | None = None) -> SequenceSnapshot:
        scope = self._require_write()
        source = await self._validate_reference_payload(scope, payload)
        async def resolve_create_selection() -> Any:
            if self.async_selection_resolver is None:
                return None
            value = self.async_selection_resolver(str(source.get("image_model_selection_id") or ""))
            return await value if inspect.isawaitable(value) else value
        payload_operation_key = source.pop("operation_idempotency_key", None)
        if operation_idempotency_key is not None and payload_operation_key is not None and str(operation_idempotency_key) != str(payload_operation_key):
            conflict = SequenceConflict("operation_idempotency_key differs between payload and argument")
            setattr(conflict, "code", "idempotency_conflict")
            raise conflict
        operation_key = operation_idempotency_key if operation_idempotency_key is not None else payload_operation_key
        if operation_key is None:
            return await self._mutate(scope, "create", source, _resolved_create_selection=await resolve_create_selection())
        # SequenceService performs the lexical validation too, but validate
        # before querying so direct Canvas conversion callers cannot derive an
        # unbounded identity.  Scope-salt the ID: the same key in two
        # projects must never address the same aggregate.
        from .sequence import _validate_operation_idempotency_key

        key = _validate_operation_idempotency_key(operation_key)
        requested_sequence_id = str(source.get("id") or "")
        source["id"] = _stable_create_identity(key, scope=self._scope_salt(scope))
        # Normalize the canonical payload once before computing the durable
        # request digest. Item identities are supplied by the caller and are
        # never synthesized by the compatibility layer.
        preview = normalize_sequence(source)
        source = preview.model_dump(mode="python")
        semantic_digest = _sequence_creation_digest(source)
        # The stable server identity intentionally ignores a caller-provided
        # ID, but that ID is still part of the request body.  Include it in
        # the receipt digest so reusing a key with only ``id`` changed does
        # not silently replay the first conversion.
        digest = hashlib.sha256(
            json.dumps(
                {"requested_sequence_id": requested_sequence_id, "semantic_digest": semantic_digest},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        # Do not leave the preview in the semantic cache if persistence fails;
        # `_mutate` will create the authoritative projection below.
        self._service.store.sequences.pop(preview.id, None)
        receipt = {"operation_idempotency_key": key, "request_digest": digest}

        # Fast-path a committed receipt from a prior process.  The write path
        # repeats the check under the database row lock to close the race where
        # two workers observe no receipt concurrently.
        for _canvas, revision in await self._rows(scope):
            marker = self._marker(getattr(revision, "graph_json", {}))
            if not marker or marker[0] != "generation_sequence" or marker[1] != preview.id:
                continue
            stored = self._creation_receipt(revision)
            if stored is None:
                continue
            if dict(stored) != receipt:
                conflict = SequenceConflict("sequence create idempotency key was reused with different content")
                setattr(conflict, "code", "idempotency_conflict")
                raise conflict
            replay = self._sequence_projection(marker[0], marker[1], marker[2])
            self._service.store.save_sequence(replay)
            return replay

        return await self._mutate(scope, "create", source, _creation_receipt=receipt, _resolved_create_selection=await resolve_create_selection())

    create_sequence = create

    async def update(self, sequence_id: str, payload: Mapping[str, Any]) -> SequenceSnapshot:
        scope = self._require_write()
        validated = await self._validate_reference_payload(scope, payload)
        return await self._mutate(scope, "update", sequence_id, validated)

    async def get_character_context(self, sequence_id: str) -> Mapping[str, Any]:
        """Read the reusable Character context from the scoped Sequence."""

        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.get_character_context(sequence_id)

    async def update_character(
        self,
        sequence_id: str,
        character: Mapping[str, Any],
        *,
        character_id: str | None = None,
        revision: int | None = None,
    ) -> SequenceSnapshot:
        """Persist reusable Character material with the existing Sequence CAS."""

        return await self._mutate(
            self._require_write(),
            "update_character",
            sequence_id,
            character,
            character_id=character_id,
            revision=revision,
        )

    async def apply_storyboard_proposal(
        self,
        sequence_id: str,
        proposal: Mapping[str, Any] | Any,
        *,
        revision: int | None = None,
        operation_idempotency_key: str | None = None,
        preserve_unplanned_items: bool = True,
        allow_destructive_removal: bool = False,
        force: bool = False,
    ) -> SequenceSnapshot:
        """Apply a reviewed planner proposal as one durable Canvas revision."""

        return await self._mutate(
            self._require_write(),
            "apply_storyboard_proposal",
            sequence_id,
            proposal,
            revision=revision,
            operation_idempotency_key=operation_idempotency_key,
            preserve_unplanned_items=preserve_unplanned_items,
            allow_destructive_removal=allow_destructive_removal,
            force=force,
        )

    async def apply_storyboard_proposal_atomic(
        self,
        sequence_id: str,
        proposal: Mapping[str, Any] | Any,
        *,
        revision: int | None = None,
        operation_idempotency_key: str | None = None,
        preserve_unplanned_items: bool = True,
        allow_destructive_removal: bool = False,
        force: bool = False,
        canonical_proposal: Mapping[str, Any] | Any | None = None,
        reviewed_scene_fields: Mapping[Any, Any] | None = None,
        character_update_factory: Any = None,
    ) -> SequenceSnapshot:
        """Apply Storyboard, Character catalog, and Component as one transaction.

        The route supplies ``character_update_factory`` only for the optional
        Character identity work.  The callback receives this method's active
        SQLAlchemy session and must perform every catalog/component write
        through the corresponding ``*_in_session`` store seam.  The Sequence
        revision is appended through ``_persist(session=...)`` in that same
        transaction, so a stale CAS or any later failure rolls all identity
        writes back together.
        """

        scope = self._require_write()
        from .storyboard_planner import (
            StoryboardPlannerApplyOptions,
            _apply_projection,
            validate_storyboard_planner_proposal,
        )

        async with self._scope_lock:
            await self._load_scope(scope)
            current = self._service.get(sequence_id)
            if current is None:
                from .storyboard_planner import StoryboardPlannerError

                raise StoryboardPlannerError("Sequence not found")

            validated = validate_storyboard_planner_proposal(proposal, storyboard_id=sequence_id)
            if operation_idempotency_key is not None:
                from .sequence import _validate_operation_idempotency_key

                operation_idempotency_key = _validate_operation_idempotency_key(operation_idempotency_key)
            projection = _apply_projection(
                current,
                validated,
                options=StoryboardPlannerApplyOptions(
                    preserve_unplanned_items=preserve_unplanned_items,
                    allow_destructive_removal=allow_destructive_removal,
                    force=force,
                ),
                operation_idempotency_key=operation_idempotency_key,
                canonical_proposal=canonical_proposal,
                reviewed_scene_fields=reviewed_scene_fields,
            )
            if projection.replayed:
                return current
            if revision is not None and int(revision) != current.revision:
                conflict = SequenceConflict("sequence changed; reload before saving")
                setattr(conflict, "code", "sequence_revision_conflict")
                raise conflict

            store = self._service.store
            known_sequence_ids = set(getattr(store, "sequences", {}))
            known_sequences = {
                aggregate_id: snapshot.model_copy(deep=True)
                for aggregate_id, snapshot in getattr(store, "sequences", {}).items()
            }

            def restore_local_cache() -> None:
                sequences = getattr(store, "sequences", None)
                if not isinstance(sequences, dict):
                    return
                for aggregate_id in tuple(sequences):
                    if aggregate_id not in known_sequence_ids:
                        sequences.pop(aggregate_id, None)
                for aggregate_id, snapshot in known_sequences.items():
                    sequences[aggregate_id] = snapshot.model_copy(deep=True)

            update_payload: dict[str, Any] = {
                "revision": current.revision,
                "items": [item.model_dump(mode="python") for item in projection.snapshot.items],
                "provenance": projection.snapshot.provenance,
                "_storyboard_update_origin": "planner",
            }

            try:
                async with self.session_factory() as session:
                    async with session.begin():
                        character_update = None
                        if callable(character_update_factory):
                            try:
                                parameters = inspect.signature(character_update_factory).parameters.values()
                                accepts_varargs = any(
                                    parameter.kind == inspect.Parameter.VAR_POSITIONAL
                                    for parameter in parameters
                                )
                                positional_count = sum(
                                    parameter.kind
                                    in {
                                        inspect.Parameter.POSITIONAL_ONLY,
                                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                    }
                                    for parameter in parameters
                                )
                            except (TypeError, ValueError):
                                accepts_varargs = True
                                positional_count = 2
                            character_update = (
                                character_update_factory(session, current)
                                if accepts_varargs or positional_count >= 2
                                else character_update_factory(session)
                            )
                            if inspect.isawaitable(character_update):
                                character_update = await character_update
                        if isinstance(character_update, Mapping):
                            if "character" in character_update:
                                update_payload["character"] = copy.deepcopy(character_update["character"])
                            if "character_id" in character_update:
                                update_payload["character_id"] = (
                                    str(character_update["character_id"])
                                    if character_update["character_id"] is not None
                                    else None
                                )
                        updated = self._service.update(sequence_id, update_payload)
                        await self._persist(
                            scope,
                            "generation_sequence",
                            updated.id,
                            updated.title or "Sequence",
                            updated.model_dump(mode="json"),
                            None,
                            expected_sequence_revision=current.revision,
                            session=session,
                        )
                return updated
            except BaseException:
                # DB rollback is handled by the transaction context.  Restore
                # the semantic cache as well so the next retry observes the
                # same pre-Apply revision and cannot claim a phantom success.
                restore_local_cache()
                raise

    async def add_item(self, sequence_id: str, item: Mapping[str, Any] | None = None, *, index: int | None = None, revision: int | None = None) -> SequenceSnapshot:
        scope = self._require_write()
        validated = await self._validate_reference_payload(scope, {"items": [item or {}]})
        canonical_item = (validated.get("items") or [{}])[0]
        return await self._mutate(scope, "add_item", sequence_id, canonical_item, index=index, revision=revision)

    async def delete_item(self, sequence_id: str, item_id: str, *, revision: int | None = None) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "delete_item", sequence_id, item_id, revision=revision)

    async def duplicate_item(self, sequence_id: str, item_id: str, *, index: int | None = None, revision: int | None = None) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "duplicate_item", sequence_id, item_id, index=index, revision=revision)

    async def reorder_item(self, sequence_id: str, item_id: str, index: int, *, revision: int | None = None) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "reorder_item", sequence_id, item_id, index, revision=revision)

    async def duplicate_sequence(self, sequence_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "duplicate_sequence", sequence_id, **kwargs)

    async def archive_sequence(self, sequence_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "archive_sequence", sequence_id, **kwargs)

    async def restore_sequence(self, sequence_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "restore_sequence", sequence_id, **kwargs)

    async def item_history(self, sequence_id: str, item_id: str) -> Mapping[str, Any]:
        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.item_history(sequence_id, item_id)

    async def adopt_output(self, sequence_id: str, item_id: str, output_version_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "adopt_output", sequence_id, item_id, output_version_id, **kwargs)

    async def generate_item(self, sequence_id: str, item_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "generate_item_async", sequence_id, item_id, **kwargs)

    async def regenerate_item(self, sequence_id: str, item_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "regenerate_item_async", sequence_id, item_id, **kwargs)

    async def generate_all(self, sequence_id: str, **kwargs: Any) -> SequenceSnapshot:
        return await self._mutate(self._require_write(), "generate_all_async", sequence_id, **kwargs)

    async def save_as_template(
        self,
        sequence_id: str,
        name: str | None = None,
        *,
        summary: str | None = None,
        operation_idempotency_key: str | None = None,
    ) -> SequenceTemplate:
        scope = self._require_write()
        async with self._scope_lock:
            await self._load_scope(scope)
            store = self._service.store
            known_templates = {
                template_id: template.model_copy(deep=True)
                for template_id, template in getattr(store, "templates", {}).items()
            }
            known_template_receipts = dict(getattr(store, "template_creation_receipts", {}) or {})
            from .sequence import _validate_operation_idempotency_key

            key = _validate_operation_idempotency_key(operation_idempotency_key) if operation_idempotency_key is not None else None
            result = self._service.save_as_template(
                sequence_id,
                name,
                summary=summary,
                operation_idempotency_key=key,
                scope_salt=self._scope_salt(scope) if key is not None else None,
            )
            receipt = (
                {
                    "operation_idempotency_key": key,
                    "request_digest": _template_creation_digest(result),
                }
                if key is not None
                else None
            )
            existing = await self._find(scope, "generation_sequence_template", result.id)
            if receipt is not None:
                # A raw operation key is scoped to the project, not to the
                # source sequence.  Reusing it for another source must still
                # produce a typed conflict even though deterministic template
                # IDs include the source sequence identity.
                for _canvas, revision in await self._rows(scope):
                    marker = self._marker(getattr(revision, "graph_json", {}))
                    if marker is None or marker[0] != "generation_sequence_template":
                        continue
                    stored_receipt = self._creation_receipt(revision)
                    if stored_receipt is None or stored_receipt.get("operation_idempotency_key") != key:
                        continue
                    if dict(stored_receipt) != receipt:
                        conflict = SequenceConflict("template save idempotency key was reused with different content")
                        setattr(conflict, "code", "idempotency_conflict")
                        store.templates.clear()
                        store.templates.update({template_id: template.model_copy(deep=True) for template_id, template in known_templates.items()})
                        store.template_creation_receipts.clear()
                        store.template_creation_receipts.update(known_template_receipts)
                        raise conflict
                    if marker[1] != result.id:
                        replay = self._template_projection(marker[2])
                        self._service.store.save_template(replay)
                        return replay
            if receipt is not None and existing is not None:
                stored_receipt = self._creation_receipt(existing[1])
                if stored_receipt is not None:
                    if dict(stored_receipt) != receipt:
                        conflict = SequenceConflict("template save idempotency key was reused with different content")
                        setattr(conflict, "code", "idempotency_conflict")
                        store.templates.clear()
                        store.templates.update({template_id: template.model_copy(deep=True) for template_id, template in known_templates.items()})
                        store.template_creation_receipts.clear()
                        store.template_creation_receipts.update(known_template_receipts)
                        raise conflict
                    marker = self._marker(getattr(existing[1], "graph_json", {}))
                    if marker is not None:
                        replay = self._template_projection(marker[2])
                        self._service.store.save_template(replay)
                        return replay
            try:
                await self._persist(
                    scope,
                    "generation_sequence_template",
                    result.id,
                    result.name,
                    result.model_dump(mode="json"),
                    existing,
                    **self._persist_kwargs(creation_receipt=receipt),
                )
            except _TemplateCreateReplay as replay:
                self._service.store.save_template(replay.template)
                return replay.template
            except Exception:
                templates = getattr(store, "templates", None)
                if isinstance(templates, dict):
                    templates.clear()
                    templates.update({template_id: template.model_copy(deep=True) for template_id, template in known_templates.items()})
                receipts = getattr(store, "template_creation_receipts", None)
                if isinstance(receipts, dict):
                    receipts.clear()
                    receipts.update(known_template_receipts)
                raise
            return result

    async def list_templates(self) -> list[SequenceTemplate]:
        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.list_templates()

    async def get_template(self, template_id: str) -> SequenceTemplate | None:
        scope = self._require_scope()
        async with self._scope_lock:
            await self._load_scope(scope)
            return self._service.get_template(template_id)

    async def instantiate_template(self, template_id: str, **kwargs: Any) -> SequenceSnapshot:
        scope = self._require_write()
        operation_key = kwargs.get("operation_idempotency_key")
        if operation_key is not None:
            from .sequence import _validate_operation_idempotency_key

            kwargs = dict(kwargs)
            kwargs["operation_idempotency_key"] = _validate_operation_idempotency_key(operation_key)
            # Scope is an adapter authority; never allow a caller-provided
            # salt to address another project's deterministic aggregate.
            kwargs["scope_salt"] = self._scope_salt(scope)
        return await self._mutate(scope, "instantiate_template", template_id, **kwargs)


__all__ = ["PostgresSequenceService"]

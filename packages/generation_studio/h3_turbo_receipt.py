"""Server-owned, signed attestation of the *running* H3 Turbo process.

The dependency inspector only measures disk and object_info; it is deliberately
not an attestor.  An independently trusted runtime owner must establish that the
specific process loaded these exact node classes and module bytes, then register
a signed, short-lived receipt.  Neither a browser nor a Registry record is an
authority.  This module never issues a receipt or assumes that installation,
object_info, or a disk hash proves loaded code.
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from . import h3_turbo_readiness as readiness

_SHA = re.compile(r"[0-9a-f]{64}\Z")
_PROCESS_KEYS = frozenset({"pid", "started_at", "executable_sha256", "endpoint_sha256", "instance_sha256"})
_PAYLOAD_KEYS = frozenset({"version", "issuer", "issued_at", "expires_at", "process", "dependencies",
                           "loaded_code_verified", "loaded_module_origin_sha256", "loaded_module_sha256", "loaded_class_names"})
_CLASSES = frozenset({"MiniMaxH3TurboLoRA", "MiniMaxH3TurboSampler"})
_MAX_AGE = 300


class H3TurboReceiptError(ValueError):
    """An independent runtime attestation or a current observation is invalid."""


class H3TurboReceiptAuthority(Protocol):
    def verify(self, issuer: str, payload: bytes, signature: str) -> bool: ...


class H3TurboHmacAuthority:
    """Verifier for an operator-owned HMAC key; key and receipt must be separate.

    Provision this object only from trusted server configuration.  The runtime
    owner signs ``canonical_h3_turbo_receipt_payload(payload)`` using HMAC-SHA256.
    Do not put the key or signature into a Run, client payload, log or manifest.
    """
    def __init__(self, issuer: str, key: bytes):
        if not isinstance(issuer, str) or not issuer or not isinstance(key, bytes) or len(key) < 32:
            raise ValueError("a trusted issuer and at least 32 key bytes are required")
        self._issuer = issuer
        self._key = key

    def verify(self, issuer: str, payload: bytes, signature: str) -> bool:
        return (issuer == self._issuer and isinstance(signature, str) and bool(_SHA.fullmatch(signature))
                and hmac.compare_digest(hmac.new(self._key, payload, hashlib.sha256).hexdigest(), signature))


def canonical_h3_turbo_receipt_payload(payload: Mapping[str, Any]) -> bytes:
    """Exact bytes signed by the independent runtime owner during registration."""
    try:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                          allow_nan=False).encode("ascii")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise H3TurboReceiptError("invalid receipt payload") from exc


def _sha(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA.fullmatch(value)) and value != "0" * 64


def _process(value: Any) -> bool:
    return (isinstance(value, Mapping) and set(value) == _PROCESS_KEYS
            and type(value["pid"]) is int and value["pid"] > 0
            and type(value["started_at"]) is int and value["started_at"] > 0
            and all(_sha(value[key]) for key in ("executable_sha256", "endpoint_sha256", "instance_sha256")))


@dataclass(frozen=True)
class H3TurboVerifiedRuntimeReceipt:
    """Non-secret result suitable for server-side provenance (never the signature)."""
    issuer: str
    issued_at: int
    expires_at: int
    process: Mapping[str, Any]
    dependencies: Mapping[str, Any]
    receipt_sha256: str


def verify_h3_turbo_runtime_receipt(*, receipt: Any, authority: H3TurboReceiptAuthority,
                                    process_identity: Any, snapshot: readiness.H3TurboDependencySnapshot,
                                    now: int | None = None) -> H3TurboVerifiedRuntimeReceipt:
    """Verify signed evidence against fresh, independently obtained observations.

    ``process_identity`` is {process: identity, observed_at: unix seconds}; its
    supplier must query the actual process locally, not copy the receipt.  The
    snapshot must come from a fresh inspector call against the same endpoint.
    The authority attests the two named class objects came from the loaded
    module whose exact source bytes hash to ``loaded_module_sha256``. It must
    inspect the running process, not sign file existence or object_info alone.
    """
    now = int(time.time()) if now is None else now
    if type(now) is not int or not isinstance(receipt, Mapping) or set(receipt) != {"payload", "signature"}:
        raise H3TurboReceiptError("runtime receipt missing or malformed")
    payload = receipt["payload"]
    if not isinstance(payload, Mapping) or set(payload) != _PAYLOAD_KEYS:
        raise H3TurboReceiptError("runtime receipt payload malformed")
    if (payload["version"] != 1 or type(payload["version"]) is not int
            or not isinstance(payload["issuer"], str) or not payload["issuer"]
            or type(payload["issued_at"]) is not int or type(payload["expires_at"]) is not int
            or not 0 <= now - payload["issued_at"] <= _MAX_AGE
            or not now < payload["expires_at"] <= payload["issued_at"] + _MAX_AGE
            or payload["loaded_code_verified"] is not True):
        raise H3TurboReceiptError("runtime attestation is unverified or stale")
    if (not isinstance(process_identity, Mapping) or set(process_identity) != {"process", "observed_at"}
            or type(process_identity["observed_at"]) is not int
            or not 0 <= now - process_identity["observed_at"] <= _MAX_AGE
            or not _process(process_identity["process"]) or not _process(payload["process"])
            or dict(process_identity["process"]) != dict(payload["process"])
            or payload["process"]["started_at"] > payload["issued_at"]):
        raise H3TurboReceiptError("runtime process identity mismatch or stale observation")
    if (not isinstance(snapshot, readiness.H3TurboDependencySnapshot) or snapshot.loaded_code_verified is not False
            or snapshot.node_commit != readiness.NODE_COMMIT
            or snapshot.node_source_sha256 != readiness.NODE_SOURCE_SHA256
            or snapshot.grid_sha256 != readiness.GRID_SHA256
            or snapshot.lora_sha256 != readiness.MODEL_SHA256
            or snapshot.base_sha256 != readiness.BASE_MODEL_SHA256
            or snapshot.base_name != readiness.BASE_MODEL_FILENAME
            or not all(_sha(getattr(snapshot, field)) for field in
                       ("node_source_file_sha256", "object_info_sha256"))):
        raise H3TurboReceiptError("fresh pinned dependency snapshot required")
    dependencies = asdict(snapshot)
    del dependencies["loaded_code_verified"]
    classes = payload["loaded_class_names"]
    if (not isinstance(payload["dependencies"], Mapping) or dict(payload["dependencies"]) != dependencies
            or not _sha(payload["loaded_module_origin_sha256"])
            or payload["loaded_module_sha256"] != snapshot.node_source_file_sha256
            or not isinstance(classes, list) or len(classes) != len(_CLASSES)
            or not all(isinstance(name, str) for name in classes) or set(classes) != _CLASSES):
        raise H3TurboReceiptError("runtime loaded code or dependency binding mismatch")
    encoded = canonical_h3_turbo_receipt_payload(payload)
    try:
        trusted = authority is not None and authority.verify(payload["issuer"], encoded, receipt["signature"]) is True
    except Exception as exc:
        raise H3TurboReceiptError("runtime authority verification failed") from exc
    if not trusted:
        raise H3TurboReceiptError("runtime receipt is not signed by the trusted authority")
    return H3TurboVerifiedRuntimeReceipt(payload["issuer"], payload["issued_at"], payload["expires_at"],
                                         dict(payload["process"]), dependencies, hashlib.sha256(encoded).hexdigest())


class H3TurboRuntimeProvider:
    """Hold signed observation inputs; generic execution verification is unavailable.

    Suppliers and authority must be installed by the server operator, never from
    a client request.  Identity supplies {process, observed_at}; receipt supplies
    the registered signed envelope; object_info supplies the live same-process
    schema. The operator must authenticate/bind the latter to the observed
    endpoint. Hashing runs off the event loop so the caller can maintain its
    heartbeat, cancellation and fencing while awaiting this method.
    """
    def __init__(self, *, authority: H3TurboReceiptAuthority,
                 process_identity: Callable[[], Awaitable[Mapping[str, Any]]],
                 receipt: Callable[[], Awaitable[Mapping[str, Any]]],
                 object_info: Callable[[], Awaitable[Mapping[str, Any]]],
                 node_directory: Path, lora_search_roots: Sequence[Path],
                 diffusion_search_roots: Sequence[Path], adapter: Any = None):
        if authority is None or not all(callable(item) for item in (process_identity, receipt, object_info)):
            raise H3TurboReceiptError("trusted runtime authority and suppliers are required")
        self._authority, self._identity, self._receipt, self._object_info = authority, process_identity, receipt, object_info
        self._adapter = adapter
        self._node_directory = node_directory
        self._lora_roots = tuple(lora_search_roots)
        self._diffusion_roots = tuple(diffusion_search_roots)

    async def verify(self) -> H3TurboVerifiedRuntimeReceipt:
        # Signed disk observations do not attest the executing Comfy loader,
        # cache or submission boundary. They cannot authorize execution.
        raise H3TurboReceiptError("execution-bound Comfy runtime attestation is unavailable")

    async def _inspect_signed_observations(self) -> H3TurboVerifiedRuntimeReceipt:
        """Verify signed disk observations for diagnostics only, never admission."""
        before = await self._identity()
        receipt = await self._receipt()
        object_info = await self._object_info()
        snapshot = await asyncio.to_thread(readiness.inspect_h3_turbo_dependencies,
                                           node_directory=self._node_directory, object_info=object_info,
                                           lora_search_roots=self._lora_roots,
                                           diffusion_search_roots=self._diffusion_roots)
        after = await self._identity()
        if (not isinstance(before, Mapping) or not isinstance(after, Mapping)
                or before.get("process") != after.get("process")):
            raise H3TurboReceiptError("runtime process changed during dependency inspection")
        # Both observations must be fresh; the final one is checked again by
        # the verifier together with the independently signed receipt.
        now = int(time.time())
        if (type(before.get("observed_at")) is not int or not 0 <= now - before["observed_at"] <= _MAX_AGE):
            raise H3TurboReceiptError("initial runtime process observation is stale")
        return verify_h3_turbo_runtime_receipt(receipt=receipt, authority=self._authority,
                                              process_identity=after, snapshot=snapshot, now=now)


class H3TurboExecutionVerifier:
    """Bind normal Video Registry selection to independently verified runtime.

    ``registry`` and ``runtime_provider`` are server-owned dependencies. Registry
    re-resolution enforces the current scope, canonical source certification and
    profile relationships; this verifier does not trust the saved request alone.
    The provider's adapter must be the exact worker adapter used for submission.
    """
    def __init__(self, *, registry: Any, runtime_provider: H3TurboRuntimeProvider):
        if not callable(getattr(registry, "resolve_video_selector", None)) or not isinstance(runtime_provider, H3TurboRuntimeProvider):
            raise H3TurboReceiptError("trusted scoped registry and runtime provider required")
        self._registry = registry
        self._runtime = runtime_provider

    @staticmethod
    def _registry_evidence(selector: Any) -> Mapping[str, Any]:
        from .comfy import comfy_unet_model_id
        from .h3_turbo import BASE_MODEL_FILENAME
        from .video import VideoWorkflowSelector
        if not isinstance(selector, VideoWorkflowSelector) or selector.verified is not True:
            raise H3TurboReceiptError("verified Turbo selector required")
        evidence = selector.evidence
        pin = evidence.get("turbo_registry")
        expected_roles = [] if evidence.get("h3_mode") == "T2VA" else ["first_frame"]
        if (evidence.get("native_h3") is not True or evidence.get("h3_turbo") is not True
                or evidence.get("h3_mode") not in ("T2VA", "I2VA")
                or evidence.get("pika_h3") is not None or evidence.get("h3_candidate") is not None
                or evidence.get("relay_hires") not in (None, False)
                or not isinstance(pin, Mapping)
                or pin.get("mode") != evidence.get("h3_mode")
                or pin.get("selector_id") != selector.selector_id
                or pin.get("workflow_version_id") != selector.workflow_version_id
                or pin.get("render_profile_id") != selector.render_profile_id
                or pin.get("model_id") != selector.model_id
                or selector.model_id != comfy_unet_model_id(BASE_MODEL_FILENAME)
                or pin.get("roles") != expected_roles
                or not _sha(pin.get("compiled_graph_hash"))
                or pin.get("source_graph_hash") != pin.get("compiled_graph_hash")
                or not all(isinstance(pin.get(k), str) and pin[k] for k in
                           ("source_workflow_version_id", "source_render_profile_id",
                            "source_video_profile_id", "profile_id"))):
            raise H3TurboReceiptError("Turbo scoped Registry evidence is invalid")
        return pin

    async def verify_h3_turbo(self, selector: Any) -> bool:
        # API only receives selectors just resolved by its server-owned scoped
        # Registry; it never accepts a browser-provided selector object.
        self._registry_evidence(selector)
        await self._runtime.verify()
        return True

    async def verify_h3_turbo_execution(self, scope: Any, *, run: Any, workflow_record: Any,
                                        adapter: Any) -> dict[str, Any]:
        from .h3_video_vae import native_graph_hash
        from .video import VideoWorkflowSelection, normalize_h3_turbo_contract
        request = getattr(run, "request_json", None)
        if not isinstance(request, Mapping) or self._runtime._adapter is None or self._runtime._adapter is not adapter:
            raise H3TurboReceiptError("runtime provider is not bound to the executing adapter")
        selection = VideoWorkflowSelection.model_validate(request.get("workflow_selection"))
        selector = await self._registry.resolve_video_selector(
            scope, request.get("video_selector_id"), workflow_version_id=request.get("workflow_version_id"),
            model_id=request.get("model_id"), adapter_id=request.get("adapter_id"))
        pin = self._registry_evidence(selector)
        bindings = request.get("asset_bindings")
        if not isinstance(bindings, (list, tuple)):
            raise H3TurboReceiptError("Turbo Run bindings are missing")
        normalized = normalize_h3_turbo_contract(selector, selection, bindings)
        def field(name: str) -> Any:
            return workflow_record.get(name) if isinstance(workflow_record, Mapping) else getattr(workflow_record, name, None)
        graph = field("compiled_graph")
        if graph is None:
            graph = field("compiled_graph_json")
        if (request.get("generation_method") != "h3_turbo" or request.get("relay_hires") is not False
                or request.get("h3_mode") != normalized["h3_mode"]
                or request.get("h3_turbo_settings") != normalized["h3_turbo_settings"]
                or request.get("compiled_graph_hash") != pin["compiled_graph_hash"]
                or request.get("h3_turbo_registry") != dict(pin)
                or (field("version_id") or field("workflow_version_id")) != selector.workflow_version_id
                or (field("version_id") is not None and field("workflow_version_id") is not None
                    and field("version_id") != field("workflow_version_id"))
                or field("compiled_graph_hash") != pin["compiled_graph_hash"]
                or not isinstance(graph, Mapping) or native_graph_hash(graph) != pin["compiled_graph_hash"]):
            raise H3TurboReceiptError("Turbo immutable Run and scoped Registry disagree")
        result = await self._runtime.verify()
        return {"runtime_receipt_sha256": result.receipt_sha256, "runtime_issuer": result.issuer,
                "runtime_issued_at": result.issued_at, "runtime_expires_at": result.expires_at,
                "dependency_hashes": dict(result.dependencies), "registry": dict(pin)}

    async def verify_h3_turbo_technical_execution(self, scope: Any, *, run: Any,
                                                   workflow_record: Any, adapter: Any) -> dict[str, Any]:
        """初回技術 Run を再 admission し、同じ実行 runtime を検証する。

        未検証の対象 profile を selector に偽装しない。getter は同じ scope の
        reservation、Run、親と対象の Registry 契約を再解決する。worker が既に
        読み込んだ record と再解決結果の差も拒否する。
        """
        from .h3_turbo_bootstrap import get_turbo_technical_proof
        from .h3_video_vae import native_graph_hash

        request = getattr(run, "request_json", None)
        factory = getattr(self._registry, "session_factory", None)
        run_id = getattr(run, "run_id", None)
        run_key = getattr(run, "idempotency_key", None)
        if (not isinstance(request, Mapping) or not callable(factory) or not run_id or not run_key
                or self._runtime._adapter is None or self._runtime._adapter is not adapter):
            raise H3TurboReceiptError("technical runtime or Run binding is unavailable")
        version_id = request.get("workflow_version_id")
        if not isinstance(version_id, str) or not version_id:
            raise H3TurboReceiptError("technical workflow pin missing")
        trusted = await get_turbo_technical_proof(factory, scope, version_id, run_id=run_id, run_key=run_key)
        if not isinstance(trusted, Mapping):
            raise H3TurboReceiptError("technical Registry admission missing")
        def field(record: Any, name: str) -> Any:
            return record.get(name) if isinstance(record, Mapping) else getattr(record, name, None)
        graph = field(trusted, "compiled_graph")
        selected_graph = field(workflow_record, "compiled_graph")
        pin = trusted.get("turbo_registry")
        if (not isinstance(pin, Mapping) or request.get("h3_turbo_registry") != dict(pin)
                or trusted.get("version_id") != version_id or trusted.get("workflow_version_id") != version_id
                or field(workflow_record, "version_id") != version_id
                or field(workflow_record, "compiled_graph_hash") != trusted.get("compiled_graph_hash")
                or request.get("compiled_graph_hash") != trusted.get("compiled_graph_hash")
                or not isinstance(graph, Mapping) or graph != selected_graph
                or native_graph_hash(graph) != trusted.get("compiled_graph_hash")
                or field(workflow_record, "definition") != trusted.get("definition")):
            raise H3TurboReceiptError("technical Run and scoped Registry disagree")
        result = await self._runtime.verify()
        return {"runtime_receipt_sha256": result.receipt_sha256, "runtime_issuer": result.issuer,
                "runtime_issued_at": result.issued_at, "runtime_expires_at": result.expires_at,
                "dependency_hashes": dict(result.dependencies), "registry": dict(pin)}


def create_h3_turbo_execution_verifier(*, registry: Any, issuer: str, authority_key: bytes,
        process_identity: Callable[[], Awaitable[Mapping[str, Any]]],
        receipt: Callable[[], Awaitable[Mapping[str, Any]]],
        object_info: Callable[[], Awaitable[Mapping[str, Any]]], node_directory: Path,
        lora_search_roots: Sequence[Path], diffusion_search_roots: Sequence[Path],
        adapter: Any) -> H3TurboExecutionVerifier:
    """Construct a verifier whose generic provider remains unavailable for execution.

    Retained for compatibility with operator configuration. Signed observations
    lack execution-bound guarantees, so this verifier cannot authorize execution.
    """
    if adapter is None:
        raise H3TurboReceiptError("execution adapter is required")
    provider = H3TurboRuntimeProvider(authority=H3TurboHmacAuthority(issuer, authority_key),
        process_identity=process_identity, receipt=receipt, object_info=object_info,
        node_directory=node_directory, lora_search_roots=lora_search_roots,
        diffusion_search_roots=diffusion_search_roots, adapter=adapter)
    return H3TurboExecutionVerifier(registry=registry, runtime_provider=provider)


def load_h3_turbo_verifier_from_environment(*, registry: Any, adapter: Any) -> H3TurboExecutionVerifier | None:
    """Load an explicitly installed, admin-owned provider factory; otherwise disable.

    ``GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY`` is ``module:function``.
    The synchronous factory is called with ``adapter=adapter`` and must return a
    provider whose trusted suppliers inspect that exact adapter's process.
    The setting is server bootstrap configuration, never an HTTP/Run value.
    Misconfiguration is fail-closed and does not log environment or exceptions.
    """
    import importlib
    import os

    setting = os.environ.get("GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY", "")
    if (adapter is None or not isinstance(setting, str)
            or not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", setting, flags=re.ASCII)):
        return None
    module_name, function_name = setting.split(":", 1)
    try:
        factory = getattr(importlib.import_module(module_name), function_name)
        if not callable(factory):
            return None
        provider = factory(adapter=adapter)
        if not isinstance(provider, H3TurboRuntimeProvider) or provider._adapter is not adapter:
            return None
        return H3TurboExecutionVerifier(registry=registry, runtime_provider=provider)
    except Exception:  # noqa: BLE001 - operator factory errors must leave Turbo disabled.
        return None

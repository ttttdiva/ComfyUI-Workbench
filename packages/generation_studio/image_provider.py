"""Typed remote image-generation provider boundary.

The API never constructs this provider and never sees its credentials.  The
worker owns the provider configuration and invokes the optional Node driver
through a small JSON-lines stdin/stdout protocol.  Inputs are already read
from Studio CAS by the worker; this module deliberately has no database or
filesystem lookup capability.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Protocol
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS, ImageGenerationSemantics


# Server/worker-owned defaults.  The semantic API deliberately does not
# expose these values; deployments may override them through the worker/API
# environment variables below.  Keep one canonical pair so readiness and
# execution cannot silently route to different providers.
def openai_image_api_enabled() -> bool:
    """Paid OpenAI Images API is an explicit operator opt-in, not implied by a text API key."""
    return os.environ.get("GENERATION_STUDIO_OPENAI_IMAGES_ENABLED", "").strip().lower() in {"1", "true", "yes", "on"}


def openai_image_api_configured() -> bool:
    return openai_image_api_enabled() and bool(os.environ.get("OPENAI_API_KEY", "").strip())


DEFAULT_IMAGE_PROVIDER_ID = "vercel_ai_gateway"
DEFAULT_IMAGE_MODEL_ID = "xai/grok-imagine-image-2.0-preview"
DEFAULT_IMAGE_DRIVER_PATH = "packages/vercel-image-driver/dist/cli.js"
IMAGE_INPUT_MAX_BYTES = 8 * 1024 * 1024
# Provider-neutral/NovelAI structured inputs may total up to 64 MiB.
IMAGE_INPUT_TOTAL_MAX_BYTES = 64 * 1024 * 1024
# The existing Vercel Node protocol retains its historical 16 MiB aggregate
# reference limit. Keep it provider-specific instead of reducing NovelAI's
# structured input budget.
VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES = 16 * 1024 * 1024
IMAGE_OUTPUT_MAX_BYTES = 16 * 1024 * 1024
IMAGE_PROMPT_MAX_LENGTH = 32_000
IMAGE_NEGATIVE_PROMPT_MAX_LENGTH = 32_000
IMAGE_TIMEOUT_MAX_MS = 10 * 60 * 1000

# ``VercelAiGatewayImageProvider`` starts an untrusted (and independently
# updated) Node process.  Keep its environment explicit instead of inheriting
# the worker's database credentials, auth material, provider keys, or worker
# identifiers.  The runtime names below cover Node startup on POSIX and
# Windows.  CA/proxy overrides are intentionally excluded: they can redirect
# or observe the provider request, while this server-owned transport does not
# need them.  ``NODE_OPTIONS``/``NODE_PATH`` and npm configuration are also
# excluded because they can inject code or modules into the child process.
_CHILD_ENV_ALLOWLIST = (
    "AI_GATEWAY_API_KEY",
    "PATH",
    "PATHEXT",
    "SystemRoot",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "SYSTEMDRIVE",
    "OS",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
)


def _child_process_env() -> dict[str, str]:
    """Return only the runtime and provider environment for the Node driver.

    Values are copied only when present and non-empty.  Keeping this helper
    local to the provider makes the subprocess boundary auditable and avoids
    accidentally widening it when worker environment variables are added.
    """

    return {
        name: value
        for name in _CHILD_ENV_ALLOWLIST
        if (value := os.environ.get(name))
    }


class ImageGenerationProviderError(RuntimeError):
    """Sanitized provider/driver failure."""


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    mime_type: str = Field(pattern=r"^image/[A-Za-z0-9.+-]+$")
    data: bytes = Field(min_length=1, max_length=IMAGE_INPUT_MAX_BYTES)


class ImageGenerationProviderRequest(BaseModel):
    """Only semantic image inputs cross the provider boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(min_length=1, max_length=IMAGE_PROMPT_MAX_LENGTH)
    # Browser-operated providers use the durable Run id as their external
    # submission correlation key.  API providers may omit it for backwards
    # compatibility; a browser provider rejects such a request before it can
    # open a tab or submit a prompt.
    run_id: str | None = Field(default=None, pattern=r"^run_[A-Za-z0-9_-]{8,160}$")
    # Provider-neutral negative prompt and seed controls.  Existing providers
    # may deliberately ignore these fields; NovelAI V5 maps them into its
    # typed ``parameters`` object.  Keeping them here (rather than accepting
    # an untyped provider payload) lets the worker preserve an immutable,
    # secret-free request snapshot.
    negative_prompt: str = Field(default="", max_length=IMAGE_NEGATIVE_PROMPT_MAX_LENGTH)
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    input_images: tuple[ImageInput, ...] = Field(
        default=(),
        max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    image_semantics: ImageGenerationSemantics = Field(
        default_factory=ImageGenerationSemantics
    )
    generation_settings: dict[str, str | int | float | bool] = Field(
        default_factory=dict
    )
    aspect_ratio: str | None = Field(default=None, max_length=32, pattern=r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")
    # Optional canvas controls are provider-neutral.  Existing callers omit
    # them and retain each provider's server-owned defaults; providers that do
    # not support explicit dimensions (for example the Vercel adapter) ignore
    # them deliberately.  Keep a generous contract-level bound while each
    # provider applies its own billing/safety policy.
    width: int | None = Field(default=None, ge=1, le=16_384)
    height: int | None = Field(default=None, ge=1, le=16_384)
    # ``metered`` is an internal worker confirmation that a user has accepted
    # a paid/custom-size generation.  It is never serialized by provider
    # adapters unless an API explicitly defines such a parameter.
    metered: bool = False

    @field_validator("prompt")
    @classmethod
    def prompt_safe(cls, value: str) -> str:
        # Natural-language prompts may intentionally contain paragraphs and
        # tabs.  Reject NUL and all other Unicode control characters, while
        # allowing the transport-safe whitespace controls CR/LF/TAB.
        if any(unicodedata.category(char) == "Cc" and char not in "\r\n\t" for char in value):
            raise ValueError("prompt contains unsafe control characters")
        return value

    @field_validator("negative_prompt")
    @classmethod
    def negative_prompt_safe(cls, value: str) -> str:
        if any(unicodedata.category(char) == "Cc" and char not in "\r\n\t" for char in value):
            raise ValueError("negative_prompt contains unsafe control characters")
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def seed_safe(cls, value: Any) -> Any:
        # Do not let Pydantic coerce booleans or strings into a seed.  Seeds
        # are part of the worker's immutable typed request and should never
        # be smuggled through a generic provider payload.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("seed must be an integer")
        return value

    @field_validator("aspect_ratio")
    @classmethod
    def aspect_ratio_safe(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[1-9][0-9]{0,2}:[1-9][0-9]{0,2}", value):
            raise ValueError("aspect_ratio must use width:height notation")
        return value

    @field_validator("width", "height", mode="before")
    @classmethod
    def dimension_safe(cls, value: Any) -> Any:
        # Do not let Pydantic coerce bool/string values into integers before
        # this boundary check; worker requests originate from an immutable
        # server snapshot and must carry concrete integer dimensions.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("image dimensions must be integers")
        return value

    @field_validator("metered", mode="before")
    @classmethod
    def metered_safe(cls, value: Any) -> bool:
        # Do not let strings such as ``"false"`` or arbitrary truthy values
        # silently authorize an Anlas-billed request.  The API layer already
        # performs its own strict validation; this remains authoritative at
        # the worker/provider boundary.
        if not isinstance(value, bool):
            raise ValueError("metered must be a boolean")
        return value

    @field_validator("generation_settings", mode="before")
    @classmethod
    def generation_settings_safe(cls, value: Any) -> dict[str, str | int | float | bool]:
        """Accept only the server-declared scalar control subset.

        This validator is intentionally repeated at the worker/provider
        boundary.  Requests are reconstructed from an immutable server
        snapshot, but a direct caller must not be able to smuggle raw
        provider payloads, credentials, graphs, or filesystem paths through
        an untyped settings object.
        """

        if not isinstance(value, Mapping):
            raise ValueError("generation_settings must be an object")
        if len(value) > 64:
            raise ValueError("generation_settings has too many controls")
        forbidden = re.compile(
            r"provider|token|secret|credential|authorization|cookie|graph|workflow|path|checkpoint|api_model",
            re.I,
        )
        result: dict[str, str | int | float | bool] = {}
        for key, item in value.items():
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]{0,79}", key)
                or forbidden.search(key)
            ):
                raise ValueError("generation_settings contains an invalid control name")
            if isinstance(item, bool):
                result[key] = item
            elif isinstance(item, int):
                result[key] = item
            elif isinstance(item, float):
                if not math.isfinite(item):
                    raise ValueError("generation_settings values must be finite")
                result[key] = item
            elif isinstance(item, str):
                if "\x00" in item:
                    raise ValueError("generation_settings values must not contain NUL")
                result[key] = item
            else:
                raise ValueError(
                    "generation_settings must contain scalar string, integer, float, or boolean values"
                )
        return result

    @model_validator(mode="after")
    def dimensions_pair(self) -> "ImageGenerationProviderRequest":
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be supplied together")
        return self

    @model_validator(mode="after")
    def input_bytes_safe(self) -> "ImageGenerationProviderRequest":
        total = sum(len(image.data) for image in self.input_images)
        if total > IMAGE_INPUT_TOTAL_MAX_BYTES:
            raise ValueError("image references exceed the total byte limit")
        return self


def provider_reported_output_seed(provenance: Mapping[str, Any]) -> int | None:
    """Run固有OutputVersionの報告seedだけを読み、共有Assetや要求値を使わない。"""
    result = provenance.get("generation_result")
    if not isinstance(result, Mapping) or result.get("seed_provenance") != "provider_reported":
        return None
    seed = result.get("actual_seed")
    return seed if type(seed) is int and 0 <= seed <= 2**63 - 1 else None


class ImageGenerationProviderResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    image_bytes: bytes = Field(min_length=1, max_length=IMAGE_OUTPUT_MAX_BYTES)
    mime_type: str = Field(pattern=r"^image/[A-Za-z0-9.+-]+$")
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    provider_generation_id: str | None = Field(default=None, max_length=160)
    # requestのseedを実seedとして推測しない。providerが報告した場合だけ設定。
    actual_seed: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)

    @field_validator("provider_generation_id")
    @classmethod
    def generation_id_safe(cls, value: str | None) -> str | None:
        if value is not None and (not re.fullmatch(r"[A-Za-z0-9._:-]{1,160}", value) or ".." in value):
            raise ValueError("provider generation ID is invalid")
        return value


class ImageGenerationProvider(Protocol):
    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        """Generate one image from semantic request data."""

    async def cancel(self, generation_id: str | None) -> None:
        """Best-effort targeted cancellation (optional provider support)."""


class ImageProviderRegistry:
    """Exact ``(provider_id, model_id)`` routing for remote image providers.

    Provider instances are worker-owned and may hold credential resolvers, so
    this registry never serializes or exposes their internals.  Resolution is
    deliberately strict: an unknown pair raises instead of silently falling
    back to a deployment default or another model.
    """

    def __init__(
        self,
        providers: Iterable[ImageGenerationProvider] | Mapping[tuple[str, str], ImageGenerationProvider] | ImageGenerationProvider | None = None,
    ) -> None:
        self._providers: dict[tuple[str, str], ImageGenerationProvider] = {}
        if providers is None:
            return
        if isinstance(providers, Mapping):
            for key, provider in providers.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    raise ValueError("image provider registry keys must be (provider_id, model_id) tuples")
                provider_id, model_id = key
                self._register(provider, expected_key=(provider_id, model_id))
            return
        if hasattr(providers, "generate") and hasattr(providers, "cancel"):
            self.register(providers)  # type: ignore[arg-type]
            return
        for provider in providers:
            self.register(provider)

    @staticmethod
    def _key_part(value: Any, field_name: str) -> str:
        if not isinstance(value, str) or not value or "\x00" in value:
            raise ValueError(f"image provider {field_name} is invalid")
        # Keep the same conservative syntax as the manifest provider/model
        # validators.  Slashes may represent an internal namespace (for
        # example ``xai/model``), but absolute/traversal paths are rejected.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}", value) or ".." in value or "//" in value or value.endswith("/"):
            raise ValueError(f"image provider {field_name} is invalid")
        return value

    def _register(
        self,
        provider: ImageGenerationProvider,
        *,
        expected_key: tuple[str, str] | None = None,
    ) -> None:
        provider_id = self._key_part(getattr(provider, "provider_id", None), "provider_id")
        model_id = self._key_part(getattr(provider, "model_id", None), "model_id")
        key = (provider_id, model_id)
        if expected_key is not None:
            expected = (
                self._key_part(expected_key[0], "provider_id"),
                self._key_part(expected_key[1], "model_id"),
            )
            if key != expected:
                raise ValueError("image provider registry key does not match provider identity")
        if key in self._providers:
            raise ValueError(f"image provider is already registered for {provider_id}/{model_id}")
        self._providers[key] = provider

    def register(self, provider: ImageGenerationProvider) -> None:
        """Register one provider/model instance; duplicate keys are rejected."""

        self._register(provider)

    def resolve(self, provider_id: str, model_id: str) -> ImageGenerationProvider:
        """Resolve an exact provider/model pair without fallback."""

        key = (self._key_part(provider_id, "provider_id"), self._key_part(model_id, "model_id"))
        try:
            return self._providers[key]
        except KeyError:
            raise KeyError(f"unknown image provider/model: {provider_id}/{model_id}") from None

    # ``get`` is a concise compatibility spelling used by worker adapters;
    # unlike ``dict.get`` it remains fail-closed and never returns a default.
    def get(self, provider_id: str, model_id: str) -> ImageGenerationProvider:
        return self.resolve(provider_id, model_id)

    def __len__(self) -> int:
        return len(self._providers)


class FakeImageGenerationProvider:
    """Deterministic fake used by API/worker lifecycle tests."""

    provider_id = DEFAULT_IMAGE_PROVIDER_ID
    model_id = DEFAULT_IMAGE_MODEL_ID

    def __init__(self, *, output: bytes = b"fake-remote-image", mime_type: str = "image/png") -> None:
        self.output = bytes(output)
        self.mime_type = mime_type
        self.requests: list[ImageGenerationProviderRequest] = []
        self.cancelled: list[str | None] = []

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        self.requests.append(request)
        return ImageGenerationProviderResult(image_bytes=self.output, mime_type=self.mime_type, provider_generation_id=f"fake-{len(self.requests)}")

    async def cancel(self, generation_id: str | None) -> None:
        self.cancelled.append(generation_id)


@dataclass(frozen=True)
class VercelAiGatewayConfig:
    """Worker-owned process configuration for the Node image driver."""

    provider_id: str = DEFAULT_IMAGE_PROVIDER_ID
    model_id: str = DEFAULT_IMAGE_MODEL_ID
    driver_path: str = DEFAULT_IMAGE_DRIVER_PATH
    node_executable: str = "node"
    timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}", self.provider_id):
            raise ValueError("provider_id is unsafe")
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}/[a-z0-9][a-z0-9._:-]{0,191}", self.model_id) or ".." in self.model_id:
            raise ValueError("model_id is unsafe")
        if not self.driver_path or "\x00" in self.driver_path:
            raise ValueError("driver_path is invalid")
        if not self.node_executable or "\x00" in self.node_executable:
            raise ValueError("node executable is invalid")
        if isinstance(self.timeout_seconds, bool) or not math.isfinite(self.timeout_seconds):
            raise ValueError("image driver timeout is invalid")
        timeout_ms = self.timeout_seconds * 1000
        if timeout_ms < 1 or timeout_ms > IMAGE_TIMEOUT_MAX_MS or not math.isfinite(timeout_ms):
            raise ValueError("image driver timeout must be between 1ms and 10 minutes")


class VercelAiGatewayImageProvider:
    """Thin Node child-process adapter with secret-safe IPC."""

    def __init__(self, config: VercelAiGatewayConfig | None = None, *, cwd: str | os.PathLike[str] | None = None) -> None:
        # Environment construction belongs to the provider factory below, not
        # to the frozen dataclass.  Keep the no-argument adapter path usable
        # for worker wiring and preflight validation.
        self.config = config or self.from_env().config
        self.cwd = str(cwd) if cwd is not None else None

    @property
    def provider_id(self) -> str:
        return self.config.provider_id

    @property
    def model_id(self) -> str:
        return self.config.model_id

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        # The driver receives only semantic values and base64 image bytes.  In
        # particular, no API key, path, provider config object, or asset
        # storage key is serialized into stdin.
        # Enforce the same byte limits as the Node protocol before creating
        # any base64 representation, avoiding an attacker-controlled memory
        # expansion before rejection.
        total_input_bytes = 0
        for image in request.input_images:
            if len(image.data) > IMAGE_INPUT_MAX_BYTES:
                raise ImageGenerationProviderError("image reference exceeds the byte limit")
            total_input_bytes += len(image.data)
        if total_input_bytes > VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES:
            raise ImageGenerationProviderError("image references exceed the total byte limit")
        wire = {
            "model": self.config.model_id,
            "prompt": request.prompt,
            "images": [{"base64": base64.b64encode(image.data).decode("ascii"), "mime": image.mime_type} for image in request.input_images],
            **({"aspectRatio": request.aspect_ratio} if request.aspect_ratio else {}),
            # The Python config is expressed in seconds while the Node
            # driver protocol is explicitly milliseconds.
            "timeout": int(self.config.timeout_seconds * 1000),
        }
        return await self._invoke(wire)

    async def cancel(self, generation_id: str | None) -> None:
        # Cancellation is best effort.  The Node driver may not support a
        # long-lived session; do not include the ID in logs or manifests.
        # The bundled driver is one-shot stdin/stdout and has no cancellation
        # channel.  Keep this method for the common lifecycle protocol; a
        # future long-lived driver can override it without changing workers.
        del generation_id
        return

    async def _invoke(self, wire: dict[str, Any]) -> ImageGenerationProviderResult:
        try:
            process = await asyncio.create_subprocess_exec(
                self.config.node_executable,
                self.config.driver_path,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                cwd=self.cwd,
                # Pass only Node/runtime settings and the one provider secret.
                # The key is never put in the request/manifest/log, and worker
                # DB/auth/LLM credentials are not inherited by the child.
                env=_child_process_env(),
            )
        except (OSError, ValueError):
            raise ImageGenerationProviderError("image provider driver unavailable") from None
        payload = (json.dumps(wire, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(payload), timeout=self.config.timeout_seconds)
        except asyncio.CancelledError:
            # A worker cancellation must terminate the one-shot child rather
            # than leaving a paid gateway request alive until its timeout.
            # ``communicate`` is drained after kill so pipes and the process
            # handle are not leaked on Windows or POSIX.
            try:
                if process.returncode is None:
                    process.kill()
            except (OSError, ProcessLookupError, ValueError):
                pass
            try:
                await asyncio.shield(process.communicate())
            except BaseException:
                pass
            raise
        except asyncio.TimeoutError:
            try:
                if process.returncode is None:
                    process.kill()
            except (OSError, ProcessLookupError, ValueError):
                pass
            try:
                await process.communicate()
            except BaseException:
                pass
            raise ImageGenerationProviderError("image provider timed out") from None
        except OSError:
            try:
                if process.returncode is None:
                    process.kill()
                await process.communicate()
            except BaseException:
                pass
            raise ImageGenerationProviderError("image provider transport failed") from None
        if process.returncode != 0:
            raise ImageGenerationProviderError("image provider returned an error")
        try:
            raw = json.loads(stdout.decode("utf-8"))
            if not isinstance(raw, dict) or raw.get("ok") is not True:
                raise ValueError
            image = raw.get("image")
            if not isinstance(image, dict):
                raise ValueError
            encoded = image.get("base64")
            if not isinstance(encoded, str):
                raise ValueError
            image_bytes = base64.b64decode(encoded, validate=True)
            result = ImageGenerationProviderResult(
                image_bytes=image_bytes,
                mime_type=str(image.get("mime") or "image/png"),
                provider_generation_id=None,
            )
            return result
        except (ValueError, TypeError, KeyError, json.JSONDecodeError, UnicodeDecodeError):
            raise ImageGenerationProviderError("image provider returned invalid output") from None

    @classmethod
    def from_env(cls) -> "VercelAiGatewayImageProvider":
        timeout_raw = os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_TIMEOUT_SECONDS", "120")
        try:
            timeout = float(timeout_raw)
        except ValueError as exc:
            raise ValueError("GENERATION_STUDIO_IMAGE_DRIVER_TIMEOUT_SECONDS is invalid") from exc
        config = VercelAiGatewayConfig(
            provider_id=os.environ.get("GENERATION_STUDIO_IMAGE_PROVIDER_ID", DEFAULT_IMAGE_PROVIDER_ID).strip() or DEFAULT_IMAGE_PROVIDER_ID,
            model_id=os.environ.get("GENERATION_STUDIO_IMAGE_MODEL_ID", DEFAULT_IMAGE_MODEL_ID).strip() or DEFAULT_IMAGE_MODEL_ID,
            driver_path=os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_PATH", VercelAiGatewayConfig.driver_path),
            node_executable=os.environ.get("GENERATION_STUDIO_NODE_EXECUTABLE", "node"),
            timeout_seconds=timeout,
        )
        return cls(config, cwd=os.environ.get("GENERATION_STUDIO_IMAGE_DRIVER_CWD") or None)


# Concise aliases used by worker integrations and downstream tests.
VercelAiGatewayProvider = VercelAiGatewayImageProvider
FakeImageProvider = FakeImageGenerationProvider

__all__ = [
    "FakeImageGenerationProvider",
    "FakeImageProvider",
    "ImageGenerationProvider",
    "ImageProviderRegistry",
    "ImageGenerationProviderError",
    "ImageGenerationProviderRequest",
    "ImageGenerationProviderResult",
    "ImageInput",
    "DEFAULT_IMAGE_PROVIDER_ID",
    "DEFAULT_IMAGE_MODEL_ID",
    "DEFAULT_IMAGE_DRIVER_PATH",
    "IMAGE_INPUT_MAX_BYTES",
    "IMAGE_INPUT_TOTAL_MAX_BYTES",
    "VERCEL_IMAGE_INPUT_TOTAL_MAX_BYTES",
    "IMAGE_OUTPUT_MAX_BYTES",
    "IMAGE_PROMPT_MAX_LENGTH",
    "IMAGE_TIMEOUT_MAX_MS",
    "VercelAiGatewayConfig",
    "VercelAiGatewayImageProvider",
    "VercelAiGatewayProvider",
]

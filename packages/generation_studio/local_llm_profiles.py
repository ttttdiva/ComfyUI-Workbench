"""Server-owned profiles for local OpenAI-compatible model runtimes.

The profile registry is intentionally independent from the process manager.  A
profile describes a model and its llama.cpp requirements; the runtime manager
is responsible for locating a configured file, checking the host, and owning
the child process.  Keeping this metadata in one small module prevents a
model-specific branch from leaking into the API, worker, or provider adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path, PureWindowsPath
import re
from types import MappingProxyType
from typing import Mapping


# The ordinary Qwen3.8 GGUF is the managed default because it is present on
# the target host.  The Heretic profile remains an explicit compatibility
# option, but it must never be selected implicitly when its artifact is
# absent.
DEFAULT_LOCAL_LLM_PROFILE_ID = "qwen3.8-27b"


@dataclass(frozen=True, slots=True)
class LocalLLMProfile:
    """Immutable model metadata consumed by the local runtime manager."""

    id: str
    label: str
    runtime: str
    served_alias: str
    gguf_filename: str
    source_repository: str
    source_url: str
    quantization: str
    default_context_size: int
    native_context_size: int
    minimum_llama_cpp_build: int
    reasoning_tools_minimum_llama_cpp_build: int
    required_args: tuple[str, ...] = ()
    reasoning: bool = False
    tools: bool = False
    image: bool = False
    audio: bool = False
    reasoning_effort: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    mtp_supported: bool = False
    mtp_mode: str = "unavailable"
    verification: Mapping[str, str] = field(default_factory=dict)
    # ``model_directory`` is relative to ``default_model_root`` when the
    # profile owns a known local artifact location.  Text profiles keep the
    # historical environment/root resolution by leaving both fields empty.
    model_directory: str = ""
    default_model_root: str | None = None
    mmproj_filename: str | None = None
    mmproj_sha256: str | None = None
    n_gpu_layers: str = "all"
    fit: str | None = None
    license: str = "unknown"

    def __post_init__(self) -> None:
        if not self.id or not self.label or not self.served_alias:
            raise ValueError("local LLM profile identifiers and labels are required")
        if not self.source_repository or not self.source_url or not self.quantization:
            raise ValueError("local LLM profile source and quantization metadata are required")
        source_unknown = self.source_repository == "unknown" or self.source_url == "unknown"
        if source_unknown and (self.source_repository != "unknown" or self.source_url != "unknown"):
            raise ValueError("local LLM profile source metadata must be jointly unknown")
        if not source_unknown and not self.source_url.startswith("https://"):
            raise ValueError("local LLM profile source URL must use HTTPS")
        if self.runtime != "llama_cpp":
            raise ValueError("unsupported local LLM runtime")
        if not self.gguf_filename.endswith(".gguf"):
            raise ValueError("local LLM profile must identify a GGUF file")
        if self.default_context_size < 1 or self.native_context_size < self.default_context_size:
            raise ValueError("local LLM profile context sizes are invalid")
        if self.minimum_llama_cpp_build < 1 or self.reasoning_tools_minimum_llama_cpp_build < self.minimum_llama_cpp_build:
            raise ValueError("local LLM profile build gates are invalid")
        model_directory_path = Path(self.model_directory)
        if self.model_directory and (
            model_directory_path.is_absolute()
            or PureWindowsPath(self.model_directory).is_absolute()
            or ".." in model_directory_path.parts
            or ".." in PureWindowsPath(self.model_directory).parts
        ):
            raise ValueError("local LLM profile model directory must be relative")
        if self.default_model_root is not None and not (
            Path(self.default_model_root).is_absolute()
            or PureWindowsPath(self.default_model_root).is_absolute()
        ):
            raise ValueError("local LLM profile default model root must be absolute")
        if self.mmproj_filename is not None and not self.mmproj_filename.endswith(".gguf"):
            raise ValueError("local LLM profile projector must be a GGUF file")
        if self.mmproj_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", self.mmproj_sha256):
            raise ValueError("local LLM profile projector hash is invalid")
        if not isinstance(self.n_gpu_layers, str) or not (self.n_gpu_layers == "all" or self.n_gpu_layers.isdigit()):
            raise ValueError("local LLM profile GPU layer setting is invalid")
        if self.fit is not None and self.fit not in {"on", "off"}:
            raise ValueError("local LLM profile fit setting is invalid")
        if not self.license:
            raise ValueError("local LLM profile license metadata is required")
        if self.default_reasoning_effort is not None and self.default_reasoning_effort not in self.reasoning_effort:
            raise ValueError("default reasoning effort must be supported by the profile")
        # Copy caller-owned mappings into an immutable mapping so metadata
        # cannot change after a catalog row has been published.
        object.__setattr__(self, "verification", MappingProxyType(dict(self.verification)))

    @property
    def model_id(self) -> str:
        """Compatibility spelling used by runtime/provider projections."""

        return self.id

    @property
    def projector_filename(self) -> str | None:
        """Compatibility spelling for the llama.cpp ``--mmproj`` artifact."""

        return self.mmproj_filename

    @property
    def projector_sha256(self) -> str | None:
        return self.mmproj_sha256

    @property
    def model_sha256(self) -> str | None:
        value = self.verification.get("sha256")
        return value if isinstance(value, str) else None

    @property
    def capabilities(self) -> Mapping[str, bool]:
        return MappingProxyType(
            {
                "reasoning": self.reasoning,
                "tools": self.tools,
                "image": self.image,
                "audio": self.audio,
            }
        )


QWEN38_HERETIC_PROFILE = LocalLLMProfile(
    id="qwen3.8-27b-heretic-uncensored",
    label="Qwen3.8-27B Heretic Abliterated Uncensored Q4_K_M",
    runtime="llama_cpp",
    served_alias="qwen3.8-27b-heretic-uncensored",
    gguf_filename="Qwen3.8-27B-Heretic-Q4_K_M.gguf",
    source_repository="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
    source_url="https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
    quantization="Q4_K_M",
    default_context_size=32_768,
    native_context_size=262_144,
    minimum_llama_cpp_build=7_990,
    reasoning_tools_minimum_llama_cpp_build=10_227,
    required_args=("--jinja",),
    reasoning=True,
    tools=True,
    image=False,
    audio=False,
    reasoning_effort=("low", "medium", "xhigh"),
    default_reasoning_effort="xhigh",
    mtp_supported=False,
    mtp_mode="unavailable",
)


QWEN38_OFFICIAL_PROFILE = LocalLLMProfile(
    id=DEFAULT_LOCAL_LLM_PROFILE_ID,
    label="Qwen3.8-27B 通常版 UD-Q4_K_XL",
    runtime="llama_cpp",
    served_alias=DEFAULT_LOCAL_LLM_PROFILE_ID,
    gguf_filename="Qwen3.8-27B-UD-Q4_K_XL.gguf",
    source_repository="unsloth/Qwen3.8-27B-GGUF",
    source_url="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF",
    quantization="UD-Q4_K_XL",
    default_context_size=32_768,
    native_context_size=262_144,
    minimum_llama_cpp_build=7_990,
    reasoning_tools_minimum_llama_cpp_build=10_227,
    required_args=("--jinja",),
    reasoning=True,
    tools=True,
    image=False,
    audio=False,
    reasoning_effort=("low", "medium", "xhigh"),
    default_reasoning_effort="xhigh",
    # The sidecar is intentionally not enabled by the standalone Workbench
    # profile.  A separate artifact/build gate is required before MTP can be
    # advertised or launched.
    mtp_supported=False,
    mtp_mode="unavailable",
)

# ``QWEN38_NORMAL_PROFILE`` is a descriptive alias for callers that avoid
# the upstream "official" wording.  Both names refer to the same immutable
# profile object and therefore cannot drift.
QWEN38_NORMAL_PROFILE = QWEN38_OFFICIAL_PROFILE


DARK_SCARLETT_PROFILE = LocalLLMProfile(
    id="dark-scarlett-27b-v2.0",
    label="Dark-Scarlett-27B-v2.0 Q4_K_M (vision)",
    runtime="llama_cpp",
    served_alias="dark-scarlett-27b-v2.0",
    gguf_filename="Dark-Scarlett-27B-v2.0-Q4_K_M.gguf",
    source_repository="unknown",
    source_url="unknown",
    quantization="Q4_K_M",
    default_context_size=32_768,
    native_context_size=262_144,
    minimum_llama_cpp_build=10_405,
    reasoning_tools_minimum_llama_cpp_build=10_405,
    required_args=("--jinja",),
    model_directory="dark-scarlett-27b-v2.0",
    default_model_root=r"F:\AI\models\Cold_F\llm",
    mmproj_filename="MMPROJ-Dark-Scarlett-27B-v2.0-Q8_0.gguf",
    mmproj_sha256="08af092b6bf0e29ef907170e2e0ef8c284333779962fcf7dac4a05a759056637",
    n_gpu_layers="999",
    fit="off",
    license="unknown",
    reasoning=True,
    tools=False,
    image=True,
    audio=False,
    reasoning_effort=("low", "medium", "xhigh"),
    default_reasoning_effort="xhigh",
    mtp_supported=False,
    mtp_mode="unavailable",
    verification={
        "sha256": "464c09dd5fb42bd8b8e61b8d3c6e368c75d1089a3cf5ed01bd47ac0c9b46739b",
        "mmproj_sha256": "08af092b6bf0e29ef907170e2e0ef8c284333779962fcf7dac4a05a759056637",
        "runtime": "b10405 cuda13.3",
        "source": "unknown",
        "license": "unknown",
    },
)


LOCAL_LLM_PROFILES: Mapping[str, LocalLLMProfile] = MappingProxyType(
    {
        QWEN38_OFFICIAL_PROFILE.id: QWEN38_OFFICIAL_PROFILE,
        QWEN38_HERETIC_PROFILE.id: QWEN38_HERETIC_PROFILE,
        DARK_SCARLETT_PROFILE.id: DARK_SCARLETT_PROFILE,
    }
)


def get_local_llm_profile(profile_id: str = DEFAULT_LOCAL_LLM_PROFILE_ID) -> LocalLLMProfile:
    """Resolve a profile by its server-owned identifier, failing closed."""

    try:
        return LOCAL_LLM_PROFILES[profile_id]
    except (KeyError, TypeError):
        raise KeyError("unknown local LLM profile") from None


def all_local_llm_profiles() -> tuple[LocalLLMProfile, ...]:
    return tuple(LOCAL_LLM_PROFILES.values())


def resolve_profile_model_path(
    profile: LocalLLMProfile | str = QWEN38_OFFICIAL_PROFILE,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve a configured model root without accepting browser input.

    The runtime process may supply a server-owned environment mapping.  A
    configured path can be either a model file or a directory; in both cases
    the profile's immutable filename is enforced.  If no root is configured,
    returning the profile filename relative to the current working directory
    keeps the result explicitly unavailable rather than inventing a host path.
    """

    if isinstance(profile, str):
        resolved = get_local_llm_profile(profile)
    else:
        # Paths are a server-owned projection of an immutable registry entry;
        # do not let a caller construct a look-alike profile with an arbitrary
        # filename and smuggle it into runtime configuration.
        try:
            canonical = get_local_llm_profile(profile.id)
        except (AttributeError, KeyError):
            raise ValueError("unknown local LLM profile") from None
        if canonical != profile:
            raise ValueError("local LLM profile is not server-owned")
        resolved = canonical
    values = os.environ if env is None else env
    raw = next(
        (
            values[name].strip()
            for name in (
                "GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH",
                "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT",
                "GENERATION_STUDIO_LOCAL_MODEL_ROOT",
            )
            if values.get(name) and values[name].strip()
        ),
        None,
    )
    if resolved.default_model_root is not None:
        # The accepted VLM artifact is in a separate, server-owned Cold_F
        # root.  The launcher text-model root must not silently redirect this
        # profile to a sibling that does not contain its projector.
        return Path(resolved.default_model_root) / resolved.model_directory / resolved.gguf_filename
    if raw is None:
        return Path(resolved.gguf_filename)
    candidate = Path(raw).expanduser()
    if candidate.suffix.lower() == ".gguf":
        if candidate.name != resolved.gguf_filename:
            raise ValueError("configured local model filename does not match profile")
        return candidate
    return candidate / resolved.gguf_filename


# Small aliases make the profile registry convenient for adapters while
# keeping one canonical lookup implementation.
profile_for = get_local_llm_profile
get_profile = get_local_llm_profile


__all__ = [
    "DARK_SCARLETT_PROFILE",
    "DEFAULT_LOCAL_LLM_PROFILE_ID",
    "LOCAL_LLM_PROFILES",
    "LocalLLMProfile",
    "QWEN38_NORMAL_PROFILE",
    "QWEN38_OFFICIAL_PROFILE",
    "QWEN38_HERETIC_PROFILE",
    "all_local_llm_profiles",
    "get_local_llm_profile",
    "get_profile",
    "profile_for",
    "resolve_profile_model_path",
]

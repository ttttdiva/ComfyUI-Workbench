"""Optional, server-owned configuration for shared local runtime profiles."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
from collections.abc import Mapping


@dataclass(frozen=True)
class SharedLocalProfile:
    profile_id: str

    @property
    def model_id(self) -> str:
        return f"shared:{self.profile_id}"


@dataclass(frozen=True)
class SharedLocalConfig:
    enabled: bool = False
    origin: str = "http://127.0.0.1:47641"
    profiles: tuple[SharedLocalProfile, ...] = ()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "SharedLocalConfig":
        env = os.environ if environ is None else environ
        enabled = env.get("GENERATION_STUDIO_SHARED_LOCAL_LLM_ENABLED", "").strip().lower()
        if enabled not in {"1", "true", "yes", "on"}:
            return cls()
        origin = env.get("GENERATION_STUDIO_SHARED_LOCAL_LLM_ORIGIN", cls.origin).strip().rstrip("/")
        raw = env.get("GENERATION_STUDIO_SHARED_LOCAL_LLM_PROFILE_ID", "").strip()
        # Fail closed for invalid optional settings without preventing startup.
        if origin != cls.origin or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", raw):
            return cls()
        return cls(enabled=True, origin=origin, profiles=(SharedLocalProfile(raw),))

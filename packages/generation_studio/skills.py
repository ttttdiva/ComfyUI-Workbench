"""Mini-Agent compatible ``SKILL.md`` discovery and progressive disclosure.

The Generation Studio skill boundary intentionally stops at parsing and
versioning.  A skill may describe actions and ship reference assets/scripts,
but those files are never executed by this module.  The browser and agent are
given opaque ``skill://`` URIs instead of filesystem paths.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import unquote

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .domain import opaque_id
from .security import reject_secret_or_path


SKILL_FILENAME = "SKILL.md"
SKILL_CATEGORIES = ("scripts", "references", "assets")
SKILL_ALLOWED_TOOLS = frozenset(
    {
        "canvas_action",
        "generate_image",
        "generate_video",
        "read_asset",
        "get_skill",
    }
)
SKILL_URI_PREFIX = "skill://"
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_SKILL_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$", re.I)
_SAFE_RELATIVE = re.compile(r"^[^\\/\x00]+(?:/[^\\/\x00]+)*$")
_SKILL_ID = re.compile(r"^skd_[A-Za-z0-9_-]{2,160}$")
_SKILL_VERSION_ID = re.compile(r"^skv_[A-Za-z0-9_-]{2,160}$")


class SkillParseError(ValueError):
    """A malformed or unsafe ``SKILL.md`` document."""


class SkillResourceNotFound(KeyError):
    """The requested resource is not part of the immutable skill version."""


class SkillCompatibilityError(ValueError):
    """A skill requests a tool not exposed by Generation Studio."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bounded_text(value: Any, field: str, *, max_length: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SkillParseError(f"{field} must be text")
    if not allow_empty and not value.strip():
        raise SkillParseError(f"{field} must not be empty")
    if len(value) > max_length:
        raise SkillParseError(f"{field} exceeds {max_length} characters")
    reject_secret_or_path(value, field)
    return value


def _normalise_allowed_tools(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        # Mini-Agent examples use both a YAML sequence and a whitespace or
        # comma separated string.  Preserve order while removing duplicates.
        values: Sequence[Any] = tuple(item for item in re.split(r"[,\s]+", value) if item)
    elif isinstance(value, (list, tuple, set)):
        values = tuple(value)
    else:
        raise SkillParseError("allowed-tools must be a sequence or string")
    result: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip() or len(item) > 128:
            raise SkillParseError("allowed-tools entries must be non-empty text")
        tool = item.strip()
        if tool not in result:
            result.append(tool)
    return tuple(result)


def _normalise_metadata(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise SkillParseError("metadata must be a mapping")
    metadata = {str(key): child for key, child in value.items()}
    reject_secret_or_path(metadata, "metadata")
    return metadata


def _yaml_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split and parse YAML frontmatter without making PyYAML mandatory."""

    # UTF-8 BOMs are harmless in uploaded documents and are accepted by the
    # Mini-Agent loader, but the delimiter must still be the first line.
    normalized = text.lstrip("\ufeff")
    lines = normalized.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise SkillParseError("SKILL.md must start with YAML frontmatter")
    end_index: int | None = None
    for index in range(1, len(lines)):
        if lines[index].strip() in {"---", "..."}:
            end_index = index
            break
    if end_index is None:
        raise SkillParseError("SKILL.md frontmatter is not terminated")
    raw_yaml = "".join(lines[1:end_index])
    body = "".join(lines[end_index + 1 :])
    try:
        import yaml  # type: ignore[import-not-found]

        parsed = yaml.safe_load(raw_yaml) if raw_yaml.strip() else {}
    except ImportError:
        parsed = _minimal_yaml_mapping(raw_yaml)
    except Exception as exc:  # PyYAML's scanner/parser errors
        raise SkillParseError(f"invalid SKILL.md frontmatter: {exc}") from exc
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, Mapping):
        raise SkillParseError("SKILL.md frontmatter must be a mapping")
    return {str(key): value for key, value in parsed.items()}, body


def _minimal_yaml_mapping(raw_yaml: str) -> dict[str, Any]:
    """Small fallback parser for environments without PyYAML.

    It intentionally accepts only scalar keys and simple ``- item`` lists;
    complex metadata should use the declared optional PyYAML dependency of the
    host application rather than being interpreted ambiguously.
    """

    result: dict[str, Any] = {}
    current_list: str | None = None
    for line in raw_yaml.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("-"):
            if current_list is None:
                raise SkillParseError("invalid YAML list")
            result.setdefault(current_list, []).append(stripped[1:].strip().strip("'\""))
            continue
        if ":" not in stripped:
            raise SkillParseError("unsupported YAML frontmatter")
        key, value = stripped.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value:
            current_list = None
            if value.lower() in {"true", "false"}:
                parsed: Any = value.lower() == "true"
            else:
                parsed = value.strip("'\"")
            result[key] = parsed
        else:
            current_list = key
            result[key] = []
    return result


def _safe_relative_path(value: str, *, category: str | None = None) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise SkillResourceNotFound("resource path is invalid")
    decoded = unquote(value).replace("\\", "/")
    # Reject rather than normalise traversal.  This prevents encoded and
    # Windows-style traversal from being converted into a valid path.
    if decoded.startswith("/") or re.match(r"^[A-Za-z]:", decoded) or any(
        part in {"", ".", ".."} for part in decoded.split("/")
    ):
        raise SkillResourceNotFound("resource path traversal is not allowed")
    if not _SAFE_RELATIVE.fullmatch(decoded):
        raise SkillResourceNotFound("resource path is invalid")
    if category is not None:
        if category not in SKILL_CATEGORIES or not decoded.startswith(category + "/"):
            raise SkillResourceNotFound("resource is outside its declared category")
    return decoded


class SkillFrontmatter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    license: str | None = None
    allowed_tools: tuple[str, ...] = Field(default=())
    metadata: dict[str, Any] = Field(default_factory=dict)
    compatibility: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            raise SkillParseError("frontmatter must be a mapping")
        raw = dict(value)
        if "allowed-tools" in raw:
            raw["allowed_tools"] = raw.pop("allowed-tools")
        unknown = set(raw) - {"name", "description", "license", "allowed_tools", "metadata", "compatibility"}
        if unknown:
            raise SkillParseError(f"unsupported frontmatter fields: {', '.join(sorted(map(str, unknown)))}")
        raw["allowed_tools"] = _normalise_allowed_tools(raw.get("allowed_tools"))
        raw["metadata"] = _normalise_metadata(raw.get("metadata"))
        if raw.get("license") is not None:
            raw["license"] = _bounded_text(raw["license"], "license", max_length=256)
        if raw.get("compatibility") is not None:
            raw["compatibility"] = _bounded_text(raw["compatibility"], "compatibility", max_length=1024)
        return raw

    @model_validator(mode="after")
    def validate_values(self) -> "SkillFrontmatter":
        _bounded_text(self.name, "name", max_length=64)
        if not _SKILL_NAME.fullmatch(self.name):
            raise SkillParseError("name contains unsupported characters")
        _bounded_text(self.description, "description", max_length=4096)
        return self

    @property
    def allowed_tools_yaml(self) -> tuple[str, ...]:
        return self.allowed_tools


class SkillResource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    uri: str
    path: str
    category: str
    content_sha256: str
    size_bytes: int = Field(ge=0)
    media_type: str | None = None

    @model_validator(mode="after")
    def validate_resource(self) -> "SkillResource":
        if not self.uri.startswith(SKILL_URI_PREFIX):
            raise ValueError("skill resource URI is invalid")
        _safe_relative_path(self.path, category=self.category)
        if not _SHA256.fullmatch(self.content_sha256):
            raise ValueError("resource checksum must be lowercase SHA-256")
        return self


class SkillResourcePayload(BaseModel):
    """One on-demand resource and its bytes, with no source path disclosure."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    resource: SkillResource
    content: bytes

    @property
    def uri(self) -> str:
        return self.resource.uri

    @property
    def path(self) -> str:
        return self.resource.path

    @property
    def text(self) -> str:
        return self.content.decode("utf-8")

    @property
    def content_base64(self) -> str:
        return base64.b64encode(self.content).decode("ascii")


class SkillMetadata(BaseModel):
    """Level-1 progressive-disclosure payload (no body/resources)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    skill_id: str
    skill_version_id: str
    name: str
    description: str
    compatibility: str | None = None
    compatible: bool = True
    blocked_reason: str | None = None

    @property
    def version_id(self) -> str:
        return self.skill_version_id

    @property
    def id(self) -> str:
        return self.skill_id


class SkillDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    skill_id: str
    name: str
    description: str
    source: str | None = None
    latest_version_id: str
    enabled: bool = True
    created_at: datetime

    @property
    def id(self) -> str:
        return self.skill_id


class SkillVersion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    skill_version_id: str
    skill_id: str
    version: int = Field(ge=1)
    content_sha256: str
    frontmatter: SkillFrontmatter
    body_text: str
    resource_manifest: tuple[SkillResource, ...] = ()
    source: str | None = None
    created_at: datetime
    compatible: bool = True
    blocked_reason: str | None = None

    @property
    def id(self) -> str:
        return self.skill_version_id

    @property
    def version_id(self) -> str:
        return self.skill_version_id

    @property
    def definition_id(self) -> str:
        return self.skill_id

    @property
    def name(self) -> str:
        return self.frontmatter.name

    @property
    def description(self) -> str:
        return self.frontmatter.description

    @property
    def compatibility(self) -> str | None:
        return self.frontmatter.compatibility

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        return self.frontmatter.allowed_tools

    @property
    def frontmatter_json(self) -> dict[str, Any]:
        payload = self.frontmatter.model_dump(mode="json")
        payload["allowed-tools"] = payload.pop("allowed_tools")
        return payload

    @property
    def resource_manifest_json(self) -> tuple[dict[str, Any], ...]:
        return tuple(item.model_dump(mode="json") for item in self.resource_manifest)

    def level_one(self) -> SkillMetadata:
        return SkillMetadata(
            skill_id=self.skill_id,
            skill_version_id=self.skill_version_id,
            name=self.name,
            description=self.description,
            compatibility=self.compatibility,
            compatible=self.compatible,
            blocked_reason=self.blocked_reason,
        )

    def resource(self, path: str) -> SkillResource:
        normalized = _safe_relative_path(path)
        for resource in self.resource_manifest:
            if resource.path == normalized:
                return resource
        raise SkillResourceNotFound(path)


def _skill_compatibility(frontmatter: SkillFrontmatter) -> tuple[bool, str | None]:
    unknown = tuple(tool for tool in frontmatter.allowed_tools if tool not in SKILL_ALLOWED_TOOLS)
    if unknown:
        return False, f"unsupported allowed tool: {', '.join(unknown)}"
    return True, None


def _resource_manifest(root: Path, version_id: str) -> tuple[SkillResource, ...]:
    resources: list[SkillResource] = []
    root_resolved = root.resolve()
    total_bytes = 0
    max_file_bytes = 32 * 1024 * 1024
    max_total_bytes = 128 * 1024 * 1024
    for category in SKILL_CATEGORIES:
        base = root / category
        if not base.exists():
            continue
        if not base.is_dir() or base.is_symlink():
            raise SkillParseError(f"skill {category} must be a directory")
        for path in sorted(base.rglob("*")):
            if path.is_symlink() or not path.is_file():
                raise SkillParseError("skill resources may not contain symlinks or special files")
            try:
                resolved = path.resolve()
                resolved.relative_to(root_resolved)
            except (OSError, ValueError) as exc:
                raise SkillParseError("skill resource escapes skill root") from exc
            relative = _safe_relative_path(path.relative_to(root).as_posix(), category=category)
            size = path.stat().st_size
            total_bytes += size
            if size > max_file_bytes or total_bytes > max_total_bytes:
                raise SkillParseError("skill resources exceed size limits")
            data = path.read_bytes()
            resources.append(
                SkillResource(
                    uri=f"{SKILL_URI_PREFIX}{version_id}/{relative}",
                    path=relative,
                    category=category,
                    content_sha256=_sha256(data),
                    size_bytes=size,
                    media_type=None,
                )
            )
    return tuple(resources)


def parse_skill_markdown(
    text: str,
    *,
    skill_id: str | None = None,
    skill_version_id: str | None = None,
    version: int = 1,
    source: str | None = None,
    resource_manifest: Iterable[SkillResource] = (),
    raw_bytes: bytes | None = None,
) -> SkillVersion:
    """Parse one SKILL.md body into an immutable version snapshot."""

    if not isinstance(text, str):
        raise SkillParseError("SKILL.md must be UTF-8 text")
    if source is not None:
        reject_secret_or_path(source, "skill.source")
    frontmatter, body = _yaml_frontmatter(text)
    typed = SkillFrontmatter.model_validate(frontmatter)
    # Keep body limits bounded to prevent an import from becoming an agent
    # prompt memory exhaustion vector.  Empty bodies are valid Mini-Agent
    # metadata-only skills and are disclosed as an empty Level 2 body.
    if len(body) > 2 * 1024 * 1024:
        raise SkillParseError("SKILL.md body exceeds 2 MiB")
    reject_secret_or_path(body, "skill.body")
    sid = skill_id or opaque_id("skd")
    svid = skill_version_id or opaque_id("skv")
    if not _SKILL_ID.fullmatch(sid) or not _SKILL_VERSION_ID.fullmatch(svid):
        raise SkillParseError("skill IDs must use server-issued prefixes")
    if version < 1:
        raise SkillParseError("skill version must be positive")
    content_sha = _sha256(raw_bytes if raw_bytes is not None else text.encode("utf-8"))
    compatible, blocked_reason = _skill_compatibility(typed)
    return SkillVersion(
        skill_version_id=svid,
        skill_id=sid,
        version=version,
        content_sha256=content_sha,
        frontmatter=typed,
        body_text=body,
        resource_manifest=tuple(resource_manifest),
        source=source,
        created_at=_now(),
        compatible=compatible,
        blocked_reason=blocked_reason,
    )


def discover_skill_roots(root: str | os.PathLike[str]) -> tuple[Path, ...]:
    """Recursively discover directories containing a root ``SKILL.md``."""

    base = Path(root)
    if not base.exists() or not base.is_dir():
        raise SkillParseError("skill root does not exist or is not a directory")
    resolved = base.resolve()
    result: list[Path] = []
    for candidate in sorted(base.rglob(SKILL_FILENAME)):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        try:
            candidate.resolve().relative_to(resolved)
        except (ValueError, OSError) as exc:
            raise SkillParseError("skill discovery escaped root") from exc
        result.append(candidate.parent)
    return tuple(result)


def load_skill_directory(
    root: str | os.PathLike[str],
    *,
    skill_id: str | None = None,
    version: int = 1,
    skill_version_id: str | None = None,
) -> tuple[SkillDefinition, SkillVersion]:
    """Load one directory; resource bytes remain server-side and unexposed."""

    path = Path(root)
    if not path.exists() or not path.is_dir() or path.is_symlink():
        raise SkillParseError("skill root is not a directory")
    document = path / SKILL_FILENAME
    if not document.exists() or not document.is_file() or document.is_symlink():
        raise SkillParseError("skill root must contain SKILL.md")
    raw = document.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillParseError("SKILL.md must be UTF-8") from exc
    sid = skill_id or opaque_id("skd")
    svid = skill_version_id or opaque_id("skv")
    resources = _resource_manifest(path, svid)
    versioned = parse_skill_markdown(
        text,
        skill_id=sid,
        skill_version_id=svid,
        version=version,
        source=None,
        resource_manifest=resources,
        raw_bytes=raw,
    )
    definition = SkillDefinition(
        skill_id=sid,
        name=versioned.name,
        description=versioned.description,
        source=None,
        latest_version_id=svid,
        created_at=versioned.created_at,
    )
    return definition, versioned


load_skill = load_skill_directory


def skill_metadata(version: SkillVersion) -> SkillMetadata:
    """Project an immutable version to Level 1 context."""

    return version.level_one()


def get_skill_resource(loader: SkillLoader, skill_version_id: str, relative_path: str) -> SkillResourcePayload:
    """Explicit Level 3 helper used by API/agent adapters."""

    return loader.get_resource(skill_version_id, relative_path)


class SkillLoader:
    """In-memory skill registry implementing Level 1/2/3 disclosure."""

    def __init__(
        self,
        roots: Iterable[str | os.PathLike[str]] = (),
        *,
        skills_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.definitions: dict[str, SkillDefinition] = {}
        self.versions: dict[str, SkillVersion] = {}
        self.loaded_skills: dict[str, SkillVersion] = {}
        self._by_name: dict[str, str] = {}
        self._content_hashes: set[tuple[str, str]] = set()
        self._resource_bytes: dict[tuple[str, str], bytes] = {}
        self._discovered_roots: set[Path] = set()
        self.skill_roots: tuple[Path, ...] = ()
        if skills_dir is not None:
            roots = (skills_dir,)
        elif isinstance(roots, (str, os.PathLike)):
            roots = (roots,)
        root_paths = tuple(Path(root) for root in roots)
        self.skill_roots = root_paths
        for root in root_paths:
            if (root / SKILL_FILENAME).is_file():
                self.import_directory(root)
            elif root.is_dir():
                self.discover(root)

    def discover(self, root: str | os.PathLike[str]) -> tuple[SkillVersion, ...]:
        versions: list[SkillVersion] = []
        for directory in discover_skill_roots(root):
            resolved = directory.resolve()
            if resolved in self._discovered_roots:
                continue
            _, versioned = self.import_directory(directory)
            self._discovered_roots.add(resolved)
            versions.append(versioned)
        return tuple(versions)

    def discover_skills(self, root: str | os.PathLike[str] | None = None) -> tuple[SkillVersion, ...]:
        roots = (Path(root),) if root is not None else self.skill_roots
        loaded: list[SkillVersion] = []
        for candidate in roots:
            loaded.extend(self.discover(candidate))
        return tuple(loaded)

    def import_directory(
        self,
        root: str | os.PathLike[str],
        *,
        source: str | None = None,
        skill_id: str | None = None,
        version: int | None = None,
    ) -> tuple[SkillDefinition, SkillVersion]:
        path = Path(root)
        if source is not None:
            reject_secret_or_path(source, "skill.source")
        # Reuse the parser, then add the source only in the immutable snapshot.
        definition, loaded = load_skill_directory(path, skill_id=skill_id, version=version or 1)
        if source is not None:
            loaded = loaded.model_copy(update={"source": source})
            definition = definition.model_copy(update={"source": source})
        existing_id = self._by_name.get(loaded.name)
        if existing_id and existing_id != loaded.skill_id:
            # A name identifies one skill definition; imports from another root
            # become subsequent versions rather than ambiguous definitions.
            loaded = loaded.model_copy(update={"skill_id": existing_id})
            definition = definition.model_copy(update={"skill_id": existing_id})
        definition = self.definitions.get(loaded.skill_id, definition)
        if version is None and loaded.skill_id in self.definitions:
            latest = [item.version for item in self.versions.values() if item.skill_id == loaded.skill_id]
            next_version = max(latest, default=0) + 1
            loaded = loaded.model_copy(update={"version": next_version})
            definition = definition.model_copy(update={"latest_version_id": loaded.skill_version_id})
        key = (loaded.skill_id, loaded.content_sha256)
        if key in self._content_hashes:
            raise SkillParseError("duplicate skill version content hash")
        self._content_hashes.add(key)
        definition = definition.model_copy(update={"latest_version_id": loaded.skill_version_id})
        self.definitions[definition.skill_id] = definition
        self.versions[loaded.skill_version_id] = loaded
        self.loaded_skills[loaded.name] = loaded
        self._by_name[loaded.name] = definition.skill_id
        self._discovered_roots.add(path.resolve())
        for resource in loaded.resource_manifest:
            # Read once while the importer still has the trusted root.  The
            # public DTO retains only a URI/checksum, never this source path.
            resource_path = path / Path(resource.path)
            self._resource_bytes[(loaded.skill_version_id, resource.path)] = resource_path.read_bytes()
        return definition, loaded

    def load_skill(self, skill_path: str | os.PathLike[str]) -> SkillVersion:
        """Mini-Agent compatible single-file loader (returns Level 2 DTO)."""

        path = Path(skill_path)
        root = path.parent if path.name == SKILL_FILENAME else path
        _, version = self.import_directory(root)
        return version

    # Explicit aliases used by API/application code.
    import_skill = import_directory

    def import_markdown(
        self,
        text: str,
        *,
        source: str | None = None,
        skill_id: str | None = None,
        version: int | None = None,
        resource_manifest: Iterable[SkillResource] = (),
    ) -> tuple[SkillDefinition, SkillVersion]:
        """Register uploaded ``SKILL.md`` content without filesystem access."""

        # Parse once to discover the name/hash, then issue a new opaque version
        # ID.  Existing name/content checks are identical to directory imports.
        sid = skill_id
        if sid is None:
            try:
                existing_name = SkillFrontmatter.model_validate(_yaml_frontmatter(text)[0]).name
            except Exception:
                raise
            sid = self._by_name.get(existing_name) or opaque_id("skd")
        prior_versions = [item.version for item in self.versions.values() if item.skill_id == sid]
        next_version = version or (max(prior_versions, default=0) + 1)
        versioned = parse_skill_markdown(
            text,
            skill_id=sid,
            skill_version_id=opaque_id("skv"),
            version=next_version,
            source=source,
            resource_manifest=resource_manifest,
        )
        if (sid, versioned.content_sha256) in self._content_hashes:
            raise SkillParseError("duplicate skill version content hash")
        definition = self.definitions.get(
            sid,
            SkillDefinition(
                skill_id=sid,
                name=versioned.name,
                description=versioned.description,
                source=source,
                latest_version_id=versioned.skill_version_id,
                created_at=versioned.created_at,
            ),
        ).model_copy(update={"latest_version_id": versioned.skill_version_id})
        self._content_hashes.add((sid, versioned.content_sha256))
        self.definitions[sid] = definition
        self.versions[versioned.skill_version_id] = versioned
        self.loaded_skills[versioned.name] = versioned
        self._by_name[versioned.name] = sid
        return definition, versioned

    import_content = import_markdown

    def list_skills(self, *_scope: Any) -> tuple[SkillMetadata, ...]:
        versions = sorted(
            (
                self.versions[item.latest_version_id]
                for item in self.definitions.values()
                if item.latest_version_id in self.versions
                and self.versions[item.latest_version_id].compatible
            ),
            key=lambda item: item.name.casefold(),
        )
        return tuple(item.level_one() for item in versions)

    def list_skill_names(self, *_scope: Any) -> tuple[str, ...]:
        return tuple(item.name for item in self.list_skills())

    def get_definition(self, skill_id_or_name: str | Any, maybe_skill_id: str | None = None) -> SkillDefinition:
        # Scope-aware Canvas stores pass ``(scope, id)``.  Skills are imported
        # from an authenticated server boundary, so the in-memory projection
        # has no additional scope state but accepts that call shape.
        if maybe_skill_id is not None:
            skill_id_or_name = maybe_skill_id
        skill_id = skill_id_or_name if skill_id_or_name in self.definitions else self._by_name.get(skill_id_or_name)
        if skill_id is None or skill_id not in self.definitions:
            raise KeyError(skill_id_or_name)
        return self.definitions[skill_id]

    def get_skill(
        self,
        skill_id_or_name: str | Any,
        maybe_skill_id: str | None = None,
        *,
        version_id: str | None = None,
        include_body: bool = True,
    ) -> SkillVersion | SkillMetadata:
        if maybe_skill_id is not None:
            skill_id_or_name = maybe_skill_id
        definition = self.get_definition(skill_id_or_name)
        selected = self.versions.get(version_id or definition.latest_version_id)
        if selected is None or selected.skill_id != definition.skill_id:
            raise KeyError(version_id or definition.latest_version_id)
        if not selected.compatible:
            raise SkillCompatibilityError(selected.blocked_reason or "skill is blocked")
        return selected if include_body else selected.level_one()

    def get_version(self, skill_version_id: str | Any, maybe_version_id: str | None = None) -> SkillVersion:
        if maybe_version_id is not None:
            skill_version_id = maybe_version_id
        version = self.versions.get(skill_version_id)
        if version is None:
            raise KeyError(skill_version_id)
        if not version.compatible:
            raise SkillCompatibilityError(version.blocked_reason or "skill is blocked")
        return version

    def get_resource(self, skill_version_id: str, relative_path: str) -> SkillResourcePayload:
        version = self.versions.get(skill_version_id)
        if version is None:
            raise SkillResourceNotFound(skill_version_id)
        resource = version.resource(relative_path)
        content = self._resource_bytes.get((skill_version_id, resource.path))
        if content is None:
            raise SkillResourceNotFound(resource.uri)
        if _sha256(content) != resource.content_sha256:
            raise SkillParseError("skill resource checksum changed after import")
        return SkillResourcePayload(resource=resource, content=content)

    def level_one(self) -> tuple[SkillMetadata, ...]:
        return self.list_skills()

    def get_skills_metadata_prompt(self, *_scope: Any) -> str:
        metadata = self.list_skills()
        if not metadata:
            return ""
        lines = ["## Available Skills", ""]
        lines.extend(f"- `{item.name}`: {item.description}" for item in metadata)
        return "\n".join(lines)

    def level_two(self, skill_name: str) -> SkillVersion:
        result = self.get_skill(skill_name, include_body=True)
        assert isinstance(result, SkillVersion)
        return result

    def level_three(self, skill_version_id: str, relative_path: str) -> SkillResourcePayload:
        return self.get_resource(skill_version_id, relative_path)


class PostgresSkillStore(SkillLoader):
    """PostgreSQL-backed immutable Skill registry.

    Skill rows are global (the migration intentionally does not attach a
    project scope), while access still occurs behind the authenticated API.
    Test and local simulation callers should use ``InMemorySkillStore``
    explicitly; this class always uses its durable session factory.
    """

    is_fake = False

    def __init__(self, session_factory: Any) -> None:
        if session_factory is None:
            raise TypeError("PostgresSkillStore requires an explicit session_factory")
        super().__init__()
        self.session_factory = session_factory

    @staticmethod
    def _scope_value(value: Any, maybe_value: Any = None) -> Any:
        return maybe_value if maybe_value is not None else value

    @staticmethod
    def _manifest_rows(value: Any) -> list[dict[str, Any]]:
        if isinstance(value, Mapping):
            raw = value.get("resources", value.get("items", ()))
        else:
            raw = value
        if not isinstance(raw, (list, tuple)):
            return []
        return [dict(item) for item in raw if isinstance(item, Mapping)]

    @classmethod
    def _frontmatter_from_row(cls, row: Any) -> SkillFrontmatter:
        raw = dict(getattr(row, "frontmatter_json", None) or {})
        if "name" not in raw:
            raw["name"] = "skill"
        if "description" not in raw:
            raw["description"] = ""
        return SkillFrontmatter.model_validate(raw)

    @classmethod
    def _version_from_rows(cls, definition_row: Any, version_row: Any) -> SkillVersion:
        frontmatter = cls._frontmatter_from_row(version_row)
        resources: list[SkillResource] = []
        for raw in cls._manifest_rows(getattr(version_row, "resource_manifest_json", None)):
            raw.pop("content_base64", None)
            try:
                resources.append(SkillResource.model_validate(raw))
            except Exception:
                # A corrupt manifest must fail closed rather than leaking a
                # path or exposing an unvalidated resource to the agent.
                continue
        compatible, blocked_reason = _skill_compatibility(frontmatter)
        return SkillVersion(
            skill_version_id=version_row.id,
            skill_id=version_row.definition_id,
            version=version_row.version,
            content_sha256=version_row.content_sha256,
            frontmatter=frontmatter,
            body_text=version_row.body_text,
            resource_manifest=tuple(resources),
            source=getattr(definition_row, "source", None),
            created_at=getattr(version_row, "created_at", None) or _now(),
            compatible=compatible,
            blocked_reason=blocked_reason,
        )

    def _remember(self, definition: SkillDefinition, version: SkillVersion) -> None:
        self.definitions[definition.skill_id] = definition
        self.versions[version.skill_version_id] = version
        self.loaded_skills[version.name] = version
        self._by_name[version.name] = definition.skill_id
        self._content_hashes.add((version.skill_id, version.content_sha256))

    async def _db_definition(self, identifier: str) -> Any:
        from sqlalchemy import select
        from .models import SkillDefinitionRecord

        async with self.session_factory() as session:
            row = await session.scalar(
                select(SkillDefinitionRecord).where(
                    (SkillDefinitionRecord.id == identifier) | (SkillDefinitionRecord.name == identifier)
                )
            )
            return row

    async def list_skills(self, *_scope: Any) -> tuple[SkillMetadata, ...]:
        from sqlalchemy import select
        from .models import SkillDefinitionRecord, SkillVersionRecord

        async with self.session_factory() as session:
            result = await session.scalars(
                select(SkillDefinitionRecord).where(SkillDefinitionRecord.enabled.is_(True)).order_by(SkillDefinitionRecord.name)
            )
            definitions = list(result.all())
            output: list[SkillMetadata] = []
            for definition_row in definitions:
                if not definition_row.latest_version_id:
                    continue
                version_row = await session.scalar(
                    select(SkillVersionRecord).where(SkillVersionRecord.id == definition_row.latest_version_id)
                )
                if version_row is None:
                    continue
                version = self._version_from_rows(definition_row, version_row)
                self._remember(
                    SkillDefinition(
                        skill_id=definition_row.id,
                        name=definition_row.name,
                        description=definition_row.description,
                        source=definition_row.source,
                        latest_version_id=definition_row.latest_version_id,
                        enabled=definition_row.enabled,
                        created_at=getattr(definition_row, "created_at", None) or _now(),
                    ),
                    version,
                )
                if version.compatible:
                    output.append(version.level_one())
            return tuple(output)

    async def discover(self, root: str | os.PathLike[str]) -> tuple[SkillVersion, ...]:
        versions: list[SkillVersion] = []
        for directory in discover_skill_roots(root):
            _, version = await self.import_directory(directory)
            versions.append(version)
        return tuple(versions)

    async def discover_skills(self, root: str | os.PathLike[str] | None = None) -> tuple[SkillVersion, ...]:
        roots = (Path(root),) if root is not None else self.skill_roots
        versions: list[SkillVersion] = []
        for candidate in roots:
            versions.extend(await self.discover(candidate))
        return tuple(versions)

    async def load_scope(self, *_scope: Any) -> tuple[SkillMetadata, ...]:
        """Hydrate the immutable projection after restart via ``session.scalars``."""

        return await self.list_skills(*_scope)

    async def list_skill_names(self, *_scope: Any) -> tuple[str, ...]:
        return tuple(item.name for item in await self.list_skills(*_scope))

    async def get_definition(self, skill_id_or_name: Any, maybe_skill_id: str | None = None) -> SkillDefinition:
        identifier = self._scope_value(skill_id_or_name, maybe_skill_id)
        row = await self._db_definition(identifier)
        if row is None:
            raise KeyError(identifier)
        result = SkillDefinition(
            skill_id=row.id,
            name=row.name,
            description=row.description,
            source=row.source,
            latest_version_id=row.latest_version_id or "",
            enabled=row.enabled,
            created_at=getattr(row, "created_at", None) or _now(),
        )
        self.definitions[result.skill_id] = result
        self._by_name[result.name] = result.skill_id
        return result

    async def get_version(self, skill_version_id: Any, maybe_version_id: str | None = None) -> SkillVersion:
        identifier = self._scope_value(skill_version_id, maybe_version_id)
        from sqlalchemy import select
        from .models import SkillDefinitionRecord, SkillVersionRecord

        async with self.session_factory() as session:
            row = await session.scalar(select(SkillVersionRecord).where(SkillVersionRecord.id == identifier))
            if row is None:
                raise KeyError(identifier)
            definition_row = await session.scalar(
                select(SkillDefinitionRecord).where(SkillDefinitionRecord.id == row.definition_id)
            )
        if definition_row is None:
            raise KeyError(row.definition_id)
        version = self._version_from_rows(definition_row, row)
        if not version.compatible:
            raise SkillCompatibilityError(version.blocked_reason or "skill is blocked")
        self.versions[version.skill_version_id] = version
        return version

    async def get_skill(
        self,
        skill_id_or_name: Any,
        maybe_skill_id: str | None = None,
        *,
        version_id: str | None = None,
        include_body: bool = True,
    ) -> SkillVersion | SkillMetadata:
        identifier = self._scope_value(skill_id_or_name, maybe_skill_id)
        definition = await self.get_definition(identifier)
        selected = await self.get_version(version_id or definition.latest_version_id)
        return selected if include_body else selected.level_one()

    async def get_resource(
        self,
        skill_version_id: Any,
        relative_path: str | None = None,
        maybe_path: str | None = None,
    ) -> SkillResourcePayload:
        if maybe_path is not None:
            skill_version_id, relative_path = relative_path, maybe_path
        identifier = skill_version_id
        if relative_path is None:
            raise SkillResourceNotFound("resource path is required")
        from sqlalchemy import select
        from .models import SkillDefinitionRecord, SkillVersionRecord

        normalized = _safe_relative_path(relative_path)
        async with self.session_factory() as session:
            row = await session.scalar(select(SkillVersionRecord).where(SkillVersionRecord.id == identifier))
            if row is None:
                raise SkillResourceNotFound(identifier)
            definition_row = await session.scalar(
                select(SkillDefinitionRecord).where(SkillDefinitionRecord.id == row.definition_id)
            )
        for raw in self._manifest_rows(getattr(row, "resource_manifest_json", None)):
            if raw.get("path") != normalized:
                continue
            encoded = raw.get("content_base64")
            content = b""
            if isinstance(encoded, str):
                try:
                    content = base64.b64decode(encoded, validate=True)
                except (ValueError, binascii.Error):
                    raise SkillParseError("skill resource content is corrupt")
            manifest = dict(raw)
            manifest.pop("content_base64", None)
            resource = SkillResource.model_validate(manifest)
            if content and _sha256(content) != resource.content_sha256:
                raise SkillParseError("skill resource checksum mismatch")
            return SkillResourcePayload(resource=resource, content=content)
        raise SkillResourceNotFound(normalized)

    async def import_markdown(
        self,
        text: Any,
        maybe_text: str | None = None,
        *,
        source: str | None = None,
        skill_id: str | None = None,
        version: int | None = None,
        resource_manifest: Iterable[SkillResource] = (),
    ) -> tuple[SkillDefinition, SkillVersion]:
        if maybe_text is not None:
            text = maybe_text
        if not isinstance(text, str):
            raise SkillParseError("SKILL.md must be UTF-8 text")
        frontmatter, _ = _yaml_frontmatter(text)
        typed = SkillFrontmatter.model_validate(frontmatter)
        from sqlalchemy import select
        from .models import SkillDefinitionRecord

        if skill_id is None:
            async with self.session_factory() as session:
                existing = await session.scalar(select(SkillDefinitionRecord).where(SkillDefinitionRecord.name == typed.name))
            skill_id = existing.id if existing is not None else opaque_id("skd")
        versioned = parse_skill_markdown(
            text,
            skill_id=skill_id,
            skill_version_id=opaque_id("skv"),
            version=version or 1,
            source=source or "uploaded",
            resource_manifest=resource_manifest,
        )
        return await self._persist_version(versioned)

    import_content = import_markdown

    async def import_skill(self, value: Any, maybe_value: Any = None, **kwargs: Any) -> tuple[SkillDefinition, SkillVersion]:
        """Import uploaded Markdown or a server-approved source directory.

        Scope-aware API callers may pass ``(scope, path/text)``; the scope is
        already authenticated at the route boundary and is intentionally not
        persisted in these global skill tables.
        """

        candidate = maybe_value if maybe_value is not None else value
        if isinstance(candidate, (str, os.PathLike)) and Path(candidate).is_dir():
            return await self.import_directory(candidate, **kwargs)
        if isinstance(candidate, os.PathLike):
            return await self.import_directory(candidate, **kwargs)
        return await self.import_markdown(candidate, **kwargs)

    async def import_directory(
        self,
        root: Any,
        maybe_root: str | os.PathLike[str] | None = None,
        **kwargs: Any,
    ) -> tuple[SkillDefinition, SkillVersion]:
        if maybe_root is not None:
            root = maybe_root
        path = Path(root)
        definition, versioned = load_skill_directory(
            path,
            skill_id=kwargs.get("skill_id"),
            version=kwargs.get("version") or 1,
        )
        source = kwargs.get("source") or "filesystem"
        versioned = versioned.model_copy(update={"source": source})
        return await self._persist_version(versioned, resource_root=path)

    async def _persist_version(
        self,
        versioned: SkillVersion,
        *,
        resource_root: Path | None = None,
    ) -> tuple[SkillDefinition, SkillVersion]:
        try:
            return await self._persist_version_once(versioned, resource_root=resource_root)
        except Exception as exc:
            # SQLAlchemy's uniqueness race is surfaced as a stable domain
            # error instead of leaking provider/driver details to the API.
            from sqlalchemy.exc import IntegrityError

            if isinstance(exc, IntegrityError):
                raise SkillParseError("duplicate skill version content hash or version") from exc
            raise

    async def _persist_version_once(
        self,
        versioned: SkillVersion,
        *,
        resource_root: Path | None = None,
    ) -> tuple[SkillDefinition, SkillVersion]:
        from sqlalchemy import select
        from sqlalchemy.exc import IntegrityError
        from .models import SkillDefinitionRecord, SkillVersionRecord

        source = versioned.source or "uploaded"
        existing_definition: Any = None
        async with self.session_factory() as session:
            existing_definition = await session.scalar(
                select(SkillDefinitionRecord).where(SkillDefinitionRecord.id == versioned.skill_id)
            )
            if existing_definition is None:
                existing_definition = await session.scalar(
                    select(SkillDefinitionRecord).where(SkillDefinitionRecord.name == versioned.name)
                )
            if existing_definition is None:
                existing_definition = SkillDefinitionRecord(
                    id=versioned.skill_id,
                    name=versioned.name,
                    description=versioned.description,
                    source=source[:120],
                    enabled=True,
                )
                session.add(existing_definition)
                await session.flush()
            elif existing_definition.id != versioned.skill_id:
                versioned = versioned.model_copy(update={"skill_id": existing_definition.id})
            duplicate = await session.scalar(
                select(SkillVersionRecord).where(
                    SkillVersionRecord.definition_id == existing_definition.id,
                    SkillVersionRecord.content_sha256 == versioned.content_sha256,
                )
            )
            if duplicate is not None:
                await session.rollback()
                raise SkillParseError("duplicate skill version content hash")
            latest = await session.scalar(
                select(SkillVersionRecord)
                .where(SkillVersionRecord.definition_id == existing_definition.id)
                .order_by(SkillVersionRecord.version.desc())
            )
            next_version = max(versioned.version, (latest.version + 1 if latest is not None else 1))
            if next_version != versioned.version:
                versioned = versioned.model_copy(update={"version": next_version})
            manifest_rows: list[dict[str, Any]] = []
            for resource in versioned.resource_manifest:
                raw = resource.model_dump(mode="json")
                if resource_root is not None:
                    content = (resource_root / Path(resource.path)).read_bytes()
                    raw["content_base64"] = base64.b64encode(content).decode("ascii")
                manifest_rows.append(raw)
            row = SkillVersionRecord(
                id=versioned.skill_version_id,
                definition_id=existing_definition.id,
                version=versioned.version,
                content_sha256=versioned.content_sha256,
                frontmatter_json=versioned.frontmatter_json,
                body_text=versioned.body_text,
                resource_manifest_json={"resources": manifest_rows},
                immutable=True,
            )
            session.add(row)
            await session.flush()
            existing_definition.latest_version_id = row.id
            await session.commit()
            definition = SkillDefinition(
                skill_id=existing_definition.id,
                name=existing_definition.name,
                description=existing_definition.description,
                source=existing_definition.source,
                latest_version_id=row.id,
                enabled=existing_definition.enabled,
                created_at=getattr(existing_definition, "created_at", None) or _now(),
            )
        versioned = versioned.model_copy(update={"skill_id": definition.skill_id})
        self._remember(definition, versioned)
        return definition, versioned


# Naming used by the Canvas DI boundary.  The in-memory implementation is the
# safe default for tests; production persistence is selected explicitly with a
# session factory.
SkillStore = SkillLoader
InMemorySkillStore = SkillLoader


def skill_resource_uri(skill_version_id: str, relative_path: str) -> str:
    """Build a path-hidden resource URI after strict traversal validation."""

    if not isinstance(skill_version_id, str) or not _SKILL_VERSION_ID.fullmatch(skill_version_id):
        raise SkillResourceNotFound("invalid skill version id")
    return f"{SKILL_URI_PREFIX}{skill_version_id}/{_safe_relative_path(relative_path)}"


__all__ = [
    "InMemorySkillStore",
    "PostgresSkillStore",
    "SKILL_ALLOWED_TOOLS",
    "SKILL_CATEGORIES",
    "SKILL_FILENAME",
    "SKILL_URI_PREFIX",
    "SkillCompatibilityError",
    "SkillDefinition",
    "SkillFrontmatter",
    "SkillLoader",
    "SkillMetadata",
    "SkillParseError",
    "SkillResource",
    "SkillResourcePayload",
    "SkillResourceNotFound",
    "SkillStore",
    "SkillVersion",
    "discover_skill_roots",
    "get_skill_resource",
    "load_skill_directory",
    "load_skill",
    "parse_skill_markdown",
    "skill_metadata",
    "skill_resource_uri",
]

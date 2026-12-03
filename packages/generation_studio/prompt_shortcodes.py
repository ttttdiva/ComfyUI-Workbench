"""Prompt Shortcode Dictionary & Expansion Engine (Pure Helper & DTO).

ユーザー編集可能な辞書（<旅装> 等 -> default / model family / selection 別 tags）から
原文 prompt を安全に展開する pure helper と DTO.

Contracts for task d98351cf-0c7e-490e-8b4d-956df5d6d574:
- <lora:...>, <hypernet:...>, <embedding:...> など既存 ComfyUI 特殊タグを誤置換しない.
- \\<key> によるエスケープに対応.
- 再帰展開と循環参照 (cycle) 検知.
- 解決順序: selection -> model_family -> default.
- Pydantic v2 による型検証・NFC正規化保存・mapping key不一致拒否・重複衝突検出.
- 既存 variation_dynamic_prompt.MAX_REFERENCE_DEPTH reuse による RecursionError / 指数爆発防止.
- 辞書 revision / 元 prompt / 展開後 prompt / 展開 trace を返す最小 API.
- モデル別 renderer 自身を別実装せず、前段展開として core から呼べる小契約.
- 一般非性的成人創作 fixture のみ.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal, Mapping, Sequence
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .variation_dynamic_prompt import MAX_REFERENCE_DEPTH as MAX_SHORTCODE_DEPTH_LIMIT

MAX_TOTAL_EXPANSIONS_LIMIT: int = 10_000


def _normalize_key(key: str) -> str:
    """キーの Unicode 正規化 (NFC) と前後の空白除去."""
    return unicodedata.normalize("NFC", key).strip()


# ---------------------------------------------------------------------------
# Data Transfer Objects (DTO)
# ---------------------------------------------------------------------------


class ShortcodeEntry(BaseModel):
    """辞書内の1つの shortcode 定義."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=128)
    default_tags: str
    model_family_tags: dict[str, str] = Field(default_factory=dict)
    selection_tags: dict[str, str] = Field(default_factory=dict)
    category: str | None = None
    description: str | None = None
    enabled: bool = True

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Shortcode key must be a string")
        norm = _normalize_key(v)
        if not norm:
            raise ValueError("Shortcode key cannot be empty or whitespace only")
        if ":" in norm:
            raise ValueError(f"Shortcode key cannot contain ':' (reserved for ComfyUI tags): {v}")
        if "<" in norm or ">" in norm:
            raise ValueError(f"Shortcode key cannot contain '<' or '>': {v}")
        return norm


class ShortcodeDictionary(BaseModel):
    """ユーザー編集可能な shortcode 辞書."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dictionary_id: str = Field(default="default", min_length=1)
    revision: int = Field(default=1, ge=1)
    entries: dict[str, ShortcodeEntry] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def revision_str(self) -> str:
        return f"{self.dictionary_id}@rev{self.revision}"

    @field_validator("entries", mode="before")
    @classmethod
    def _validate_and_normalize_entries(cls, v: Any) -> dict[str, Any]:
        """mapping key を正規化キーへ変換して保存し、NFC衝突や key 不一致を検知."""
        if not isinstance(v, Mapping):
            return v

        normalized_entries: dict[str, Any] = {}
        for raw_k, raw_val in v.items():
            if not isinstance(raw_k, str):
                raise ValueError(f"Dictionary key must be string, got {type(raw_k).__name__}")
            norm_k = _normalize_key(raw_k)
            if not norm_k:
                raise ValueError("Dictionary key cannot be empty or whitespace only")

            if norm_k in normalized_entries:
                raise ValueError(
                    f"NFC normalized key collision detected: '{raw_k}' conflicts with '{norm_k}'"
                )

            if isinstance(raw_val, ShortcodeEntry):
                if norm_k != raw_val.key:
                    raise ValueError(
                        f"Dictionary key '{raw_k}' does not match entry.key '{raw_val.key}'"
                    )
                normalized_entries[norm_k] = raw_val
            elif isinstance(raw_val, Mapping):
                explicit_k = raw_val.get("key")
                if explicit_k is not None:
                    norm_explicit = _normalize_key(str(explicit_k))
                    if norm_k != norm_explicit:
                        raise ValueError(
                            f"Dictionary key '{raw_k}' does not match entry payload key '{explicit_k}'"
                        )
                entry_dict = dict(raw_val)
                entry_dict["key"] = norm_k
                normalized_entries[norm_k] = entry_dict
            else:
                normalized_entries[norm_k] = raw_val

        return normalized_entries

    @model_validator(mode="after")
    def _validate_entries_integrity(self) -> "ShortcodeDictionary":
        for dict_key, entry in self.entries.items():
            if dict_key != entry.key:
                raise ValueError(
                    f"Dictionary map key '{dict_key}' does not match entry.key '{entry.key}'"
                )
        return self


class ShortcodeExpansionContext(BaseModel):
    """shortcode 展開時の実行コンテキスト."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_family: str | None = None
    selections: dict[str, str] = Field(default_factory=dict)
    max_depth: int = Field(default=10, ge=1, le=MAX_SHORTCODE_DEPTH_LIMIT)
    max_total_expansions: int = Field(default=1000, ge=1, le=MAX_TOTAL_EXPANSIONS_LIMIT)
    preserve_unresolved: bool = True


class ShortcodeExpansionStep(BaseModel):
    """1ステップの展開トレース."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    depth: int
    shortcode_key: str
    raw_token: str
    resolved_tags: str
    resolution_source: Literal["selection", "model_family", "default", "disabled", "empty"]
    selection_key: str | None = None


class ShortcodeExpansionResult(BaseModel):
    """展開結果 DTO."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_prompt: str
    expanded_prompt: str
    dictionary_id: str
    dictionary_revision: int
    dictionary_revision_str: str
    trace: list[ShortcodeExpansionStep] = Field(default_factory=list)
    unresolved_shortcodes: list[str] = Field(default_factory=list)
    cycle_detected_keys: list[str] = Field(default_factory=list)
    depth_exceeded_keys: list[str] = Field(default_factory=list)
    expansion_limit_exceeded: bool = False


# ---------------------------------------------------------------------------
# Lexer & Expansion Implementation
# ---------------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"(?P<escape>\\+)?<(?P<token>[^<>]+)>")


def build_shortcode_dictionary_from_dict(data: Mapping[str, Any]) -> ShortcodeDictionary:
    """辞書データ (dict / JSON 由来) から ShortcodeDictionary を構築するファクトリ.

    - 不正な形式・型不正・必須フィールド欠落を黙ってドロップせず Pydantic ValidationError を送出.
    - enabled='false' 等の文字列も Pydantic v2 により正しく boolean として評価.
    - raw mapping key 正規化と明示 entry.key の一致を変換前に検証し、不一致を黙って rename しない.
    - リストまたはマップ形式の entries を受け入れ、重複・NFC衝突を厳格に検査.
    """
    if not isinstance(data, Mapping):
        raise ValueError("Dictionary data must be a mapping (dict-like)")

    entries_raw = data.get("entries", {})
    parsed_entries: dict[str, ShortcodeEntry] = {}

    if isinstance(entries_raw, Mapping):
        for raw_k, raw_v in entries_raw.items():
            if not isinstance(raw_v, Mapping):
                raise ValueError(
                    f"Entry value for '{raw_k}' must be a mapping, got {type(raw_v).__name__}"
                )
            if not isinstance(raw_k, str):
                raise ValueError(f"Dictionary key must be string, got {type(raw_k).__name__}")
            norm_k = _normalize_key(raw_k)
            if not norm_k:
                raise ValueError("Dictionary key cannot be empty or whitespace only")

            explicit_k = raw_v.get("key")
            if explicit_k is not None:
                norm_explicit = _normalize_key(str(explicit_k))
                if norm_k != norm_explicit:
                    raise ValueError(
                        f"Mapping key '{raw_k}' does not match explicit entry key '{explicit_k}'"
                    )

            entry_dict = dict(raw_v)
            entry_dict["key"] = norm_k
            entry = ShortcodeEntry.model_validate(entry_dict)
            if norm_k in parsed_entries:
                raise ValueError(
                    f"NFC normalized key collision detected: '{raw_k}' conflicts with '{norm_k}'"
                )
            parsed_entries[norm_k] = entry
    elif isinstance(entries_raw, Sequence):
        for idx, item in enumerate(entries_raw):
            if not isinstance(item, Mapping):
                raise ValueError(
                    f"Entry at index {idx} must be a mapping, got {type(item).__name__}"
                )
            entry = ShortcodeEntry.model_validate(item)
            if entry.key in parsed_entries:
                raise ValueError(f"Duplicate entry key in entries sequence: '{entry.key}'")
            parsed_entries[entry.key] = entry
    else:
        raise ValueError(
            f"entries must be a mapping or sequence, got {type(entries_raw).__name__}"
        )

    dict_data = {
        "dictionary_id": data.get("dictionary_id", "default"),
        "revision": data.get("revision", 1),
        "entries": parsed_entries,
        "metadata": data.get("metadata", {}),
    }
    return ShortcodeDictionary.model_validate(dict_data)


def _resolve_entry_tags(
    entry: ShortcodeEntry,
    context: ShortcodeExpansionContext,
) -> tuple[str, Literal["selection", "model_family", "default", "disabled", "empty"], str | None]:
    """ShortcodeEntry からコンテキストに応じた最適な展開タグを導出する."""
    if not entry.enabled:
        return "", "disabled", None

    # 1. Selection 解決
    selected_choice = context.selections.get(entry.key)
    if selected_choice and selected_choice in entry.selection_tags:
        return entry.selection_tags[selected_choice], "selection", selected_choice

    # 2. Model Family 解決
    if context.model_family:
        mf_norm = context.model_family.strip().lower()
        for target_mf, tags in entry.model_family_tags.items():
            if target_mf.strip().lower() == mf_norm:
                return tags, "model_family", None

    # 3. Default 解決
    if entry.default_tags:
        return entry.default_tags, "default", None

    return "", "empty", None


def expand_prompt_shortcodes(
    prompt: str,
    dictionary: ShortcodeDictionary,
    context: ShortcodeExpansionContext | None = None,
) -> ShortcodeExpansionResult:
    """ユーザー編集可能な辞書からプロンプト内の shortcode (<key>) を安全に展開する.

    - <lora:...>, <hypernet:...>, <embedding:...> など既存 ComfyUI 特殊タグは完全保護 (誤置換しない).
    - \\<key> によるエスケープに対応.
    - 再帰展開と循環参照 (cycle) 検知.
    - 解決順序: selection -> model_family -> default.
    - 技術的上限による RecursionError / 指数展開防止.
    """
    if context is None:
        context = ShortcodeExpansionContext()

    orig_prompt = prompt or ""
    trace: list[ShortcodeExpansionStep] = []
    unresolved: list[str] = []
    cycles: list[str] = []
    depth_exceeded: list[str] = []
    total_expansions = 0
    limit_exceeded = False

    def _expand_text(text: str, current_depth: int, stack: tuple[str, ...]) -> str:
        nonlocal total_expansions, limit_exceeded
        if not text or "<" not in text or limit_exceeded:
            return text

        parts: list[str] = []
        last_end = 0

        for m in _TOKEN_PATTERN.finditer(text):
            if limit_exceeded:
                break
            start = m.start()
            end = m.end()
            escape_part = m.group("escape") or ""
            token = m.group("token")

            # マッチ前の通常テキストを追加
            parts.append(text[last_end:start])
            last_end = end

            escape_len = len(escape_part)
            if escape_len % 2 == 1:
                # 奇数個のバックスラッシュ -> エスケープ
                unescaped_slashes = "\\" * ((escape_len - 1) // 2)
                parts.append(f"{unescaped_slashes}<{token}>")
                continue
            elif escape_len > 0:
                # 偶数個のバックスラッシュ -> バックスラッシュ自身のエスケープ
                unescaped_slashes = "\\" * (escape_len // 2)
                parts.append(unescaped_slashes)

            # ComfyUI 特殊タグ保護 (コロン ':' を含むものは shortcode 展開対象から除外)
            if ":" in token:
                parts.append(f"<{token}>")
                continue

            normalized_key = _normalize_key(token)
            if not normalized_key:
                parts.append(f"<{token}>")
                continue

            # 辞書内の存在確認
            entry = dictionary.entries.get(normalized_key)
            if entry is None:
                if normalized_key not in unresolved:
                    unresolved.append(normalized_key)
                if context.preserve_unresolved:
                    parts.append(f"<{token}>")
                continue

            # 循環参照 (cycle) 検知
            if normalized_key in stack:
                if normalized_key not in cycles:
                    cycles.append(normalized_key)
                parts.append(f"<{token}>")
                continue

            # 深度上限超過検知
            if current_depth >= context.max_depth:
                if normalized_key not in depth_exceeded:
                    depth_exceeded.append(normalized_key)
                parts.append(f"<{token}>")
                continue

            # 総展開回数上限 (指数爆発防止)
            total_expansions += 1
            if total_expansions > context.max_total_expansions:
                limit_exceeded = True
                if normalized_key not in depth_exceeded:
                    depth_exceeded.append(normalized_key)
                parts.append(f"<{token}>")
                break

            resolved_tags, source, sel_key = _resolve_entry_tags(entry, context)

            trace.append(
                ShortcodeExpansionStep(
                    depth=current_depth,
                    shortcode_key=normalized_key,
                    raw_token=f"<{token}>",
                    resolved_tags=resolved_tags,
                    resolution_source=source,
                    selection_key=sel_key,
                )
            )

            # 解決されたタグ文字列の中にさらに shortcode がある場合は再帰展開
            next_stack = stack + (normalized_key,)
            expanded_inner = _expand_text(resolved_tags, current_depth + 1, next_stack)
            parts.append(expanded_inner)

        parts.append(text[last_end:])
        return "".join(parts)

    expanded = _expand_text(orig_prompt, current_depth=0, stack=())

    return ShortcodeExpansionResult(
        original_prompt=orig_prompt,
        expanded_prompt=expanded,
        dictionary_id=dictionary.dictionary_id,
        dictionary_revision=dictionary.revision,
        dictionary_revision_str=dictionary.revision_str,
        trace=trace,
        unresolved_shortcodes=unresolved,
        cycle_detected_keys=cycles,
        depth_exceeded_keys=depth_exceeded,
        expansion_limit_exceeded=limit_exceeded,
    )

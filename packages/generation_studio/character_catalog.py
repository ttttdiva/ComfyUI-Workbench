"""作品とキャラクターの確認付きカタログ。生成は既存Componentへ委譲する。"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from .domain import ScopeContext, opaque_id


class CatalogError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def require_catalog_write(scope: ScopeContext) -> None:
    if str(getattr(scope.role, "value", scope.role)) not in {"owner", "admin", "editor"}:
        raise CatalogError("catalog_access_denied", "カタログの編集権限がありません。", 403)


def catalog_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def selected_import(
    preview: Mapping[str, Any], scope: ScopeContext, checksum: str, selected: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if (
        preview.get("workspace_id") != scope.workspace_id
        or preview.get("principal_id") != scope.principal_id
    ):
        raise CatalogError("catalog_preview_not_found", "取込プレビューが見つかりません。", 404)
    if preview.get("checksum") != checksum:
        raise CatalogError(
            "catalog_preview_changed", "取込内容が変わりました。再確認してください。", 409
        )
    if datetime.fromisoformat(str(preview["created_at"])) < datetime.now(UTC) - timedelta(hours=24):
        raise CatalogError("catalog_preview_expired", "取込プレビューの期限が切れました。", 409)
    payload = preview["payload"]
    if payload["errors"]:
        raise CatalogError("catalog_import_invalid", "取込データのエラーを修正してください。")
    by_id = {item["candidate_id"]: item for item in payload["candidates"]}
    if (
        not selected
        or len(selected) > 5000
        or len(set(selected)) != len(selected)
        or any(key not in by_id for key in selected)
    ):
        raise CatalogError("catalog_selection_invalid", "採用する候補を正しく選択してください。")
    candidates = [copy.deepcopy(by_id[key]) for key in selected]
    work_keys = {item["work_key"] for item in candidates}
    works = [copy.deepcopy(item) for item in payload["works"] if item["work_key"] in work_keys]
    if {item["work_key"] for item in works} != work_keys:
        raise CatalogError("catalog_membership_invalid", "候補の作品参照が不正です。")
    return works, candidates


def _mapping(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return dict(value)


class CharacterCatalogService:
    def __init__(self, store: Any, component_store: Any) -> None:
        self.store = store
        self.component_store = component_store

    async def preview_import(
        self, scope: ScopeContext, content: str, format: str
    ) -> dict[str, Any]:
        from .character_catalog_import import parse_catalog_import

        require_catalog_write(scope)
        payload = parse_catalog_import(content, format)
        preview = {
            "preview_id": opaque_id("ccp"),
            "workspace_id": scope.workspace_id,
            "principal_id": scope.principal_id,
            "created_at": datetime.now(UTC).isoformat(),
            "checksum": catalog_digest(payload),
            "payload": payload,
        }
        await self.store.save_preview(scope, preview)
        return {
            "preview_id": preview["preview_id"],
            "checksum": preview["checksum"],
            **{key: payload[key] for key in ("works", "candidates", "errors", "warnings")},
        }

    async def componentize(
        self,
        scope: ScopeContext,
        character_id: str,
        work_id: str,
        idempotency_key: str,
        expected_project_id: str,
        *,
        session: Any = None,
    ) -> Any:
        require_catalog_write(scope)
        if not scope.project_id:
            raise CatalogError(
                "catalog_project_required", "先に制作Projectを選択してください。", 409
            )
        if expected_project_id != scope.project_id:
            raise CatalogError(
                "catalog_project_changed", "Projectが切り替わりました。選択し直してください。", 409
            )
        if not 8 <= len(idempotency_key) <= 256:
            raise CatalogError("catalog_idempotency_invalid", "操作識別子が不正です。")
        if session is not None:
            getter = getattr(self.store, "get_character_in_session", None)
            if not callable(getter):
                raise CatalogError(
                    "catalog_atomic_unavailable", "キャラクター台帳のtransaction境界を利用できません。", 503
                )
            character = await getter(scope, character_id, session=session)
        else:
            character = await self.store.get_character(scope, character_id)
        work = next((item for item in character["works"] if item["work_id"] == work_id), None)
        if work is None:
            raise CatalogError(
                "catalog_work_not_found", "このキャラクターの所属作品が見つかりません。", 404
            )
        if not callable(getattr(self.component_store, "create_component", None)):
            raise CatalogError(
                "catalog_components_unavailable", "Prompt Libraryを利用できません。", 503
            )
        namespace = f"character-catalog/{character_id}/{work_id}"
        if session is not None:
            lister = getattr(self.component_store, "list_components_in_session", None)
            if not callable(lister):
                raise CatalogError(
                    "catalog_atomic_unavailable", "Prompt Libraryのtransaction境界を利用できません。", 503
                )
            rows = await lister(
                scope, namespace_prefix=namespace, include_revisions=True, session=session
            )
        else:
            rows = await self.component_store.list_components(
                scope, namespace_prefix=namespace, include_revisions=True
            )
        for row in rows:
            raw = _mapping(row)
            stable = raw.get("component", raw)
            if stable.get("namespace_path") == namespace:
                if stable.get("status") != "active":
                    raise CatalogError(
                        "catalog_component_archived",
                        "この素材はArchive済みです。Prompt Libraryで復元してください。",
                        409,
                    )
                return row
        tags = list(
            dict.fromkeys(tag for tag in [character["canonical_tag"], work["canonical_tag"]] if tag)
        )
        payload = {
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": namespace,
            "label": character["name"][:160],
            "template_source": "",
            "default_category": "positive",
            "positive_segments": [
                {
                    "segment_key": f"tag_{index}",
                    "category": "positive",
                    "template_source": tag,
                    "literal_tag": True,
                }
                for index, tag in enumerate(tags)
            ],
            "metadata": {"kind": "character"},
        }
        # 同一キャラと作品の再選択は、UI操作キーが変わっても同じ素材へ結び付ける。
        stable_key = "character-catalog:" + catalog_digest(
            [scope.workspace_id, scope.project_id, character_id, work_id]
        )
        try:
            if session is not None:
                creator = getattr(self.component_store, "create_component_in_session", None)
                if not callable(creator):
                    raise CatalogError(
                        "catalog_atomic_unavailable", "Prompt Libraryのtransaction境界を利用できません。", 503
                    )
                return await creator(scope, payload, idempotency_key=stable_key, session=session)
            return await self.component_store.create_component(
                scope, payload, idempotency_key=stable_key
            )
        except Exception:
            # 並行作成がnamespaceの一意制約へ当たった場合だけ、保存済みidentityを再取得する。
            if session is not None:
                # An IntegrityError leaves the SQL transaction failed until
                # rollback.  Never issue a compensating read on that same
                # session; the outer Apply boundary will roll back the whole
                # catalog/component/Sequence transaction.
                raise
            else:
                rows = await self.component_store.list_components(
                    scope, namespace_prefix=namespace, include_revisions=True
                )
            for row in rows:
                raw = _mapping(row)
                stable = raw.get("component", raw)
                if stable.get("namespace_path") == namespace and stable.get("status") == "active":
                    return row
            raise


class InMemoryCharacterCatalogStore:
    """明示したfake runtime用。実運用はPostgreSQL storeを使用する。"""

    is_fake = True

    def __init__(self, tag_dictionary_store: Any = None) -> None:
        self.works: dict[str, dict[str, Any]] = {}
        self.characters: dict[str, dict[str, Any]] = {}
        self.memberships: dict[tuple[str, str], dict[str, Any]] = {}
        self.previews: dict[str, dict[str, Any]] = {}
        self.receipts: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.character_creation_receipts: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.tag_dictionary_store = tag_dictionary_store
        self._lock = asyncio.Lock()

    def _character(self, scope: ScopeContext, character_id: str) -> dict[str, Any]:
        row = self.characters.get(character_id)
        if row is None or row["workspace_id"] != scope.workspace_id:
            raise CatalogError("catalog_character_not_found", "キャラクターが見つかりません。", 404)
        works = [
            {key: self.works[work_id][key] for key in ("work_id", "name", "canonical_tag")}
            for work_id, cid in self.memberships
            if cid == character_id and self.works[work_id]["workspace_id"] == scope.workspace_id
        ]
        works.sort(key=lambda item: (item["name"], item["work_id"]))
        return {
            key: copy.deepcopy(row[key])
            for key in (
                "character_id",
                "name",
                "canonical_tag",
                "ja_aliases",
                "post_count",
                "favorite",
            )
        } | {"works": works}

    async def list_works(self, scope: ScopeContext) -> dict[str, Any]:
        async with self._lock:
            items = [
                {key: row[key] for key in ("work_id", "name", "canonical_tag", "category")}
                | {
                    "character_count": sum(
                        work_id == row["work_id"] for work_id, _ in self.memberships
                    )
                }
                for row in self.works.values()
                if row["workspace_id"] == scope.workspace_id
            ]
            return {"items": sorted(items, key=lambda item: (item["name"], item["work_id"]))}

    async def list_characters(
        self,
        scope: ScopeContext,
        *,
        query: str = "",
        work_id: str | None = None,
        favorite: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or len(query) > 256 or not 1 <= limit <= 200 or offset < 0:
            raise CatalogError("catalog_query_invalid", "検索条件が無効です。")
        async with self._lock:
            if work_id is not None and (
                work_id not in self.works
                or self.works[work_id]["workspace_id"] != scope.workspace_id
            ):
                raise CatalogError("catalog_work_not_found", "作品が見つかりません。", 404)
            query = query.strip().casefold().replace("_", " ")
            items = []
            for row in self.characters.values():
                if row["workspace_id"] != scope.workspace_id or (
                    favorite is not None and row["favorite"] is not favorite
                ):
                    continue
                item = self._character(scope, row["character_id"])
                if work_id is not None and not any(
                    work["work_id"] == work_id for work in item["works"]
                ):
                    continue
                fields = [
                    item["name"],
                    item["canonical_tag"],
                    *item["ja_aliases"],
                    *(work[field] for work in item["works"] for field in ("name", "canonical_tag")),
                ]
                if query and not any(
                    query in value.casefold().replace("_", " ") for value in fields
                ):
                    continue
                items.append(item)
            items.sort(
                key=lambda item: (
                    not item["favorite"],
                    item["post_count"] is None,
                    -(item["post_count"] or 0),
                    item["name"],
                    item["character_id"],
                )
            )
            return {"items": items[offset : offset + limit], "total": len(items)}

    async def get_character(self, scope: ScopeContext, character_id: str) -> dict[str, Any]:
        async with self._lock:
            return self._character(scope, character_id)

    async def create_character(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Create/reuse a prompt-planner Character without a work membership."""

        require_catalog_write(scope)
        if (
            not isinstance(payload, Mapping)
            or not isinstance(idempotency_key, str)
            or not re.fullmatch(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$", idempotency_key)
        ):
            raise CatalogError("catalog_idempotency_invalid", "操作識別子が不正です。")
        name = str(payload.get("name") or "").strip()
        canonical_tag = str(payload.get("canonical_tag") or "").strip()
        aliases = payload.get("ja_aliases") or payload.get("aliases") or ()
        aliases = [str(item).strip() for item in aliases if isinstance(item, str) and item.strip()]
        if not name or not canonical_tag or len(name) > 256 or len(canonical_tag) > 160 or len(aliases) > 32:
            raise CatalogError("catalog_character_invalid", "Character情報が不正です。")
        digest = catalog_digest([scope.workspace_id, name, canonical_tag, aliases])
        key = (scope.workspace_id, scope.principal_id, idempotency_key)
        async with self._lock:
            receipt = self.character_creation_receipts.get(key)
            if receipt is not None:
                if receipt["digest"] != digest:
                    raise CatalogError("catalog_idempotency_conflict", "同じ操作識別子で内容が変わっています。", 409)
                return copy.deepcopy(receipt["result"]) | {"replayed": True}
            character_id = "ccc_" + hashlib.sha256(
                f"storyboard-character:{scope.workspace_id}:{scope.principal_id}:{idempotency_key}".encode()
            ).hexdigest()[:32]
            keyed = self.characters.get(character_id)
            if keyed is not None and keyed["workspace_id"] != scope.workspace_id:
                raise CatalogError("catalog_idempotency_conflict", "同じ操作識別子が別scopeで使われています。", 409)
            if keyed is not None and (
                keyed["name"] != name
                or keyed["canonical_tag"] != canonical_tag
                or sorted(keyed.get("ja_aliases", ())) != sorted(aliases)
            ):
                raise CatalogError("catalog_idempotency_conflict", "同じ操作識別子で内容が変わっています。", 409)
            existing = keyed or next(
                (
                    row
                    for row in self.characters.values()
                    if row["workspace_id"] == scope.workspace_id and row["canonical_tag"] == canonical_tag
                ),
                None,
            )
            if existing is not None and existing["character_id"] != character_id:
                raise CatalogError("catalog_character_conflict", "同じcanonical Characterが既に存在します。", 409)
            if existing is None:
                existing = {
                    "character_id": character_id,
                    "workspace_id": scope.workspace_id,
                    "name": name,
                    "canonical_tag": canonical_tag,
                    "ja_aliases": aliases,
                    "post_count": None,
                    "favorite": False,
                }
                self.characters[character_id] = existing
            result = self._character(scope, existing["character_id"])
            self.character_creation_receipts[key] = {"digest": digest, "result": copy.deepcopy(result)}
            return result

    async def set_favorite(
        self, scope: ScopeContext, character_id: str, favorite: bool
    ) -> dict[str, Any]:
        require_catalog_write(scope)
        if type(favorite) is not bool:
            raise CatalogError("catalog_favorite_invalid", "お気に入りの指定が無効です。")
        async with self._lock:
            self._character(scope, character_id)
            self.characters[character_id]["favorite"] = favorite
            return self._character(scope, character_id)

    async def save_preview(self, scope: ScopeContext, preview: dict[str, Any]) -> None:
        require_catalog_write(scope)
        if (
            preview.get("workspace_id") != scope.workspace_id
            or preview.get("principal_id") != scope.principal_id
        ):
            raise CatalogError("catalog_preview_not_found", "プレビューが見つかりません。", 404)
        async with self._lock:
            if preview["preview_id"] in self.previews:
                raise CatalogError(
                    "catalog_preview_changed", "保存済みプレビューは変更できません。", 409
                )
            self.previews[preview["preview_id"]] = copy.deepcopy(preview)

    @staticmethod
    def _merge_vocabulary(current_rows: dict[str, Any], vocabulary: list[dict[str, Any]]) -> None:
        from .tag_dictionary import TagRecordState

        for item in vocabulary:
            tag = item["name"]
            old = current_rows.get(tag)
            observed_count = item["post_count"]
            if old is not None:
                if (
                    old.source == "imported"
                    and old.status == "active"
                    and old.category == item["category"]
                    and observed_count is not None
                ):
                    old.post_count = observed_count
                    old.updated_at = datetime.now(UTC)
                continue
            current_rows[tag] = TagRecordState(
                name=tag,
                category=item["category"],
                ja_aliases=tuple(item["ja_aliases"]),
                post_count=observed_count or 0,
                source="imported",
            )

    async def commit_import(
        self,
        scope: ScopeContext,
        preview_id: str,
        checksum: str,
        selected_candidate_ids: list[str],
        idempotency_key: str,
    ) -> dict[str, Any]:
        require_catalog_write(scope)
        if (
            not isinstance(selected_candidate_ids, list)
            or not selected_candidate_ids
            or len(selected_candidate_ids) > 5000
            or any(not isinstance(value, str) or not value for value in selected_candidate_ids)
            or len(set(selected_candidate_ids)) != len(selected_candidate_ids)
        ):
            raise CatalogError(
                "catalog_selection_invalid", "採用する候補を正しく選択してください。"
            )
        if (
            not isinstance(idempotency_key, str)
            or not idempotency_key.strip()
            or len(idempotency_key) > 256
            or any(ord(char) < 32 for char in idempotency_key)
        ):
            raise CatalogError("catalog_idempotency_invalid", "確定キーが無効です。")
        async with self._lock:
            key = (scope.workspace_id, scope.principal_id, idempotency_key)
            digest = catalog_digest([preview_id, checksum, sorted(selected_candidate_ids)])
            receipt = self.receipts.get(key)
            if receipt:
                if receipt["digest"] != digest:
                    raise CatalogError(
                        "catalog_idempotency_conflict",
                        "同じ操作識別子で取込内容が変わっています。",
                        409,
                    )
                return copy.deepcopy(receipt["result"]) | {"replayed": True}
            preview = self.previews.get(preview_id)
            if preview is None:
                raise CatalogError(
                    "catalog_preview_not_found", "取込プレビューが見つかりません。", 404
                )
            works, candidates = selected_import(
                preview, scope, checksum, sorted(selected_candidate_ids)
            )
            if len({row["work_key"] for row in preview["payload"]["works"]}) != len(
                preview["payload"]["works"]
            ) or len({row["candidate_id"] for row in preview["payload"]["candidates"]}) != len(
                preview["payload"]["candidates"]
            ):
                raise CatalogError(
                    "catalog_selection_invalid", "選択した候補または作品の参照が無効です。"
                )
            next_works, next_chars, next_members, next_receipts = copy.deepcopy(
                (self.works, self.characters, self.memberships, self.receipts)
            )
            work_ids: dict[str, str] = {}
            result = {
                "imported_works": 0,
                "imported_characters": 0,
                "updated_characters": 0,
                "skipped": len(preview["payload"]["candidates"]) - len(candidates),
                "replayed": False,
            }
            vocabulary: list[dict[str, Any]] = []
            source = preview["payload"].get("source_evidence", {})
            work_index = {
                row["source_key"]: row
                for row in next_works.values()
                if row["workspace_id"] == scope.workspace_id
            }
            character_index = {
                row["canonical_tag"]: row
                for row in next_chars.values()
                if row["workspace_id"] == scope.workspace_id
            }
            for work in sorted(works, key=lambda row: row["work_key"]):
                current = work_index.get(work["work_key"])
                if current is None:
                    current = {
                        "work_id": opaque_id("ccw"),
                        "workspace_id": scope.workspace_id,
                        "source_key": work["work_key"],
                        **{key: work[key] for key in ("name", "canonical_tag", "category")},
                    }
                    next_works[current["work_id"]] = current
                    work_index[work["work_key"]] = current
                    result["imported_works"] += 1
                work_ids[work["work_key"]] = current["work_id"]
                if work["canonical_tag"]:
                    counts = [
                        row["post_count"]
                        for row in source.get("works", {}).get(work["work_key"], [])
                        if row.get("post_count") is not None
                    ]
                    vocabulary.append(
                        {
                            "name": work["canonical_tag"],
                            "category": "copyright",
                            "ja_aliases": [work["name"]] if not work["name"].isascii() else [],
                            "post_count": max(counts) if counts else None,
                        }
                    )
            counts_by_tag: dict[str, int] = {}
            for candidate in candidates:
                if candidate["post_count"] is not None:
                    tag = candidate["canonical_tag"]
                    counts_by_tag[tag] = max(counts_by_tag.get(tag, 0), candidate["post_count"])
            imported_ids: set[str] = set()
            updated_ids: set[str] = set()
            for candidate in candidates:
                tag = candidate["canonical_tag"]
                current = character_index.get(tag)
                observed_count = counts_by_tag.get(tag)
                if current is None:
                    current = {
                        "character_id": opaque_id("ccc"),
                        "workspace_id": scope.workspace_id,
                        "favorite": False,
                        **{
                            key: copy.deepcopy(candidate[key])
                            for key in ("name", "canonical_tag", "ja_aliases")
                        },
                        "post_count": observed_count,
                    }
                    next_chars[current["character_id"]] = current
                    character_index[tag] = current
                    imported_ids.add(current["character_id"])
                else:
                    if observed_count is not None:
                        current["post_count"] = observed_count
                    if current["character_id"] not in imported_ids:
                        updated_ids.add(current["character_id"])
                evidence = {
                    key: source[key] for key in ("source", "fetched_at", "params") if key in source
                }
                evidence.update(
                    format=preview["payload"].get("format"),
                    overlap=candidate.get("overlap"),
                    work=source.get("works", {}).get(candidate["work_key"], []),
                    candidate=source.get("candidates", {}).get(candidate["candidate_id"], []),
                )
                next_members[(work_ids[candidate["work_key"]], current["character_id"])] = (
                    copy.deepcopy(evidence)
                )
                vocabulary.append(
                    {
                        "name": tag,
                        "category": "character",
                        "ja_aliases": candidate["ja_aliases"],
                        "post_count": observed_count,
                    }
                )
            result["imported_characters"] = len(imported_ids)
            result["updated_characters"] = len(updated_ids)
            next_receipts[key] = {"digest": digest, "result": copy.deepcopy(result)}
            if self.tag_dictionary_store is not None:
                from .tag_dictionary import InMemoryTagDictionaryStore

                if not isinstance(self.tag_dictionary_store, InMemoryTagDictionaryStore):
                    raise CatalogError(
                        "catalog_unavailable", "fake用のタグ辞書を利用できません。", 503
                    )
                async with self.tag_dictionary_store._lock:
                    next_dictionary = copy.deepcopy(self.tag_dictionary_store._rows)
                    workspace_rows = next_dictionary.setdefault(scope.workspace_id, {})
                    self._merge_vocabulary(workspace_rows, vocabulary)
                    # 全部の準備が成功してから、awaitを挟まず同時に正本を交換する。
                    self.tag_dictionary_store._rows = next_dictionary
                    self.works, self.characters, self.memberships, self.receipts = (
                        next_works,
                        next_chars,
                        next_members,
                        next_receipts,
                    )
            else:
                self.works, self.characters, self.memberships, self.receipts = (
                    next_works,
                    next_chars,
                    next_members,
                    next_receipts,
                )
            return result


__all__ = [
    "CatalogError",
    "CharacterCatalogService",
    "InMemoryCharacterCatalogStore",
    "catalog_digest",
    "require_catalog_write",
    "selected_import",
]

"""作品・キャラクター台帳の永続化。語彙の統合と確定記録は同一 transaction。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    and_,
    func,
    insert,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SQLAlchemyError

from .domain import MembershipRole, ScopeContext
from .tag_dictionary import search_text_for

# 既存 ORM 全体を変更せず、依存表は FK 解決に必要な最小定義だけを持つ。
metadata = MetaData()
Table("workspaces", metadata, Column("id", String(64), primary_key=True))
Table("principals", metadata, Column("id", String(64), primary_key=True))
_JSON = JSON().with_variant(JSONB(), "postgresql")


def _workspace() -> Column:
    return Column(
        "workspace_id", String(64), ForeignKey("workspaces.id", ondelete="CASCADE"), nullable=False
    )


def _timestamps() -> list[Column]:
    return [
        Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
        Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ]


works = Table(
    "character_catalog_works",
    metadata,
    Column("work_id", String(64), primary_key=True),
    _workspace(),
    Column("work_key", String(256), nullable=False),
    Column("name", String(256), nullable=False),
    Column("canonical_tag", String(160), nullable=False),
    Column("category", String(16), nullable=False),
    *_timestamps(),
    UniqueConstraint("workspace_id", "work_key", name="uq_cc_work_natural"),
    UniqueConstraint("workspace_id", "work_id", name="uq_cc_work_scope"),
    CheckConstraint("category IN ('game','manga','anime','other')", name="ck_cc_work_category"),
    Index("ix_cc_work_name", "workspace_id", "name"),
)
characters = Table(
    "character_catalog_characters",
    metadata,
    Column("character_id", String(64), primary_key=True),
    _workspace(),
    Column("name", String(256), nullable=False),
    Column("canonical_tag", String(160), nullable=False),
    Column("ja_aliases", _JSON, nullable=False),
    # Danbooru未取得は NULL として保持し、実際の0件と区別する。
    Column("post_count", BigInteger, nullable=True),
    Column("favorite", Boolean, nullable=False, server_default="false"),
    Column("search_text", Text, nullable=False),
    *_timestamps(),
    UniqueConstraint("workspace_id", "canonical_tag", name="uq_cc_character_natural"),
    UniqueConstraint("workspace_id", "character_id", name="uq_cc_character_scope"),
    CheckConstraint("post_count >= 0 AND post_count <= 1000000000", name="ck_cc_character_count"),
    Index("ix_cc_character_rank", "workspace_id", "favorite", "post_count"),
)
memberships = Table(
    "character_catalog_memberships",
    metadata,
    Column("workspace_id", String(64), primary_key=True),
    Column("work_id", String(64), primary_key=True),
    Column("character_id", String(64), primary_key=True),
    Column("evidence", _JSON, nullable=False),
    *_timestamps(),
    ForeignKeyConstraint(
        ["workspace_id", "work_id"],
        ["character_catalog_works.workspace_id", "character_catalog_works.work_id"],
        ondelete="CASCADE",
        name="fk_cc_membership_work",
    ),
    ForeignKeyConstraint(
        ["workspace_id", "character_id"],
        ["character_catalog_characters.workspace_id", "character_catalog_characters.character_id"],
        ondelete="CASCADE",
        name="fk_cc_membership_character",
    ),
    Index("ix_cc_membership_character", "workspace_id", "character_id"),
)
previews = Table(
    "character_catalog_previews",
    metadata,
    Column("preview_id", String(64), primary_key=True),
    _workspace(),
    Column(
        "principal_id", String(64), ForeignKey("principals.id", ondelete="CASCADE"), nullable=False
    ),
    Column("checksum", String(64), nullable=False),
    Column("payload", _JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint("workspace_id", "principal_id", "preview_id", name="uq_cc_preview_scope"),
    Index("ix_cc_preview_expiry", "created_at"),
)
receipts = Table(
    "character_catalog_receipts",
    metadata,
    Column("workspace_id", String(64), primary_key=True),
    Column("principal_id", String(64), primary_key=True),
    Column("idempotency_key", String(256), primary_key=True),
    Column("preview_id", String(64), nullable=False),
    Column("request_digest", String(64), nullable=False),
    Column("result", _JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    ForeignKeyConstraint(
        ["workspace_id", "principal_id", "preview_id"],
        [
            "character_catalog_previews.workspace_id",
            "character_catalog_previews.principal_id",
            "character_catalog_previews.preview_id",
        ],
        ondelete="CASCADE",
        name="fk_cc_receipt_preview",
    ),
)
CATALOG_TABLES = (works, characters, memberships, previews, receipts)

# 既存 tag_dictionary_entries の Core projection。migration はこの表を作成しない。
tag_dictionary = Table(
    "tag_dictionary_entries",
    metadata,
    Column("workspace_id", String(64), primary_key=True),
    Column("name", String(160), primary_key=True),
    Column("category", String(16), nullable=False),
    Column("aliases", _JSON, nullable=False),
    Column("ja_aliases", _JSON, nullable=False),
    Column("description", Text, nullable=False),
    Column("related", _JSON, nullable=False),
    Column("post_count", BigInteger, nullable=False),
    Column("favorite", Boolean, nullable=False),
    Column("source", String(16), nullable=False),
    Column("status", String(16), nullable=False),
    Column("search_text", Text, nullable=False),
    *_timestamps(),
)


def _error(code: str, message: str, status: int = 422) -> Exception:
    from .character_catalog import CatalogError

    return CatalogError(code, message, status)


def _write(scope: ScopeContext) -> None:
    if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.EDITOR}:
        raise _error("catalog_access_denied", "キャラクター台帳の変更には編集権限が必要です。", 403)


def _utc(value: datetime | str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
        if parsed.tzinfo is None:
            # SQLite の日時型だけが timezone 情報を落とす。保存入口は別途検証する。
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError, AttributeError):
        raise _error("catalog_import_invalid", "プレビュー日時が無効です。") from None


def _selection(
    selected: list[str], preview_id: str, checksum: str, key: str
) -> tuple[list[str], str]:
    if (
        not isinstance(selected, list)
        or not selected
        or len(selected) > 5_000
        or any(not isinstance(item, str) or not item for item in selected)
    ):
        raise _error("catalog_selection_invalid", "取り込む候補を1〜5000件選択してください。")
    if len(set(selected)) != len(selected):
        raise _error("catalog_selection_invalid", "候補の選択が重複しています。")
    if (
        not isinstance(key, str)
        or not key.strip()
        or len(key) > 256
        or any(ord(char) < 32 for char in key)
    ):
        raise _error("catalog_idempotency_invalid", "確定キーが無効です。")
    ordered = sorted(selected)
    digest = hashlib.sha256(
        json.dumps(
            [preview_id, checksum, ordered], ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()
    return ordered, digest


class PostgresCharacterCatalogStore:
    is_fake = False

    def __init__(self, session_factory: Any) -> None:
        if session_factory is None:
            raise _error(
                "catalog_unavailable", "キャラクター台帳の保存先が設定されていません。", 503
            )
        self.session_factory = session_factory

    @asynccontextmanager
    async def _session(self):
        try:
            async with self.session_factory() as session:
                yield session
        except SQLAlchemyError:
            raise _error(
                "catalog_unavailable",
                "キャラクター台帳を利用できません。時間をおいて再試行してください。",
                503,
            ) from None

    async def list_works(self, scope: ScopeContext) -> dict[str, Any]:
        stmt = (
            select(
                works.c.work_id,
                works.c.name,
                works.c.canonical_tag,
                works.c.category,
                func.count(memberships.c.character_id).label("character_count"),
            )
            .select_from(
                works.outerjoin(
                    memberships,
                    and_(
                        works.c.workspace_id == memberships.c.workspace_id,
                        works.c.work_id == memberships.c.work_id,
                    ),
                )
            )
            .where(works.c.workspace_id == scope.workspace_id)
            .group_by(works.c.work_id, works.c.name, works.c.canonical_tag, works.c.category)
            .order_by(works.c.name, works.c.work_id)
        )
        async with self._session() as session:
            return {"items": [dict(row) for row in (await session.execute(stmt)).mappings()]}

    async def _dtos(
        self, session: Any, workspace_id: str, rows: list[Mapping]
    ) -> list[dict[str, Any]]:
        if not rows:
            return []
        related: dict[str, list[dict[str, Any]]] = {row["character_id"]: [] for row in rows}
        stmt = (
            select(memberships.c.character_id, works.c.work_id, works.c.name, works.c.canonical_tag)
            .join(
                works,
                and_(
                    works.c.workspace_id == memberships.c.workspace_id,
                    works.c.work_id == memberships.c.work_id,
                ),
            )
            .where(
                memberships.c.workspace_id == workspace_id,
                works.c.workspace_id == workspace_id,
                memberships.c.character_id.in_(related),
            )
            .order_by(works.c.name, works.c.work_id)
        )
        for row in (await session.execute(stmt)).mappings():
            related[row["character_id"]].append(
                {key: row[key] for key in ("work_id", "name", "canonical_tag")}
            )
        return [
            {
                "character_id": row["character_id"],
                "name": row["name"],
                "canonical_tag": row["canonical_tag"],
                "ja_aliases": list(row["ja_aliases"]),
                "post_count": row["post_count"],
                "favorite": row["favorite"],
                "works": related[row["character_id"]],
            }
            for row in rows
        ]

    async def list_characters(
        self,
        scope: ScopeContext,
        query: str = "",
        work_id: str | None = None,
        favorite: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or len(query) > 256 or not 1 <= limit <= 200 or offset < 0:
            raise _error("catalog_query_invalid", "検索条件が無効です。")
        conditions = [characters.c.workspace_id == scope.workspace_id]
        if query.strip():
            needle = query.strip().casefold().replace("_", " ")
            work_match = (
                select(memberships.c.character_id)
                .join(
                    works,
                    and_(
                        works.c.workspace_id == memberships.c.workspace_id,
                        works.c.work_id == memberships.c.work_id,
                    ),
                )
                .where(
                    memberships.c.workspace_id == scope.workspace_id,
                    memberships.c.character_id == characters.c.character_id,
                    works.c.workspace_id == scope.workspace_id,
                    or_(
                        func.lower(func.replace(works.c.name, "_", " ")).contains(
                            needle, autoescape=True
                        ),
                        func.replace(works.c.canonical_tag, "_", " ").contains(
                            needle, autoescape=True
                        ),
                    ),
                )
                .exists()
            )
            conditions.append(
                or_(
                    func.replace(characters.c.search_text, "_", " ").contains(
                        needle, autoescape=True
                    ),
                    work_match,
                )
            )
        if favorite is not None:
            conditions.append(characters.c.favorite.is_(favorite))
        if work_id is not None:
            conditions.append(
                select(memberships.c.character_id)
                .where(
                    memberships.c.workspace_id == scope.workspace_id,
                    memberships.c.work_id == work_id,
                    memberships.c.character_id == characters.c.character_id,
                )
                .exists()
            )
        async with self._session() as session:
            if work_id is not None and not await session.scalar(
                select(works.c.work_id).where(
                    works.c.workspace_id == scope.workspace_id, works.c.work_id == work_id
                )
            ):
                raise _error("catalog_work_not_found", "作品が見つかりません。", 404)
            total = await session.scalar(
                select(func.count()).select_from(characters).where(*conditions)
            )
            stmt = (
                select(characters)
                .where(*conditions)
                .order_by(
                    characters.c.favorite.desc(),
                    characters.c.post_count.desc().nulls_last(),
                    characters.c.name,
                    characters.c.character_id,
                )
                .limit(limit)
                .offset(offset)
            )
            rows = list((await session.execute(stmt)).mappings())
            return {
                "items": await self._dtos(session, scope.workspace_id, rows),
                "total": int(total or 0),
            }

    async def _get(self, session: Any, scope: ScopeContext, character_id: str) -> Mapping:
        row = (
            (
                await session.execute(
                    select(characters).where(
                        characters.c.workspace_id == scope.workspace_id,
                        characters.c.character_id == character_id,
                    )
                )
            )
            .mappings()
            .first()
        )
        if row is None:
            raise _error("catalog_character_not_found", "キャラクターが見つかりません。", 404)
        return row

    async def get_character_in_session(
        self, scope: ScopeContext, character_id: str, *, session: Any
    ) -> dict[str, Any]:
        """Read one Character using a caller-owned transaction."""

        return (
            await self._dtos(
                session, scope.workspace_id, [await self._get(session, scope, character_id)]
            )
        )[0]

    async def get_character(self, scope: ScopeContext, character_id: str) -> dict[str, Any]:
        async with self._session() as session:
            return await self.get_character_in_session(scope, character_id, session=session)

    async def _create_character_in_session(
        self,
        session: Any,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Create/reuse a planner Character in a caller-owned transaction."""

        _write(scope)
        if (
            not isinstance(payload, Mapping)
            or not isinstance(idempotency_key, str)
            or not re.fullmatch(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$", idempotency_key)
        ):
            raise _error("catalog_idempotency_invalid", "操作識別子が不正です。")
        name = str(payload.get("name") or "").strip()
        canonical_tag = str(payload.get("canonical_tag") or "").strip()
        aliases = payload.get("ja_aliases") or payload.get("aliases") or ()
        aliases = [str(item).strip() for item in aliases if isinstance(item, str) and item.strip()]
        if not name or not canonical_tag or len(name) > 256 or len(canonical_tag) > 160 or len(aliases) > 32:
            raise _error("catalog_character_invalid", "Character情報が不正です。")
        await self._lock(session, scope, f"character-create:{canonical_tag}")
        character_id = "ccc_" + hashlib.sha256(
            f"storyboard-character:{scope.workspace_id}:{scope.principal_id}:{idempotency_key}".encode()
        ).hexdigest()[:32]
        keyed = (
            (
                await session.execute(
                    select(characters).where(
                        characters.c.workspace_id == scope.workspace_id,
                        characters.c.character_id == character_id,
                    )
                )
            )
            .mappings()
            .first()
        )
        if keyed is not None and (
            str(keyed["name"]) != name
            or str(keyed["canonical_tag"]) != canonical_tag
            or sorted(keyed["ja_aliases"] or ()) != sorted(aliases)
        ):
            raise _error("catalog_idempotency_conflict", "同じ操作識別子で内容が変わっています。", 409)
        existing = keyed or (
            (
                await session.execute(
                    select(characters).where(
                        characters.c.workspace_id == scope.workspace_id,
                        characters.c.canonical_tag == canonical_tag,
                    )
                )
            )
            .mappings()
            .first()
        )
        if existing is not None and str(existing["character_id"]) != character_id:
            raise _error("catalog_character_conflict", "同じcanonical Characterが既に存在します。", 409)
        if existing is None:
            await session.execute(
                insert(characters).values(
                    character_id=character_id,
                    workspace_id=scope.workspace_id,
                    name=name,
                    canonical_tag=canonical_tag,
                    ja_aliases=aliases,
                    post_count=None,
                    favorite=False,
                    search_text=search_text_for(canonical_tag, [name.casefold()], aliases),
                )
            )
        return await self.get_character_in_session(scope, character_id, session=session)

    async def create_character_in_session(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
        session: Any,
    ) -> dict[str, Any]:
        """Persist a planner Character without opening a nested transaction."""

        return await self._create_character_in_session(
            session, scope, payload, idempotency_key=idempotency_key
        )

    async def create_character(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Create/reuse a planner Character in the workspace catalog."""

        async with self._session() as session, session.begin():
            return await self._create_character_in_session(
                session, scope, payload, idempotency_key=idempotency_key
            )

    async def set_favorite(
        self, scope: ScopeContext, character_id: str, favorite: bool
    ) -> dict[str, Any]:
        _write(scope)
        if type(favorite) is not bool:
            raise _error("catalog_favorite_invalid", "お気に入りの指定が無効です。")
        async with self._session() as session, session.begin():
            await self._get(session, scope, character_id)
            await session.execute(
                update(characters)
                .where(
                    characters.c.workspace_id == scope.workspace_id,
                    characters.c.character_id == character_id,
                )
                .values(favorite=favorite, updated_at=datetime.now(UTC))
            )
            return (
                await self._dtos(
                    session, scope.workspace_id, [await self._get(session, scope, character_id)]
                )
            )[0]

    async def save_preview(self, scope: ScopeContext, preview: dict[str, Any]) -> None:
        _write(scope)
        if (
            preview.get("workspace_id") != scope.workspace_id
            or preview.get("principal_id") != scope.principal_id
        ):
            raise _error("catalog_preview_not_found", "プレビューが見つかりません。", 404)
        created_at = _utc(preview["created_at"])
        async with self._session() as session, session.begin():
            await session.execute(
                insert(previews).values(
                    preview_id=preview["preview_id"],
                    workspace_id=scope.workspace_id,
                    principal_id=scope.principal_id,
                    created_at=created_at,
                    checksum=preview["checksum"],
                    payload=preview["payload"],
                )
            )

    async def _lock(self, session: Any, scope: ScopeContext, key: str) -> None:
        if session.get_bind().dialect.name == "postgresql":
            # 異なる確定キー同士でも natural key の作成が競合しないよう workspace を直列化。
            for parts in (
                ("catalog-workspace", scope.workspace_id),
                ("catalog-receipt", scope.workspace_id, scope.principal_id, key),
            ):
                digest = hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).digest()
                lock_id = int.from_bytes(digest[:8], "big", signed=True)
                await session.execute(
                    text("SELECT pg_advisory_xact_lock(:lock_id)"), {"lock_id": lock_id}
                )

    async def _merge_dictionary(
        self,
        session: Any,
        scope: ScopeContext,
        *,
        canonical_tag: str,
        category: str,
        ja_aliases: list[str],
        post_count: int | None,
    ) -> None:
        if not canonical_tag:
            return
        # 辞書の import・編集と同一 workspace ロックを共有する。
        if session.get_bind().dialect.name == "postgresql":
            await session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:workspace, 0))"), {"workspace": scope.workspace_id})
        conditions = [
            tag_dictionary.c.workspace_id == scope.workspace_id,
            tag_dictionary.c.name == canonical_tag,
        ]
        existing = (
            (await session.execute(select(tag_dictionary).where(*conditions).with_for_update()))
            .mappings()
            .first()
        )
        if existing is not None:
            # 手動・組込・削除済み行は一切上書きしない。取込行も観測 count 以外は維持。
            if (
                existing["source"] == "imported"
                and existing["status"] == "active"
                and existing["category"] == category
                and post_count is not None
            ):
                await session.execute(
                    update(tag_dictionary)
                    .where(*conditions)
                    .values(post_count=post_count, updated_at=datetime.now(UTC))
                )
            return
        # 語彙の同時編集とは upsert の DO NOTHING で競合し、ユーザー編集を優先する。
        values = {
            "workspace_id": scope.workspace_id,
            "name": canonical_tag,
            "category": category,
            "aliases": [],
            "ja_aliases": ja_aliases,
            "description": "",
            "related": [],
            "post_count": post_count or 0,
            "favorite": False,
            "source": "imported",
            "status": "active",
            "search_text": search_text_for(canonical_tag, (), ja_aliases),
        }
        statement: Any
        if session.get_bind().dialect.name == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            statement = pg_insert(tag_dictionary)
        else:
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert

            statement = sqlite_insert(tag_dictionary)
        await session.execute(
            statement.values(**values).on_conflict_do_nothing(
                index_elements=["workspace_id", "name"]
            )
        )

    async def commit_import(
        self,
        scope: ScopeContext,
        preview_id: str,
        checksum: str,
        selected_candidate_ids: list[str],
        idempotency_key: str,
    ) -> dict[str, Any]:
        _write(scope)
        selected, digest = _selection(selected_candidate_ids, preview_id, checksum, idempotency_key)
        async with self._session() as session, session.begin():
            await self._lock(session, scope, idempotency_key)
            receipt = (
                (
                    await session.execute(
                        select(receipts).where(
                            receipts.c.workspace_id == scope.workspace_id,
                            receipts.c.principal_id == scope.principal_id,
                            receipts.c.idempotency_key == idempotency_key,
                        )
                    )
                )
                .mappings()
                .first()
            )
            if receipt is not None:
                if receipt["request_digest"] != digest:
                    raise _error(
                        "catalog_idempotency_conflict",
                        "同じ確定キーで選択内容を変更することはできません。",
                        409,
                    )
                return {**receipt["result"], "replayed": True}
            preview = (
                (
                    await session.execute(
                        select(previews)
                        .where(
                            previews.c.workspace_id == scope.workspace_id,
                            previews.c.principal_id == scope.principal_id,
                            previews.c.preview_id == preview_id,
                        )
                        .with_for_update()
                    )
                )
                .mappings()
                .first()
            )
            if preview is None:
                raise _error("catalog_preview_not_found", "プレビューが見つかりません。", 404)
            if preview["checksum"] != checksum:
                raise _error(
                    "catalog_preview_changed",
                    "プレビューの確認値が一致しません。再度読み込んでください。",
                    409,
                )
            if datetime.now(UTC) - _utc(preview["created_at"]) >= timedelta(hours=24):
                raise _error(
                    "catalog_preview_expired",
                    "プレビューの有効期限が切れました。再度読み込んでください。",
                    409,
                )
            payload = preview["payload"]
            if payload.get("errors"):
                raise _error("catalog_import_invalid", "エラーのあるプレビューは確定できません。")
            work_rows = {row["work_key"]: row for row in payload["works"]}
            candidates = {row["candidate_id"]: row for row in payload["candidates"]}
            if (
                len(work_rows) != len(payload["works"])
                or len(candidates) != len(payload["candidates"])
                or any(item not in candidates for item in selected)
                or any(candidates[item]["work_key"] not in work_rows for item in selected)
            ):
                raise _error(
                    "catalog_selection_invalid", "選択した候補または作品の参照が無効です。"
                )
            result = await self._merge(
                session, scope, payload, [candidates[item] for item in selected], work_rows
            )
            result["skipped"] = len(candidates) - len(selected)
            result["replayed"] = False
            await session.execute(
                insert(receipts).values(
                    workspace_id=scope.workspace_id,
                    principal_id=scope.principal_id,
                    idempotency_key=idempotency_key,
                    preview_id=preview_id,
                    request_digest=digest,
                    result=result,
                )
            )
            return result

    async def _merge(
        self,
        session: Any,
        scope: ScopeContext,
        payload: dict[str, Any],
        selected: list[dict[str, Any]],
        work_rows: dict[str, dict[str, Any]],
    ) -> dict[str, int]:
        result = {"imported_works": 0, "imported_characters": 0, "updated_characters": 0}
        work_ids: dict[str, str] = {}
        source = payload.get("source_evidence", {})
        now = datetime.now(UTC)
        for work_key in sorted({item["work_key"] for item in selected}):
            data = work_rows[work_key]
            existing = (
                (
                    await session.execute(
                        select(works).where(
                            works.c.workspace_id == scope.workspace_id, works.c.work_key == work_key
                        )
                    )
                )
                .mappings()
                .first()
            )
            if existing is None:
                work_id = "ccw_" + uuid4().hex
                await session.execute(
                    insert(works).values(
                        work_id=work_id,
                        workspace_id=scope.workspace_id,
                        work_key=work_key,
                        name=data["name"],
                        canonical_tag=data["canonical_tag"],
                        category=data["category"],
                    )
                )
                result["imported_works"] += 1
            else:
                work_id = existing["work_id"]
            work_ids[work_key] = work_id
            observed_counts = [
                row["post_count"]
                for row in source.get("works", {}).get(work_key, [])
                if "post_count" in row
            ]
            await self._merge_dictionary(
                session,
                scope,
                canonical_tag=data["canonical_tag"],
                category="copyright",
                ja_aliases=[data["name"]] if not data["name"].isascii() else [],
                post_count=max(observed_counts) if observed_counts else None,
            )
        imported_ids: set[str] = set()
        updated_ids: set[str] = set()
        # 複数作品の同一タグでは観測 count の最大値を採用し、選択順に依存させない。
        counts: dict[str, int] = {}
        for row in selected:
            tag = row["canonical_tag"]
            if row["post_count"] is not None:
                counts[tag] = max(counts.get(tag, 0), row["post_count"])
        for candidate in selected:
            tag = candidate["canonical_tag"]
            conditions = [
                characters.c.workspace_id == scope.workspace_id,
                characters.c.canonical_tag == tag,
            ]
            existing = (
                (await session.execute(select(characters).where(*conditions))).mappings().first()
            )
            post_count = counts.get(tag)
            if existing is None:
                character_id = "ccc_" + uuid4().hex
                aliases = candidate["ja_aliases"]
                await session.execute(
                    insert(characters).values(
                        character_id=character_id,
                        workspace_id=scope.workspace_id,
                        name=candidate["name"],
                        canonical_tag=tag,
                        ja_aliases=aliases,
                        post_count=post_count,
                        favorite=False,
                        search_text=search_text_for(tag, [candidate["name"].casefold()], aliases),
                    )
                )
                imported_ids.add(character_id)
            else:
                character_id = existing["character_id"]
                await session.execute(
                    update(characters)
                    .where(*conditions)
                    .values(
                        post_count=existing["post_count"] if post_count is None else post_count,
                        updated_at=now,
                    )
                )
                if character_id not in imported_ids:
                    updated_ids.add(character_id)
            work_id = work_ids[candidate["work_key"]]
            member_where = [
                memberships.c.workspace_id == scope.workspace_id,
                memberships.c.work_id == work_id,
                memberships.c.character_id == character_id,
            ]
            member_exists = await session.scalar(
                select(memberships.c.character_id).where(*member_where)
            )
            evidence = {
                key: source[key] for key in ("source", "fetched_at", "params") if key in source
            }
            evidence.update(
                format=payload.get("format"),
                overlap=candidate.get("overlap"),
                work=source.get("works", {}).get(candidate["work_key"], []),
                candidate=source.get("candidates", {}).get(candidate["candidate_id"], []),
            )
            if member_exists is None:
                await session.execute(
                    insert(memberships).values(
                        workspace_id=scope.workspace_id,
                        work_id=work_id,
                        character_id=character_id,
                        evidence=evidence,
                    )
                )
            else:
                await session.execute(
                    update(memberships)
                    .where(*member_where)
                    .values(evidence=evidence, updated_at=now)
                )
            await self._merge_dictionary(
                session,
                scope,
                canonical_tag=tag,
                category="character",
                ja_aliases=candidate["ja_aliases"],
                post_count=post_count,
            )
        result["imported_characters"] = len(imported_ids)
        result["updated_characters"] = len(updated_ids)
        return result

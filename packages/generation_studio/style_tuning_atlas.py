"""Booru Atlas公式公開5ファイルの明示取込と、厳密な画風探索カタログ変換。

取得はstartだけで行う。原データはローカルruntime cacheだけに保存し、再配布しない。
公開元に版番号・再配布ライセンスの記載は確認できないため、契約版と取得hashを保存する。
"""

from __future__ import annotations

import array
import asyncio
import json
import math
import re
import shutil
import sys
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

from .style_tuning import ArtistCandidate, ArtistCatalog, StyleTuningError, canonical, digest
from .style_tuning_store import scope_key

SOURCE_URL = "https://booruatlas.b-cdn.net/"
SOURCE_SCRIPT_URL = SOURCE_URL + "site2.js"
CONTRACT_VERSION = "booru-atlas-2026-10-index-aligned.v1"
ADAPTER_VERSION = "nai-booru-atlas-style.v1"
SOURCE_SNAPSHOT_DATE = "2026-10-06"
LICENSE_NOTICE = "公開閲覧用データです。再配布ライセンスは未確認です。ローカル利用に限定します。"
ACTIVE = frozenset({"queued", "downloading", "validating"})
IMPORT_ID = re.compile(r"^atlas_[a-f0-9]{40}$")
IDEMPOTENCY_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
AXES = ("chroma", "contrast", "palette", "warm", "linework", "detail")


@dataclass(frozen=True)
class AtlasFile:
    name: str
    expected_bytes: int
    max_bytes: int
    expected_sha256: str

    @property
    def url(self) -> str:
        return SOURCE_URL + self.name


FILES = (
    AtlasFile(
        "data.json",
        12_036_714,
        16_000_000,
        "82eb6f38e2a2665f7c0c94bdfa2b7218cade252b933f6359d3deacf777fd680e",
    ),
    AtlasFile(
        "detail.json",
        12_980_294,
        16_000_000,
        "5b310ca780e96d5aa5ccb9b13540b788cc73bc33d76d8c1b604493a49bd675c8",
    ),
    AtlasFile(
        "map.json",
        2_679_921,
        4_000_000,
        "a86173b8f1ec1cde4db3e9a269fd4d2292f63cb443f9aea319777dd961e57d8d",
    ),
    AtlasFile(
        "search.json",
        114_707,
        256_000,
        "b0aa6fc3a5bfa08ffb3d829987fa51e68ca2dbc3c51205956eb4b2b837912b0a",
    ),
    AtlasFile(
        "search.bin",
        22_641_408,
        24_000_000,
        "71de8b3fd31f82ac0ec4ca037c04d5b294de3ba94119f50c16c3088b52c1880f",
    ),
)


@dataclass(frozen=True)
class AtlasContract:
    artist_count: int = 24_402
    dims: int = 384
    tag_count: int = 5_079
    region_count: int = 10
    subregion_count: int = 24


DEFAULT_CONTRACT = AtlasContract()


class AtlasImportError(StyleTuningError):
    pass


def _fail(code: str = "atlas_schema_invalid") -> None:
    raise AtlasImportError(code, "公開データが対応する契約・版と一致しません。取込を中止しました。")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _integer(value: Any, lower: int, upper: int) -> bool:
    return type(value) is int and lower <= value <= upper


def _number(value: Any, lower: float, upper: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and lower <= value <= upper


def _list(value: Any, length: int) -> bool:
    return isinstance(value, list) and len(value) == length


def _text(value: Any, maximum: int = 1024) -> bool:
    return isinstance(value, str) and 0 < len(value) <= maximum


def _json(raw: bytes) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                _fail("atlas_duplicate_json_key")
            result[key] = value
        return result

    def reject(_: str) -> None:
        _fail("atlas_nonfinite_value")

    try:
        return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
    except (UnicodeError, ValueError, RecursionError) as exc:
        if isinstance(exc, AtlasImportError):
            raise
        raise AtlasImportError("atlas_json_invalid", "公開JSONを解釈できません。") from None


def _finite_tree(value: Any, check: Callable[[], None]) -> None:
    # 未使用の追加metadataもNaN/Infinity、過大値、異常な深さを拒否する。
    stack = [(value, 0)]
    visited = 0
    while stack:
        item, depth = stack.pop()
        visited += 1
        if visited % 2048 == 0:
            check()
        if depth > 20 or visited > 4_000_000:
            _fail()
        if type(item) in (int, float) and not _number(item, -1e12, 1e12):
            _fail("atlas_nonfinite_value")
        if isinstance(item, str) and len(item) > 4096:
            _fail()
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)


def adapt_atlas(
    payloads: Mapping[str, bytes],
    *,
    contract: AtlasContract = DEFAULT_CONTRACT,
    check_cancelled: Callable[[], None] = lambda: None,
    include_model_features: bool = False,
) -> tuple[ArtistCatalog, dict[str, Any]]:
    """取得元の構造検証とprompt入力screeningを分離する。除外件数を必ず返す。"""
    if set(payloads) != {f.name for f in FILES}:
        _fail("atlas_files_missing")
    for f in FILES:
        if not isinstance(payloads[f.name], bytes) or len(payloads[f.name]) > f.max_bytes:
            _fail("atlas_file_too_large")
    data, detail, mapping, search = (_json(payloads[f.name]) for f in FILES[:4])
    for value in (data, detail, mapping, search):
        _finite_tree(value, check_cancelled)
    if not all(isinstance(v, dict) for v in (data, mapping, search)):
        _fail()
    n = contract.artist_count
    artists, axes = data.get("p"), data.get("ax")
    if not _list(artists, n) or not _list(axes, n) or not _list(detail, n):
        _fail("atlas_edition_mismatch")
    if (
        data.get("axNames") != list(AXES)
        or not isinstance(data.get("axLabels"), dict)
        or set(data["axLabels"]) != set(AXES)
        or any(
            not _list(v, 2) or any(not _text(t, 80) for t in v) for v in data["axLabels"].values()
        )
    ):
        _fail()
    if search.get("nArtists") != n or not _integer(search.get("nArtists"), n, n):
        _fail("atlas_edition_mismatch")
    if not _integer(search.get("dims"), contract.dims, contract.dims):
        _fail()
    tags = search.get("tags")
    if not _list(tags, contract.tag_count) or any(not _text(t, 512) for t in tags):
        _fail()
    if len(set(tags)) != len(tags):
        _fail("atlas_duplicate_id")
    auc = search.get("auc")
    if auc is not None and (not _list(auc, len(tags)) or any(not _number(v, -1, 1) for v in auc)):
        _fail()
    if not _integer(mapping.get("n"), n, n):
        _fail("atlas_edition_mismatch")
    if not _list(mapping.get("pct"), n) or any(not _number(v, 0, 100) for v in mapping["pct"]):
        _fail()
    if not _list(mapping.get("th"), n):
        _fail()
    layouts = mapping.get("lx")
    if not isinstance(layouts, dict) or set(layouts) != {"style", "subject", "blend"}:
        _fail()
    for positions in layouts.values():
        if not _list(positions, n) or any(
            not _list(p, 2) or any(not _number(v, -10, 10) for v in p) for p in positions
        ):
            _fail()
    groups = mapping.get("rg")
    if groups is None:
        style = mapping
    elif not isinstance(groups, dict) or set(groups) != {"style", "subject", "blend"}:
        _fail()
    else:
        style = groups["style"]
    if not isinstance(style, dict):
        _fail()
    regions, assignments = style.get("regions"), style.get("cl")
    subs, subassignments = style.get("subs"), style.get("cls")
    if not _list(regions, contract.region_count) or not _list(subs, contract.subregion_count):
        _fail()
    if not _list(assignments, n) or not _list(subassignments, n):
        _fail("atlas_edition_mismatch")
    if any(not _integer(v, 0, len(regions) - 1) for v in assignments):
        _fail()
    if any(not _integer(v, 0, len(subs) - 1) for v in subassignments):
        _fail()
    counts = Counter(assignments)
    safe_regions: dict[int, str] = {}
    region_count_mismatches = []
    for i, region in enumerate(regions):
        if not isinstance(region, dict) or not _integer(region.get("id"), i, i):
            _fail("atlas_duplicate_id")
        if not _integer(region.get("n"), 0, 100_000_000) or not _text(region.get("name"), 80):
            _fail()
        if region["n"] != counts[i]:
            region_count_mismatches.append(
                {"region_id": i, "declared_count": region["n"], "assigned_count": counts[i]}
            )
        ex = region.get("ex")
        if not _list(ex, min(6, counts[i])) or any(not _integer(v, 0, n - 1) for v in ex):
            _fail()
        if len(set(ex)) != len(ex) or any(assignments[v] != i for v in ex):
            _fail()
        raxes = region.get("axes")
        if not isinstance(raxes, dict) or set(raxes) != set(AXES):
            _fail()
        if any(not _number(v, 0, 100) for v in raxes.values()):
            _fail()
        # 領域ラベルの句読点だけを明示的に変換し、作家タグには変換を加えない。
        label = " ".join(region["name"].replace(",", " ").replace("&", " and ").split())
        try:
            safe_regions[i] = ArtistCandidate(artist_id="probe", tag="probe", region=label).region
        except ValidationError:
            _fail("atlas_region_label_invalid")
    if len(set(safe_regions.values())) != len(regions):
        _fail("atlas_duplicate_id")
    for i, sub in enumerate(subs):
        if not isinstance(sub, dict) or not _integer(sub.get("id"), i, i):
            _fail("atlas_duplicate_id")
        if not _integer(sub.get("parent"), 0, len(regions) - 1) or not _text(sub.get("name"), 120):
            _fail()
    if any(subs[subassignments[i]]["parent"] != assignments[i] for i in range(n)):
        _fail()
    if groups is not None and any(
        mapping.get(k) != style.get(k) for k in ("regions", "cl", "subs", "cls")
    ):
        _fail("atlas_edition_mismatch")
    names: set[str] = set()
    source_neighbor_count = 0
    for i, (artist, axis, row) in enumerate(zip(artists, axes, detail, strict=True)):
        if i % 512 == 0:
            check_cancelled()
        if not isinstance(artist, dict) or not _text(artist.get("a")):
            _fail()
        if not _integer(artist.get("n"), 0, 100_000_000):
            _fail()
        if artist["a"] in names:
            _fail("atlas_duplicate_id")
        names.add(artist["a"])
        if not _list(axis, 6) or any(not _number(v, 0, 100) for v in axis):
            _fail()
        if not isinstance(row, dict):
            _fail()
        for key in ("nbs", "nb", "nbb"):
            neighbors = row.get(key)
            if not isinstance(neighbors, list) or len(neighbors) > 10:
                _fail()
            if any(not _integer(v, 0, n - 1) or v == i for v in neighbors):
                _fail("atlas_neighbor_invalid")
            if len(set(neighbors)) != len(neighbors):
                _fail("atlas_neighbor_invalid")
        source_neighbor_count += len(row["nbs"])
    expected = (n + contract.tag_count) * contract.dims * 2
    if len(payloads["search.bin"]) != expected:
        _fail("atlas_vector_size_invalid")
    half = array.array("H")
    half.frombytes(payloads["search.bin"])
    if sys.byteorder != "little":
        half.byteswap()
    for i, value in enumerate(half):
        if i % 8192 == 0:
            check_cancelled()
        if value & 0x7C00 == 0x7C00 or value & 0x7FFF > 0x3C00:
            _fail("atlas_vector_invalid")
    screened: dict[int, ArtistCandidate] = {}
    normalized: set[str] = set()
    excluded: Counter[str] = Counter()
    for i, artist in enumerate(artists):
        if i % 512 == 0:
            check_cancelled()
        try:
            candidate = ArtistCandidate(
                artist_id=f"atlas_{i}",
                tag=artist["a"],
                region=safe_regions[assignments[i]],
            )
        except ValidationError:
            excluded["unsafe_artist_tag"] += 1
            continue
        key = " ".join(candidate.tag.casefold().replace("_", " ").split())
        if key in normalized:
            excluded["duplicate_normalized_tag"] += 1
            continue
        normalized.add(key)
        screened[i] = candidate
    candidates = tuple(
        candidate.model_copy(
            update={"neighbors": tuple(f"atlas_{j}" for j in detail[i]["nbs"] if j in screened)}
        )
        for i, candidate in screened.items()
    )
    try:
        catalog = ArtistCatalog(candidates=candidates)
    except ValidationError:
        _fail("atlas_catalog_invalid")
    summary = {
        "source_artist_count": n,
        "artist_count": len(candidates),
        "region_count": len({c.region for c in candidates}),
        "excluded_artist_count": sum(excluded.values()),
        "excluded_reasons": {
            key: excluded[key] for key in ("unsafe_artist_tag", "duplicate_normalized_tag")
        },
        "source_neighbor_count": source_neighbor_count,
        "neighbor_count": sum(len(c.neighbors) for c in candidates),
        "neighbor_basis": "nbs: appearance/style",
        "region_label_normalization": "comma-to-space; ampersand-to-and; collapse-spaces",
        "semantic_vectors_used_for_ranking": False,
        "source_region_count_mismatches": region_count_mismatches,
    }
    if include_model_features:
        import numpy as np

        from .style_tuning_model import build_features

        check_cancelled()
        vectors = np.frombuffer(payloads["search.bin"], dtype="<f2", count=n * contract.dims)
        vectors = vectors.reshape(n, contract.dims)[list(screened)]
        summary["_model_features"] = build_features(
            catalog,
            [axes[i] for i in screened],
            vectors,
            dataset_sha256=digest([[f.name, sha256(payloads[f.name]).hexdigest()] for f in FILES]),
        )
        summary["semantic_vectors_available_for_bayes"] = True
        check_cancelled()
    return catalog, summary


class _Lease:
    """プロセス終了でOSが解放するローカルcache lock。Windows/Linux対応。"""

    def __init__(self, path: Path, *, create: bool = True):
        self.file = path.open("a+b" if create else "r+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                self.file.seek(0)
                if not self.file.read(1):
                    self.file.write(b"0")
                    self.file.flush()
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise

    def close(self) -> None:
        if not self.file.closed:
            if sys.platform == "win32":
                import msvcrt

                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            self.file.close()


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(canonical(value), encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(path)


class AtlasImportService:
    """取得taskと永続manifest。認証scopeをhash化し、他scopeのIDは常に404。"""

    def __init__(
        self,
        cache_root: Path | str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        contract: AtlasContract = DEFAULT_CONTRACT,
        files: tuple[AtlasFile, ...] = FILES,
    ):
        if tuple(f.name for f in files) != tuple(f.name for f in FILES):
            raise ValueError("公式5ファイルだけを取得できます。")
        if any(not re.fullmatch(r"[a-f0-9]{64}", f.expected_sha256) for f in files):
            raise ValueError("各公式fileの検証済snapshot hashが必要です。")
        self.root = Path(cache_root).resolve()
        self.transport, self.contract, self.files = transport, contract, files
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.cancellations: dict[str, threading.Event] = {}
        self._lock = asyncio.Lock()
        self._downloads = asyncio.Semaphore(2)

    def _directory(self, scope: Any, import_id: str) -> Path:
        if not IMPORT_ID.fullmatch(import_id):
            raise AtlasImportError("atlas_not_found", "取込が見つかりません。", 404)
        return self.root / digest(scope_key(scope)) / import_id

    @staticmethod
    def _public(state: dict[str, Any]) -> dict[str, Any]:
        return deepcopy({k: v for k, v in state.items() if not k.startswith("_")})

    def _read(self, directory: Path) -> dict[str, Any]:
        try:
            data = _json((directory / "status.json").read_bytes())
            if not isinstance(data, dict) or data.get("contract_version") != CONTRACT_VERSION:
                raise ValueError()
            return data
        except FileNotFoundError:
            raise AtlasImportError("atlas_not_found", "取込が見つかりません。", 404) from None
        except (ValueError, OSError):
            raise AtlasImportError(
                "atlas_cache_invalid", "取込cacheを検証できません。", 503
            ) from None

    async def start(self, scope: Any, idempotency_key: str) -> dict[str, Any]:
        if not isinstance(idempotency_key, str) or not IDEMPOTENCY_KEY.fullmatch(idempotency_key):
            raise AtlasImportError("atlas_key_invalid", "操作キーが不正です。")
        import_id = "atlas_" + digest([scope_key(scope), idempotency_key])[:40]
        directory = self._directory(scope, import_id)
        async with self._lock:
            directory.mkdir(parents=True, mode=0o700, exist_ok=True)
            try:
                lease = _Lease(directory / "running.lock")
            except OSError:
                return await self.get(scope, import_id)
            if (directory / "status.json").exists():
                lease.close()
                return await self.get(scope, import_id)
            try:
                scope_lease = _Lease(directory.parent / "active.lock")
            except OSError:
                lease.close()
                raise AtlasImportError(
                    "atlas_import_active",
                    "このProjectでは取込が進行中です。完了または取消後に再試行してください。",
                    409,
                ) from None
            created = _now()
            state: dict[str, Any] = {
                "import_id": import_id,
                "status": "queued",
                "created_at": created,
                "updated_at": created,
                "completed_at": None,
                "current_file": None,
                "received_bytes": 0,
                "total_bytes": sum(f.expected_bytes for f in self.files),
                "contract_version": CONTRACT_VERSION,
                "cancel_requested": False,
                "files": [
                    {
                        "name": f.name,
                        "url": f.url,
                        "expected_bytes": f.expected_bytes,
                        "received_bytes": 0,
                        "status": "pending",
                        "sha256": None,
                    }
                    for f in self.files
                ],
                "summary": None,
                "error": None,
                "provenance": {
                    "source_url": SOURCE_URL,
                    "source_script_url": SOURCE_SCRIPT_URL,
                    "source_version": None,
                    "snapshot_date": SOURCE_SNAPSHOT_DATE,
                    "edition_verification": "pinned-sha256",
                    "contract_version": CONTRACT_VERSION,
                    "adapter_version": ADAPTER_VERSION,
                    "license_status": "unconfirmed",
                    "license_notice": LICENSE_NOTICE,
                    "redistribution_permitted": False,
                    "retrieved_at": None,
                    "dataset_sha256": None,
                    "files": [],
                },
            }
            try:
                _write(directory / "status.json", state)
                event = threading.Event()
                self.cancellations[import_id] = event
                self.tasks[import_id] = asyncio.create_task(
                    self._run(directory, state, event, lease, scope_lease)
                )
            except BaseException:
                scope_lease.close()
                lease.close()
                raise
            # taskへlease所有権を渡した後のHTTP切断ではleaseを解放しない。
            # taskのfinallyが有効になるまで進め、直後の取消でもcleanupする。
            await asyncio.sleep(0)
            return self._public(state)

    async def get(self, scope: Any, import_id: str) -> dict[str, Any]:
        directory = self._directory(scope, import_id)
        state = self._read(directory)
        if state["status"] in ACTIVE:
            # GETは永続状態変更・再開・外部通信を行わない。終了したprocessの状態を表示するだけ。
            interrupted = not (directory / "running.lock").exists()
            if not interrupted:
                try:
                    lease = _Lease(directory / "running.lock", create=False)
                except OSError:
                    pass
                else:
                    lease.close()
                    interrupted = True
            if interrupted:
                state.update(
                    status="interrupted",
                    current_file=None,
                    error={
                        "code": "atlas_interrupted",
                        "message": "前回の取込は停止しました。再試行は明示操作が必要です。",
                        "retryable": True,
                    },
                )
        state["cancel_requested"] = (directory / "cancel.requested").exists()
        return self._public(state)

    async def cancel(self, scope: Any, import_id: str) -> dict[str, Any]:
        directory = self._directory(scope, import_id)
        state = await self.get(scope, import_id)
        if state["status"] == "interrupted":
            # 再起動後の部分cacheも、明示取消でだけ片付ける。GETには副作用を持たせない。
            try:
                lease = _Lease(directory / "running.lock")
            except OSError:
                return await self.get(scope, import_id)
            try:
                raw = directory / "raw"
                if raw.exists():
                    shutil.rmtree(raw)
                (directory / "catalog.json").unlink(missing_ok=True)
                (directory / "model_features.json").unlink(missing_ok=True)
                (directory / "cancel.requested").touch(mode=0o600, exist_ok=True)
                state.update(
                    status="cancelled", cancel_requested=True, error=None, updated_at=_now()
                )
                for item in state["files"]:
                    if item["status"] == "downloading":
                        item["status"] = "cancelled"
                _write(directory / "status.json", state)
            except OSError:
                raise AtlasImportError(
                    "atlas_cleanup_failed",
                    "部分cacheを削除できません。保存先の権限を確認してください。",
                    503,
                ) from None
            finally:
                lease.close()
            return self._public(state)
        if state["status"] not in ACTIVE:
            return state
        (directory / "cancel.requested").touch(mode=0o600, exist_ok=True)
        event = self.cancellations.get(import_id)
        if event is not None:
            event.set()
        task = self.tasks.get(import_id)
        if task is not None:
            # 検証threadの完了も_runで待ち、部分ファイル削除を確認してから返す。
            if not task.cancelling():
                task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        return await self.get(scope, import_id)

    async def catalog(self, scope: Any, import_id: str) -> dict[str, Any]:
        state = await self.get(scope, import_id)
        if state["status"] != "completed":
            raise AtlasImportError("atlas_not_ready", "公開データの取込が完了していません。", 409)
        try:
            value = _json((self._directory(scope, import_id) / "catalog.json").read_bytes())
            catalog = ArtistCatalog.model_validate(value)
            if digest(catalog) != state.get("catalog_sha256"):
                raise ValueError()
            features_path = self._directory(scope, import_id) / "model_features.json"
            if features_path.exists():
                features = _json(features_path.read_bytes())
                if digest(features) != state.get("model_features_sha256"):
                    raise ValueError()
            else:
                # v1 cacheの原5ファイルを再検証して純粋計算する。GETはcacheを書き換えない。
                payloads = {
                    f.name: (self._directory(scope, import_id) / "raw" / f.name).read_bytes()
                    for f in self.files
                }
                if any(
                    sha256(payloads[f.name]).hexdigest() != f.expected_sha256 for f in self.files
                ):
                    raise ValueError()
                _, expanded = adapt_atlas(
                    payloads, contract=self.contract, include_model_features=True
                )
                features = expanded["_model_features"]
            from .style_tuning_model import validate_features

            validate_features(catalog, features)
        except (OSError, ValueError):
            raise AtlasImportError(
                "atlas_cache_invalid", "取込cacheを検証できません。", 503
            ) from None
        return {
            "catalog": catalog.model_dump(mode="json", by_alias=True),
            "provenance": state["provenance"],
            "summary": state["summary"],
            "model_features": features,
        }

    async def close(self) -> None:
        tasks = list(self.tasks.values())
        for event in self.cancellations.values():
            event.set()
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _run(
        self,
        directory: Path,
        state: dict[str, Any],
        event: threading.Event,
        lease: _Lease,
        scope_lease: _Lease,
    ) -> None:
        raw = directory / "raw"
        validation: asyncio.Task[Any] | None = None

        def check() -> None:
            if event.is_set() or (directory / "cancel.requested").exists():
                raise AtlasImportError("atlas_cancelled", "取込を取り消しました。")

        def save() -> None:
            state["updated_at"] = _now()
            _write(directory / "status.json", state)

        try:
            check()
            raw.mkdir(mode=0o700, exist_ok=True)
            async with self._downloads, asyncio.timeout(300):
                check()
                async with httpx.AsyncClient(
                    transport=self.transport,
                    follow_redirects=False,
                    trust_env=False,
                    timeout=httpx.Timeout(30, connect=10),
                    headers={"Accept-Encoding": "identity"},
                ) as client:
                    for spec, item in zip(self.files, state["files"], strict=True):
                        check()
                        state.update(status="downloading", current_file=spec.name)
                        item["status"] = "downloading"
                        save()
                        async with client.stream("GET", spec.url) as response:
                            if response.status_code != 200 or str(response.url) != spec.url:
                                raise AtlasImportError(
                                    "atlas_http_failed", "公式データを取得できません。", 502
                                )
                            if response.headers.get("Content-Encoding", "identity") != "identity":
                                raise AtlasImportError(
                                    "atlas_encoding_invalid", "圧縮された応答は受け付けません。"
                                )
                            declared = response.headers.get("Content-Length")
                            if declared is not None:
                                if (
                                    len(declared) > 12
                                    or not declared.isascii()
                                    or not declared.isdigit()
                                    or int(declared) > spec.max_bytes
                                ):
                                    raise AtlasImportError(
                                        "atlas_file_too_large",
                                        "公式データのサイズ上限を超えています。",
                                    )
                                item["expected_bytes"] = int(declared)
                                state["total_bytes"] = sum(
                                    f["expected_bytes"] for f in state["files"]
                                )
                            hasher = sha256()
                            with (raw / (spec.name + ".part")).open("wb") as output:
                                async for chunk in response.aiter_bytes(64 * 1024):
                                    check()
                                    if item["received_bytes"] + len(chunk) > spec.max_bytes:
                                        raise AtlasImportError(
                                            "atlas_file_too_large",
                                            "公式データの受信上限を超えています。",
                                        )
                                    output.write(chunk)
                                    hasher.update(chunk)
                                    item["received_bytes"] += len(chunk)
                                    state["received_bytes"] += len(chunk)
                                    save()
                            if (
                                declared is not None
                                and response.headers.get("Content-Encoding", "identity")
                                == "identity"
                                and int(declared) != item["received_bytes"]
                            ):
                                _fail("atlas_download_truncated")
                            if hasher.hexdigest() != spec.expected_sha256:
                                raise AtlasImportError(
                                    "atlas_snapshot_changed",
                                    "公開データ版が変わりました。未取込のまま停止しました。対応するコード更新が必要です。",
                                )
                            (raw / (spec.name + ".part")).replace(raw / spec.name)
                            item.update(
                                status="downloaded",
                                sha256=hasher.hexdigest(),
                                retrieved_at=_now(),
                                expected_bytes=item["received_bytes"],
                            )
                            state["total_bytes"] = sum(f["expected_bytes"] for f in state["files"])
                            save()
                check()
                state.update(status="validating", current_file=None)
                save()

                def validate() -> tuple[ArtistCatalog, dict[str, Any]]:
                    return adapt_atlas(
                        {f.name: (raw / f.name).read_bytes() for f in self.files},
                        contract=self.contract,
                        check_cancelled=check,
                        include_model_features=True,
                    )

                validation = asyncio.create_task(asyncio.to_thread(validate))
                catalog, summary = await asyncio.shield(validation)
                check()
                features = summary.pop("_model_features")
                _write(directory / "model_features.json", features)
                _write(directory / "catalog.json", catalog.model_dump(mode="json", by_alias=True))
                completed = _now()
                proof = [
                    {
                        "name": f["name"],
                        "url": f["url"],
                        "sha256": f["sha256"],
                        "bytes": f["received_bytes"],
                        "retrieved_at": f["retrieved_at"],
                    }
                    for f in state["files"]
                ]
                state["provenance"].update(
                    retrieved_at=completed,
                    files=proof,
                    dataset_sha256=digest([[f["name"], f["sha256"]] for f in proof]),
                )
                state.update(
                    status="completed",
                    summary=summary,
                    completed_at=completed,
                    catalog_sha256=digest(catalog),
                    model_features_sha256=digest(features),
                )
                for item in state["files"]:
                    item["status"] = "verified"
                save()
        except asyncio.CancelledError:
            event.set()
            state.update(status="cancelled", current_file=None, error=None)
        except AtlasImportError as exc:
            if exc.code == "atlas_cancelled":
                state.update(status="cancelled", current_file=None, error=None)
            else:
                state.update(
                    status="failed",
                    current_file=None,
                    error={
                        "code": exc.code,
                        "message": str(exc),
                        "retryable": exc.code != "atlas_snapshot_changed",
                    },
                )
        except (httpx.HTTPError, TimeoutError):
            state.update(
                status="failed",
                current_file=None,
                error={
                    "code": "atlas_network_failed",
                    "message": "公式データを取得できませんでした。明示操作で再試行できます。",
                    "retryable": True,
                },
            )
        except Exception:  # noqa: BLE001 -- 背景taskの例外本文を公開しない境界
            state.update(
                status="failed",
                current_file=None,
                error={
                    "code": "atlas_import_failed",
                    "message": "公開データの取込を完了できませんでした。",
                    "retryable": True,
                },
            )
        finally:
            if validation is not None:
                with suppress(Exception, asyncio.CancelledError):
                    await asyncio.shield(validation)
            if state["status"] != "completed":
                try:
                    if raw.exists():
                        shutil.rmtree(raw)
                    (directory / "catalog.json").unlink(missing_ok=True)
                    (directory / "model_features.json").unlink(missing_ok=True)
                except OSError:
                    state.update(
                        status="failed",
                        error={
                            "code": "atlas_cleanup_failed",
                            "message": "部分cacheを削除できません。保存先の権限を確認してください。",
                            "retryable": False,
                        },
                    )
                for item in state["files"]:
                    if item["status"] == "downloading":
                        item["status"] = state["status"]
            with suppress(OSError):
                save()
            lease.close()
            scope_lease.close()
            self.tasks.pop(state["import_id"], None)
            self.cancellations.pop(state["import_id"], None)

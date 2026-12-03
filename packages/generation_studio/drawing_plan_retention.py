"""作画計画 payload の GC 参照集合。

drawing_plan の本文 payload は既存 CAS (CasStorage) へ content-addressed
保存され、Sequence provenance には参照 (storage_key / checksum / byte_size)
だけが残る。worker の reconcile_storage は Asset 行の checksum だけを
参照集合として CAS の orphan 回収を行うため、この module が Sequence
provenance (drawing_plan / drawing_plan_source) から payload checksum を
集め、GC 参照集合へ合流する。GC の停止や保持期限の延長、Asset 行への
登録はしない (Gallery へ原稿内部 payload を露出させないため)。

参照集合の完全性が確認できない場合は呼び出し側が削除を行わない
(fail closed)。既知の envelope / payload 参照が破損している場合、その
部分だけを飛ばして集計を続けることはしない。参照 snapshot 全体の完全性
が不明なため例外で止める。正当な旧 inline 形式の版 (payload 参照を持た
ず plan を inline で持つもの) だけが集計対象外になる。型・schema の区別
は ``drawing_plan._parse_envelope`` / ``_resolve_plan_entry`` と同じ基準
(現行版・過去版は Mapping、payload 参照は 64 桁 hex の checksum を持つ
Mapping、旧 inline は plan が Mapping) で行う。

この module 自身は読み取り専用の純粋関数で、CAS への副作用はない。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

_CHECKSUM_RE = re.compile(r"[0-9a-f]{64}")

_PLAN_PROVENANCE_KEY = "drawing_plan"
_SOURCE_PROVENANCE_KEY = "drawing_plan_source"


class DrawingPlanRetentionError(ValueError):
    """GC 参照集合が不完全・破損しているため削除してはならない状態。"""


def _is_checksum(value: Any) -> bool:
    return isinstance(value, str) and _CHECKSUM_RE.fullmatch(value) is not None


def _envelope_entries(envelope: Any, *, key: str) -> list[Mapping[str, Any]]:
    """envelope の現行版と過去版の版エントリを返す。破損は例外で止める。

    ``current`` が無い (None) envelope は空として扱い、``versions`` が無
    い場合は空リストとして扱う。それ以外の型・schema の不一致は既知の
    envelope の破損であり、そのまま集計を続けると参照済み CAS を削除し
    得るため例外で止める。
    """

    if envelope is None:
        return []
    if not isinstance(envelope, Mapping):
        raise DrawingPlanRetentionError(f"drawing-plan {key} envelope is not a mapping")
    entries: list[Mapping[str, Any]] = []
    current = envelope.get("current")
    if current is not None:
        if not isinstance(current, Mapping):
            raise DrawingPlanRetentionError(f"drawing-plan {key} current entry is not a mapping")
        entries.append(current)
    versions = envelope.get("versions", [])
    if not isinstance(versions, list):
        raise DrawingPlanRetentionError(f"drawing-plan {key} versions is not a list")
    for item in versions:
        if not isinstance(item, Mapping):
            raise DrawingPlanRetentionError(f"drawing-plan {key} version entry is not a mapping")
        entries.append(item)
    return entries


def _collect_entry_checksums(checksums: set[str], entry: Mapping[str, Any], *, key: str) -> None:
    """1 版エントリの payload checksum を集める。破損は例外で止める。

    payload 参照を持つ版は checksum が 64 桁 hex であることが必須で、
    None・不正な形・Mapping でない payload は破損として止める。payload
    参照を持たず plan を inline で持つ版だけが正当な旧 inline 形式で、
    CAS に実体がなく集計対象外になる。どちらでもない版は破損として止める。
    """

    if "payload" in entry:
        payload = entry["payload"]
        if not isinstance(payload, Mapping):
            raise DrawingPlanRetentionError(f"drawing-plan {key} payload is not a mapping")
        checksum = payload.get("checksum")
        if not _is_checksum(checksum):
            raise DrawingPlanRetentionError(f"drawing-plan {key} payload checksum is invalid")
        checksums.add(checksum)
        return
    plan = entry.get("plan")
    if isinstance(plan, Mapping):
        return
    raise DrawingPlanRetentionError(
        f"drawing-plan {key} entry has neither a payload reference nor an inline plan"
    )


def _collect_document_checksum(
    checksums: set[str], envelope: Mapping[str, Any], *, key: str
) -> None:
    """plan envelope の source_document 参照の checksum を集める。"""

    if "source_document" not in envelope:
        return
    document_ref = envelope["source_document"]
    if document_ref is None:
        return
    if not isinstance(document_ref, Mapping):
        raise DrawingPlanRetentionError(f"drawing-plan {key} source_document is not a mapping")
    checksum = document_ref.get("checksum")
    if not _is_checksum(checksum):
        raise DrawingPlanRetentionError(f"drawing-plan {key} source_document checksum is invalid")
    checksums.add(checksum)


def collect_drawing_plan_checksums(
    provenances: Iterable[Mapping[str, Any] | None],
) -> set[str]:
    """Sequence provenance 群から作画計画 payload の checksum を集める。

    対象は次の全てで、現行版・過去版・snapshot pin を区別しない。

    - ``drawing_plan`` envelope の各版エントリの ``payload.checksum``
    - ``drawing_plan`` envelope の ``source_document.checksum`` (原稿参照)
    - ``drawing_plan_source`` envelope の各版エントリの ``payload.checksum``

    provenance 自体が無い (None・非 Mapping) 場合と、envelope の key が
    無い場合はその provenance / envelope が無いものとして扱う。既知の
    envelope・版・payload 参照・source_document 参照が破損している場合は
    例外 (``DrawingPlanRetentionError``) で止め、呼び出し側は削除を行わな
    い (fail closed)。旧 inline 形式の版は CAS に実体がなく集計対象外に
    なる。checksum の形 (64 桁の小文字 hex) に合わない値は参照として扱わ
    ない。
    """

    checksums: set[str] = set()
    for provenance in provenances:
        if not isinstance(provenance, Mapping):
            continue
        for key in (_PLAN_PROVENANCE_KEY, _SOURCE_PROVENANCE_KEY):
            if key not in provenance:
                continue
            envelope = provenance[key]
            if envelope is None:
                continue
            for entry in _envelope_entries(envelope, key=key):
                _collect_entry_checksums(checksums, entry, key=key)
            if key == _PLAN_PROVENANCE_KEY:
                _collect_document_checksum(checksums, envelope, key=key)
    return checksums


def validate_reference_checksums(value: Any, *, source: str) -> set[str]:
    """provider が返した参照集合が完全な checksum 集合であることを検証する。

    None・不正な checksum を含む集合・想定外の型は不完全な参照 snapshot
    であり、そのまま削除へ進むと参照済み CAS を削除し得るため例外で止め
    る。戻り値は検証済みの checksum 集合。
    """

    if not isinstance(value, (set, frozenset, list, tuple)):
        raise DrawingPlanRetentionError(f"{source} reference snapshot is not a checksum set")
    checksums: set[str] = set()
    for item in value:
        if not _is_checksum(item):
            raise DrawingPlanRetentionError(
                f"{source} reference snapshot contains an invalid checksum"
            )
        checksums.add(item)
    return checksums

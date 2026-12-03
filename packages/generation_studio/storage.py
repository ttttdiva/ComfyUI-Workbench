"""Local content-addressed storage with atomic, traversal-safe ingest."""

from __future__ import annotations

import hashlib
import asyncio
import json
import os
import re
import stat
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Any

from .domain import AssetState, ProvenanceKind, opaque_id
from .security import reject_secret_or_path


class StorageError(Exception):
    """Expected CAS validation or filesystem error."""


_MIME_PREFIXES = ("image/", "video/", "audio/")
_MIME_EXACT = {"application/octet-stream", "application/json"}


def _is_reparse_or_symlink(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    # Windows exposes reparse points through st_file_attributes.  Do not
    # follow one inside the CAS even when it is not a POSIX symlink.
    attrs = getattr(info, "st_file_attributes", 0)
    return bool(attrs & 0x400)  # FILE_ATTRIBUTE_REPARSE_POINT


def _assert_relative_key(key: str) -> str:
    if not key or "\x00" in key or "\\" in key:
        raise StorageError("storage key must be a non-empty POSIX relative key")
    pure = PurePosixPath(key)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in pure.parts):
        raise StorageError("storage key traversal is not allowed")
    return pure.as_posix()


@dataclass(frozen=True)
class CasObject:
    asset_id: str
    checksum: str
    mime_type: str
    byte_size: int
    storage_key: str
    state: AssetState = AssetState.READY
    width: int | None = None
    height: int | None = None
    duration_ms: int | None = None
    metadata: dict[str, Any] | None = None
    provenance: dict[str, ProvenanceKind | str] | None = None
    # ``True`` only for the request that atomically published the object.  A
    # concurrent deduplicating ingest receives ``False`` and must never
    # compensate by deleting the shared object after its metadata transaction
    # fails.
    created_new: bool = False


class CasStorage:
    """CAS under ``<root>/objects/sha256`` plus private quarantine staging."""

    def __init__(self, root: str | os.PathLike[str], max_bytes: int = 2 * 1024 * 1024 * 1024):
        if max_bytes < 1:
            raise ValueError("CAS maximum size must be positive")
        self.root = Path(root).expanduser()
        self._assert_no_reparse_chain(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._assert_no_reparse_chain(self.root)
        self.objects = self.root / "objects" / "sha256"
        self.quarantine = self.root / "quarantine"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.quarantine.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        # CAS publication is process-local locked in addition to the atomic
        # filesystem operation.  This makes the ``created_new`` result
        # authoritative for concurrent ASGI requests sharing a storage
        # instance; the destination checksum is still verified on every race.
        self._publish_locks: dict[str, threading.Lock] = {}
        self._publish_locks_guard = threading.Lock()
        # 配信時の checksum 検証結果。同じファイル実体（size/mtime/inode）
        # に限って再利用し、Range 要求ごとの全量 sha256 を避ける。
        self._verified_identities: OrderedDict[tuple[str, int, int, int], None] = OrderedDict()
        self._verified_guard = threading.Lock()
        # Metadata persistence happens after CAS publication.  Keep a short
        # async per-checksum lease from sink finalization through the metadata
        # transaction so a failed request cannot delete an object while a
        # concurrent deduplicating request is still committing its Asset row.
        self._async_publish_locks: dict[str, asyncio.Lock] = {}
        self._async_publish_counts: dict[str, int] = {}
        self._async_publish_locks_guard = threading.Lock()
        # Keep process-local upload identities so a maintenance tick cannot
        # remove a file that an active ``CasUploadSink`` is still writing.
        # Hard-killed processes lose this in-memory set; their stale files are
        # reclaimed by the age-bounded sweep below on the next worker tick.
        self._active_staging_paths: set[Path] = set()
        self._active_staging_guard = threading.Lock()
        self._orphan_journal_lock = threading.Lock()
        self._assert_inside(self.objects)
        self._assert_inside(self.quarantine)

    @staticmethod
    def _assert_no_reparse_chain(path: Path) -> None:
        """Reject symlink/reparse parents, not just the final CAS root."""

        absolute = path.absolute()
        current = Path(absolute.anchor)
        for part in absolute.parts[1:]:
            current = current / part
            if current.exists() and _is_reparse_or_symlink(current):
                raise StorageError("CAS root/parent contains a symlink or reparse point")

    def _assert_inside(self, path: Path) -> Path:
        try:
            resolved_root = self.root.resolve(strict=True)
            resolved = path.resolve(strict=False)
            resolved.relative_to(resolved_root)
        except (ValueError, OSError) as exc:
            raise StorageError("CAS path escapes configured root") from exc
        current = self.root
        try:
            relative = resolved.relative_to(resolved_root)
        except ValueError as exc:
            raise StorageError("CAS path escapes configured root") from exc
        for part in relative.parts:
            current = current / part
            if _is_reparse_or_symlink(current):
                raise StorageError("CAS path contains a symlink or reparse point")
        return path

    @staticmethod
    def object_key(checksum: str) -> str:
        if len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
            raise StorageError("checksum must be a lowercase SHA-256 digest")
        return f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}"

    def _publish_lock(self, checksum: str) -> threading.Lock:
        with self._publish_locks_guard:
            return self._publish_locks.setdefault(checksum, threading.Lock())

    def _async_publish_lock(self, checksum: str) -> asyncio.Lock:
        # asyncio locks are intentionally kept per storage instance.  API
        # requests use one event loop; separate loops (for example isolated
        # test clients) cannot safely await the same asyncio primitive.
        with self._async_publish_locks_guard:
            return self._async_publish_locks.setdefault(checksum, asyncio.Lock())

    @contextmanager
    def _cross_process_publish_lock(self, checksum: str):
        """Serialize publication/compensation across API processes.

        ``threading.Lock`` protects one worker only.  A small lock file uses
        the host OS advisory locking primitive so two API processes sharing a
        CAS root cannot both decide that they own a newly published digest.
        The file contains no runtime path or secret and may safely remain in
        quarantine after a process exits.
        """

        lock_path = self.quarantine / f".publish-{checksum}.lock"
        self._assert_inside(lock_path.parent)
        handle = lock_path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"0")
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                if os.name == "nt":
                    import msvcrt

                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            finally:
                handle.close()

    def _publication_marker_path(self, checksum: str) -> Path:
        return self.quarantine / f".publish-{checksum}-{opaque_id('lease')}.marker"

    def create_publication_marker(self, checksum: str) -> Path:
        """Create a durable metadata-transaction lease for a digest."""

        self.object_key(checksum)
        with self._cross_process_publish_lock(checksum):
            marker = self._publication_marker_path(checksum)
            with marker.open("xb") as handle:
                handle.write(json.dumps({"checksum": checksum, "created_at": time.time()}, separators=(",", ":")).encode("ascii"))
                handle.flush()
                os.fsync(handle.fileno())
            return marker

    def release_publication_marker(self, marker: Path | None) -> None:
        if marker is None:
            return
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            # A later orphan reconciler can remove stale markers; never turn a
            # successful metadata transaction into an API failure here.
            return

    def has_competing_publication(self, checksum: str, own_marker: Path | None = None) -> bool:
        """Check durable leases held by other API processes."""

        prefix = f".publish-{checksum}-"
        for marker in self.quarantine.glob(f"{prefix}*.marker"):
            if own_marker is None or marker != own_marker:
                return True
        return False

    def record_orphan(self, storage_key: str, checksum: str, *, reason: str) -> None:
        """Append a sanitized orphan receipt for a later reconciler."""

        expected_key = self.object_key(checksum)
        if _assert_relative_key(storage_key) != expected_key:
            raise StorageError("orphan storage key does not match checksum")
        if not isinstance(reason, str) or not reason or "\x00" in reason:
            reason = "compensation_not_safe"
        receipt = self.quarantine / ".orphan-journal.jsonl"
        with self._orphan_journal_lock, receipt.open("a", encoding="utf-8") as handle:
            self._append_orphan_receipt(handle, storage_key, checksum, reason)

    def forget_orphan(self, checksum: str) -> int:
        """Remove orphan-journal entries for a checksum that is referenced again.

        A successful metadata commit proves the checksum is referenced now,
        so a stale journal line recorded by an earlier failed save must not
        delete it under a reference snapshot taken before the commit.  This
        closes the post-commit window a publication marker alone cannot
        cover: the marker is released once the commit is determined, but a
        GC tick that already captured its snapshot may resume afterwards.
        Returns the number of entries removed; a missing journal is a
        no-op.  Unparseable lines are kept for the reconciler to compact.
        """

        self.object_key(checksum)
        receipt = self.quarantine / ".orphan-journal.jsonl"
        removed = 0
        with self._orphan_journal_lock:
            if not receipt.exists():
                return 0
            lines = receipt.read_text(encoding="utf-8").splitlines()
            kept: list[str] = []
            for line in lines:
                try:
                    entry_checksum = str(json.loads(line)["checksum"])
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    kept.append(line)
                    continue
                if entry_checksum == checksum:
                    removed += 1
                else:
                    kept.append(line)
            if removed == 0:
                return 0
            if kept:
                temp = self.quarantine / f".orphan-journal-{opaque_id('tmp')}"
                with temp.open("w", encoding="utf-8") as handle:
                    handle.write("\n".join(kept) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp, receipt)
            else:
                receipt.unlink(missing_ok=True)
        return removed

    def _orphan_entry_present(self, checksum: str) -> bool:
        """Re-read the journal file and check whether an entry still exists.

        A reconciler holds a cached copy of the journal for the whole tick;
        another CAS instance may forget an entry after a successful
        publication in the meantime.  Deleting from the cached copy would
        defeat that publication, so the delete path re-validates here.
        """

        receipt = self.quarantine / ".orphan-journal.jsonl"
        try:
            lines = receipt.read_text(encoding="utf-8").splitlines()
        except OSError:
            return False
        for line in lines:
            try:
                if str(json.loads(line)["checksum"]) == checksum:
                    return True
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return False

    @staticmethod
    def _append_orphan_receipt(handle: Any, storage_key: str, checksum: str, reason: str) -> None:
        handle.write(json.dumps({"storage_key": storage_key, "checksum": checksum, "reason": reason, "recorded_at": time.time()}, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    def reconcile_orphans(
        self,
        *,
        referenced_checksums: set[str] | frozenset[str] | None = None,
        delete_unreferenced: bool = False,
        retention_seconds: float = 7 * 24 * 60 * 60,
    ) -> dict[str, int]:
        """Reconcile the durable compensation journal without guessing DB state.

        Production callers pass the checksums currently referenced by Asset
        rows in the same scope/transaction.  Without that authoritative set
        the method only compacts missing/invalid receipts; it never deletes a
        CAS object.  ``delete_unreferenced=True`` is reserved for a reconciler
        that has completed the reference query and applies a bounded age
        retention window.  With an authoritative snapshot, stale upload
        staging files and unjournaled post-rename objects are also reconciled;
        the latter use a two-pass journal before deletion.  Per-digest lock
        files intentionally remain as one bounded small lock per checksum so
        a second process cannot race lock-file recreation.
        """

        if retention_seconds < 0:
            raise ValueError("orphan retention must not be negative")
        has_authoritative_snapshot = referenced_checksums is not None
        referenced = {str(value) for value in (referenced_checksums or set())}
        receipt = self.quarantine / ".orphan-journal.jsonl"
        now = time.time()
        kept: list[str] = []
        scanned = resolved = deleted = retained = markers_removed = staging_removed = journaled = 0
        with self._orphan_journal_lock:
            lines = receipt.read_text(encoding="utf-8").splitlines() if receipt.exists() else []
            for line in lines:
                try:
                    item = json.loads(line)
                    checksum = str(item["checksum"])
                    storage_key = str(item["storage_key"])
                    recorded_at = float(item.get("recorded_at", now))
                    self.object_key(checksum)
                    if self.object_key(checksum) != storage_key:
                        raise StorageError("orphan storage key mismatch")
                except (KeyError, TypeError, ValueError, StorageError, json.JSONDecodeError):
                    resolved += 1
                    continue
                scanned += 1
                path = self._path_for_key(storage_key)
                if not path.exists() or not self.verify(storage_key, checksum):
                    resolved += 1
                    continue
                markers_removed += self._remove_stale_publication_markers(
                    checksum,
                    referenced=referenced,
                    now=now,
                    retention_seconds=retention_seconds,
                    delete_unreferenced=delete_unreferenced,
                    record_unjournaled=False,
                )
                if checksum in referenced:
                    resolved += 1
                    continue
                age = max(0.0, now - recorded_at)
                if delete_unreferenced and age >= retention_seconds:
                    with self._cross_process_publish_lock(checksum):
                        if self.has_competing_publication(checksum):
                            kept.append(line)
                            retained += 1
                        elif not self._orphan_entry_present(checksum):
                            # Another CAS instance may have forgotten this entry
                            # after a successful publication while this tick held
                            # a cached copy of the journal.  The entry is gone,
                            # so the object is referenced again: do not delete
                            # and do not keep the stale line.
                            resolved += 1
                        elif self.verify(storage_key, checksum):
                            try:
                                path.unlink()
                                deleted += 1
                            except FileNotFoundError:
                                resolved += 1
                        else:
                            resolved += 1
                else:
                    kept.append(line)
                    retained += 1
            if kept:
                temp = self.quarantine / f".orphan-journal-{opaque_id('tmp')}"
                with temp.open("w", encoding="utf-8") as handle:
                    handle.write("\n".join(kept) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temp, receipt)
            else:
                receipt.unlink(missing_ok=True)
        # A process can be hard-killed while ``CasUploadSink`` is still
        # streaming its server-generated ``upl_`` quarantine file.  There is
        # no metadata transaction/journal line yet in that window, so only a
        # bounded name/age sweep can reclaim the orphan.  Never inspect or
        # delete arbitrary operator files: the sink's opaque upload prefix is
        # the sole accepted staging identity and active files stay protected
        # by the retention window.
        for candidate in self.quarantine.glob("upl_*"):
            if not candidate.is_file() or _is_reparse_or_symlink(candidate):
                continue
            if self._is_staging_path_active(candidate):
                continue
            if re.fullmatch(r"upl_[A-Za-z0-9_-]{8,160}", candidate.name) is None:
                continue
            try:
                age = max(0.0, now - candidate.stat().st_mtime)
            except OSError:
                continue
            if age < retention_seconds:
                continue
            try:
                candidate.unlink()
                staging_removed += 1
            except OSError:
                continue
        # Crash recovery can leave a marker without a journal line (the
        # process may have died between publication and receipt append).  A
        # stale marker is safe to clear only after the authoritative snapshot
        # says the checksum is referenced, or after the same retention policy
        # has admitted it to orphan reconciliation.
        marker_checksums: set[str] = set()
        for marker in self.quarantine.glob(".publish-*-*.marker"):
            checksum = self._marker_checksum(marker)
            if checksum is None:
                continue
            marker_checksums.add(checksum)
            markers_removed += self._remove_stale_publication_markers(
                checksum,
                referenced=referenced,
                now=now,
                retention_seconds=retention_seconds,
                delete_unreferenced=delete_unreferenced,
                record_unjournaled=True,
            )
        # A hard kill can occur after the content-addressed rename but before
        # the publication marker/journal is created.  When the caller supplied
        # an authoritative Asset checksum snapshot, scan only canonical
        # ``objects/sha256/<2>/<2>/<digest>`` leaves and journal aged,
        # unreferenced objects.  A later reconciliation removes the journaled
        # object, matching the existing two-pass compensation contract. Never
        # perform this scan without that snapshot (a shared CAS may contain
        # another scope's assets), and keep one short grace period for an
        # immediate ``retention_seconds=0`` probe so a concurrent ingest can
        # finish publishing its marker/metadata.
        if delete_unreferenced and has_authoritative_snapshot:
            object_min_age = max(float(retention_seconds), 1.0)
            try:
                candidates = tuple(self.objects.glob("*/*/*"))
            except OSError:
                candidates = ()
            for path in candidates:
                if not path.is_file() or _is_reparse_or_symlink(path):
                    continue
                checksum = path.name
                if re.fullmatch(r"[0-9a-f]{64}", checksum) is None:
                    continue
                try:
                    relative = path.relative_to(self.objects).parts
                except ValueError:
                    continue
                if relative != (checksum[:2], checksum[2:4], checksum):
                    continue
                if checksum in referenced or checksum in marker_checksums:
                    continue
                try:
                    age = max(0.0, now - path.stat().st_mtime)
                except OSError:
                    continue
                if age < object_min_age:
                    continue
                storage_key = self.object_key(checksum)
                try:
                    with self._cross_process_publish_lock(checksum):
                        # A marker may have appeared after the initial
                        # snapshot; never delete while another publisher is
                        # still deciding its metadata transaction.
                        if self.has_competing_publication(checksum):
                            continue
                        if checksum in referenced or not self.verify(storage_key, checksum):
                            continue
                        # Require one durable journal pass before deleting an
                        # object that had no publication marker.  This closes
                        # the narrow race where another process is still
                        # between CAS rename and marker/metadata commit: the
                        # next reconciliation sees its Asset checksum and
                        # resolves the journal without deleting the object.
                        receipt = self.quarantine / ".orphan-journal.jsonl"
                        with self._orphan_journal_lock, receipt.open("a", encoding="utf-8") as handle:
                            self._append_orphan_receipt(
                                handle,
                                storage_key,
                                checksum,
                                "rename_before_marker",
                            )
                        journaled += 1
                except (FileNotFoundError, OSError):
                    continue
        return {
            "scanned": scanned,
            "resolved": resolved,
            "deleted": deleted,
            "retained": retained,
            "markers_removed": markers_removed,
            "staging_removed": staging_removed,
            "journaled": journaled,
        }

    @staticmethod
    def _marker_checksum(marker: Path) -> str | None:
        match = re.fullmatch(r"\.publish-([0-9a-f]{64})-[A-Za-z0-9_-]+\.marker", marker.name)
        return match.group(1) if match else None

    def _remove_stale_publication_markers(
        self,
        checksum: str,
        *,
        referenced: set[str],
        now: float,
        retention_seconds: float,
        delete_unreferenced: bool,
        record_unjournaled: bool,
    ) -> int:
        removed = 0
        for marker in self.quarantine.glob(f".publish-{checksum}-*.marker"):
            try:
                age = max(0.0, now - marker.stat().st_mtime)
            except FileNotFoundError:
                continue
            if age < retention_seconds:
                continue
            # A visible Asset row proves the metadata transaction completed;
            # otherwise only an explicit retention-enabled orphan run may
            # clear the marker and record its object for the next pass.
            if checksum not in referenced and not delete_unreferenced:
                continue
            try:
                with self._cross_process_publish_lock(checksum):
                    storage_key = self.object_key(checksum)
                    object_path = self._path_for_key(storage_key)
                    if record_unjournaled and checksum not in referenced and delete_unreferenced and object_path.exists() and self.verify(storage_key, checksum):
                        receipt = self.quarantine / ".orphan-journal.jsonl"
                        with receipt.open("a", encoding="utf-8") as handle:
                            self._append_orphan_receipt(handle, storage_key, checksum, "stale_publication_marker")
                    marker.unlink(missing_ok=True)
                removed += 1
            except OSError:
                continue
        return removed

    async def acquire_publication(self, checksum: str) -> asyncio.Lock:
        lock = self._async_publish_lock(checksum)
        with self._async_publish_locks_guard:
            self._async_publish_counts[checksum] = self._async_publish_counts.get(checksum, 0) + 1
        try:
            await lock.acquire()
        except BaseException:
            with self._async_publish_locks_guard:
                remaining = self._async_publish_counts.get(checksum, 1) - 1
                if remaining <= 0:
                    self._async_publish_counts.pop(checksum, None)
                else:
                    self._async_publish_counts[checksum] = remaining
            raise
        return lock

    def _release_publication_count(self, checksum: str) -> None:
        with self._async_publish_locks_guard:
            remaining = self._async_publish_counts.get(checksum, 1) - 1
            if remaining <= 0:
                self._async_publish_counts.pop(checksum, None)
            else:
                self._async_publish_counts[checksum] = remaining

    def _path_for_key(self, key: str) -> Path:
        key = _assert_relative_key(key)
        path = self.root / Path(*PurePosixPath(key).parts)
        self._assert_inside(path.parent)
        self._assert_no_reparse_chain(path.parent)
        if path.exists():
            self._assert_inside(path)
        return path

    def _register_staging_path(self, path: Path) -> None:
        with self._active_staging_guard:
            self._active_staging_paths.add(path)

    def _release_staging_path(self, path: Path) -> None:
        with self._active_staging_guard:
            self._active_staging_paths.discard(path)

    def _is_staging_path_active(self, path: Path) -> bool:
        with self._active_staging_guard:
            return path in self._active_staging_paths

    @staticmethod
    def _validate_mime(mime_type: str) -> str:
        mime = mime_type.split(";", 1)[0].strip().lower()
        if not mime or (not mime.startswith(_MIME_PREFIXES) and mime not in _MIME_EXACT):
            raise StorageError("unsupported or unsafe MIME type")
        return mime

    def ingest(
        self,
        source: bytes | bytearray | memoryview | BinaryIO,
        *,
        mime_type: str,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
        provenance: dict[str, ProvenanceKind | str] | None = None,
        asset_id: str | None = None,
    ) -> CasObject:
        """Stream source to quarantine, hash it, then atomically publish to CAS."""

        mime = self._validate_mime(mime_type)
        if width is not None and width < 0 or height is not None and height < 0 or duration_ms is not None and duration_ms < 0:
            raise StorageError("dimensions and duration cannot be negative")
        metadata = dict(metadata or {})
        provenance = dict(provenance or {})
        reject_secret_or_path(metadata, "metadata")
        reject_secret_or_path(provenance, "provenance")

        upload_id = opaque_id("upl")
        temp_path = self.quarantine / upload_id
        digest = hashlib.sha256()
        total = 0
        try:
            with temp_path.open("xb") as target:
                if isinstance(source, (bytes, bytearray, memoryview)):
                    source = memoryview(source)
                    for start in range(0, len(source), 1024 * 1024):
                        chunk = source[start : start + 1024 * 1024]
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise StorageError("asset exceeds configured maximum size")
                        digest.update(chunk)
                        target.write(chunk)
                else:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        if not isinstance(chunk, (bytes, bytearray, memoryview)):
                            raise StorageError("source must yield bytes")
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise StorageError("asset exceeds configured maximum size")
                        digest.update(chunk)
                        target.write(chunk)
                target.flush()
                os.fsync(target.fileno())
            checksum = digest.hexdigest()
            key = self.object_key(checksum)
            created_new = False
            # The lock covers the existence check and publication as one
            # decision.  Without it two requests can both observe a missing
            # destination, both mark themselves as the creator, and the one
            # whose DB transaction loses could delete the other's object.
            with self._cross_process_publish_lock(checksum):
                with self._publish_lock(checksum):
                    destination = self._path_for_key(key)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    self._assert_inside(destination.parent)
                    self._assert_no_reparse_chain(destination.parent)
                    if destination.exists():
                        self._assert_inside(destination)
                        if not destination.is_file() or _is_reparse_or_symlink(destination):
                            raise StorageError("CAS destination is not a regular file")
                        # A pre-existing object at the content-addressed name must
                        # itself match the digest; never silently accept a raced or
                        # tampered object merely because the path exists.
                        existing_digest = hashlib.sha256()
                        with destination.open("rb") as existing:
                            for chunk in iter(lambda: existing.read(1024 * 1024), b""):
                                existing_digest.update(chunk)
                        if existing_digest.hexdigest() != checksum:
                            raise StorageError("CAS destination checksum mismatch")
                        temp_path.unlink(missing_ok=True)
                    else:
                        # Re-check immediately before the rename to narrow the
                        # symlink/reparse race window on a concurrently modified
                        # tree.  The per-key lock makes this atomic for all
                        # requests using this storage instance.
                        self._assert_inside(destination.parent)
                        self._assert_no_reparse_chain(destination.parent)
                        os.replace(temp_path, destination)
                        created_new = True
                        # fsync the containing directory to make the rename durable.
                        try:
                            directory_fd = os.open(destination.parent, os.O_RDONLY)
                            try:
                                os.fsync(directory_fd)
                            finally:
                                os.close(directory_fd)
                        except OSError:
                            # Windows does not permit opening directories as regular
                            # fds.  The file fsync and atomic rename still hold.
                            pass
            return CasObject(
                asset_id=asset_id or opaque_id("ast"),
                checksum=checksum,
                mime_type=mime,
                byte_size=total,
                storage_key=key,
                width=width,
                height=height,
                duration_ms=duration_ms,
                metadata=metadata,
                provenance=provenance,
                created_new=created_new,
            )
        finally:
            temp_path.unlink(missing_ok=True)

    def open(self, storage_key: str) -> BinaryIO:
        path = self._path_for_key(storage_key)
        if not path.is_file() or _is_reparse_or_symlink(path):
            raise StorageError("CAS object is unavailable")
        self._assert_inside(path)
        self._assert_no_reparse_chain(path)
        return path.open("rb")

    def verify(self, storage_key: str, checksum: str) -> bool:
        if self.object_key(checksum) != storage_key:
            return False
        with self.open(storage_key) as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == checksum

    def verify_cached(self, storage_key: str, checksum: str) -> bool:
        """配信用の verify。検証済みの同一ファイル実体なら再計算しない。

        CAS object は checksum 由来の key で不変なので、置換・追記されると
        size/mtime/inode のいずれかが変わり、再検証になる。失敗結果は保存しない。
        """

        if self.object_key(checksum) != storage_key:
            return False
        try:
            info = self._path_for_key(storage_key).stat()
        except (OSError, StorageError):
            # 実体を stat できない保存先（欠落・差し替え実装）は従来の verify に任せる。
            return self.verify(storage_key, checksum)
        identity = (storage_key, info.st_size, info.st_mtime_ns, info.st_ino)
        with self._verified_guard:
            if identity in self._verified_identities:
                self._verified_identities.move_to_end(identity)
                return True
        if not self.verify(storage_key, checksum):
            return False
        with self._verified_guard:
            self._verified_identities[identity] = None
            while len(self._verified_identities) > 4096:
                self._verified_identities.popitem(last=False)
        return True

    def remove_object_if_unreferenced(self, storage_key: str, checksum: str, *, own_marker: Path | None = None) -> bool:
        """Compensate a failed metadata transaction safely.

        Upload code calls this only for an object it just created.  Existing
        content-addressed objects are never removed, preserving shared/dedup
        references across concurrent uploads.
        """
        with self._cross_process_publish_lock(checksum):
            if self.has_competing_publication(checksum, own_marker):
                self.record_orphan(storage_key, checksum, reason="competing_publication")
                return False
            if not self.verify(storage_key, checksum):
                return False
            path = self._path_for_key(storage_key)
            try:
                path.unlink()
                return True
            except FileNotFoundError:
                return False


class CasUploadSink:
    """ASGI streaming sink backed by the CAS quarantine area.

    The HTTP boundary writes chunks to a private, server-generated quarantine
    file and only calls :meth:`CasStorage.ingest` during finalization.  This
    keeps request bodies out of memory while preserving the CAS class's
    checksum, atomic publish, and symlink/reparse protections.  The temporary
    file is always removed on finalize or abort.
    """

    def __init__(
        self,
        storage: CasStorage,
        *,
        mime_type: str,
        metadata: dict[str, Any] | None = None,
        provenance: dict[str, ProvenanceKind | str] | None = None,
    ) -> None:
        self.storage = storage
        self.mime_type = mime_type
        self.metadata = dict(metadata or {})
        self.provenance = dict(provenance or {})
        self.path = storage.quarantine / opaque_id("upl")
        storage._assert_inside(self.path.parent)
        storage._assert_no_reparse_chain(self.path.parent)
        self._handle = self.path.open("xb")
        self._closed = False
        self.published_object_key: str | None = None
        self.published_checksum: str | None = None
        self.published_new = False
        self._publication_lock: asyncio.Lock | None = None
        self._publication_marker: Path | None = None
        storage._register_staging_path(self.path)

    async def write(self, chunk: bytes) -> None:
        if self._closed or not isinstance(chunk, bytes):
            raise StorageError("upload sink is closed")
        self._handle.write(chunk)

    async def finalize(self, _upload_metadata: Any = None) -> CasObject:
        if self._closed:
            raise StorageError("upload sink is closed")
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._handle.close()
        self._closed = True
        try:
            with self.path.open("rb") as source:
                digest = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            checksum = digest.hexdigest()
            with self.path.open("rb") as source:
                result = self.storage.ingest(
                    source,
                    mime_type=self.mime_type,
                    metadata=self.metadata,
                    provenance=self.provenance,
                )
            self.published_object_key = result.storage_key
            self.published_checksum = result.checksum
            self.published_new = result.created_new
            # Create the durable lease before waiting on the process-local
            # metadata lock.  A second API process can therefore not publish
            # the same digest and then lose its object while this request is
            # still deciding whether to compensate.
            self._publication_marker = self.storage.create_publication_marker(result.checksum)
            # Keep a per-checksum lease until the caller's metadata
            # transaction completes.  A competing upload can publish the
            # same digest, but it cannot reach its own metadata commit while
            # this request still decides whether the object is compensable.
            self._publication_lock = await self.storage.acquire_publication(result.checksum)
            return result
        finally:
            try:
                self.path.unlink(missing_ok=True)
            finally:
                self.storage._release_staging_path(self.path)

    async def cleanup_published(self) -> bool:
        """Remove only a newly-created object after DB metadata rollback."""
        if not self.published_new or not self.published_object_key or not self.published_checksum:
            return False
        acquired_here = False
        if self._publication_lock is None:
            self._publication_lock = await self.storage.acquire_publication(self.published_checksum)
            acquired_here = True
        try:
            # If another finalized sink is waiting for the same digest, the
            # object may become referenced as soon as this lease is released.
            # Leave it for the durable orphan reconciler rather than deleting
            # a CAS object that the winner is about to persist.
            if self.storage.has_competing_publication(self.published_checksum, self._publication_marker):
                removed = False
                self.storage.record_orphan(self.published_object_key, self.published_checksum, reason="competing_publication")
            else:
                removed = self.storage.remove_object_if_unreferenced(
                    self.published_object_key,
                    self.published_checksum,
                    own_marker=self._publication_marker,
                )
        finally:
            if acquired_here:
                self._publication_lock.release()
                self.storage._release_publication_count(self.published_checksum)
                self._publication_lock = None
            # Cleanup is the terminal metadata-failure path.  Release both
            # the process-local lock and durable cross-process lease even
            # when the object was retained for a competing publisher.
            await self.release_publication()
        self.published_new = False
        return removed

    async def release_publication(self) -> None:
        """Release the metadata-commit lease held after :meth:`finalize`."""

        lock = self._publication_lock
        if lock is not None:
            self._publication_lock = None
            if lock.locked():
                lock.release()
            if self.published_checksum:
                self.storage._release_publication_count(self.published_checksum)
        marker = self._publication_marker
        self._publication_marker = None
        self.storage.release_publication_marker(marker)

    async def abort(self) -> None:
        await self.release_publication()
        if self._closed:
            try:
                self.path.unlink(missing_ok=True)
            finally:
                self.storage._release_staging_path(self.path)
            return
        self._closed = True
        try:
            self._handle.close()
        finally:
            try:
                self.path.unlink(missing_ok=True)
            finally:
                self.storage._release_staging_path(self.path)


__all__ = ["CasObject", "CasStorage", "CasUploadSink", "StorageError"]

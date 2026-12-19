"""Verify archive structure, payloads, reconstructed pixels and source bytes."""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import asdict
import json
from pathlib import Path
from typing import Optional

from pxc_core.errors import PxcError
from pxc_core.i18n import t
from .container import ArchiveEntry, ArchiveReader, PxcsFormatError
from .format import CODEC_RAW, CODEC_JPEGXL, CODEC_STORE, CODEC_ZLIB
from .limits import peak_rss_bytes, resolve_threads
from .models import EntryVerification, VerifyStats
from .restore import _ImageResolver, _physical_entry, _original_bytes


VERIFY_LEVELS = ("metadata", "quick", "full", "source")
_VERIFY_PARALLEL_MIN = 64
_CHECK_ERRORS = (PxcError, OSError, ValueError, MemoryError)


def _verify_entry(
    reader: ArchiveReader, resolver: _ImageResolver, entry: ArchiveEntry, level: str,
) -> EntryVerification:
    result = EntryVerification(entry.path)
    if level == "metadata":
        return result

    deep = level in {"full", "source"}
    check_pixels = deep and entry.kind == "image" and bool(entry.pixel_sha256)
    if deep and entry.kind == "image":
        result.pixels = "blocked" if check_pixels else "unavailable"
    if level == "source":
        result.original = "unavailable"
    try:
        physical = _physical_entry(reader, entry)
        check_original = (
            deep and (level == "source" or not check_pixels)
            and physical.codec in {CODEC_RAW, CODEC_JPEGXL, CODEC_STORE, CODEC_ZLIB}
        )
        if check_original:
            result.original = "blocked" if entry.source_sha256 else "unavailable"
        payload = reader.read_entry_data(physical)
        result.payload = "passed"
    except _CHECK_ERRORS as exc:
        result.payload = "failed"
        result.error = str(exc)
        return result

    errors = []
    if check_pixels:
        try:
            image = resolver.get(entry.id, payload=payload if entry is physical else None)
            if image.pixel_hash.hex() != entry.pixel_sha256:
                raise PxcsFormatError(t("verify.pixel_hash_mismatch"))
            result.pixels = "passed"
        except _CHECK_ERRORS as exc:
            result.pixels = "failed"
            errors.append(str(exc))

    # Full level checks the strongest available reconstruction. Source level also
    # checks original bytes for entries that already received a pixel check.
    if check_original:
        try:
            _original_bytes(reader, entry, source=physical, payload=payload)
            result.original = "passed" if entry.source_sha256 else "unavailable"
        except _CHECK_ERRORS as exc:
            result.original = "failed"
            errors.append(str(exc))
    result.error = "; ".join(errors)
    return result


def _verify_range(
    reader: ArchiveReader, level: str, start: int, stop: int,
) -> list[EntryVerification]:
    resolver = _ImageResolver(reader)
    return [_verify_entry(reader, resolver, entry, level) for entry in reader.entries[start:stop]]


def verify_archive(
    archive: Path,
    *,
    quick: bool = False,
    level: Optional[str] = None,
    password: Optional[str] = None,
    threads: int = 0,
    as_json: bool = False,
) -> VerifyStats:
    if level is None:
        level = "quick" if quick else "full"
    if level not in VERIFY_LEVELS:
        raise PxcsFormatError(t("verify.level_unknown", level=str(level)))

    workers = resolve_threads(threads)
    stats = VerifyStats()
    with ArchiveReader(archive, password=password) as reader:
        total = len(reader.entries)
        stats.structure_verified = True
        stats.archive_lossy = sum(1 for entry in reader.entries if entry.lossy)
        if level != "metadata" and workers > 1 and total >= _VERIFY_PARALLEL_MIN and not reader.is_encrypted:
            chunk = (total + workers - 1) // workers
            starts = range(0, total, chunk)
            with cf.ThreadPoolExecutor(max_workers=len(starts)) as pool:
                batches = pool.map(
                    lambda start: _verify_range(reader, level, start, min(total, start + chunk)),
                    starts,
                )
                stats.entries = [entry for batch in batches for entry in batch]
        else:
            stats.entries = _verify_range(reader, level, 0, total)

    for check in ("payload", "pixels", "original"):
        counts = dict.fromkeys(("passed", "failed", "unavailable", "blocked", "not_requested"), 0)
        for entry in stats.entries:
            counts[getattr(entry, check)] += 1
        stats.coverage[check] = counts
    stats.errors = [f"{entry.path}: {entry.error}" for entry in stats.entries if entry.error]
    stats.failed = len(stats.errors)
    stats.checked = total - stats.failed
    stats.peak_rss_bytes = peak_rss_bytes()
    if as_json:
        print(json.dumps({"level": level, **asdict(stats)}, ensure_ascii=False))
        return stats

    for message in stats.errors:
        print(f"[FAIL] {message}")
    extra = t("verify.lossy_note", count=stats.archive_lossy) if stats.archive_lossy else ""
    extra += t("verify.level_suffix", level=level)
    print(t("verify.summary", checked=stats.checked, total=total, failed=stats.failed, extra=extra))
    for check, counts in stats.coverage.items():
        if counts["not_requested"] != total:
            print(t(
                "verify.coverage", check=t(f"verify.check_{check}"), passed=counts["passed"],
                failed=counts["failed"], unavailable=counts["unavailable"],
                blocked=counts["blocked"], not_requested=counts["not_requested"],
            ))
    if level == "source" and stats.coverage["original"]["unavailable"]:
        print(t("verify.source_incomplete"))
    return stats

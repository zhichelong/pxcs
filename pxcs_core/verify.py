"""Archive verification levels and worker dispatch."""
from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path
from typing import Optional
from pxc_core.errors import PxcError
from pxc_core.i18n import t
from pxc_core.utils import sha256_bytes
from .container import ArchiveEntry, ArchiveReader, PxcsFormatError
from .format import CODEC_RAW, CODEC_JPEGXL

from .models import VerifyStats
from .restore import _ImageResolver, _original_bytes, _raw_payload_for_image


VERIFY_LEVELS = ("metadata", "quick", "full", "source")
_VERIFY_PARALLEL_MIN = 64


def _verify_entry(
    reader: ArchiveReader,
    resolver: "_ImageResolver",
    entry: ArchiveEntry,
    level: str,
) -> None:
    """按等级校验单个条目；失败时抛异常，由调用方记账。

    - metadata：只依赖加载时的结构校验，不读 payload；
    - quick：读 payload 校验 CRC/SHA，**不做任何图片重建**；
    - full：完整解码 + 像素哈希（默认）；
    - source：full 加上"源文件字节可还原"的校验（raw/jpegxl/store/zlib）。
    """
    if level == "metadata":
        return
    if level == "quick":
        # 旧实现里 quick 对残差条目仍会 resolver.get() 整链重建，
        # 与 help 文案"不做完整图片解码"矛盾，这里彻底切断。
        reader.read_entry_data(entry)
        return
    if entry.kind == "image":
        if entry.codec in {CODEC_RAW, CODEC_JPEGXL} and not entry.pixel_sha256:
            # Read, authenticate, and (for JXL) restore source bytes once.
            payload = _raw_payload_for_image(reader, entry)
            if len(payload) != entry.size:
                raise PxcsFormatError(t("archive.raw_image_length", path=entry.path))
            if entry.source_sha256 and sha256_bytes(payload).hex() != entry.source_sha256:
                raise PxcsFormatError(t("verify.raw_sha_mismatch"))
            return
        if not entry.pixel_sha256:
            # 没有像素哈希（例如 raw 直通且创建时跳过了解码）：
            # 只验 payload 完整性。payload 就是源文件字节，字节级
            # SHA-256 已完整覆盖等价性，再解码一遍没有额外信息。
            reader.read_entry_data(entry)
        else:
            image = resolver.get(entry.id)
            if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
                raise PxcsFormatError(t("verify.pixel_hash_mismatch"))
        if entry.codec in {CODEC_RAW, CODEC_JPEGXL}:
            payload = _raw_payload_for_image(reader, entry)
            if entry.source_sha256 and (
                sha256_bytes(payload).hex() != entry.source_sha256
            ):
                raise PxcsFormatError(t("verify.raw_sha_mismatch"))
    else:
        _original_bytes(reader, entry)


def _verify_range(
    archive: Path,
    password: Optional[str],
    level: str,
    start: int,
    stop: int,
) -> tuple[int, list[str]]:
    """校验 [start, stop) 区间的条目，返回 (通过数, 错误列表)。

    每个 worker 开自己的 reader：ArchiveReader 持有文件句柄，共享会互相抢
    读写位置。索引会被重复解析一遍，相对于解码成本可以忽略。
    """
    checked = 0
    errors: list[str] = []
    with ArchiveReader(archive, password=password) as reader:
        resolver = _ImageResolver(reader)
        for entry in reader.entries[start:stop]:
            try:
                _verify_entry(reader, resolver, entry, level)
                checked += 1
            except (PxcError, OSError, ValueError) as exc:
                errors.append(f"{entry.path}: {exc}")
    return checked, errors


def verify_archive(
    archive: Path,
    *,
    quick: bool = False,
    level: Optional[str] = None,
    password: Optional[str] = None,
    threads: int = 0,
) -> VerifyStats:
    from .limits import resolve_threads

    if level is None:
        level = "quick" if quick else "full"
    if level not in VERIFY_LEVELS:
        raise PxcsFormatError(t("verify.level_unknown", level=str(level)))

    workers = resolve_threads(threads)
    stats = VerifyStats()
    with ArchiveReader(archive, password=password) as reader:
        total = len(reader.entries)
        encrypted = reader.is_encrypted
        lossy = sum(1 for e in reader.entries if e.lossy)

        if level == "metadata":
            stats.checked = total
        elif workers > 1 and total >= _VERIFY_PARALLEL_MIN and not encrypted:
            chunk = (total + workers - 1) // workers
            ranges = [
                (start, min(total, start + chunk))
                for start in range(0, total, chunk)
            ]
            with cf.ThreadPoolExecutor(max_workers=len(ranges)) as pool:
                results = list(
                    pool.map(
                        lambda rng: _verify_range(
                            archive, password, level, rng[0], rng[1]
                        ),
                        ranges,
                    )
                )
            for checked, errors in results:
                stats.checked += checked
                stats.failed += len(errors)
                stats.errors.extend(errors)
        else:
            resolver = _ImageResolver(reader)
            for entry in reader.entries:
                try:
                    _verify_entry(reader, resolver, entry, level)
                    stats.checked += 1
                except (PxcError, OSError, ValueError) as exc:
                    stats.failed += 1
                    stats.errors.append(f"{entry.path}: {exc}")

    for message in stats.errors:
        print(f"[FAIL] {message}")
    extra = t("verify.lossy_note", count=lossy) if lossy else ""
    extra += t("verify.level_suffix", level=level)
    print(
        t(
            "verify.summary",
            checked=stats.checked,
            total=total,
            failed=stats.failed,
            extra=extra,
        )
    )
    from .limits import peak_rss_bytes

    stats.peak_rss_bytes = peak_rss_bytes()
    return stats

"""Extraction planning, conflict handling, and output operations."""
from __future__ import annotations

import concurrent.futures as cf
import fnmatch
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Optional
from pxc_core.errors import PxcError
from pxc_core.i18n import t
from pxc_core.image_io import ImageData, save_image, verify_saved_image
from pxc_core.utils import atomic_write_bytes, crc32, human_size, sha256_bytes
from .container import ArchiveEntry, ArchiveReader, PxcsFormatError
from .format import CODEC_DUP, CODEC_RAW, CODEC_JPEGXL
from .paths import safe_join

from .models import ExtractStats
from .restore import _ImageResolver, _original_bytes, _raw_payload_for_image


_EXTRACT_PARALLEL_MIN = 32


def default_output_dir(archive: Path) -> Path:
    """提取默认目录：``a.pxcs`` 与 ``a.pxcs.001`` 都得到 ``a``。"""
    from .volumes import parse_volume_name

    parsed = parse_volume_name(archive.name)
    base = archive.parent / parsed[0] if parsed else archive
    return base.with_suffix("")


def _format_supports(image: ImageData, fmt: str) -> bool:
    mode = image.mode
    if fmt == "JPEG":
        return mode in {"L", "RGB", "CMYK"}
    if fmt == "WEBP":
        return mode in {"RGB", "RGBA"}
    if fmt == "BMP":
        return mode in {"1", "L", "P", "RGB"}
    if fmt == "GIF":
        return mode in {"L", "P"}
    if fmt == "PNG":
        return mode in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16", "I;16L", "I;16B"}
    if fmt == "TIFF":
        return True
    return False


def _choose_format(entry: ArchiveEntry, image: Optional[ImageData] = None) -> str:
    fmt = (entry.format or "").upper()
    if fmt in {"JPG", "JPEG"}:
        fmt = "JPEG"
    elif fmt in {"PNG", "WEBP", "BMP", "TIFF", "TIF", "GIF"}:
        fmt = "TIFF" if fmt == "TIF" else fmt
    else:
        ext = (entry.ext or "").lower()
        if ext in (".jpg", ".jpeg"):
            fmt = "JPEG"
        elif ext == ".webp":
            fmt = "WEBP"
        elif ext == ".gif":
            fmt = "GIF"
        elif ext == ".bmp":
            fmt = "BMP"
        elif ext in (".tif", ".tiff"):
            fmt = "TIFF"
        elif ext == ".png":
            fmt = "PNG"
        else:
            fmt = ""
    if image is not None:
        if fmt and _format_supports(image, fmt):
            return fmt
        if image.mode in {"CMYK", "I", "F"}:
            return "TIFF"
        if image.mode in {"1", "L", "LA", "P", "RGB", "RGBA", "I;16", "I;16L", "I;16B"}:
            return "PNG"
        return "TIFF"
    if fmt:
        return fmt
    mode = entry.mode
    if mode in {"CMYK", "I", "F"}:
        return "TIFF"
    return "PNG"


def _safe_set_mtime(path: Path, mtime_ns: int) -> None:
    if not mtime_ns:
        return
    try:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    except OSError:
        pass


def _atomic_save_image(
    image: ImageData,
    target: Path,
    format_name: str,
    quality: Optional[int],
    overwrite: bool,
) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        return False
    tmp = target.with_name(target.name + f".pxtmp-{os.getpid()}-{time.time_ns()}")
    try:
        save_image(image, tmp, format_name, quality=quality)
        fmt = format_name.upper()
        if fmt in {"PNG", "BMP", "TIFF", "GIF"} and quality is None:
            # PNG/TIFF/BMP/GIF 必须像素无损；WebP lossless 也检查。
            verify_saved_image(tmp, image)
        os.replace(tmp, target)
        return True
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def _match_names(path: str, patterns: Optional[Iterable[str]]) -> bool:
    if not patterns:
        return True
    normalized = path.replace("\\", "/")
    return any(fnmatch.fnmatchcase(normalized, p) for p in patterns)


def _extract_file(
    reader: ArchiveReader,
    entry: ArchiveEntry,
    target: Path,
    overwrite: bool,
) -> bool:
    if target.exists() and not overwrite:
        return False
    raw = _original_bytes(reader, entry)
    if len(raw) != entry.size:
        raise PxcsFormatError(t("archive.file_length", path=entry.path))
    if entry.raw_crc32 and crc32(raw) != entry.raw_crc32:
        raise PxcsFormatError(t("archive.file_crc", path=entry.path))
    if entry.source_sha256 and sha256_bytes(raw).hex() != entry.source_sha256:
        raise PxcsFormatError(t("archive.file_sha", path=entry.path))
    atomic_write_bytes(target, raw)
    _safe_set_mtime(target, entry.mtime_ns)
    return True


def _extract_image(
    reader: ArchiveReader,
    resolver: _ImageResolver,
    entry: ArchiveEntry,
    target: Path,
    overwrite: bool,
    quality: Optional[int],
    lossless: bool = False,
) -> bool:
    if target.exists() and not overwrite:
        return False
    if lossless:
        # 强制输出像素无损格式：JPEG/WebP 解码后写 PNG/TIFF，
        # 不保留原始字节，但保证像素与归档内部重建一致。
        image = resolver.get(entry.id)
        if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
            raise PxcsFormatError(t("archive.image_pixel_hash", path=entry.path))
        fmt = "TIFF" if image.mode in {"CMYK", "I", "F"} else "PNG"
        if not _atomic_save_image(image, target, fmt, None, overwrite):
            return False
        _safe_set_mtime(target, entry.mtime_ns)
        return True
    fmt = _choose_format(entry)
    use_quality = quality is not None and fmt in {"JPEG", "WEBP"}

    # 原始 JPEG/WebP 在未要求重编码时直接落盘，保持字节和元数据。
    if entry.codec in {CODEC_RAW, CODEC_JPEGXL, CODEC_DUP} and not use_quality:
        try:
            payload = _raw_payload_for_image(reader, entry)
        except PxcsFormatError:
            payload = None
        if payload is not None:
            if len(payload) != entry.size:
                raise PxcsFormatError(t("archive.raw_image_length", path=entry.path))
            if entry.source_sha256 and sha256_bytes(payload).hex() != entry.source_sha256:
                raise PxcsFormatError(t("archive.raw_image_sha", path=entry.path))
            atomic_write_bytes(target, payload)
            _safe_set_mtime(target, entry.mtime_ns)
            return True

    image = resolver.get(entry.id)
    if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
        raise PxcsFormatError(t("archive.image_pixel_hash", path=entry.path))
    fmt = _choose_format(entry, image)
    use_quality = quality is not None and fmt in {"JPEG", "WEBP"}
    # 有损差分/JPEG 重编码的提示在 extract_archive 里汇总一次，
    # 避免 1000+ 张差分图刷屏。
    if not _atomic_save_image(
        image, target, fmt, quality if use_quality else None, overwrite
    ):
        return False
    _safe_set_mtime(target, entry.mtime_ns)
    return True


def _print_progress(done: int, total: int) -> None:
    """默认提取进度：TTY 单行刷新；重定向时每 5% 打一行。"""
    if total <= 0:
        return
    pct = done * 100.0 / total
    filled = int(pct // 5)
    bar = "#" * filled + "-" * (20 - filled)
    line = t("progress.extract", bar=bar, done=done, total=total, pct=pct)
    if sys.stdout.isatty():
        sys.stdout.write("\r" + line)
        sys.stdout.flush()
        return
    step = max(1, total // 20)
    if done == 1 or done == total or done % step == 0:
        print(line)


def _planned_target(entry: ArchiveEntry, output_dir: Path, lossless: bool) -> Path:
    """一个条目最终会写到哪个路径；提取前后的路径计算只能走这里。"""
    target = safe_join(output_dir, entry.path)
    if entry.kind == "image" and lossless:
        fmt = "TIFF" if entry.mode in {"CMYK", "I", "F"} else "PNG"
        target = target.with_suffix(".tif" if fmt == "TIFF" else ".png")
    return target


def plan_extraction(
    entries: list[ArchiveEntry],
    output_dir: Path,
    *,
    lossless: bool,
    on_conflict: str = "error",
) -> tuple[dict[int, Path], list[ArchiveEntry]]:
    """预先算出所有输出路径，返回 (entry_id -> target, 需要跳过的条目)。

    同一个归档里两条不同路径的条目，转成输出格式后可能落到同一个文件
    （例如 ``a.jpg`` 和 ``a.png`` 在 ``--lossless`` 下都写 ``a.png``）。
    旧实现各写各的，后一条被 ``target.exists()`` 静默跳过，用户只看到
    "skipped"，不知道少了一张。这里在动盘之前就发现冲突。

    ``on_conflict``：
    - ``error``：抛 ``PxcsFormatError``，消息里给出两个条目路径；
    - ``skip``：保留第一条，后续同名条目跳过；
    - ``rename``：加 `` (2)``、`` (3)`` 后缀。
    """
    if on_conflict not in {"error", "skip", "rename"}:
        raise PxcsFormatError(
            t("extract.on_conflict_invalid", value=str(on_conflict))
        )
    # safe_join resolves every target. Resolve the root too, otherwise Windows
    # 8.3 aliases and junctions look like an escape despite sharing a directory.
    output_dir = output_dir.resolve()
    output_key = os.path.normcase(str(output_dir))
    used: dict[str, ArchiveEntry] = {}
    targets: dict[int, Path] = {}
    skipped: list[ArchiveEntry] = []

    def key_of(path: Path) -> str:
        return os.path.normcase(os.path.abspath(str(path)))

    for entry in entries:
        target = _planned_target(entry, output_dir, lossless)
        key = key_of(target)
        if key == output_key or key.startswith(output_key + os.sep) is False:
            raise PxcsFormatError(t("paths.escape", value=repr(entry.path)))
        first = used.get(key)
        if first is not None:
            if on_conflict == "error":
                raise PxcsFormatError(
                    t(
                        "extract.target_conflict",
                        first=first.path,
                        second=entry.path,
                        target=str(target),
                    )
                )
            if on_conflict == "skip":
                skipped.append(entry)
                continue
            # rename：找第一个没被占用的 "name (N).ext"
            number = 2
            while True:
                candidate = target.with_name(
                    f"{target.stem} ({number}){target.suffix}"
                )
                candidate_key = key_of(candidate)
                if candidate_key not in used:
                    target = candidate
                    key = candidate_key
                    break
                number += 1
        used[key] = entry
        targets[entry.id] = target

    # 文件/目录前缀冲突：某条目的输出文件恰好是另一条的父目录。
    file_keys = set(used)
    for key, entry in used.items():
        parent = os.path.dirname(key)
        while parent and len(parent) > len(output_key):
            if parent in file_keys:
                raise PxcsFormatError(
                    t(
                        "extract.target_prefix",
                        first=used[parent].path,
                        second=entry.path,
                    )
                )
            parent = os.path.dirname(parent)
    return targets, skipped


def _extract_one(
    reader: ArchiveReader,
    resolver: "_ImageResolver",
    entry: ArchiveEntry,
    target: Path,
    overwrite: bool,
    quality: Optional[int],
    lossless: bool,
) -> bool:
    """提取单个条目，返回是否真的写了盘（False = 目标已存在被跳过）。"""
    if entry.kind == "image":
        return _extract_image(
            reader, resolver, entry, target, overwrite, quality, lossless=lossless
        )
    return _extract_file(reader, entry, target, overwrite)


def _extract_range(
    archive: Path,
    password: Optional[str],
    entry_ids: list[int],
    targets: dict[int, Path],
    overwrite: bool,
    quality: Optional[int],
    lossless: bool,
) -> tuple[int, int, int, list[str], int]:
    """提取一段条目，返回 (成功, 跳过, 失败, 错误, 字节数)。"""
    extracted = skipped = failed = 0
    total_bytes = 0
    errors: list[str] = []
    with ArchiveReader(archive, password=password) as reader:
        resolver = _ImageResolver(reader)
        for entry_id in entry_ids:
            entry = reader.get_entry(entry_id)
            try:
                if _extract_one(
                    reader,
                    resolver,
                    entry,
                    targets[entry_id],
                    overwrite,
                    quality,
                    lossless,
                ):
                    extracted += 1
                    total_bytes += entry.size
                else:
                    skipped += 1
            except (PxcError, OSError, ValueError) as exc:
                failed += 1
                errors.append(f"{entry.path}: {exc}")
    return extracted, skipped, failed, errors, total_bytes


def extract_archive(
    archive: Path,
    output_dir: Path,
    *,
    names: Optional[list[str]] = None,
    overwrite: bool = False,
    quality: Optional[int] = None,
    lossless: bool = False,
    verbose: bool = False,
    quiet: bool = False,
    password: Optional[str] = None,
    threads: int = 0,
    on_conflict: str = "error",
) -> ExtractStats:
    from .limits import resolve_threads

    workers = resolve_threads(threads)
    stats = ExtractStats()
    output_dir.mkdir(parents=True, exist_ok=True)
    with ArchiveReader(archive, password=password) as reader:
        selected = [e for e in reader.entries if _match_names(e.path, names)]
        encrypted = reader.is_encrypted
        if not selected:
            raise PxcsFormatError(t("extract.no_match"))
        # 输出路径在动盘之前全部算好：后缀转换/文件目录前缀冲突都在这里暴露。
        targets, conflict_skipped = plan_extraction(
            selected, output_dir, lossless=lossless, on_conflict=on_conflict
        )
        if conflict_skipped:
            skipped_ids = {e.id for e in conflict_skipped}
            stats.skipped += len(conflict_skipped)
            selected = [e for e in selected if e.id not in skipped_ids]
            if not quiet:
                for entry in conflict_skipped:
                    print(t("extract.skip_conflict", path=entry.path))
        if not selected:
            raise PxcsFormatError(t("extract.no_match"))
        if not quiet:
            lossy_count = sum(1 for e in selected if e.lossy)
            print(
                t("extract.info", count=len(selected), output=output_dir)
                + (
                    t("extract.quality_suffix", quality=quality)
                    if quality is not None
                    else ""
                )
            )
            if lossy_count:
                print(t("extract.lossy_warning", count=lossy_count))

        # verbose 要逐条打印，走并行会串行化输出，所以那种情况保持顺序。
        parallel = (
            workers > 1
            and len(selected) >= _EXTRACT_PARALLEL_MIN
            and not encrypted
            and not verbose
        )
        if parallel:
            chunk = (len(selected) + workers - 1) // workers
            slices = [
                [e.id for e in selected[start:start + chunk]]
                for start in range(0, len(selected), chunk)
            ]
            done = 0
            with cf.ThreadPoolExecutor(max_workers=len(slices)) as pool:
                futures = [
                    pool.submit(
                        _extract_range,
                        archive,
                        password,
                        ids,
                        targets,
                        overwrite,
                        quality,
                        lossless,
                    )
                    for ids in slices
                ]
                for future in cf.as_completed(futures):
                    extracted, skipped, failed, errors, total_bytes = future.result()
                    stats.extracted += extracted
                    stats.skipped += skipped
                    stats.failed += failed
                    stats.bytes += total_bytes
                    stats.errors.extend(errors)
                    done += extracted + skipped + failed
                    if not quiet:
                        _print_progress(done, len(selected))
            for message in stats.errors:
                print(f"[FAIL] {message}")
            if not quiet and sys.stdout.isatty():
                sys.stdout.write("\n")
                sys.stdout.flush()
        else:
            resolver = _ImageResolver(reader)
            for index, entry in enumerate(selected, 1):
                try:
                    if _extract_one(
                        reader,
                        resolver,
                        entry,
                        targets[entry.id],
                        overwrite,
                        quality,
                        lossless,
                    ):
                        stats.extracted += 1
                        stats.bytes += entry.size
                        if verbose and not quiet:
                            print(f"[OK  ] {entry.path}")
                    else:
                        stats.skipped += 1
                        if verbose and not quiet:
                            print(t("extract.skip_existing", path=entry.path))
                except (PxcError, OSError, ValueError) as exc:
                    stats.failed += 1
                    stats.errors.append(f"{entry.path}: {exc}")
                    print(f"[FAIL] {entry.path}: {exc}")
                if not quiet and not verbose:
                    _print_progress(index, len(selected))
            if not quiet and not verbose and sys.stdout.isatty():
                sys.stdout.write("\n")
                sys.stdout.flush()

    if not quiet:
        print(
            t(
                "extract.done",
                extracted=stats.extracted,
                skipped=stats.skipped,
                failed=stats.failed,
                size=human_size(stats.bytes),
            )
        )
    from .limits import peak_rss_bytes

    stats.peak_rss_bytes = peak_rss_bytes()
    return stats

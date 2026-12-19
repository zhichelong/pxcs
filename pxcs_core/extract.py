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
from pxc_core.utils import atomic_write_bytes, human_size
from .container import ArchiveEntry, ArchiveReader, PxcsFormatError
from .paths import safe_join

from .models import ExtractStats
from .restore import _ImageResolver, _byte_source, _original_bytes


_EXTRACT_PARALLEL_MIN = 32
RESTORE_MODES = ("auto", "original", "pixels", "reencode", "legacy")


def default_output_dir(archive: Path) -> Path:
    """提取默认目录：``a.pxcs`` 与 ``a.pxcs.001`` 都得到 ``a``。"""
    from .volumes import parse_volume_name

    parsed = parse_volume_name(archive.name)
    base = archive.parent / parsed[0] if parsed else archive
    return base.with_suffix("")


def _format_supports(image: ImageData, fmt: str) -> bool:
    return _mode_supports(image.mode, fmt)


def _mode_supports(mode: str, fmt: str) -> bool:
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
        if fmt in {"PNG", "BMP", "TIFF", "GIF", "WEBP"} and quality is None:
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
    reader: ArchiveReader, entry: ArchiveEntry, target: Path, overwrite: bool,
) -> bool:
    if target.exists() and not overwrite:
        return False
    atomic_write_bytes(target, _original_bytes(reader, entry))
    _safe_set_mtime(target, entry.mtime_ns)
    return True


def _restore_mode(restore: Optional[str], quality: Optional[int], lossless: bool) -> str:
    if lossless and (restore is not None or quality is not None):
        raise PxcsFormatError(t("extract.restore_conflict"))
    # A legacy --quality invocation is an explicit request to re-encode.
    mode = restore or ("pixels" if lossless else "reencode" if quality is not None else "auto")
    if mode not in RESTORE_MODES or (quality is not None and mode != "reencode"):
        raise PxcsFormatError(t("extract.restore_conflict"))
    if quality is not None and not 1 <= quality <= 100:
        raise PxcsFormatError(t("cli.quality_range"))
    return mode


def _pixel_format(entry: ArchiveEntry) -> str:
    return "TIFF" if entry.mode in {"CMYK", "I", "F", "I;16B", "I;16L"} else "PNG"


def _output_format(reader: ArchiveReader, entry: ArchiveEntry, mode: str) -> Optional[str]:
    """Return the planned output codec. None means exact original bytes."""
    if entry.kind != "image":
        return None
    if mode == "pixels":
        return _pixel_format(entry)
    original_format = _choose_format(entry)
    supports_mode = not entry.mode or _mode_supports(entry.mode, original_format)
    if mode == "reencode" and supports_mode and original_format in {"JPEG", "WEBP"}:
        return original_format
    if _byte_source(reader, entry) is not None:
        return None
    if mode == "original":
        raise PxcsFormatError(t("archive.no_original_bytes", path=entry.path, codec=entry.codec))
    if supports_mode and (mode == "legacy" or original_format in {"BMP", "GIF", "PNG", "TIFF"}):
        return original_format
    return _pixel_format(entry)


def _extract_image(
    reader: ArchiveReader,
    resolver: _ImageResolver,
    entry: ArchiveEntry,
    target: Path,
    overwrite: bool,
    quality: Optional[int],
    lossless: bool = False,
    *,
    format_name: Optional[str] = None,
    planned: bool = False,
) -> bool:
    if target.exists() and not overwrite:
        return False
    if not planned:
        format_name = _output_format(reader, entry, _restore_mode(None, quality, lossless))
    if format_name is None:
        return _extract_file(reader, entry, target, overwrite)
    image = resolver.get(entry.id)
    if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
        raise PxcsFormatError(t("archive.image_pixel_hash", path=entry.path))
    if not _format_supports(image, format_name):
        raise PxcsFormatError(t("extract.output_mode", path=entry.path, format=format_name))
    output_quality = quality if format_name in {"JPEG", "WEBP"} else None
    if not _atomic_save_image(image, target, format_name, output_quality, overwrite):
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


_OUTPUT_SUFFIXES = {
    "JPEG": (".jpg", ".jpeg"), "WEBP": (".webp",), "PNG": (".png",),
    "TIFF": (".tif", ".tiff"), "BMP": (".bmp",), "GIF": (".gif",),
}


def _planned_target(
    entry: ArchiveEntry, output_dir: Path, lossless: bool,
    *, format_name: Optional[str] = None,
) -> Path:
    """Choose the extension before resolving the final filesystem path."""
    from .paths import normalize_rel_path

    rel = Path(normalize_rel_path(entry.path))
    if lossless and entry.kind == "image":
        format_name = _pixel_format(entry)
    if format_name is not None:
        suffixes = _OUTPUT_SUFFIXES[format_name]
        if rel.suffix.lower() not in suffixes:
            rel = rel.with_suffix(suffixes[0])
    return safe_join(output_dir, rel.as_posix())


def plan_extraction(
    entries: list[ArchiveEntry],
    output_dir: Path,
    *,
    lossless: bool,
    on_conflict: str = "error",
    formats: Optional[dict[int, Optional[str]]] = None,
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

    planned_targets = {
        entry.id: _planned_target(
            entry, output_dir, lossless, format_name=formats[entry.id] if formats else None
        )
        for entry in entries
    }
    reserved = {key_of(path) for path in planned_targets.values()}
    for entry in entries:
        target = planned_targets[entry.id]
        key = key_of(target)
        if key == output_key or not key.startswith(output_key.rstrip(os.sep) + os.sep):
            raise PxcsFormatError(t("paths.escape", value=repr(entry.path)))
        first = used.get(key)
        if first is not None:
            if on_conflict == "error":
                raise PxcsFormatError(
                    t("extract.target_conflict", first=first.path, second=entry.path, target=str(target))
                )
            if on_conflict == "skip":
                skipped.append(entry)
                continue
            number = 2
            while True:
                candidate = target.with_name(f"{target.stem} ({number}){target.suffix}").resolve()
                candidate_key = key_of(candidate)
                if (
                    output_dir in candidate.parents and not candidate.exists()
                    and candidate_key not in used and candidate_key not in reserved
                ):
                    target, key = candidate, candidate_key
                    break
                number += 1
        used[key] = entry
        targets[entry.id] = target

    # Check planned file/directory prefix conflicts before writing.
    for key, entry in used.items():
        parent = os.path.dirname(key)
        while parent and parent != output_key and len(parent) > len(output_key):
            if parent in used:
                raise PxcsFormatError(
                    t("extract.target_prefix", first=used[parent].path, second=entry.path)
                )
            parent = os.path.dirname(parent)
    return targets, skipped


def _extract_one(
    reader: ArchiveReader,
    resolver: _ImageResolver,
    entry: ArchiveEntry,
    target: Path,
    overwrite: bool,
    quality: Optional[int],
    lossless: bool,
    *,
    format_name: Optional[str] = None,
    planned: bool = False,
) -> bool:
    if entry.kind == "image":
        return _extract_image(
            reader, resolver, entry, target, overwrite, quality, lossless,
            format_name=format_name, planned=planned,
        )
    return _extract_file(reader, entry, target, overwrite)


def _extract_range(
    reader: ArchiveReader,
    entries: list[ArchiveEntry],
    targets: dict[int, Path],
    formats: dict[int, Optional[str]],
    overwrite: bool,
    quality: Optional[int],
    verbose: bool = False,
    progress: bool = False,
) -> ExtractStats:
    stats = ExtractStats()
    resolver = _ImageResolver(reader)
    for index, entry in enumerate(entries, 1):
        fmt = formats[entry.id]
        try:
            if _extract_one(
                reader, resolver, entry, targets[entry.id], overwrite, quality,
                False, format_name=fmt, planned=True,
            ):
                stats.extracted += 1
                stats.bytes += entry.size
                stats.archive_lossy += int(entry.lossy)
                if fmt is None:
                    stats.originals += 1
                elif fmt == "JPEG" or (fmt == "WEBP" and quality is not None):
                    stats.reencoded += 1
                else:
                    stats.pixels += 1
                if verbose:
                    print(f"[OK  ] {entry.path}")
            else:
                stats.skipped += 1
                if verbose:
                    print(t("extract.skip_existing", path=entry.path))
        except (PxcError, OSError, ValueError, MemoryError) as exc:
            stats.failed += 1
            stats.errors.append(f"{entry.path}: {exc}")
        if progress:
            _print_progress(index, len(entries))
    return stats


def extract_archive(
    archive: Path,
    output_dir: Path,
    *,
    names: Optional[list[str]] = None,
    overwrite: bool = False,
    quality: Optional[int] = None,
    lossless: bool = False,
    restore: Optional[str] = None,
    verbose: bool = False,
    quiet: bool = False,
    password: Optional[str] = None,
    threads: int = 0,
    on_conflict: str = "error",
) -> ExtractStats:
    from .limits import peak_rss_bytes, resolve_threads

    mode = _restore_mode(restore, quality, lossless)
    if mode == "reencode" and quality is None:
        quality = 95
    workers = resolve_threads(threads)
    with ArchiveReader(archive, password=password) as reader:
        selected = [entry for entry in reader.entries if _match_names(entry.path, names)]
        if not selected:
            raise PxcsFormatError(t("extract.no_match"))
        formats = {entry.id: _output_format(reader, entry, mode) for entry in selected}
        targets, conflict_skipped = plan_extraction(
            selected, output_dir, lossless=False, on_conflict=on_conflict, formats=formats
        )
        selected = [entry for entry in selected if entry.id in targets]
        if not selected:
            raise PxcsFormatError(t("extract.no_match"))
        if not quiet:
            print(t("extract.info", count=len(selected), output=output_dir))
            for entry in conflict_skipped:
                print(t("extract.skip_conflict", path=entry.path))
        parallel = workers > 1 and len(selected) >= _EXTRACT_PARALLEL_MIN and not verbose and not reader.is_encrypted
        if parallel:
            chunk = (len(selected) + workers - 1) // workers
            slices = [selected[start:start + chunk] for start in range(0, len(selected), chunk)]
            stats = ExtractStats()
            with cf.ThreadPoolExecutor(max_workers=len(slices)) as pool:
                futures = [
                    pool.submit(_extract_range, reader, entries, targets, formats, overwrite, quality)
                    for entries in slices
                ]
                done = 0
                for future in cf.as_completed(futures):
                    result = future.result()
                    stats.errors.extend(result.errors)
                    for field in ("extracted", "skipped", "failed", "bytes", "archive_lossy",
                                  "originals", "pixels", "reencoded"):
                        setattr(stats, field, getattr(stats, field) + getattr(result, field))
                    done += result.extracted + result.skipped + result.failed
                    if not quiet:
                        _print_progress(done, len(selected))
        else:
            stats = _extract_range(
                reader, selected, targets, formats, overwrite, quality,
                verbose=verbose and not quiet, progress=not quiet and not verbose,
            )
        stats.skipped += len(conflict_skipped)

    if not quiet and sys.stdout.isatty() and not verbose:
        sys.stdout.write("\n")
        sys.stdout.flush()
    for message in stats.errors:
        print(f"[FAIL] {message}")
    if not quiet:
        print(t(
            "extract.done", extracted=stats.extracted, skipped=stats.skipped,
            failed=stats.failed, size=human_size(stats.bytes),
        ))
        print(t(
            "extract.coverage", originals=stats.originals, pixels=stats.pixels,
            archive_lossy=stats.archive_lossy, reencoded=stats.reencoded,
        ))
    stats.peak_rss_bytes = peak_rss_bytes()
    return stats

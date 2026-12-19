"""Entry construction and creation reporting."""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Optional
from pxc_core.i18n import t
from pxc_core.image_io import ImageData
from pxc_core.utils import crc32, human_size, ratio_text
from ..container import ArchiveEntry, ArchiveReader
from ..format import CODEC_STORE, CODEC_ZLIB

from ..models import CreateOptions, CreateStats


def _crypto_params(opts: "CreateOptions"):
    """把 CreateOptions 里的口令/KDF 设置转成 CryptoParams。"""
    if not opts.password:
        return None
    from ..crypto import CryptoParams

    return CryptoParams.from_config(
        kdf=opts.kdf,
        argon2_memory_kib=opts.kdf_memory_kib,
        argon2_iterations=opts.kdf_iterations,
        argon2_lanes=opts.kdf_lanes,
        encrypt_filenames=opts.encrypt_filenames,
    )


def summary_text(stats: "CreateStats", path: Path, extra: str = "") -> str:
    """创建完成后的单行摘要，自然模式与分组模式共用。"""
    return t(
        "create.summary",
        path=path,
        original=human_size(stats.original_bytes),
        archive=human_size(stats.archive_bytes),
        ratio=ratio_text(stats.archive_bytes, stats.original_bytes),
        groups=stats.groups,
        keys=stats.keys,
        images=stats.images,
        keyframes=stats.keyframes,
        deltas=stats.deltas,
        lossy=stats.lossy_deltas,
        raw=stats.raw_images,
        files=stats.files,
        image_dups=stats.image_dups,
        file_dups=stats.file_dups,
        dups=stats.dups,
        elapsed=f"{stats.elapsed:.2f}",
        extra=extra,
    )


def _make_entry(
    entry_id: int,
    path: str,
    kind: str,
    codec: str,
    *,
    size: int,
    mtime_ns: int,
    width: int = 0,
    height: int = 0,
    mode: str = "",
    source_sha256: str = "",
    payload_info: Optional[tuple[int, int, int, str]] = None,
    raw_crc32: int = 0,
    image: Optional[ImageData] = None,
    ref: Optional[int] = None,
    depth: int = 0,
    format_name: str = "",
    ext: str = "",
    constant_alpha: Optional[int] = None,
    pixel_sha256: str = "",
    quant: int = 0,
    centered: bool = False,
    lossy: bool = False,
    reason: str = "",
    meta: Optional[dict] = None,
) -> ArchiveEntry:
    if payload_info:
        offset, length, plain_length, data_crc, data_sha = payload_info
    else:
        offset, length, plain_length, data_crc, data_sha = 0, 0, None, 0, ""
    return ArchiveEntry(
        id=entry_id,
        path=path,
        kind=kind,
        codec=codec,
        offset=offset,
        length=length,
        plain_length=plain_length,
        size=size,
        ref=ref,
        depth=depth,
        width=image.width if image is not None else width,
        height=image.height if image is not None else height,
        mode=image.mode if image is not None else mode,
        format=format_name or (image.source_format if image is not None else ""),
        ext=ext,
        constant_alpha=constant_alpha,
        quant=quant,
        centered=centered,
        lossy=lossy,
        pixel_sha256=pixel_sha256 or (
            image.pixel_hash.hex() if image is not None else ""
        ),
        source_sha256=source_sha256,
        data_crc32=data_crc,
        raw_crc32=raw_crc32,
        data_sha256=data_sha,
        mtime_ns=mtime_ns,
        reason=reason,
        meta=meta,
    )


def _compress_file(raw: bytes, level: int) -> tuple[str, bytes, int]:
    raw_crc = crc32(raw)
    if not raw:
        return CODEC_STORE, b"", raw_crc
    comp = zlib.compress(raw, level)
    if len(comp) + 16 < len(raw):
        return CODEC_ZLIB, comp, raw_crc
    return CODEC_STORE, raw, raw_crc


from ..container import PxcsSelfCheckError


def _self_check_archive(
    path: Path, expected_entries: int, password: Optional[str]
) -> None:
    """重开刚写完的归档，确认头和索引都能读、条目数对得上。

    成本约为一次 `list`（几毫秒），但能在磁盘满/被杀软改写/网络盘掉线的
    情况下当场报错，而不是等下次 verify 才发现。
    """
    try:
        # 自己刚写的归档：允许用创建时指定的高开销 KDF 参数自检。
        # 通过显式参数放行，不修改进程级全局状态，避免多线程库调用时竞态。
        with ArchiveReader(
            path, password=password, allow_expensive_kdf=True
        ) as reader:
            found = len(reader.entries)
            index_length = int(reader.header.index_length)
    except Exception as exc:  # 任何异常都说明产物不可信
        raise PxcsSelfCheckError(
            t("create.self_check_failed", reason=f"{type(exc).__name__}: {exc}")
        ) from exc
    if index_length <= 0:
        raise PxcsSelfCheckError(
            t("create.self_check_failed", reason="index is empty")
        )
    if found != expected_entries:
        raise PxcsSelfCheckError(
            t(
                "create.self_check_failed",
                reason=f"entries {found} != expected {expected_entries}",
            )
        )


def _print_summary(stats: CreateStats, path: Path, opts: CreateOptions) -> None:
    print("-" * 72)
    extra = ""
    if stats.volumes > 1:
        extra += t("create.volumes_suffix", count=stats.volumes)
    if stats.deltas:
        extra += t(
            "create.depth_suffix",
            max=stats.max_depth,
            mean=f"{stats.mean_depth:.1f}",
        )
    if opts.password:
        extra += t(
            "create.encrypted_suffix"
            if opts.encrypt_filenames
            else "create.encrypted_plain_suffix"
        )
    print(summary_text(stats, path, extra))
    if stats.quality_reported:
        mean_psnr = stats.psnr_sum / max(1, stats.quality_reported)
        print(
            t(
                "create.lossy_quality",
                count=stats.lossy_deltas,
                max_error=stats.max_pixel_error,
                psnr=f"{mean_psnr:.2f}",
            )
        )
    if stats.peak_rss_bytes:
        print(t("create.peak_rss", rss=human_size(stats.peak_rss_bytes)))
    if stats.skipped:
        print(t("create.skipped_warning", count=stats.skipped))
        shown = stats.errors[:20]
        for detail in shown:
            print(t("create.skipped_detail", detail=detail))
        remaining = len(stats.errors) - len(shown)
        if remaining > 0:
            print(t("create.skipped_more", count=remaining))

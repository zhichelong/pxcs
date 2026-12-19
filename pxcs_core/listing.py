"""Human-readable and JSON archive inspection."""
from __future__ import annotations

from pathlib import Path
from typing import Optional
from pxc_core.i18n import t
from pxc_core.utils import human_size, ratio_text
from .container import ArchiveEntry, ArchiveReader
from .format import (
    CODEC_DUP,
    CODEC_PXC,
    CODEC_PXC_RESIDUAL,
    CODEC_WEBP_LOSSLESS,
    CODEC_JXL_LOSSLESS,
    CODEC_RAW,
    CODEC_JPEGXL,
    CODEC_ZLIB_RESIDUAL,
)


def _fmt_image(entry: ArchiveEntry) -> str:
    return f"{entry.width}x{entry.height} {entry.mode}"


def archive_banner(reader: ArchiveReader) -> str:
    """list/info 共用的一行摘要：版本、条目数、体积、分卷与加密状态。"""
    total_source = sum(e.size for e in reader.entries)
    text = t(
        "list.header",
        version=f"{reader.header.version_major}.{reader.header.version_minor}",
        entries=len(reader.entries),
        original=human_size(total_source),
        archive=human_size(reader.logical_size),
        ratio=ratio_text(reader.logical_size, total_source),
    )
    if reader.volume_count > 1:
        text += t("list.volumes", count=reader.volume_count)
    if reader.is_encrypted:
        text += t(
            "list.encrypted_names" if reader.names_encrypted else "list.encrypted_plain"
        )
    return text


def list_entries(
    archive: Path,
    *,
    as_json: bool = False,
    long: bool = False,
    password: Optional[str] = None,
) -> str:
    import json

    with ArchiveReader(archive, password=password) as reader:
        total_source = sum(e.size for e in reader.entries)
        if as_json:
            data = {
                "format": "PXCS",
                "version": 1,
                "archive": str(archive),
                "archive_size": reader.logical_size,
                "physical_size": reader.physical_size,
                "volumes": reader.volume_count,
                "encrypted": reader.is_encrypted,
                "names_encrypted": reader.names_encrypted,
                "original_size": total_source,
                "entries": [e.to_dict() for e in reader.entries],
            }
            return json.dumps(data, ensure_ascii=False, indent=2)

        lines: list[str] = [archive_banner(reader)]
        for e in reader.entries:
            ref = f" <-#{e.ref}" if e.ref is not None else ""
            if e.codec == CODEC_DUP:
                detail = "DUP"
            elif e.stored_length:
                detail = (
                    f"{human_size(e.stored_length)} "
                    f"({ratio_text(e.stored_length, e.size)})"
                )
            else:
                detail = "0 B"
            kind = "IMG" if e.kind == "image" else "FILE"
            if e.kind == "image":
                detail = f"{_fmt_image(e)} {detail}"
                if e.lossy:
                    detail += f" [lossy q={e.quant}]"
            if long:
                lines.append(
                    f"{e.id:5d} {kind:4s} {e.codec:13s} {detail:32s} "
                    f"{e.path}{ref}"
                )
            else:
                lines.append(f"{e.id:5d} {kind:4s} {e.codec:13s} {e.path}{ref}")
        return "\n".join(lines)


def archive_info(archive: Path, *, password: Optional[str] = None) -> str:
    from .crypto import crypto_summary

    with ArchiveReader(archive, password=password) as reader:
        size = reader.logical_size
        original = sum(e.size for e in reader.entries)
        images = sum(1 for e in reader.entries if e.kind == "image")
        files = len(reader.entries) - images
        keyframes = sum(
            1 for e in reader.entries
            if e.codec in {CODEC_PXC, CODEC_WEBP_LOSSLESS, CODEC_JXL_LOSSLESS}
        )
        deltas = sum(
            1 for e in reader.entries
            if e.codec in {CODEC_PXC_RESIDUAL, CODEC_ZLIB_RESIDUAL}
        )
        raws = sum(
            1 for e in reader.entries
            if e.codec in {CODEC_RAW, CODEC_JPEGXL} and e.kind == "image"
        )
        image_dups = sum(1 for e in reader.entries if e.codec == CODEC_DUP and e.kind == "image")
        file_dups = sum(1 for e in reader.entries if e.codec == CODEC_DUP and e.kind == "file")
        max_depth = max((e.depth for e in reader.entries), default=0)
        lossy = sum(1 for e in reader.entries if e.lossy)
        lines = [
            t(
                "info.version",
                major=reader.header.version_major,
                minor=reader.header.version_minor,
            ),
            t("info.archive_id", value=reader.header.archive_id.hex()),
            t(
                "info.entries",
                total=len(reader.entries),
                images=images,
                files=files,
            ),
            t(
                "info.codecs",
                keyframes=keyframes,
                deltas=deltas,
                lossy=lossy,
                raw=raws,
                image_dups=image_dups,
                file_dups=file_dups,
            ),
            t("info.max_depth", depth=max_depth),
            t("info.original", size=human_size(original)),
            t(
                "info.archive",
                size=human_size(size),
                ratio=ratio_text(size, original),
            ),
            t("info.index", size=human_size(reader.header.index_length)),
        ]
        if reader.volume_count > 1:
            lines.append(
                t(
                    "info.volumes",
                    count=reader.volume_count,
                    first=reader.volume_paths[0].name,
                    last=reader.volume_paths[-1].name,
                    physical=human_size(reader.physical_size),
                )
            )
        if reader.crypto_header is not None:
            lines.append(crypto_summary(reader.crypto_header))
        return "\n".join(lines)

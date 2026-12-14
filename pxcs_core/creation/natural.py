"""Legacy natural-order search and encoding."""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
from pxc_core.errors import PxcError
from pxc_core.i18n import t
from pxc_core.image_io import ImageData, is_supported_image_path, load_image
from pxc_core.utils import crc32, human_size, sha256_bytes
from ..codec import (
    encode_keyframe,
    encode_residual,
    encode_residual_with_preview,
    encode_webp_lossless,
    is_delta_capable,
    make_thumbnail,
    sample_score,
    set_zlib_level,
    thumbnail_score,
)
from ..container import ArchiveEntry, ArchiveWriter, compute_flags
from ..format import CODEC_DUP, CODEC_PXC, CODEC_PXC_RESIDUAL, CODEC_WEBP_LOSSLESS, CODEC_RAW
from ..progress import ProgressDisplay
from ..paths import SourceFile, collect_source_files

from ..models import CreateOptions, CreateStats
from ..scan import (
    _order_work_items,
    _is_archive_artifact,
    _is_pxcs_artifact,
    _source_ext,
    _source_format,
    _variant_key,
    _RAW_IMAGE_FORMATS,
    _LOSSLESS_FORMATS,
)

from .entry import _crypto_params, summary_text, _make_entry, _compress_file


_DELTA_SCORE_CUTOFF = 0.85


def create_natural_archive(output: Path, inputs: Iterable[str], opts: CreateOptions) -> CreateStats:
    from ..limits import resolve_threads
    threads = resolve_threads(opts.threads)
    set_zlib_level(opts.zlib_level)
    started = time.perf_counter()
    input_paths = list(inputs)
    sources = collect_source_files(
        input_paths, recursive=opts.recursive, exclude=output
    )
    sources = [
        item for item in sources
        if not _is_archive_artifact(item.path.name, output.name)
        and not _is_pxcs_artifact(item.path.name)
    ]
    work_items = _order_work_items(
        sources,
        group_mode=opts.group_mode,
        group_regex=opts.group_regex,
        group_regex_fallback=opts.group_regex_fallback,
    )
    image_group_keys = {
        item.group_key for item in work_items if item.probe is not None
    }
    stats = CreateStats(files_total=len(sources), groups=len(image_group_keys))
    strict_group = opts.group_mode in {"resolution", "regex"}
    total_source = sum(s.path.stat().st_size for s in sources)
    stats.original_bytes = total_source
    title = str(input_paths[0]) if input_paths else str(output)
    progress = ProgressDisplay(
        title,
        len(sources),
        total_source,
        enabled=bool(opts.progress and not opts.quiet),
        details=bool(opts.details and not opts.quiet),
        detail_lines=opts.detail_lines,
        refresh_seconds=opts.progress_refresh_seconds,
    )
    progress.start()

    writer = ArchiveWriter(
        output,
        overwrite=opts.overwrite,
        zlib_level=opts.zlib_level,
        password=opts.password,
        encrypt_filenames=opts.encrypt_filenames,
        crypto_params=_crypto_params(opts),
        volume_size=opts.volume_size,
    )
    entries: list[ArchiveEntry] = []
    raw_hash_index: dict[str, int] = {}
    last_pixel: Optional[ArchiveEntry] = None
    last_image: Optional[ImageData] = None
    anchor_id: Optional[int] = None
    anchor_image: Optional[ImageData] = None
    # 只保存小缩略图，不保存全部原图；用于跨图候选搜索。
    history: list[tuple[ArchiveEntry, np.ndarray, SourceFile]] = []
    current_group_key: Optional[tuple] = None

    def remember(entry: ArchiveEntry, image: ImageData, source: SourceFile) -> None:
        if opts.search_window <= 0 or not is_delta_capable(image):
            return
        history.append((entry, make_thumbnail(image), source))
        keep = max(1, opts.search_window)
        if len(history) > keep:
            del history[:-keep]

    if not opts.quiet and not opts.progress:
        print(
            t(
                "archive.create_info",
                count=len(sources),
                size=human_size(total_source),
                group_mode=opts.group_mode,
                groups=len(image_group_keys),
                tile=opts.tile_size,
                keyframe=opts.keyframe_interval,
                reference=opts.reference,
                workers=threads,
            )
        )
    if opts.show_groups and not opts.quiet:
        counts: dict[tuple, int] = defaultdict(int)
        for item in work_items:
            if item.probe is not None:
                counts[item.group_key] += 1
        for key, count in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
            print(f"[GROUP] {key} x{count}")

    processed_so_far = 0
    prev_size = 0
    prev_rel = ""
    group_index = 0
    try:
        for index, item in enumerate(work_items, 1):
            source = item.source
            src_size = source.path.stat().st_size
            if index > 1:
                processed_so_far += prev_size
            group_text = ""
            if item.probe is not None:
                group_text = t(
                    "archive.group_progress",
                    index=max(1, group_index),
                    total=len(image_group_keys),
                )
            progress.update(
                index - 1,
                source.rel + group_text,
                processed_so_far,
                writer.position(),
            )
            prev_size = src_size
            prev_rel = source.rel
            if item.group_key != current_group_key:
                # 换尺寸/模式/有损-无损分组时，清空参考状态，避免旧组锚点污染。
                last_pixel = None
                last_image = None
                anchor_id = None
                anchor_image = None
                history.clear()
                current_group_key = item.group_key
                if item.probe is not None:
                    group_index += 1
            rel = source.rel
            src_path = source.path
            st = src_path.stat()
            mtime_ns = st.st_mtime_ns
            src_size = st.st_size
            image: Optional[ImageData] = None
            image_error: Optional[str] = None

            if is_supported_image_path(src_path):
                try:
                    image = load_image(src_path, compute_file_hash=True)
                except PxcError as exc:
                    image_error = str(exc)

            source_sha = ""
            raw_bytes: Optional[bytes] = None
            fallback_reason = ""
            if image is not None:
                source_sha = (
                    image.source_file_hash.hex() if image.source_file_hash else ""
                )
            else:
                raw_bytes = src_path.read_bytes()
                source_sha = sha256_bytes(raw_bytes).hex()

            if image_error and not opts.quiet:
                print(
                    t("archive.decode_failed", path=rel, reason=image_error)
                )

            # ---- 完全相同文件：只对可还原原始字节的条目去重 ----
            if (
                source_sha
                and source_sha in raw_hash_index
                and not (strict_group and item.probe is not None and anchor_id is None)
            ):
                ref_id = raw_hash_index[source_sha]
                ref_entry = entries[ref_id]
                if ref_entry.kind == ("image" if image is not None else "file"):
                    entry = _make_entry(
                        len(entries),
                        rel,
                        ref_entry.kind,
                        CODEC_DUP,
                        size=src_size,
                        mtime_ns=mtime_ns,
                        source_sha256=source_sha,
                        image=image,
                        ref=ref_id,
                        depth=1,
                        format_name=(
                            image.source_format if image is not None else ""
                        ),
                        ext=_source_ext(src_path),
                        constant_alpha=(
                            image.constant_alpha if image is not None else None
                        ),
                        reason="duplicate",
                    )
                    entries.append(entry)
                    stats.dups += 1
                    if ref_entry.kind == "image":
                        stats.images += 1
                    else:
                        stats.files += 1
                    progress.detail(f"[DUP ] {rel} -> #{ref_id}")
                    continue

            if image is not None:
                src_format = (image.source_format or _source_format(src_path)).upper()
                is_raw = (
                    opts.algorithm == "passthrough"
                    or (
                        opts.algorithm == "auto"
                        and src_format in _RAW_IMAGE_FORMATS
                    )
                )
                prefer_raw = is_raw
                delta_allowed = is_delta_capable(image) and (
                    not prefer_raw
                    or (
                        opts.algorithm == "auto"
                        and opts.reference != "none"
                    )
                )

                # ---- 选择参考图 ----
                ref_entry: Optional[ArchiveEntry] = None
                ref_image: Optional[ImageData] = None
                if delta_allowed and strict_group and opts.reference != "none":
                    # 分辨率/正则模式：每组只有一个 key，所有后续图片都贴这个 key。
                    # 不做“同尺寸但不同作品”的提前淘汰，交给残差体积决定是否回退。
                    if anchor_id is not None and anchor_image is not None:
                        ref_entry = entries[anchor_id]
                        ref_image = anchor_image
                elif delta_allowed:
                    current_thumb = make_thumbnail(image)
                    seen_candidates: set[int] = set()
                    candidates: list[
                        tuple[float, ArchiveEntry, Optional[ImageData], Optional[SourceFile]]
                    ] = []

                    def add_candidate(
                        candidate: ArchiveEntry,
                        candidate_image: Optional[ImageData],
                        candidate_source: Optional[SourceFile],
                        candidate_thumb: Optional[np.ndarray],
                    ) -> None:
                        if candidate.id in seen_candidates:
                            return
                        if candidate.mode != image.mode:
                            return
                        if candidate.width != image.width or candidate.height != image.height:
                            return
                        if candidate_thumb is None:
                            if candidate_image is None:
                                return
                            candidate_thumb = make_thumbnail(candidate_image)
                        changed, mean_abs = thumbnail_score(
                            current_thumb, candidate_thumb
                        )
                        seen_candidates.add(candidate.id)
                        candidates.append(
                            (
                                changed + mean_abs / 255.0,
                                candidate,
                                candidate_image,
                                candidate_source,
                            )
                        )

                    if (
                        opts.reference in {"auto", "chain"}
                        and last_pixel is not None
                        and last_image is not None
                        and (
                            opts.keyframe_interval == 0
                            or last_pixel.depth < opts.keyframe_interval
                        )
                    ):
                        add_candidate(last_pixel, last_image, None, None)
                    if (
                        opts.reference in {"auto", "anchor"}
                        and anchor_id is not None
                        and anchor_image is not None
                    ):
                        add_candidate(entries[anchor_id], anchor_image, None, None)
                    if opts.reference == "auto" and opts.search_window > 0:
                        for h_entry, h_thumb, h_source in history[-opts.search_window:]:
                            if (
                                opts.keyframe_interval == 0
                                or h_entry.depth < opts.keyframe_interval
                            ):
                                add_candidate(h_entry, None, h_source, h_thumb)

                    candidates.sort(key=lambda item: item[0])
                    if candidates and candidates[0][0] >= _DELTA_SCORE_CUTOFF:
                        current_variant = _variant_key(rel)
                        # 旧逻辑的严重 bug：文件名不匹配 pN 时把候选清空，
                        # 导致所有同尺寸差分图都变成 raw。只在确实有
                        # variant 且找到同 variant 候选时才过滤。
                        if current_variant:
                            filtered = [
                                item for item in candidates
                                if _variant_key(item[1].path) == current_variant
                            ]
                            if filtered:
                                candidates = filtered

                    for _score, candidate, candidate_image, candidate_source in candidates:
                        if candidate_image is None:
                            if candidate_source is None:
                                continue
                            try:
                                loaded = load_image(
                                    candidate_source.path, compute_file_hash=True
                                )
                            except PxcError:
                                continue
                            if (
                                loaded.mode != image.mode
                                or loaded.width != image.width
                                or loaded.height != image.height
                            ):
                                continue
                            if (
                                candidate.source_sha256
                                and loaded.source_file_hash
                                and loaded.source_file_hash.hex()
                                != candidate.source_sha256
                            ):
                                continue
                            candidate_image = loaded
                        ref_entry = candidate
                        ref_image = candidate_image
                        break

                    if ref_entry is not None and ref_image is not None:
                        changed, mean_abs = sample_score(ref_image, image)
                        threshold = 20.0 if prefer_raw else 64.0
                        if changed >= 0.985 and mean_abs >= threshold:
                            ref_entry = None
                            ref_image = None
                            fallback_reason = "dissimilar"

                if ref_entry is not None and ref_image is not None:
                        changed, mean_abs = sample_score(ref_image, image)
                        # 有损源先用更严格的阈值排除“同尺寸但不同作品”，
                        # 避免为明显不同的 JPEG 白算一次残差。
                        threshold = 20.0 if prefer_raw else 64.0
                        if changed >= 0.985 and mean_abs >= threshold:
                            ref_entry = None
                            ref_image = None
                            fallback_reason = "dissimilar"

                if ref_entry is not None and ref_image is not None:
                    # JPEG/WebP 的像素差分会被解码噪声淹没。用“居中 + 量化”
                    # 把 ±quant 内的噪声归零；q=16 在实测 2023 组里通常能把
                    # 6MB JPEG 的差分压到 0.3–4MB。q=0 保留像素级差分。
                    is_lossy_image = image.source_format.upper() in _RAW_IMAGE_FORMATS
                    quant_base = (
                        int(opts.delta_quant)
                        if strict_group and is_lossy_image
                        and image.data.dtype == np.dtype(np.uint8)
                        else 0
                    )
                    quant_values: list[int] = [quant_base]
                    if (
                        strict_group
                        and quant_base > 0
                        and opts.delta_quant_max > quant_base
                    ):
                        quant_values.append(int(opts.delta_quant_max))

                    chosen_payload: Optional[bytes] = None
                    chosen_hash = ""
                    chosen_quant = 0
                    for quant in quant_values:
                        if strict_group:
                            payload, approx = encode_residual_with_preview(
                                ref_image,
                                image,
                                opts.tile_size,
                                threads=threads,
                                quant=quant,
                                centered=True,
                            )
                            approx_hex = approx.pixel_hash.hex()
                        else:
                            payload = encode_residual(
                                ref_image, image, opts.tile_size, threads=threads
                            )
                            approx_hex = image.pixel_hash.hex()
                        if (
                            chosen_payload is None
                            or len(payload) < len(chosen_payload)
                        ):
                            chosen_payload = payload
                            chosen_hash = approx_hex
                            chosen_quant = quant
                        # 只有严格模式下才为了争取 < 源文件而尝试更大量化；
                        # natural 模式仍保持原来的无损残差行为。
                        if (
                            not strict_group
                            or src_size <= 0
                            or len(payload) < src_size * 0.98
                        ):
                            break

                    residual_payload = chosen_payload or b""
                    # 残差若接近/超过原文件，回退原始码流。
                    if (
                        src_size > 0
                        and len(residual_payload) >= src_size * 0.98
                    ):
                        ref_entry = None
                        ref_image = None
                        fallback_reason = "residual_larger_than_source"
                        stats.fallbacks += 1
                    else:
                        info = writer.add_payload(residual_payload)
                        entry = _make_entry(
                            len(entries),
                            rel,
                            "image",
                            CODEC_PXC_RESIDUAL,
                            size=src_size,
                            mtime_ns=mtime_ns,
                            source_sha256=source_sha,
                            payload_info=info,
                            image=image,
                            ref=ref_entry.id,
                            depth=ref_entry.depth + 1,
                            ext=_source_ext(src_path),
                            constant_alpha=image.constant_alpha,
                            pixel_sha256=chosen_hash,
                            quant=chosen_quant,
                            centered=bool(strict_group),
                            lossy=bool(chosen_quant > 0),
                            reason=(
                                "residual_lossy" if chosen_quant > 0 else "residual"
                            ),
                        )
                        entries.append(entry)
                        stats.images += 1
                        stats.deltas += 1
                        if chosen_quant > 0:
                            stats.lossy_deltas += 1
                        last_pixel = entry
                        last_image = image
                        remember(entry, image, source)
                        progress.detail(
                            f"[DELT] {rel} <- #{ref_entry.id} | "
                            f"{human_size(src_size)} -> "
                            f"{human_size(len(residual_payload))}"
                            + (f" q={chosen_quant}" if chosen_quant else "")
                        )
                        continue

                # ---- 关键帧 ----
                if prefer_raw:
                    if raw_bytes is None:
                        raw_bytes = src_path.read_bytes()
                    info = writer.add_payload(raw_bytes)
                    entry = _make_entry(
                        len(entries),
                        rel,
                        "image",
                        CODEC_RAW,
                        size=src_size,
                        mtime_ns=mtime_ns,
                        source_sha256=source_sha,
                        payload_info=info,
                        raw_crc32=crc32(raw_bytes),
                        image=image,
                        ext=_source_ext(src_path),
                        constant_alpha=image.constant_alpha,
                        reason=fallback_reason or "lossy_passthrough",
                    )
                    entries.append(entry)
                    raw_hash_index.setdefault(source_sha, entry.id)
                    stats.images += 1
                    stats.raw_images += 1
                    if anchor_id is None:
                        stats.keys += 1
                    last_pixel = entry
                    last_image = image
                    remember(entry, image, source)
                    if anchor_id is None:
                        anchor_id = entry.id
                        anchor_image = image
                    progress.detail(
                        t(
                            "progress.detail_raw_source",
                            path=rel,
                            size=human_size(src_size),
                        )
                    )
                    continue

                if (
                    opts.keyframe_codec in {"auto", "webp"}
                    and image.mode in {"RGB", "RGBA"}
                    and src_format in _LOSSLESS_FORMATS
                ):
                    payload = encode_webp_lossless(image, method=opts.webp_method)
                    keyframe_codec = CODEC_WEBP_LOSSLESS
                else:
                    payload = encode_keyframe(image, opts.tile_size, threads=threads)
                    keyframe_codec = CODEC_PXC
                # 像素模式比源文件还大时，允许回退到原始字节（仍可作为后续参考）。
                if (
                    opts.algorithm == "auto"
                    and src_format in _LOSSLESS_FORMATS
                    and src_size > 0
                    and len(payload) >= src_size * 1.02
                ):
                    if raw_bytes is None:
                        raw_bytes = src_path.read_bytes()
                    info = writer.add_payload(raw_bytes)
                    entry = _make_entry(
                        len(entries),
                        rel,
                        "image",
                        CODEC_RAW,
                        size=src_size,
                        mtime_ns=mtime_ns,
                        source_sha256=source_sha,
                        payload_info=info,
                        raw_crc32=crc32(raw_bytes),
                        image=image,
                        ext=_source_ext(src_path),
                        constant_alpha=image.constant_alpha,
                        reason="pixel_pxc_larger",
                    )
                    entries.append(entry)
                    raw_hash_index.setdefault(source_sha, entry.id)
                    stats.images += 1
                    stats.raw_images += 1
                    stats.fallbacks += 1
                    last_pixel = entry
                    last_image = image
                    remember(entry, image, source)
                    if anchor_id is None:
                        anchor_id = entry.id
                        anchor_image = image
                    progress.detail(
                        t("progress.detail_raw_fallback", path=rel)
                    )
                    continue

                info = writer.add_payload(payload)
                entry = _make_entry(
                    len(entries),
                    rel,
                    "image",
                    keyframe_codec,
                    size=src_size,
                    mtime_ns=mtime_ns,
                    source_sha256=source_sha,
                    payload_info=info,
                    image=image,
                    ext=_source_ext(src_path),
                    constant_alpha=image.constant_alpha,
                    reason=fallback_reason or ("first" if last_pixel is None else "keyframe"),
                )
                entries.append(entry)
                stats.images += 1
                stats.keyframes += 1
                if anchor_id is None:
                    stats.keys += 1
                last_pixel = entry
                last_image = image
                remember(entry, image, source)
                if anchor_id is None:
                    anchor_id = entry.id
                    anchor_image = image
                progress.detail(
                    f"[KEY ] {rel} | {human_size(src_size)} -> "
                    f"{human_size(len(payload))}"
                )
                continue

            # ---- 非图片文件 ----
            assert raw_bytes is not None
            codec, payload, raw_crc = _compress_file(raw_bytes, opts.zlib_level)
            info = writer.add_payload(payload)
            entry = _make_entry(
                len(entries),
                rel,
                "file",
                codec,
                size=src_size,
                mtime_ns=mtime_ns,
                source_sha256=source_sha,
                payload_info=info,
                raw_crc32=raw_crc,
                ext=_source_ext(src_path),
                format_name=_source_format(src_path),
                reason=codec,
            )
            entries.append(entry)
            raw_hash_index.setdefault(source_sha, entry.id)
            stats.files += 1
            progress.detail(
                f"[FILE] {rel} | {human_size(src_size)} -> "
                f"{human_size(len(payload))} ({codec})"
            )

        flags = compute_flags(entries)
        final_path, archive_size = writer.finish(entries, flags)
        stats.archive_bytes = archive_size
        stats.elapsed = time.perf_counter() - started
        processed_so_far += prev_size
        progress.update(
            len(work_items), prev_rel, processed_so_far, archive_size
        )
        progress.finish()
    except BaseException:
        writer.abort()
        raise

    if not opts.quiet:
        print("-" * 72)
        print(summary_text(stats, final_path))
    return stats

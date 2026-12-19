"""Main-thread archive commits, duplicate decisions, and reference mapping."""
from __future__ import annotations

import hashlib
import os
import zlib
from pathlib import Path
from typing import Optional
import numpy as np
from pxc_core.errors import PxcError
from pxc_core.i18n import t
from pxc_core.image_io import load_image
from pxc_core.utils import crc32, human_size, sha256_bytes
from ..container import ArchiveEntry, ArchiveWriter
from ..progress import ProgressDisplay
from ..format import (
    CODEC_DUP,
    CODEC_PXC,
    CODEC_PXC_RESIDUAL,
    CODEC_WEBP_LOSSLESS,
    CODEC_RAW,
    CODEC_JXL_LOSSLESS,
    CODEC_JPEGXL,
    CODEC_STORE,
    CODEC_ZLIB,
    MAX_DEPTH,
)

from ..models import CreateOptions, CreateStats, WorkItem
from ..scan import _source_ext, _source_format
from ..codec import _expand_ref_to_mode


from .entry import _make_entry, _compress_file
from .types import _Result, _GroupState
from .planning import _file_thumbnail, _cross_ref_modes_ok, _group_is_lossy
from .encoding import _raw_result, _read_raw_result, _encode_delta_body
from .payloads import take_payload
from ..format import RESIDUAL_CODECS


_STREAM_FILE_THRESHOLD = 64 * 1024 * 1024
_STREAM_CHUNK = 1 << 20


def _hash_file_streaming(path: Path, size: int) -> tuple[int, str]:
    """分块算 crc32 + sha256，不把文件读进内存。"""
    crc = 0
    digest = hashlib.sha256()
    remaining = int(size)
    with path.open("rb") as fh:
        while remaining > 0:
            chunk = fh.read(min(_STREAM_CHUNK, remaining))
            if not chunk:
                raise OSError(f"file shrank while reading: {path}")
            crc = zlib.crc32(chunk, crc)
            digest.update(chunk)
            remaining -= len(chunk)
    return crc & 0xFFFFFFFF, digest.hexdigest()

def _looks_compressible(path: Path, size: int) -> bool:
    """抽样判断大文件值不值得压缩。

    大文件一律 store 会把"65 MB 日志压到 1 MB"也放弃掉，压缩率代价太大；
    一律压缩又会让视频/压缩包白烧 CPU。取首/中/尾各 256 KiB，用 zlib
    最低档试压，总体比例低于 90% 才认为值得走流式压缩。
    """
    sample = 256 * 1024
    points = [0, max(0, size // 2 - sample // 2), max(0, size - sample)]
    raw_total = 0
    comp_total = 0
    try:
        with path.open("rb") as fh:
            for point in points:
                fh.seek(point)
                data = fh.read(min(sample, size - point))
                if not data:
                    continue
                raw_total += len(data)
                comp_total += len(zlib.compress(data, 1))
    except OSError:
        return False
    if raw_total <= 0:
        return False
    return comp_total < raw_total * 0.9

def _restorable_entry(entries: list[ArchiveEntry], entry_id: int) -> bool:
    """DUP 只能指向能还原原始字节的条目，否则默认提取会丢失源字节。"""
    seen: set[int] = set()
    current = entry_id
    while 0 <= current < len(entries):
        if current in seen:
            return False
        seen.add(current)
        entry = entries[current]
        if entry.codec == CODEC_DUP:
            if entry.ref is None:
                return False
            current = entry.ref
            continue
        return entry.codec in {CODEC_RAW, CODEC_JPEGXL, CODEC_STORE, CODEC_ZLIB}
    return False

def _write_result(
    writer: ArchiveWriter,
    entries: list[ArchiveEntry],
    result: _Result,
    raw_hash_index: dict[str, int],
    *,
    ref_id: Optional[int] = None,
    ref_depth: int = 0,
) -> tuple[int, bool]:
    """把一个编码结果写成条目；返回 (写入字节数, 是否重复)。"""
    item = result.item
    source = item.source
    src_path = source.path
    src_size = src_path.stat().st_size
    st = src_path.stat()
    source_sha = result.source_sha

    # 同字节文件：若前面的条目可还原原始字节，则只写 DUP。
    if (
        source_sha
        and source_sha in raw_hash_index
        and result.kind == "image"
    ):
        ref_entry = entries[raw_hash_index[source_sha]]
        if ref_entry.kind == "image" and _restorable_entry(
            entries, raw_hash_index[source_sha]
        ):
            entry = _make_entry(
                len(entries),
                source.rel,
                "image",
                CODEC_DUP,
                size=src_size,
                mtime_ns=st.st_mtime_ns,
                source_sha256=source_sha,
                ref=raw_hash_index[source_sha],
                # DUP 也参与引用链：depth 必须是父条目 +1，不能写死 1，
                # 否则容器加载时的链深校验会拒绝自己写出的归档。
                depth=ref_entry.depth + 1,
                width=result.width,
                height=result.height,
                mode=result.mode,
                format_name=result.image_format,
                ext=_source_ext(src_path),
                constant_alpha=result.constant_alpha,
                reason="duplicate",
            )
            entries.append(entry)
            return 0, True

    if result.error:
        # 读取/解码彻底失败时，仍然把原始字节作为普通文件保存，避免丢数据。
        try:
            raw = src_path.read_bytes()
        except OSError:
            raise
        result = _raw_result(item, codec=CODEC_RAW, payload=raw,
                             reason=f"error: {result.error}")

    payload = take_payload(result)
    if result.codec == CODEC_RAW and result.raw_crc == 0 and payload:
        result.raw_crc = crc32(payload)
    info = writer.add_payload(payload)
    entry = _make_entry(
        len(entries),
        source.rel,
        "image",
        result.codec,
        size=src_size,
        mtime_ns=st.st_mtime_ns,
        source_sha256=source_sha,
        payload_info=info,
        raw_crc32=result.raw_crc,
        ref=ref_id if result.codec in RESIDUAL_CODECS else None,
        depth=(ref_depth + 1) if result.codec in RESIDUAL_CODECS else 0,
        width=result.width,
        height=result.height,
        mode=result.mode,
        format_name=result.image_format,
        ext=_source_ext(src_path),
        constant_alpha=result.constant_alpha,
        pixel_sha256=result.approx_hash,
        quant=result.quant,
        centered=result.centered,
        lossy=result.lossy,
        reason=result.reason or result.codec,
        meta=result.meta,
    )
    entries.append(entry)
    if source_sha:
        raw_hash_index.setdefault(source_sha, entry.id)
    return len(payload), False


class GroupCommitter:
    """Own archive entries; workers and the scheduler never mutate them."""

    def __init__(
        self, writer: ArchiveWriter, opts: CreateOptions, stats: CreateStats,
        progress: ProgressDisplay, on_skipped, on_committed,
    ):
        self.writer = writer
        self.opts = opts
        self.stats = stats
        self.progress = progress
        self.on_skipped = on_skipped
        self.on_committed = on_committed
        self.entries: list[ArchiveEntry] = []
        self.raw_hash_index: dict[str, int] = {}
        self.key_registry: list[dict] = []

    def _thumbnail(self, path: Path):
        if self.opts.similarity_method == "adaptive":
            from .similarity import thumbnail
            return thumbnail(path, size=self.opts.similarity_size)
        return _file_thumbnail(path)

    def _pick_cross_key_parent(
        self,
        state: _GroupState, key_item: WorkItem, result: _Result
    ) -> Optional[dict]:
        """在已经写入的 key 里找一个可安全引用的父节点。"""
        if self.opts.key_ref_scope == "off":
            return None
        if _group_is_lossy(state.members):
            return None
        if result.codec not in {CODEC_PXC, CODEC_WEBP_LOSSLESS, CODEC_JXL_LOSSLESS}:
            return None
        if result.mode not in {"RGB", "RGBA"}:
            return None
        if result.mode == "RGBA" and result.constant_alpha is None:
            return None
        thumb = None
        if state.thumbs and state.key_index < len(state.thumbs):
            thumb = state.thumbs[state.key_index]
        if thumb is None:
            thumb = self._thumbnail(key_item.source.path)
        if thumb is None:
            return None
        folder = os.path.normcase(str(key_item.source.path.parent))
        best: Optional[tuple[float, dict]] = None
        for cand in self.key_registry:
            if cand["width"] != result.width or cand["height"] != result.height:
                continue
            if self.opts.key_ref_scope == "folder" and cand["folder"] != folder:
                continue
            if not _cross_ref_modes_ok(
                cand["mode"], cand["constant_alpha"],
                result.mode, result.constant_alpha,
            ):
                continue
            parent_entry = self.entries[cand["id"]]
            if parent_entry.depth >= MAX_DEPTH - 1:
                continue
            dist = float(
                np.abs(cand["thumb"].astype(np.int16) - thumb.astype(np.int16)).mean()
            )
            if dist > float(self.opts.key_ref_distance):
                continue
            if best is None or dist < best[0]:
                best = (dist, cand)
        return best[1] if best else None

    def commit_group_key(
        self,
        state: _GroupState,
        packed: tuple[
            int, Optional[WorkItem], Optional[_Result], list[tuple[WorkItem, str]]
        ],
    ) -> bool:
        """把已经编码好的 key 落成条目，返回是否成功（只在主线程调用）。"""
        if packed[0] < 0:
            # worker 可能在尝试完候选之前就抛异常，此时 failures 只包含
            # 第一个成员。必须把**整组**没被记录的成员都记下来，不能
            # 让第 2..7 个成员静默消失。
            recorded = {candidate.source.path for candidate, _ in packed[3]}
            for candidate, message in packed[3]:
                self.on_skipped(candidate, message)
            for candidate in state.members:
                if candidate.source.path not in recorded:
                    self.on_skipped(candidate, "group_key_unavailable")
            return False

        # key 成功，但前面尝试失败的候选取仍然要记进 skipped。
        for candidate, message in packed[3]:
            self.on_skipped(candidate, message)

        offset, key_item, result = packed[0], packed[1], packed[2]
        state.key_index = offset
        state.key_sha = result.source_sha
        if result.codec == CODEC_PXC_RESIDUAL:
            # key 永远不应该是残差；防御性回退。
            result = _read_raw_result(key_item, reason="key_invalid_residual")
            if result.error:
                self.on_skipped(key_item, result.error)
                return False
        try:
            st = key_item.source.path.stat()
        except OSError as exc:
            self.on_skipped(key_item, f"{type(exc).__name__}: {exc}")
            return False
        cross_parent = self._pick_cross_key_parent(state, key_item, result)
        cross_depth = 0
        if cross_parent is not None:
            try:
                parent_image = load_image(
                    cross_parent["path"],
                    compute_file_hash=False,
                    compute_source_pixel_hash=False,
                )
                expected_parent = self.entries[cross_parent["id"]].pixel_sha256
                if expected_parent and parent_image.pixel_hash.hex() != expected_parent:
                    # 源文件在 key 写入后被改过：归档里的父图已经不是它了。
                    raise PxcError("cross_key_parent_changed")
                parent_image = _expand_ref_to_mode(
                    parent_image, result.mode, result.constant_alpha
                )
                delta = _encode_delta_body(
                    parent_image, cross_parent["id"], key_item, self.opts, keep_image=True
                )
            except (PxcError, OSError) as exc:
                delta = _Result(item=key_item, error=f"{type(exc).__name__}: {exc}")
            if (
                not delta.error
                and delta.codec in RESIDUAL_CODECS
                and delta.source_sha == result.source_sha
                and len(delta.payload) < len(result.payload) * float(self.opts.key_ref_min_saving)
            ):
                delta.reason = "cross_key"
                result = delta
                cross_depth = self.entries[cross_parent["id"]].depth + 1
        state.key_depth = cross_depth
        state.key_id = len(self.entries)
        payload = result.payload
        result.payload = b""
        if result.codec == CODEC_RAW and result.raw_crc == 0 and payload:
            result.raw_crc = crc32(payload)
        info = self.writer.add_payload(payload)
        entry = _make_entry(
            len(self.entries),
            key_item.source.rel,
            "image",
            result.codec,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            source_sha256=result.source_sha,
            payload_info=info,
            raw_crc32=result.raw_crc,
            width=result.width,
            height=result.height,
            mode=result.mode,
            format_name=result.image_format,
            ext=_source_ext(key_item.source.path),
            constant_alpha=result.constant_alpha,
            pixel_sha256=result.approx_hash,
            quant=result.quant,
            centered=result.centered,
            lossy=result.lossy,
            ref=cross_parent["id"] if cross_parent is not None and cross_depth else None,
            depth=cross_depth,
            reason=result.reason or "key",
            meta=result.meta,
        )
        self.entries.append(entry)
        if result.source_sha:
            self.raw_hash_index.setdefault(result.source_sha, entry.id)
        self.stats.keys += 1
        self.stats.images += 1
        if result.codec in {CODEC_RAW, CODEC_JPEGXL}:
            self.stats.raw_images += 1
        elif result.codec in RESIDUAL_CODECS:
            self.stats.deltas += 1
            if result.lossy:
                self.stats.lossy_deltas += 1
        elif result.codec in {CODEC_PXC, CODEC_WEBP_LOSSLESS, CODEC_JXL_LOSSLESS}:
            self.stats.keyframes += 1
        state.key_image = result.image
        result.image = None
        if self.opts.key_ref_scope != "off" and not _group_is_lossy(state.members):
            thumb = None
            if state.thumbs and state.key_index < len(state.thumbs):
                thumb = state.thumbs[state.key_index]
            if thumb is None:
                thumb = self._thumbnail(key_item.source.path)
            if thumb is not None and result.width > 0 and result.height > 0:
                self.key_registry.append(
                    {
                        "id": entry.id,
                        "path": key_item.source.path,
                        "folder": os.path.normcase(str(key_item.source.path.parent)),
                        "width": result.width,
                        "height": result.height,
                        "mode": result.mode,
                        "constant_alpha": result.constant_alpha,
                        "depth": entry.depth,
                        "thumb": thumb,
                    }
                )
        self.on_committed(entry, True)
        self.progress.detail(
            t(
                "progress.detail_key",
                path=key_item.source.rel,
                original=human_size(entry.size),
                stored=human_size(len(payload)),
                codec=result.codec,
            )
        )
        return True

    def finish_state(self, state: _GroupState) -> None:
        # 父节点最终没能写成残差（或根本没写出来）时，子节点的 payload
        # 可能是按父节点的“重建图”算的；此时不能把 ref 换成 raw 条目。
        # 这些后代必须一起退回 raw，否则会写出结构合法但像素错误的归档。
        forced_raw: set[int] = set()
        # key 已写入；按组内自然序写剩余条目。
        for index, item in enumerate(state.members[1:], 1):
            if index <= state.key_index:
                # 这些成员在挑选 key 时已确认读不了，前面已记过跳过。
                continue
            result = state.results[index]
            state.results[index] = None
            if result is None:
                result = _read_raw_result(item, reason="missing_worker_result")
            if result.error:
                fallback = _read_raw_result(item, reason=f"error: {result.error}")
                if fallback.error:
                    self.on_skipped(item, fallback.error)
                    continue
                result = fallback
            ref_id_for_entry = None
            ref_depth_for_entry = 0
            force_raw = False
            if result.codec in RESIDUAL_CODECS:
                ref_member = state.ref_member.get(index, state.key_index)
                if ref_member in forced_raw:
                    force_raw = True
                elif ref_member == state.key_index:
                    ref_id_for_entry = state.key_id
                else:
                    ref_id_for_entry = state.entry_of_member.get(ref_member)
                    if ref_id_for_entry is None:
                        # 父节点没写成任何条目，但子节点是按它的像素算的。
                        force_raw = True
                    elif (
                        _group_is_lossy(state.members)
                        and self.entries[ref_id_for_entry].codec not in RESIDUAL_CODECS
                    ):
                        # 有损组里父节点回退成 raw：它的像素和子节点编码时
                        # 用的重建图不同，不能继续引用。
                        force_raw = True
                if not force_raw:
                    ref_depth_for_entry = (
                        self.entries[ref_id_for_entry].depth
                        if ref_id_for_entry is not None and ref_id_for_entry < len(self.entries)
                        else 0
                    )
                    if ref_depth_for_entry + 1 > MAX_DEPTH:
                        force_raw = True
            if force_raw:
                fallback = _read_raw_result(item, reason="ref_mismatch")
                if fallback.error:
                    self.on_skipped(item, fallback.error)
                    continue
                result = fallback
                forced_raw.add(index)
                ref_id_for_entry = None
                ref_depth_for_entry = 0
            try:
                written, is_dup = _write_result(
                    self.writer,
                    self.entries,
                    result,
                    self.raw_hash_index,
                    ref_id=ref_id_for_entry,
                    ref_depth=ref_depth_for_entry,
                )
            except (PxcError, OSError) as exc:
                # 单张失败不应毁掉整个归档；原始字节兜底，再失败就跳过。
                fallback = _read_raw_result(item, reason=f"write_error: {exc}")
                if fallback.error:
                    self.on_skipped(item, fallback.error)
                    continue
                try:
                    written, is_dup = _write_result(
                        self.writer, self.entries, fallback, self.raw_hash_index,
                        ref_id=None, ref_depth=0,
                    )
                except (PxcError, OSError) as exc2:
                    self.on_skipped(item, str(exc2))
                    continue
            entry = self.entries[-1]
            if _group_is_lossy(state.members) and entry.codec not in RESIDUAL_CODECS:
                # 有损组里父节点最终不是残差（raw/jpegxl/dup）：它的像素
                # 不等于子节点编码时使用的重建图，后代必须一起回退。
                forced_raw.add(index)
            state.entry_of_member[index] = entry.id
            if is_dup:
                self.stats.dups += 1
                self.stats.image_dups += 1
            if entry.codec == CODEC_DUP:
                self.stats.images += 1
            else:
                self.stats.images += 1
                if entry.codec in {CODEC_RAW, CODEC_JPEGXL}:
                    self.stats.raw_images += 1
                elif entry.codec in RESIDUAL_CODECS:
                    self.stats.deltas += 1
                    if entry.lossy:
                        self.stats.lossy_deltas += 1
                        if result.psnr > 0:
                            self.stats.quality_reported += 1
                            self.stats.max_pixel_error = max(
                                self.stats.max_pixel_error, int(result.max_error)
                            )
                            self.stats.psnr_sum += float(result.psnr)
                elif entry.codec in {CODEC_PXC, CODEC_WEBP_LOSSLESS, CODEC_JXL_LOSSLESS}:
                    self.stats.keyframes += 1
            if entry.codec in RESIDUAL_CODECS:
                self.progress.detail(
                    t(
                        "progress.detail_delta",
                        path=entry.path,
                        ref=entry.ref,
                        original=human_size(entry.size),
                        stored=human_size(entry.stored_length),
                    )
                    + (f" q={entry.quant}" if entry.quant else "")
                )
            elif entry.codec == CODEC_DUP:
                self.progress.detail(
                    t("progress.detail_dup", path=entry.path, ref=entry.ref)
                )
            else:
                self.progress.detail(
                    t(
                        "progress.detail_raw",
                        path=entry.path,
                        size=human_size(entry.size),
                    )
                )
            self.on_committed(entry)

        state.approx.clear()
        state.key_image = None
        state.results.clear()

    def write_files(self, group: list[WorkItem]) -> None:
        for item in group:
            path = item.source.path
            try:
                size = path.stat().st_size
            except OSError as exc:
                self.on_skipped(item, f"{type(exc).__name__}: {exc}")
                continue
            if size >= _STREAM_FILE_THRESHOLD and self.opts.password is None:
                # 大文件：两遍流式（算哈希 -> 写 store），任何一遍都不整读。
                try:
                    raw_crc, source_sha = _hash_file_streaming(path, size)
                except OSError as exc:
                    self.on_skipped(item, f"{type(exc).__name__}: {exc}")
                    continue
                if source_sha in self.raw_hash_index:
                    ref_id = self.raw_hash_index[source_sha]
                    ref = self.entries[ref_id]
                    if ref.kind == "file":
                        entry = _make_entry(
                            len(self.entries), item.source.rel, "file", CODEC_DUP,
                            size=size, mtime_ns=path.stat().st_mtime_ns,
                            source_sha256=source_sha, ref=ref_id,
                            depth=ref.depth + 1,
                            format_name=_source_format(path),
                            ext=_source_ext(path), reason="duplicate",
                        )
                        self.entries.append(entry)
                        self.stats.dups += 1
                        self.stats.file_dups += 1
                        self.stats.files += 1
                        self.on_committed(entry)
                        continue
                level = self.opts.zlib_level if _looks_compressible(path, size) else None
                try:
                    info = self.writer.add_stream(path, size, compress_level=level)
                except (PxcError, OSError) as exc:
                    self.on_skipped(item, f"{type(exc).__name__}: {exc}")
                    continue
                codec = CODEC_ZLIB if level is not None else CODEC_STORE
                entry = _make_entry(
                    len(self.entries), item.source.rel, "file", codec,
                    size=size, mtime_ns=path.stat().st_mtime_ns,
                    source_sha256=info[5],
                    payload_info=(info[0], info[1], None, info[2], info[3]),
                    raw_crc32=info[4], format_name=_source_format(path),
                    ext=_source_ext(path),
                    reason="zlib_stream" if level is not None else "store_stream",
                )
                self.entries.append(entry)
                self.raw_hash_index.setdefault(info[5], entry.id)
                self.stats.files += 1
                self.on_committed(entry)
                continue
            try:
                raw = path.read_bytes()
            except OSError as exc:
                self.on_skipped(item, f"{type(exc).__name__}: {exc}")
                continue
            codec, payload, raw_crc = _compress_file(raw, self.opts.zlib_level)
            source_sha = sha256_bytes(raw).hex()
            if source_sha in self.raw_hash_index:
                ref_id = self.raw_hash_index[source_sha]
                ref = self.entries[ref_id]
                if ref.kind == "file":
                    entry = _make_entry(
                        len(self.entries), item.source.rel, "file", CODEC_DUP,
                        size=len(raw), mtime_ns=item.source.path.stat().st_mtime_ns,
                        source_sha256=source_sha, ref=ref_id,
                        depth=ref.depth + 1,
                        format_name=_source_format(item.source.path),
                        ext=_source_ext(item.source.path), reason="duplicate",
                    )
                    self.entries.append(entry)
                    self.stats.dups += 1
                    self.stats.file_dups += 1
                    self.stats.files += 1
                    self.on_committed(entry)
                    continue
            info = self.writer.add_payload(payload)
            entry = _make_entry(
                len(self.entries), item.source.rel, "file", codec,
                size=len(raw), mtime_ns=item.source.path.stat().st_mtime_ns,
                source_sha256=source_sha, payload_info=info,
                raw_crc32=raw_crc, format_name=_source_format(item.source.path),
                ext=_source_ext(item.source.path), reason=codec,
            )
            self.entries.append(entry)
            self.raw_hash_index.setdefault(source_sha, entry.id)
            self.stats.files += 1
            self.on_committed(entry)

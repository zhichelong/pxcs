"""Reference-chain resolution and reconstruction shared by extract and verify."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Optional
import numpy as np
from pxc_core.i18n import t
from pxc_core.image_io import ImageData, canonical_pixel_hash, load_image_bytes
from pxc_core.utils import crc32, sha256_bytes
from . import jxl
from .codec import (
    _expand_ref_to_mode,
    decode_keyframe,
    decode_zlib_residual,
    load_raw_image,
    reconstruct_image,
)
from .container import ArchiveEntry, ArchiveReader, PxcsFormatError
from .format import (
    CODEC_DUP,
    CODEC_PXC,
    CODEC_PXC_RESIDUAL,
    CODEC_WEBP_LOSSLESS,
    CODEC_RAW,
    CODEC_JPEGXL,
    CODEC_STORE,
    CODEC_ZLIB,
    CODEC_ZLIB_RESIDUAL,
    MAX_DEPTH,
)
from .zlibsafe import decompress_bounded


class _ImageResolver:
    """按需解码图片，并缓存少量最近图像供差分链使用。"""

    def __init__(
        self,
        reader: ArchiveReader,
        cache_size: int = 4,
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.reader = reader
        self.cache: OrderedDict[int, ImageData] = OrderedDict()
        self.cache_size = max(1, cache_size)
        # 缓存同时受"张数"和"字节数"限制：8K RGBA 一张就 130 MB，
        # 只按张数算会让每个 worker 悄悄吃掉几百 MB。
        self.max_bytes = max(1, int(max_bytes))
        self._cached_bytes = 0
        self.visiting: set[int] = set()

    def _remember(self, entry_id: int, image: ImageData) -> ImageData:
        size = int(image.data.nbytes)
        previous = self.cache.pop(entry_id, None)
        if previous is not None:
            self._cached_bytes -= int(previous.data.nbytes)
        self.cache[entry_id] = image
        self.cache.move_to_end(entry_id)
        self._cached_bytes += size
        while self.cache and (
            len(self.cache) > self.cache_size
            or (self._cached_bytes > self.max_bytes and len(self.cache) > 1)
        ):
            _old_id, evicted = self.cache.popitem(last=False)
            self._cached_bytes -= int(evicted.data.nbytes)
        return image

    def get(self, entry_id: int) -> ImageData:
        """按引用链顺序迭代解码；链再长也不会触发 Python 递归上限。

        旧实现是 ``self.get(entry.ref)`` 递归：容器只校验 ``ref < id`` 和
        ``1 <= depth <= 255``，不校验 ``depth == 父.depth + 1``，伪造 depth 的
        归档能构造上千层的真实链，直接把 RecursionError 抛到 CLI 之外。
        这里先把缺失的祖先一次性收集齐，再从最底层往上解码。
        """
        cached = self.cache.get(entry_id)
        if cached is not None:
            self.cache.move_to_end(entry_id)
            return cached

        missing: list[int] = []
        cur = entry_id
        while cur not in self.cache:
            if cur in self.visiting:
                raise PxcsFormatError(t("archive.delta_cycle"))
            entry = self.reader.get_entry(cur)
            if entry.kind != "image":
                raise PxcsFormatError(t("archive.not_image", path=entry.path))
            missing.append(cur)
            if entry.ref is None:
                break
            if len(missing) > MAX_DEPTH + 1:
                # 容器层已经按真实链长拒绝过；这里只防御绕过加载校验的调用方。
                raise PxcsFormatError(t("archive.chain_too_long", path=entry.path))
            cur = entry.ref

        self.visiting.update(missing)
        try:
            # reversed：先解最底层（无 ref 或 ref 已缓存），子节点随后直接命中缓存。
            for eid in reversed(missing):
                image = self._decode(self.reader.get_entry(eid))
                self._remember(eid, image)
        finally:
            self.visiting.difference_update(missing)
        return self.cache[entry_id]

    def _decode(self, entry: ArchiveEntry) -> ImageData:
        """解码单个条目；引用链上的父节点必须已经在缓存里。"""
        if entry.codec == CODEC_PXC:
            image = decode_keyframe(self.reader.read_entry_data(entry))
            if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
                raise PxcsFormatError(t("archive.keyframe_pixel_hash", path=entry.path))
        elif entry.codec == CODEC_WEBP_LOSSLESS:
            payload = self.reader.read_entry_data(entry)
            if len(payload) != entry.stored_length:
                raise PxcsFormatError(t("archive.webp_key_length", path=entry.path))
            image = load_image_bytes(
                payload,
                Path(entry.path).name,
                source_file_size=entry.size,
                source_format=entry.format or "WEBP",
            )
            # WebP 会把“全透明/全不透明”的 alpha 平面省略。
            # 关键帧条目记录了 constant_alpha，解码后补回完整通道。
            if (
                entry.constant_alpha is not None
                and entry.mode == "RGBA"
                and image.mode == "RGB"
            ):
                alpha = np.full(
                    (image.height, image.width, 1),
                    int(entry.constant_alpha),
                    dtype=image.data.dtype,
                )
                data = np.ascontiguousarray(
                    np.concatenate([image.data, alpha], axis=2)
                )
                image = replace(
                    image,
                    mode="RGBA",
                    data=data,
                    constant_alpha=int(entry.constant_alpha),
                    pixel_hash=canonical_pixel_hash(
                        "RGBA", image.width, image.height, data
                    ),
                )
            if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
                raise PxcsFormatError(t("archive.webp_key_hash", path=entry.path))
        elif entry.codec == CODEC_PXC_RESIDUAL:
            if entry.ref is None:
                raise PxcsFormatError(t("archive.residual_need_ref"))
            residual = decode_keyframe(self.reader.read_entry_data(entry))
            ref = _expand_ref_to_mode(
                self._ref_image(entry), entry.mode, entry.constant_alpha
            )
            image = reconstruct_image(ref, residual, entry)
        elif entry.codec == CODEC_ZLIB_RESIDUAL:
            if entry.ref is None:
                raise PxcsFormatError(t("archive.zlib_residual_need_ref"))
            payload = self.reader.read_entry_data(entry)
            ref = _expand_ref_to_mode(
                self._ref_image(entry), entry.mode, entry.constant_alpha
            )
            image = decode_zlib_residual(payload, entry, ref)
        elif entry.codec in {CODEC_RAW, CODEC_JPEGXL}:
            payload = self.reader.read_entry_data(entry)
            if entry.codec == CODEC_JPEGXL:
                payload = _unpack_jpeg(entry, payload)
            if len(payload) != entry.size:
                raise PxcsFormatError(t("archive.raw_image_length", path=entry.path))
            if entry.source_sha256 and sha256_bytes(payload).hex() != entry.source_sha256:
                raise PxcsFormatError(t("archive.raw_image_sha", path=entry.path))
            image = load_raw_image(payload, entry)
            if entry.pixel_sha256 and image.pixel_hash.hex() != entry.pixel_sha256:
                raise PxcsFormatError(t("archive.raw_image_pixel_hash", path=entry.path))
        elif entry.codec == CODEC_DUP:
            if entry.ref is None:
                raise PxcsFormatError(t("archive.dup_image_need_ref"))
            image = self._ref_image(entry)
        else:
            raise PxcsFormatError(t("archive.unknown_image_codec", codec=entry.codec))
        return image

    def _ref_image(self, entry: ArchiveEntry) -> ImageData:
        ref = self.cache.get(int(entry.ref))  # type: ignore[arg-type]
        if ref is None:
            # 正常路径不会发生：get() 会先按依赖顺序补齐祖先。
            raise PxcsFormatError(t("archive.ref_not_ready", path=entry.path))
        return ref


def _original_bytes(reader: ArchiveReader, entry: ArchiveEntry) -> bytes:
    """取回文件原始字节；DUP 链用循环解析，避免长链触发递归上限。"""
    hops = 0
    while entry.codec == CODEC_DUP:
        if entry.ref is None:
            raise PxcsFormatError(t("archive.dup_need_ref"))
        hops += 1
        if hops > MAX_DEPTH:
            raise PxcsFormatError(t("archive.chain_too_long", path=entry.path))
        entry = reader.get_entry(entry.ref)
    payload = reader.read_entry_data(entry)
    if entry.codec == CODEC_JPEGXL:
        return _unpack_jpeg(entry, payload)
    if entry.codec == CODEC_STORE:
        return payload
    if entry.codec == CODEC_ZLIB:
        raw = decompress_bounded(
            payload, limit=entry.size, expected=entry.size, label=entry.path
        )
        if crc32(raw) != entry.raw_crc32:
            raise PxcsFormatError(t("archive.raw_crc", path=entry.path))
        if entry.source_sha256 and sha256_bytes(raw).hex() != entry.source_sha256:
            raise PxcsFormatError(t("archive.raw_sha", path=entry.path))
        return raw
    if entry.codec == CODEC_RAW:
        return payload
    raise PxcsFormatError(
            t("archive.no_original_bytes", path=entry.path, codec=entry.codec)
        )


def _unpack_jpeg(entry: ArchiveEntry, blob: bytes) -> bytes:
    """jpegxl 还原成原始 JPEG 字节；失败转成格式错误。"""
    try:
        return jxl.unpack(blob)
    except ValueError as exc:
        raise PxcsFormatError(
            t("archive.jxl_decode", path=entry.path, reason=exc)
        ) from exc


def _raw_payload_for_image(reader: ArchiveReader, entry: ArchiveEntry) -> bytes:
    hops = 0
    while entry.codec == CODEC_DUP:
        if entry.ref is None:
            raise PxcsFormatError(t("archive.dup_need_ref"))
        hops += 1
        if hops > MAX_DEPTH:
            raise PxcsFormatError(t("archive.chain_too_long", path=entry.path))
        entry = reader.get_entry(entry.ref)
    if entry.codec in {CODEC_RAW, CODEC_JPEGXL}:
        payload = reader.read_entry_data(entry)
        if entry.codec == CODEC_JPEGXL:
            return _unpack_jpeg(entry, payload)
        return payload
    raise PxcsFormatError(
            t("archive.not_raw_image", path=entry.path, codec=entry.codec)
        )

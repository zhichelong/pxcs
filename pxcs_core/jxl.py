"""JPEG XL 无损重打包：JPEG → JXL → 原始 JPEG 字节。

JPEG 本身已经压过一遍，zlib 对它没有任何办法，所以 PXCS 长期把 JPEG 关键帧
按原字节直通保存（100%）。JPEG XL 的「无损 JPEG 转码」保留的是 DCT 系数和
熵编码状态，解出来能**逐字节还原原始 JPEG**，体积通常小 20%–27%。

依赖 ``imagecodecs``（内置 libjxl）。没装这个依赖时 :func:`available` 返回
False，调用方自动回退 raw，其它功能完全不受影响。
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pxc_core.config import MAX_PIXELS

# 只有省到 2% 以上才值得多一个依赖和一层解码。
_MIN_GAIN = 0.98
# 小于这个体积的 JPEG 不值得转（头开销占比高）。
_MIN_BYTES = 4096

_enabled = True
_available: Optional[bool] = None


def available() -> bool:
    """当前环境是否有可用的 JPEG XL 实现。"""
    global _available
    if _available is None:
        try:
            import imagecodecs  # noqa: F401

            _available = hasattr(imagecodecs, "jpegxl_encode_jpeg")
        except Exception:  # noqa: BLE001 - 缺依赖是正常情况，不是错误
            _available = False
    return bool(_available)


def set_enabled(flag: bool) -> None:
    """create 开始前调用：``False`` 时完全不使用 jpegxl 编码。"""
    global _enabled
    _enabled = bool(flag)


def enabled() -> bool:
    return _enabled and available()


def pack(data: bytes) -> Optional[bytes]:
    """把 JPEG 字节重打包成 JXL；不划算或失败时返回 None。"""
    if not enabled():
        return None
    if len(data) < _MIN_BYTES or data[:3] != b"\xff\xd8\xff":
        return None
    try:
        import imagecodecs

        blob = imagecodecs.jpegxl_encode_jpeg(data)
    except Exception:  # noqa: BLE001 - 转码失败就回退 raw
        return None
    if not blob or len(blob) >= int(len(data) * _MIN_GAIN):
        return None
    return bytes(blob)


def unpack(blob: bytes) -> bytes:
    """把 JXL 还原成原始 JPEG 字节；失败抛 ValueError 交给调用方转格式错误。"""
    try:
        import imagecodecs

        return bytes(imagecodecs.jpegxl_decode_jpeg(blob))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"JPEG XL 还原失败: {exc}") from exc


def unpack_pixels(blob: bytes, width: int, height: int, mode: str) -> np.ndarray:
    """Decode into a buffer with the verified index dimensions and sample type."""
    if mode not in {"RGB", "RGBA"} or min(width, height) <= 0 or width * height > MAX_PIXELS:
        raise ValueError("unsupported JPEG XL keyframe dimensions or mode")
    try:
        import imagecodecs
        shape = (height, width, 4 if mode == "RGBA" else 3)
        output = np.empty(shape, dtype=np.uint8)
        decoded = imagecodecs.jpegxl_decode(
            blob, keeporientation=True, numthreads=1, out=output
        )
        if decoded.shape != shape or decoded.dtype != output.dtype:
            raise ValueError("JPEG XL keyframe shape or sample type mismatch")
        return decoded
    except Exception as exc:
        raise ValueError(f"JPEG XL pixel decode failed: {exc}") from exc


def pack_pixels(data: np.ndarray, *, limit: int) -> Optional[bytes]:
    """Encode and roundtrip-check an RGB/RGBA PNG keyframe within a size cap."""
    if not _enabled or data.dtype != np.uint8 or data.ndim != 3 or data.shape[2] not in (3, 4):
        return None
    height, width, channels = data.shape
    if min(height, width, limit) <= 0 or height * width > MAX_PIXELS:
        return None
    try:
        import imagecodecs
        # Cap encoder output and avoid nesting its worker pool inside archive workers.
        blob = imagecodecs.jpegxl_encode(
            data, lossless=True, effort=3, numthreads=1, out=limit
        )
        if not blob or len(blob) >= limit:
            return None
        mode = "RGBA" if channels == 4 else "RGB"
        if not np.array_equal(data, unpack_pixels(blob, width, height, mode)):
            return None
        return bytes(blob)
    except Exception:
        return None

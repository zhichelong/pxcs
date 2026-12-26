"""调色板、行程（RUN）与 SOLID 的 tile 级 payload 编解码。

所有 payload 都是“未压缩字节串”；zlib 由 codec.py 统一处理。
"""
from __future__ import annotations

import struct

import numpy as np

from .config import PALETTE_PLAIN, PALETTE_RLE
from .errors import PxcCorruptionError, UnsupportedImageError
from .image_io import storage_dtype


def _flat(tile: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(tile).reshape(-1, tile.shape[2])


def solid_payload(tile: np.ndarray, dtype: np.dtype) -> bytes:
    """返回单色 tile 的颜色样本字节。"""
    sd = storage_dtype(dtype)
    return tile[0, 0, :].astype(sd).tobytes()


def palette_values(flat: np.ndarray) -> np.ndarray:
    if flat.shape[1] == 1:
        return flat[:, 0]
    pixel_bytes = flat.shape[1] * flat.dtype.itemsize
    # Sorting big-endian integers gives the same byte order as the
    # original void keys, and NumPy sorts numeric keys much faster.
    key_dtype = f">u{pixel_bytes}" if pixel_bytes in (2, 4, 8) else f"V{pixel_bytes}"
    return flat.view(key_dtype).reshape(-1)


def build_palette(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回 (palette[K,C], inverse[N])，按字典序排序保证确定性。"""
    if tile.dtype.kind == "f":
        raise UnsupportedImageError("浮点图像不支持 PALETTE 模式")
    flat = _flat(tile)
    uniq, inv = np.unique(palette_values(flat), return_inverse=True)
    return uniq.view(tile.dtype).reshape(-1, tile.shape[2]), inv


def _palette_runs(indices: np.ndarray) -> bytes:
    n = indices.shape[0]
    if n == 0:
        return b""
    same = indices[1:] == indices[:-1]
    starts = np.concatenate(([0], np.flatnonzero(~same) + 1))
    return _encode_runs(indices[:, None], starts, np.dtype(np.uint8))


def palette_payload(
    tile: np.ndarray,
    dtype: np.dtype,
    rle: bool,
) -> tuple[bytes, int]:
    """返回 (payload, submode)。"""
    palette, inverse = build_palette(tile)
    k = palette.shape[0]
    if k < 1 or k > 256:
        raise UnsupportedImageError("调色板条目数超出 1..256")
    sd = storage_dtype(dtype)
    head = struct.pack("<H", k)
    entries = palette.astype(sd).tobytes()
    if rle:
        body = _palette_runs(inverse)
        return head + entries + body, PALETTE_RLE
    body = inverse.astype(np.uint8).tobytes()
    return head + entries + body, PALETTE_PLAIN


def decode_palette_payload(
    raw: bytes,
    shape: tuple[int, int, int],
    dtype: np.dtype,
    submode: int,
) -> np.ndarray:
    h, w, c = shape
    n = h * w
    if len(raw) < 2:
        raise PxcCorruptionError("PALETTE payload 过短")
    k = struct.unpack_from("<H", raw, 0)[0]
    if not (1 <= k <= 256):
        raise PxcCorruptionError(f"PALETTE 条目数非法: {k}")
    sd = storage_dtype(dtype)
    entry_bytes = c * sd.itemsize
    entries_end = 2 + k * entry_bytes
    if entries_end > len(raw):
        raise PxcCorruptionError("PALETTE 调色板数据不完整")
    palette = np.frombuffer(raw, dtype=sd, count=k * c, offset=2).reshape(k, c).astype(dtype)
    body = raw[entries_end:]

    if submode == PALETTE_PLAIN:
        if len(body) != n:
            raise PxcCorruptionError(
                f"PALETTE 索引长度错误：期望 {n}，实际 {len(body)}"
            )
        indices = np.frombuffer(body, dtype=np.uint8, count=n)
    elif submode == PALETTE_RLE:
        records = _decode_runs(body, np.dtype(np.uint8), 1, n, "PALETTE RLE")
        indices = records["sample"][:, 0]
    else:
        raise PxcCorruptionError(f"未知 PALETTE 子模式: {submode}")

    if indices.size and int(indices.max()) >= k:
        raise PxcCorruptionError("PALETTE 索引越界")
    samples = palette[indices]
    if submode == PALETTE_RLE:
        samples = np.repeat(samples, records["length"].astype(np.intp), axis=0)
    return samples.reshape(h, w, c)


def run_payload(tile: np.ndarray, dtype: np.dtype) -> bytes:
    """按行优先顺序，把 tile 编码为 (u32 长度, 颜色) 序列。"""
    if tile.dtype.kind == "f":
        raise UnsupportedImageError("浮点图像不支持 RUN 模式")
    flat = _flat(tile)
    sd = storage_dtype(dtype)
    n = flat.shape[0]
    if n == 0:
        return b""
    return _encode_runs(flat, pixel_run_starts(flat), sd)


def pixel_run_starts(flat: np.ndarray) -> np.ndarray:
    samples = palette_values(flat)
    same = samples[1:] == samples[:-1]
    return np.concatenate(([0], np.flatnonzero(~same) + 1))


def _run_record_dtype(sample_dtype: np.dtype, channels: int) -> np.dtype:
    return np.dtype([("length", "<u4"), ("sample", sample_dtype, (channels,))])


def _encode_runs(samples: np.ndarray, starts: np.ndarray, dtype: np.dtype) -> bytes:
    records = np.empty(starts.size, dtype=_run_record_dtype(dtype, samples.shape[1]))
    records["length"] = np.diff(starts, append=samples.shape[0])
    records["sample"] = samples[starts]
    return records.tobytes()


def _decode_runs(
    raw: bytes, dtype: np.dtype, channels: int, pixels: int, label: str,
) -> np.ndarray:
    layout = _run_record_dtype(dtype, channels)
    count, remainder = divmod(len(raw), layout.itemsize)
    if remainder:
        raise PxcCorruptionError(f"{label} 数据不完整")
    if count > pixels:
        raise PxcCorruptionError(f"{label} 存在多余数据")
    records = np.frombuffer(raw, dtype=layout)
    lengths = records["length"]
    if np.any(lengths == 0) or int(lengths.sum(dtype=np.uint64)) != pixels:
        raise PxcCorruptionError(f"{label} 行程长度非法")
    return records


def decode_run_payload(
    raw: bytes,
    shape: tuple[int, int, int],
    dtype: np.dtype,
) -> np.ndarray:
    h, w, c = shape
    records = _decode_runs(raw, storage_dtype(dtype), c, h * w, "RUN")
    samples = np.repeat(records["sample"], records["length"].astype(np.intp), axis=0)
    return samples.reshape(shape).astype(dtype, copy=False)

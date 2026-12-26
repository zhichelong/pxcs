"""MED 预测与有符号残差的编码/解码。

编码侧可以完全向量化；解码侧存在“左像素”依赖，只能按像素顺序恢复。
第一版按 tile 独立预测，tile 边界使用可确定的 fallback：
- 左上角：预测 0
- 第一行：用左像素
- 第一列：用上像素
- 其余：MED
"""
from __future__ import annotations

import numpy as np

from .errors import PxcCorruptionError, UnsupportedImageError


def residual_storage_dtype(sample_dtype: np.dtype) -> np.dtype:
    """zigzag 残差的无符号存储类型。"""
    dt = np.dtype(sample_dtype)
    if dt == np.dtype(np.uint8):
        return np.dtype("<u2")
    if dt == np.dtype(np.uint16):
        return np.dtype("<u4")
    if dt == np.dtype(np.int32):
        return np.dtype("<u8")
    raise UnsupportedImageError(f"预测模式不支持样本类型 {sample_dtype}")


def zigzag_encode(values: np.ndarray) -> np.ndarray:
    """有符号 -> 无符号：0,-1,1,-2,2 -> 0,1,2,3,4。"""
    v = values.astype(np.int64, copy=False)
    return np.where(v >= 0, v << 1, ((-v) << 1) - 1)


def zigzag_decode(values: np.ndarray) -> np.ndarray:
    """无符号 -> 有符号，与 zigzag_encode 严格互逆。"""
    u = values.astype(np.uint64, copy=False)
    half = (u >> 1).astype(np.int64)
    return np.where((u & 1) != 0, -(half + 1), half)


def med_predict(tile: np.ndarray) -> np.ndarray:
    """对形状 (H,W,C) 的整数 tile 计算 MED 预测值，返回 int64 数组。

    MED (LOCO-I)：
        a = W, b = N, c = NW
        if c >= max(a,b): p = min(a,b)
        elif c <= min(a,b): p = max(a,b)
        else: p = a + b - c
    """
    return _predict_tile(tile.astype(np.int64, copy=False))


def _med(left: np.ndarray, up: np.ndarray, upper_left: np.ndarray) -> np.ndarray:
    return np.clip(left + up - upper_left, np.minimum(left, up), np.maximum(left, up))


def _predict_tile(samples: np.ndarray) -> np.ndarray:
    if samples.ndim != 3:
        raise ValueError("tile 必须是 (H,W,C)")
    pred = np.empty_like(samples)
    pred[0, 0] = 0
    pred[0, 1:] = samples[0, :-1]
    pred[1:, 0] = samples[:-1, 0]
    pred[1:, 1:] = _med(samples[1:, :-1], samples[:-1, 1:], samples[:-1, :-1])
    return pred


def encode_residuals(tile: np.ndarray) -> tuple[bytes, np.dtype]:
    """返回 zigzag 残差的字节串和所用存储 dtype。"""
    rdtype = residual_storage_dtype(tile.dtype)
    # The wider signed type holds both the predictor's intermediate values
    # and the zigzag code, even at the extremes of the input dtype.
    working_dtype = np.dtype(f"i{rdtype.itemsize}")
    samples = tile.astype(working_dtype)
    pred = _predict_tile(samples)
    np.subtract(samples, pred, out=samples)
    np.left_shift(samples, 1, out=pred)
    np.right_shift(samples, working_dtype.itemsize * 8 - 1, out=samples)
    np.bitwise_xor(pred, samples, out=pred)
    return pred.astype(rdtype, copy=False).tobytes(), rdtype


def decode_residuals(
    raw: bytes,
    shape: tuple[int, int, int],
    sample_dtype: np.dtype,
) -> np.ndarray:
    """从 zigzag 残差字节串恢复 tile。"""
    h, w, c = shape
    rdtype = residual_storage_dtype(sample_dtype)
    expected = h * w * c * rdtype.itemsize
    if len(raw) != expected:
        raise PxcCorruptionError(
            f"预测残差长度错误：期望 {expected}，实际 {len(raw)}"
        )
    u = np.frombuffer(raw, dtype=rdtype, count=h * w * c).reshape(h, w, c)
    info = np.iinfo(sample_dtype)
    if not u.size:
        return np.empty(shape, dtype=sample_dtype)
    if int(u.max()) > 2 * (info.max - info.min):
        raise PxcCorruptionError("预测重建结果超出样本类型范围")
    e = zigzag_decode(u)

    out = np.empty(shape, dtype=np.int64)
    np.cumsum(e[0], axis=0, out=out[0])
    np.cumsum(e[:, 0], axis=0, out=out[:, 0])
    # Left, up and upper-left are all on earlier diagonals. Process each
    # diagonal in one NumPy operation instead of calling NumPy per pixel.
    interior_rows = np.arange(1, h)
    if h > 1 and w > 1:
        for diagonal in range(2, h + w - 1):
            rows = interior_rows[max(0, diagonal - w):diagonal - 1]
            cols = diagonal - rows
            pred = _med(out[rows, cols - 1], out[rows - 1, cols], out[rows - 1, cols - 1])
            out[rows, cols] = pred + e[rows, cols]

    if int(out.min()) < info.min or int(out.max()) > info.max:
        raise PxcCorruptionError("预测重建结果超出样本类型范围")
    return out.astype(sample_dtype)

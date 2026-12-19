"""PXCS 图片编解码。

关键帧：直接复用 PXC 的 tile 编码，把完整 PXC 文件作为 payload。
差分帧：把 (当前像素 - 参考像素) mod 2^n 当成一张“残差图片”，
再交给 PXC 编码。解码时反向相加即可。

这样不需要为 PXCS 重写一套 tile/调色板/16-bit 编解码器，
同时残差图仍然能享受 PXC 的 SOLID/PALETTE/PRED/FILTER 选择。
"""
from __future__ import annotations

import io
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from pxc_core import codec as pxc_codec
from pxc_core.container import build_pxc, parse_pxc_bytes
from pxc_core.codec import decode_image_data, encode_tiles
from pxc_core.i18n import t
from pxc_core.errors import PxcError
from pxc_core.image_io import (
    ImageData,
    canonical_pixel_hash,
    load_image_bytes,
)

from .container import ArchiveEntry
from .meta import decode_image_meta
from .zlibsafe import decompress_bounded


class PxcsImageError(PxcError):
    """图片差分编解码失败。"""


# 这些模式可以做整数模差分；P/I/F 不做（调色板/有符号/浮点语义不适合）。
_DELTA_MODES = {
    "1", "L", "LA", "RGBA", "RGB", "CMYK",
    "I;16", "I;16L", "I;16B",
}


def is_delta_capable(image: ImageData) -> bool:
    return (
        image.mode in _DELTA_MODES
        and image.width > 0
        and image.height > 0
    )


def delta_modulus(mode: str, dtype: np.dtype) -> int:
    if mode == "1":
        return 2
    if dtype == np.dtype(np.uint8):
        return 256
    if dtype == np.dtype(np.uint16):
        return 65536
    raise PxcsImageError(t("codec.mode_no_delta", mode=mode))


def encode_keyframe(image: ImageData, tile_size: int, threads: int = 1) -> bytes:
    """编码为完整 PXC 文件（作为 PXCS 的关键帧 payload）。"""
    payload = encode_tiles(image, tile_size, threads=threads)
    return build_pxc(image, payload, None, tile_size=tile_size)


def encode_webp_lossless(image: ImageData, method: int = 4) -> bytes:
    """把 8-bit RGB/RGBA 图像编码为 WebP lossless（像素精确）。"""
    if image.mode not in {"RGB", "RGBA"}:
        raise PxcsImageError(t("codec.webp_mode", mode=image.mode))
    method = max(0, min(6, int(method)))
    # 不能用 data_to_pillow：它会省略 constant alpha 通道，
    # 导致解出的 RGB/RGBA 模式与原始像素哈希不一致。
    buf = io.BytesIO()
    kwargs = {
        "format": "WEBP",
        "lossless": True,
        "exact": True,
        "method": method,
    }
    if image.icc_profile:
        kwargs["icc_profile"] = image.icc_profile
    if image.exif:
        kwargs["exif"] = image.exif
    if image.xmp:
        kwargs["xmp"] = image.xmp
    Image.fromarray(np.ascontiguousarray(image.data), mode=image.mode).save(
        buf, **kwargs
    )
    return buf.getvalue()


def decode_keyframe(payload: bytes) -> ImageData:
    pxc = parse_pxc_bytes(payload)
    return decode_image_data(pxc)


def make_residual(
    ref: ImageData, current: ImageData, *,
    quant: int = 0, centered: bool = False, hash_pixels: bool = True,
) -> ImageData:
    """Encode differences, retaining the target metadata and channel layout."""
    if ref.mode != current.mode:
        raise PxcsImageError(
            t("codec.mode_mismatch", ref=ref.mode, current=current.mode)
        )
    if ref.width != current.width or ref.height != current.height:
        raise PxcsImageError(t("codec.size_mismatch"))
    if not is_delta_capable(current):
        raise PxcsImageError(t("codec.mode_no_delta", mode=current.mode))

    mod = delta_modulus(current.mode, current.data.dtype)
    if current.mode == "1":
        if quant > 0:
            raise ValueError("quantized residuals require 8-bit sample modes")
        diff = np.bitwise_xor(current.data, ref.data)
    elif current.data.dtype == np.dtype(np.uint8):
        if quant > 0:
            # Compute the true signed difference in slabs. Avoid constructing a
            # modular frame and then re-reading it to recover signed differences.
            diff = np.empty_like(current.data)
            lut = _quant_lut(quant, centered)
            for start in range(0, current.height, 256):
                lines = slice(start, start + 256)
                signed = np.subtract(current.data[lines], ref.data[lines], dtype=np.int16)
                diff[lines] = lut[signed + 255]
        else:
            diff = np.subtract(current.data, ref.data, dtype=np.uint8)
            if centered:
                np.add(diff, 128, out=diff)
    elif current.data.dtype == np.dtype(np.uint16):
        diff = np.subtract(current.data, ref.data, dtype=np.uint16)
    else:
        # 保留通用路径；当前 _DELTA_MODES 不会走到这里。
        diff = (current.data.astype(np.int64) - ref.data.astype(np.int64)) % mod
        diff = diff.astype(current.data.dtype)
    diff = np.ascontiguousarray(diff)

    return ImageData(
        mode=current.mode,
        width=current.width,
        height=current.height,
        data=diff,
        palette=None,
        transparency=current.transparency,
        icc_profile=current.icc_profile,
        exif=current.exif,
        xmp=current.xmp,
        dpi=current.dpi,
        gamma=current.gamma,
        comment=current.comment,
        original_filename=current.original_filename,
        source_format=current.source_format,
        source_ext=current.source_ext,
        source_file_size=current.source_file_size,
        source_file_hash=None,
        source_pixel_hash=None,
        pixel_hash=canonical_pixel_hash(
            current.mode, current.width, current.height, diff
        ) if hash_pixels else b"",
        constant_alpha=None,
    )


def _quant_lut(quant: int, centered: bool = True) -> np.ndarray:
    """Map true signed differences [-255,255] to residual bytes, index = d+255.

    Quantize before reducing modulo 256. Treating the modular difference as a
    signed byte aliases a -255 black/white change to +1 and can lose the entire
    change. Truncating the true difference toward zero keeps each reconstructed
    sample between its reference and target, with absolute error < quant.
    """
    q = max(1, int(quant))
    signed = np.arange(-255, 256, dtype=np.int32)
    quantized = np.sign(signed) * (np.abs(signed) // q * q)
    return ((quantized + (128 if centered else 0)) & 255).astype(np.uint8)


def center_residual(residual: ImageData) -> ImageData:
    """Center byte differences. Binary XOR residuals must stay in {0, 1}."""
    if residual.mode == "1" or residual.data.dtype != np.dtype(np.uint8):
        return residual
    data = residual.data
    if not data.flags.writeable:
        data = data.copy()
    np.add(data, 128, out=data, dtype=np.uint8)
    data = np.ascontiguousarray(data)
    return replace(
        residual,
        data=data,
        pixel_hash=canonical_pixel_hash(
            residual.mode, residual.width, residual.height, data
        ),
    )


def quantize_residual(
    residual: ImageData,
    quant: int,
    *,
    reference: Optional[ImageData] = None,
    centered: bool = True,
) -> ImageData:
    """Quantize true signed sample differences, writing residual bytes in slabs.

    The reference is required for q>0: a bare modular difference is ambiguous.
    Recover the exact target sample before computing its signed difference.
    No full-image int16 temporary is allocated. q=0 is unchanged.
    """
    if quant <= 0 or residual.data.dtype != np.dtype(np.uint8):
        return residual
    if reference is None:
        raise ValueError("quantized residuals require reference samples")
    if reference.mode != residual.mode or reference.data.shape != residual.data.shape:
        raise PxcsImageError(t("codec.shape_mismatch"))
    if residual.mode == "1":
        raise ValueError("quantized residuals require 8-bit sample modes")
    lut = _quant_lut(quant, centered)
    data = residual.data
    if not data.flags.writeable:
        data = data.copy()
    for start in range(0, data.shape[0], 256):
        slab = data[start:start + 256]
        ref = reference.data[start:start + 256]
        target = np.add(ref, slab, dtype=np.uint8)
        signed = np.subtract(target, ref, dtype=np.int16)
        slab[...] = lut[signed + 255]
    return replace(
        residual,
        data=data,
        pixel_hash=canonical_pixel_hash(
            residual.mode, residual.width, residual.height, data
        ),
    )


def apply_residual(ref: ImageData, residual: ImageData, centered: bool) -> np.ndarray:
    """把差分样本加回参考图；centered 表示残差以 128 为中心。"""
    if residual.mode == "1":
        return np.bitwise_xor(ref.data, residual.data)
    if residual.data.dtype == np.dtype(np.uint8):
        data = np.add(ref.data, residual.data, dtype=np.uint8)
        if centered:
            # 等价于 ref + (centered - 128)，在 mod 256 下。
            np.subtract(data, 128, out=data, dtype=np.uint8)
        return data
    if residual.data.dtype == np.dtype(np.uint16):
        return np.add(ref.data, residual.data, dtype=np.uint16)
    mod = delta_modulus(residual.mode, residual.data.dtype)
    data = (
        ref.data.astype(np.int64) + residual.data.astype(np.int64)
    ) % mod
    return data.astype(residual.data.dtype)


def encode_residual(
    ref: ImageData,
    current: ImageData,
    tile_size: int,
    threads: int = 1,
    *,
    quant: int = 0,
    centered: bool = False,
) -> bytes:
    residual = make_residual(ref, current, quant=quant, centered=centered)
    return encode_keyframe(residual, tile_size, threads=threads)


def _lossless_preview(current: ImageData) -> ImageData:
    if current.pixel_hash:
        return current
    return replace(current, pixel_hash=canonical_pixel_hash(
        current.mode, current.width, current.height, current.data
    ))


def encode_residual_with_preview(
    ref: ImageData,
    current: ImageData,
    tile_size: int,
    threads: int = 1,
    *,
    quant: int = 0,
    centered: bool = True,
) -> tuple[bytes, ImageData]:
    """编码残差，并返回重建出的近似图。

    有损量化时，归档能重建的是 quantize 后的近似像素；把该近似图写进
    index 的哈希，verify 才能校验“归档内部自洽”。参考树里子节点必须拿
    这张近似图当参考——拿原始像素会让每一层的量化误差各自独立累加，
    解码结果与记录的哈希对不上。
    """
    residual = make_residual(ref, current, quant=quant, centered=centered)
    payload = encode_keyframe(residual, tile_size, threads=threads)

    if quant <= 0:
        # Modular lossless residuals reconstruct exactly the current pixels.
        # Keep their existing validated hash and avoid a full-frame allocation.
        return payload, _lossless_preview(current)
    approx_data = apply_residual(ref, residual, centered)
    approx = replace(
        current,
        data=np.ascontiguousarray(approx_data),
        pixel_hash=canonical_pixel_hash(
            current.mode, current.width, current.height, approx_data
        ),
    )
    return payload, approx


def encode_zlib_residual(
    ref: ImageData,
    current: ImageData,
    *,
    quant: int = 16,
    level: int = 6,
    centered: bool = True,
    min_zero_fraction: float = 0.0,
) -> tuple[bytes, ImageData]:
    """快速残差路径：居中/量化后直接 zlib 压缩整张残差数组。

    q=16 的残差大部分是 128，zlib 通常比 PXC tile 快 10 倍以上，
    体积只大 20–40%。JPEG 差分优先用它；像素无损残差仍走 PXC。

    只支持 8-bit：``decode_zlib_residual`` 按 uint8 解码，16-bit 残差用这个
    编码器会写出"能创建、解不开"的归档。这里直接拒绝，让调用方回退 PXC。
    """
    if current.data.dtype != np.dtype(np.uint8):
        raise PxcsImageError(t("codec.zlib_dtype", dtype=str(current.data.dtype)))
    residual = make_residual(
        ref, current, quant=quant, centered=centered, hash_pixels=False
    )
    if min_zero_fraction > 0 and quant > 0:
        # 残差太“密”时 zlib 会非常慢，而且体积往往大于源文件；
        # 直接拒绝，让调用方回退 raw。测试本数据：稀疏组零比例 0.8–0.99，
        # 内容差异大的组会低很多。
        zero = float(np.mean(residual.data == (128 if centered else 0)))
        if zero < float(min_zero_fraction):
            raise PxcsImageError(
                t(
                    "codec.zero_fraction",
                    zero=f"{zero:.3f}",
                    minimum=f"{float(min_zero_fraction):.3f}",
                )
            )
    # memoryview 走缓冲协议，省掉 tobytes() 的整图副本。
    payload = zlib.compress(
        memoryview(residual.data), max(1, min(9, int(level)))
    )
    if quant <= 0:
        return payload, _lossless_preview(current)
    approx_data = apply_residual(ref, residual, centered)
    approx = replace(
        current,
        data=np.ascontiguousarray(approx_data),
        pixel_hash=canonical_pixel_hash(
            current.mode, current.width, current.height, approx_data
        ),
    )
    return payload, approx


def decode_zlib_residual(
    payload: bytes,
    entry: ArchiveEntry,
    ref: ImageData,
) -> ImageData:
    """解 zlib 残差。

    残差数组的 dtype 固定为 uint8（``encode_zlib_residual`` 只接受 8-bit），
    所以这里先用参考图的通道数算出精确长度，再交给有界解压——旧实现在
    长度校验之前就 ``zlib.decompress`` 了整块数据，炸弹可以直接吃掉内存。
    """
    if ref is None:
        raise PxcsImageError(t("codec.residual_without_ref"))
    if ref.mode != entry.mode:
        raise PxcsImageError(
            t("codec.mode_mismatch", ref=ref.mode, current=entry.mode)
        )
    if entry.width <= 0 or entry.height <= 0:
        raise PxcsImageError(
            t("codec.zlib_length", expected=0, actual=0)
        )
    channels = ref.channels
    shape = (entry.height, entry.width, channels)
    if ref.data.shape != shape:
        raise PxcsImageError(t("codec.shape_mismatch"))
    expected = entry.width * entry.height * channels
    raw = decompress_bounded(
        payload, limit=expected, expected=expected, label=entry.path
    )
    # 不解码时不需要写权限：分块压缩的输出本来就是只读的，
    # 省掉一份整图复制（大图残差能省几十 MB）。
    data = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
    residual = ImageData(
        mode=entry.mode,
        width=entry.width,
        height=entry.height,
        data=data,
        **decode_image_meta(entry.meta),
    )
    return reconstruct_image(ref, residual, entry)


def reconstruct_image(
    ref: ImageData,
    residual: ImageData,
    entry: ArchiveEntry,
) -> ImageData:
    """把残差图加回参考图，恢复目标 ImageData。"""
    if ref.mode != residual.mode or ref.data.shape != residual.data.shape:
        raise PxcsImageError(t("codec.shape_mismatch"))
    data = apply_residual(ref, residual, bool(entry.centered))
    data = np.ascontiguousarray(data)
    actual_hash = canonical_pixel_hash(
        residual.mode, residual.width, residual.height, data
    )
    if entry.pixel_sha256 and actual_hash.hex() != entry.pixel_sha256:
        raise PxcsImageError(t("codec.restore_hash", path=entry.path))

    target = ImageData(
        mode=residual.mode,
        width=residual.width,
        height=residual.height,
        data=data,
        palette=residual.palette,
        transparency=residual.transparency,
        icc_profile=residual.icc_profile,
        exif=residual.exif,
        xmp=residual.xmp,
        dpi=residual.dpi,
        gamma=residual.gamma,
        comment=residual.comment,
        original_filename=Path(entry.path).name,
        source_format=residual.source_format or entry.format,
        source_ext=residual.source_ext or entry.ext,
        source_file_size=entry.size,
        source_file_hash=(
            bytes.fromhex(entry.source_sha256) if entry.source_sha256 else None
        ),
        source_pixel_hash=None,
        pixel_hash=actual_hash,
        constant_alpha=entry.constant_alpha,
    )
    return target


def load_raw_image(payload: bytes, entry: ArchiveEntry) -> ImageData:
    return load_image_bytes(
        payload,
        Path(entry.path).name,
        source_file_hash=(
            bytes.fromhex(entry.source_sha256) if entry.source_sha256 else None
        ),
        source_file_size=entry.size,
        source_format=entry.format or None,
        compute_source_pixel_hash=False,
    )


def sample_score(ref: ImageData, current: ImageData) -> tuple[float, float]:
    """快速估计相似度，返回 (变化通道比例, 平均绝对差)。"""
    if ref.data.shape != current.data.shape or ref.data.dtype != current.data.dtype:
        return 1.0, 1e9
    h, w = current.data.shape[:2]
    step = max(1, min(h, w) // 64)
    a = ref.data[::step, ::step].astype(np.int32)
    b = current.data[::step, ::step].astype(np.int32)
    if a.size == 0:
        return 1.0, 1e9
    d = b - a
    changed = float(np.mean(np.any(d != 0, axis=2)))
    mean_abs = float(np.mean(np.abs(d)))
    return changed, mean_abs


def make_thumbnail(image: ImageData, size: int = 32) -> np.ndarray:
    """生成用于跨图候选搜索的小缩略图（RGB uint8）。

    只用于选参考，不参与最终像素；P 模式不参与差分，因此这里不追求
    调色板颜色的精确性。
    """
    h, w = image.data.shape[:2]
    step = max(1, min(h, w) // max(1, size))
    a = image.data[::step, ::step]
    channels = a.shape[2]
    if channels == 1:
        a = np.repeat(a, 3, axis=2)
    elif channels == 2:
        a = np.repeat(a[..., :1], 3, axis=2)
    else:
        a = a[..., :3]
    if a.dtype == np.dtype(np.uint16):
        a = (a.astype(np.uint32) >> 8).clip(0, 255)
    elif a.dtype == np.dtype(np.int32):
        a = np.clip(a, 0, 255)
    elif a.dtype == np.dtype(np.float32):
        a = np.clip(a, 0, 255)
    return np.ascontiguousarray(a.astype(np.uint8))


def thumbnail_score(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if a.shape != b.shape or a.dtype != b.dtype:
        return 1.0, 1e9
    d = b.astype(np.int32) - a.astype(np.int32)
    changed = float(np.mean(np.any(d != 0, axis=2)))
    mean_abs = float(np.mean(np.abs(d)))
    return changed, mean_abs


def set_zlib_level(level: int) -> None:
    pxc_codec.ZLIB_LEVEL = max(1, min(9, int(level)))


def _expand_ref_to_mode(
    ref: ImageData, mode: str, constant_alpha: Optional[int]
) -> ImageData:
    """把 RGB 参考图补成 RGBA，供跨 mode 的无损差分使用。

    只有“当前条目是 RGBA、参考图是 RGB、且当前 alpha 是常数”时才安全：
    alpha 平面由常数补出，像素哈希与解码端一致。其它组合原样返回，
    让下游的 shape/mode 校验照常报错。
    """
    if ref.mode == mode:
        return ref
    if mode == "RGBA" and ref.mode == "RGB" and constant_alpha is not None:
        alpha = np.full(
            (ref.height, ref.width, 1), int(constant_alpha), dtype=ref.data.dtype
        )
        data = np.ascontiguousarray(np.concatenate([ref.data, alpha], axis=2))
        return replace(
            ref,
            mode="RGBA",
            data=data,
            constant_alpha=int(constant_alpha),
            pixel_hash=canonical_pixel_hash("RGBA", ref.width, ref.height, data),
        )
    return ref

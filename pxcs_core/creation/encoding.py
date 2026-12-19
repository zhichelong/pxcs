"""Worker-local keyframe and residual encoding; no archive mutations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
from pxc_core.config import MODE_SPECS
from pxc_core.errors import PxcError
from pxc_core.image_io import ImageData, load_image
from pxc_core.utils import crc32, sha256_bytes
from .. import jxl
from ..codec import encode_keyframe, encode_residual_with_preview, encode_webp_lossless
from ..format import (
    CODEC_PXC,
    CODEC_PXC_RESIDUAL,
    CODEC_WEBP_LOSSLESS,
    CODEC_RAW,
    CODEC_JXL_LOSSLESS,
    CODEC_JPEGXL,
    CODEC_STORE,
    CODEC_ZLIB_RESIDUAL,
)

from ..models import CreateOptions, WorkItem
from ..scan import _RAW_IMAGE_FORMATS, _LOSSLESS_FORMATS

from ..limits import MemoryBudget, estimate_raw_lease, estimate_working_set

from ..meta import encode_image_meta
from ..codec import encode_zlib_residual
from .types import _Result


def _null_lease():
    """没有内存预算时的空上下文管理器。"""
    import contextlib

    return contextlib.nullcontext()


def _compare_stats(ref: np.ndarray, approx: np.ndarray) -> tuple[int, float]:
    """分块算 max|diff| 与 PSNR；不额外分配整图临时数组。"""
    import math

    rows = 256
    height = min(ref.shape[0], approx.shape[0])
    max_error = 0
    sse = 0.0
    count = 0
    for start in range(0, height, rows):
        a = ref[start:start + rows].astype(np.int32)
        b = approx[start:start + rows].astype(np.int32)
        d = a - b
        if d.size:
            max_error = max(max_error, int(np.abs(d).max()))
            sse += float(np.square(d).sum())
            count += d.size
    if count == 0:
        return max_error, 0.0
    mse = sse / count
    psnr = float("inf") if mse <= 0 else 10.0 * math.log10(255.0 * 255.0 / mse)
    return max_error, psnr


def _image_sha(image: ImageData) -> str:
    if image.source_file_hash:
        return image.source_file_hash.hex()
    return ""


def _raw_result(
    item: WorkItem,
    *,
    codec: str,
    payload: bytes,
    reason: str,
    image: Optional[ImageData] = None,
    keep_image: bool = False,
    source_sha: Optional[str] = None,
    image_format: Optional[str] = None,
) -> _Result:
    """构造 raw/store 结果。

    image 为 None 时不解码，尺寸/模式取自扫描阶段的 header 探测结果
    （probe），因此调用方可以完全没有 ImageData。此时 pixel_sha256 为空，
    verify 走字节级 SHA-256 校验（payload 就是源文件字节，等价性已完整覆盖）。
    """
    src_path = item.source.path
    src_size = item.source.path.stat().st_size
    if image is not None:
        source_sha = _image_sha(image)
        fmt = (image.source_format or "").upper()
        constant_alpha = image.constant_alpha
        width, height, mode = image.width, image.height, image.mode
    else:
        if not source_sha:
            source_sha = sha256_bytes(payload).hex()
        fmt = (image_format or "").upper()
        constant_alpha = None
        width = item.probe.width if item.probe else 0
        height = item.probe.height if item.probe else 0
        mode = item.probe.mode if item.probe else ""
    raw_crc = crc32(payload) if codec in {CODEC_RAW, CODEC_STORE} else 0
    if codec == CODEC_RAW:
        packed = jxl.pack(payload)
        if packed is not None:
            # 体积变小才换编码器；raw_crc 仍然按原始字节记录。
            payload, codec = packed, CODEC_JPEGXL
    return _Result(
        item=item,
        payload=payload,
        codec=codec,
        kind="image",
        reason=reason,
        source_sha=source_sha,
        raw_crc=raw_crc,
        image_format=fmt,
        constant_alpha=constant_alpha,
        width=width,
        height=height,
        mode=mode,
        image=image if keep_image else None,
    )


def _lease_bytes(item: WorkItem, kind: str) -> int:
    """按扫描阶段拿到的图片头估算这个任务要占多少内存。"""
    probe = item.probe
    if probe is not None and probe.width > 0 and probe.height > 0:
        spec = MODE_SPECS.get(probe.mode, {})
        channels = int(spec.get("channels", 3) or 3)
        sample_bytes = 2 if probe.mode.startswith("I;16") else (
            4 if probe.mode in {"I", "F"} else 1
        )
        return estimate_working_set(
            probe.width, probe.height, channels, sample_bytes, kind=kind
        )
    try:
        return estimate_raw_lease(item.source.path.stat().st_size)
    except OSError:
        return estimate_raw_lease(0)


def _read_raw_result(item: WorkItem, reason: str = "raw") -> _Result:
    """读原始字节兜底。

    文件读不到时返回带 ``error`` 的结果而不是抛异常：单个文件不可读不应
    让整次归档作废（这是 1290 张、几分钟任务的最后防线）。
    """
    try:
        payload = item.source.path.read_bytes()
    except OSError as exc:
        return _Result(item=item, error=f"{type(exc).__name__}: {exc}")
    try:
        image = load_image(
            item.source.path,
            compute_file_hash=True,
            compute_source_pixel_hash=False,
        )
    except PxcError:
        image = None
    return _raw_result(item, codec=CODEC_RAW, payload=payload, reason=reason, image=image)


def _encode_key(
    item: WorkItem,
    opts: CreateOptions,
    need_image: bool = True,
    budget: Optional[MemoryBudget] = None,
) -> _Result:
    """编码组 key；任何 I/O 失败都转成 ``_Result.error``，不抛异常。"""
    try:
        return _encode_key_impl(item, opts, need_image, budget)
    except (PxcError, OSError, MemoryError) as exc:
        return _Result(item=item, error=f"{type(exc).__name__}: {exc}")


def _encode_key_impl(
    item: WorkItem,
    opts: CreateOptions,
    need_image: bool = True,
    budget: Optional[MemoryBudget] = None,
) -> _Result:
    """按内存预算记账后调用实际编码。"""
    lease = (
        budget.lease(_lease_bytes(item, "key")) if budget is not None
        else _null_lease()
    )
    with lease:
        return _encode_key_body(item, opts, need_image)


_JPEG_FORMATS = {"JPEG", "JPG"}
_WEBP_MAX_DIMENSION = 16383


def _pixel_keyframe(
    image: ImageData, opts: CreateOptions, source_size: int, *, threads: int = 1,
) -> tuple[Optional[bytes], str]:
    source_format = image.source_format.upper()
    jpeg_exact = opts.jpeg_pixel_lossless and source_format in _JPEG_FORMATS
    webp_candidate = (
        opts.keyframe_codec in {"auto", "webp"} and image.mode in {"RGB", "RGBA"}
        and (source_format in _LOSSLESS_FORMATS or jpeg_exact)
    )
    if (
        webp_candidate and not image.transparency
        and max(image.width, image.height) <= _WEBP_MAX_DIMENSION
    ):
        try:
            return encode_webp_lossless(image, method=opts.webp_method), CODEC_WEBP_LOSSLESS
        except (PxcError, ValueError, OSError):
            # PNG falls through to JXL. Other formats retain their original-byte path.
            pass
        except MemoryError:
            # After an allocation failure, avoid running another large encoder.
            return None, CODEC_RAW
    if source_format == "PNG" and (webp_candidate or opts.keyframe_codec == "jxl"):
        blob = jxl.pack_pixels(image.data, limit=source_size) if opts.jpegxl else None
        return (blob, CODEC_JXL_LOSSLESS) if blob is not None else (None, CODEC_RAW)
    if webp_candidate:
        return None, CODEC_RAW
    return encode_keyframe(image, opts.tile_size, threads=threads), CODEC_PXC


def _encode_key_body(
    item: WorkItem,
    opts: CreateOptions,
    need_image: bool = True,
) -> _Result:
    """加载并编码组 key。JPEG 直接保留原始字节。

    ``need_image=False`` 且确定走 raw 直通时，跳过完整解码。raw 直通存的就是
    源文件字节，字节级 SHA-256 已完整覆盖完整性；解码这一步只为确认"能解出
    像素"并取得 constant_alpha，对 raw 条目的重建没有作用，却要占掉这类归档
    创建耗时的四成以上。需要恢复原先的完整校验时用 ``CreateOptions.decode_raw``。
    """
    src_path = item.source.path
    src_size = src_path.stat().st_size
    probe = item.probe
    probed_format = (probe.format or "").upper() if probe else ""
    probed_ready = bool(
        probe is not None
        and probe.width > 0
        and probe.height > 0
        and bool(probe.mode)
    )
    will_passthrough = opts.algorithm == "passthrough" or (
        opts.algorithm == "auto" and probed_format in _RAW_IMAGE_FORMATS
        and not (opts.jpeg_pixel_lossless and probed_format in _JPEG_FORMATS)
    )
    if (
        will_passthrough
        and probed_ready
        and not need_image
        and not opts.decode_raw
    ):
        raw = src_path.read_bytes()
        return _raw_result(
            item,
            codec=CODEC_RAW,
            payload=raw,
            reason="key_lossy_passthrough",
            image_format=probed_format,
        )

    try:
        image = load_image(
            src_path,
            compute_file_hash=True,
            compute_source_pixel_hash=False,
        )
    except PxcError as exc:
        raw = src_path.read_bytes()
        return _raw_result(item, codec=CODEC_RAW, payload=raw, reason=f"decode_error: {exc}")

    src_format = (image.source_format or "").upper()
    prefer_raw = (
        opts.algorithm == "passthrough"
        or (opts.algorithm == "auto" and src_format in _RAW_IMAGE_FORMATS)
    )
    if prefer_raw and not (opts.jpeg_pixel_lossless and src_format in _JPEG_FORMATS):
        raw = src_path.read_bytes()
        return _raw_result(
            item,
            codec=CODEC_RAW,
            payload=raw,
            reason="key_lossy_passthrough",
            image=image,
            keep_image=True,
        )

    try:
        payload, codec = _pixel_keyframe(image, opts, src_size)
    except (PxcError, ValueError, OSError) as exc:
        raw = src_path.read_bytes()
        return _raw_result(
            item,
            codec=CODEC_RAW,
            payload=raw,
            reason=f"key_encode_error: {exc}",
            image=image,
            keep_image=True,
        )

    jpeg_exact = opts.jpeg_pixel_lossless and src_format in _JPEG_FORMATS
    if jpeg_exact or payload is None or (
        opts.algorithm == "auto" and src_size > 0 and len(payload) >= src_size * 1.02
    ):
        raw = _raw_result(
            item, codec=CODEC_RAW, payload=src_path.read_bytes(),
            reason="key_original_candidate" if jpeg_exact else "key_pixel_fallback",
            image=image, keep_image=True,
        )
        if payload is None or len(raw.payload) <= len(payload) or not jpeg_exact:
            return raw

    return _Result(
        item=item,
        payload=payload,
        codec=codec,
        kind="image",
        reason="key",
        meta=encode_image_meta(image) if codec == CODEC_JXL_LOSSLESS else None,
        approx_hash=image.pixel_hash.hex(),
        source_sha=_image_sha(image),
        image_format=src_format,
        constant_alpha=image.constant_alpha,
        width=image.width,
        height=image.height,
        mode=image.mode,
        image=image,
    )


@dataclass(frozen=True)
class _DeltaRef:
    """差分参考帧。

    ``image`` 非空时直接用常驻像素（key 帧）；否则由 worker 在 ``path``
    上按需解码。组内参考树里，非 key 的父节点只有少数子节点，重复解码
    一张图比让整棵树常驻内存划算得多。
    """

    path: Optional[Path] = None
    image: Optional[ImageData] = None

    def resolve(self) -> Optional[ImageData]:
        if self.image is not None:
            return self.image
        if self.path is None:
            return None
        return load_image(
            self.path,
            compute_file_hash=False,
            compute_source_pixel_hash=False,
        )


def _encode_delta(
    ref: _DeltaRef,
    item: WorkItem,
    opts: CreateOptions,
    budget: Optional[MemoryBudget] = None,
    keep_image: bool = False,
) -> _Result:
    """编码差分；任何 I/O 失败都转成 ``_Result.error``，不抛异常。"""
    try:
        return _encode_delta_impl(ref, item, opts, budget, keep_image)
    except (PxcError, OSError, MemoryError) as exc:
        return _Result(item=item, error=f"{type(exc).__name__}: {exc}")


def _encode_delta_impl(
    ref: _DeltaRef,
    item: WorkItem,
    opts: CreateOptions,
    budget: Optional[MemoryBudget] = None,
    keep_image: bool = False,
) -> _Result:
    """按内存预算记账后调用实际编码。"""
    lease = (
        budget.lease(_lease_bytes(item, "delta")) if budget is not None
        else _null_lease()
    )
    with lease:
        ref_image = ref.resolve()
        if ref_image is None:
            try:
                raw = item.source.path.read_bytes()
            except OSError as exc:
                return _Result(item=item, error=f"{type(exc).__name__}: {exc}")
            return _raw_result(
                item, codec=CODEC_RAW, payload=raw, reason="delta_ref_unavailable"
            )
        # entry id 只在写条目时才确定，编码阶段只用到像素，这里传 0 占位。
        return _encode_delta_body(ref_image, 0, item, opts, keep_image)


def _encode_delta_body(
    key_image: Optional[ImageData],
    key_id: int,
    item: WorkItem,
    opts: CreateOptions,
    keep_image: bool = False,
) -> _Result:
    """在 worker 中把一张图编码成 key 的残差；失败/不划算时回退 raw。"""
    src_path = item.source.path
    src_size = src_path.stat().st_size
    try:
        image = load_image(
            src_path,
            compute_file_hash=True,
            compute_source_pixel_hash=False,
        )
    except PxcError as exc:
        try:
            raw = src_path.read_bytes()
        except OSError as read_exc:
            return _Result(item=item, error=f"{exc}; read: {read_exc}")
        return _raw_result(item, codec=CODEC_RAW, payload=raw, reason=f"decode_error: {exc}")

    src_format = (image.source_format or "").upper()
    prefer_raw = (
        opts.algorithm == "passthrough"
        or (opts.algorithm == "auto" and src_format in _RAW_IMAGE_FORMATS)
    )
    if (
        key_image is None
        or key_id < 0
        or opts.reference == "none"
        or opts.algorithm == "passthrough"
        or not _delta_capable(image)
    ):
        return _raw_result(
            item, codec=CODEC_RAW, payload=src_path.read_bytes(),
            reason="delta_not_allowed", image=image, keep_image=keep_image,
        )

    is_lossy_image = src_format in _RAW_IMAGE_FORMATS and (
        item.probe.lossy if item.probe is not None else True
    )
    quant_base = (
        int(opts.delta_quant)
        if is_lossy_image and image.data.dtype == np.dtype(np.uint8)
        else 0
    )
    if opts.jpeg_pixel_lossless and src_format in _JPEG_FORMATS:
        quant_values = [0]
    elif opts.quant_list:
        # 显式档位只对有损 8-bit 源生效；无损源永远只有 q=0。
        quant_values = (
            [int(q) for q in opts.quant_list]
            if is_lossy_image and image.data.dtype == np.dtype(np.uint8)
            else [0]
        )
    else:
        quant_values = [quant_base]
        if quant_base > 0 and opts.delta_quant_max > quant_base:
            quant_values.append(int(opts.delta_quant_max))

    best_payload: Optional[bytes] = None
    best_hash = ""
    best_approx: Optional[ImageData] = None
    best_quant = 0
    best_codec = CODEC_PXC_RESIDUAL
    for quant in quant_values:
        try:
            use_zlib = image.data.dtype == np.dtype(np.uint8) and (
                opts.residual_codec == "zlib" or (
                    opts.residual_codec != "pxc" and quant > 0
                )
            )
            if use_zlib:
                # q>0 的残差大部分是 128，zlib 比 PXC tile 快一个数量级，
                # 体积通常只大 20–40%，是 JPEG 差分更实用的默认路径。
                payload, approx = encode_zlib_residual(
                    key_image,
                    image,
                    quant=quant,
                    level=opts.zlib_level,
                    centered=True,
                    min_zero_fraction=opts.residual_min_zero_fraction,
                )
                codec = CODEC_ZLIB_RESIDUAL
            else:
                payload, approx = encode_residual_with_preview(
                    key_image,
                    image,
                    opts.tile_size,
                    threads=1,
                    quant=quant,
                    centered=True,
                )
                codec = CODEC_PXC_RESIDUAL
        except (PxcError, ValueError, MemoryError):
            continue
        if best_payload is None or len(payload) < len(best_payload):
            best_payload = payload
            best_hash = approx.pixel_hash.hex()
            best_approx = approx
            best_quant = quant
            best_codec = codec
        # 显式档位要求"都试一遍再选最小"；默认走自适应时才提前收手省时间。
        if not opts.quant_list and (src_size <= 0 or len(payload) < src_size * 0.98):
            break

    jpeg_exact = opts.jpeg_pixel_lossless and src_format in _JPEG_FORMATS
    if jpeg_exact or best_payload is None or (src_size > 0 and len(best_payload) >= src_size * 0.98):
        raw = _raw_result(
            item,
            codec=CODEC_RAW,
            payload=src_path.read_bytes(),
            reason="residual_original_candidate" if jpeg_exact else "residual_larger_than_source",
            image=image,
            keep_image=keep_image,
        )
        if best_payload is None or len(raw.payload) <= len(best_payload) or not jpeg_exact:
            return raw

    max_error = 0
    psnr = 0.0
    if (
        best_quant > 0
        and best_approx is not None
        and (opts.report_quality or opts.quant_list)
    ):
        max_error, psnr = _compare_stats(image.data, best_approx.data)

    return _Result(
        item=item,
        payload=best_payload,
        codec=best_codec,
        kind="image",
        reason="residual_lossy" if best_quant > 0 else "residual",
        quant=best_quant,
        centered=True,
        lossy=bool(best_quant > 0),
        approx_hash=best_hash,
        source_sha=_image_sha(image),
        image_format=src_format,
        constant_alpha=image.constant_alpha,
        width=image.width,
        height=image.height,
        mode=image.mode,
        # 子节点差分要用“解码时会得到的像素”；有损量化下它和原始像素不同。
        image=best_approx if keep_image else None,
        max_error=max_error,
        psnr=psnr,
        meta=(
            encode_image_meta(image)
            if best_codec == CODEC_ZLIB_RESIDUAL
            else None
        ),
    )


def _delta_capable(image: ImageData) -> bool:
    return (
        image.mode in {"1", "L", "LA", "RGBA", "RGB", "CMYK", "I;16", "I;16L", "I;16B"}
        and image.width > 0
        and image.height > 0
    )

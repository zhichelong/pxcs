"""Validate creation options and select the creation engine."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Optional
from pxc_core.i18n import t
from ..container import PxcsFormatError

from ..models import CreateOptions, CreateStats


def create_archive(
    output: Path,
    inputs: Iterable[str],
    options: Optional[CreateOptions] = None,
) -> CreateStats:
    opts = options or CreateOptions()
    if opts.algorithm not in {"auto", "pixel", "passthrough"}:
        raise PxcsFormatError(t("archive.option_algorithm", value=opts.algorithm))
    if opts.reference not in {"auto", "chain", "anchor", "none"}:
        raise PxcsFormatError(t("archive.option_reference", value=opts.reference))
    if opts.similarity_method not in {"adaptive", "legacy"}:
        raise PxcsFormatError(t("archive.option_similarity"))
    if not 32 <= opts.similarity_size <= 256:
        raise PxcsFormatError(t("archive.option_similarity_size"))
    if not 0.0 < opts.similarity_match <= 1.0:
        raise PxcsFormatError(t("archive.option_similarity_match"))
    if not 0 <= opts.similarity_tolerance <= 32:
        raise PxcsFormatError(t("archive.option_similarity_tolerance"))
    if opts.group_mode == "natural" and opts.similarity_method != "legacy":
        # The legacy natural engine has its own search path; do not imply it
        # implements adaptive grouped selection.
        from dataclasses import replace
        opts = replace(opts, similarity_method="legacy")
    if opts.jpeg_pixel_lossless and opts.group_mode == "natural":
        raise PxcsFormatError(t("archive.jpeg_lossless_group"))
    if opts.group_mode not in {"resolution", "regex", "natural"}:
        raise PxcsFormatError(t("archive.option_group_mode", value=opts.group_mode))
    if not (0 <= opts.delta_quant <= 255):
        raise PxcsFormatError(t("archive.option_delta_quant"))
    if not (0 <= opts.delta_quant_max <= 255):
        raise PxcsFormatError(t("archive.option_delta_quant_max"))
    if opts.quant_list:
        if len(opts.quant_list) > 8:
            raise PxcsFormatError(t("archive.option_quant_list"))
        for value in opts.quant_list:
            if not (0 <= int(value) <= 255):
                raise PxcsFormatError(t("archive.option_quant_list"))
    if opts.key_ref_scope not in {"folder", "resolution", "off"}:
        raise PxcsFormatError(t("archive.option_key_ref_scope"))
    if not (0.0 <= float(opts.key_ref_distance) <= 64.0):
        raise PxcsFormatError(t("archive.option_key_ref_distance"))
    if not (0.1 <= float(opts.key_ref_min_saving) <= 1.0):
        raise PxcsFormatError(t("archive.option_key_ref_saving"))
    if opts.residual_codec not in {"auto", "zlib", "pxc"}:
        raise PxcsFormatError(t("archive.option_residual_codec"))
    if not (0.0 <= opts.residual_min_zero_fraction <= 1.0):
        raise PxcsFormatError(t("archive.option_residual_min_zero"))
    if not (0 <= opts.tree_depth <= 255):
        raise PxcsFormatError(t("archive.option_tree_depth"))
    if opts.group_mode == "regex":
        try:
            re.compile(opts.group_regex)
        except re.error as exc:
            raise PxcsFormatError(
                t("archive.group_regex_invalid", regex=opts.group_regex, reason=exc)
            ) from exc
        if opts.group_regex_fallback not in {"resolution", "singleton", "error"}:
            raise PxcsFormatError(t("archive.option_group_fallback"))
    if opts.parallel_groups < 0:
        raise PxcsFormatError(t("archive.option_parallel_groups"))
    if opts.keyframe_codec not in {"auto", "pxc", "webp", "jxl"}:
        raise PxcsFormatError(t("archive.option_keyframe_codec", value=opts.keyframe_codec))
    if not (0 <= opts.webp_method <= 6):
        raise PxcsFormatError(t("archive.option_webp_method"))
    if opts.tile_size < 8 or opts.tile_size > 1024:
        raise PxcsFormatError(t("archive.option_tile_size"))
    if opts.keyframe_interval < 0:
        raise PxcsFormatError(t("archive.option_keyframe_interval"))
    if opts.search_window < 0:
        raise PxcsFormatError(t("archive.option_search_window"))
    if opts.volume_size is not None:
        from ..volumes import MIN_VOLUME_SIZE

        if int(opts.volume_size) < MIN_VOLUME_SIZE:
            raise PxcsFormatError(
                t("volume.too_small", value=int(opts.volume_size), minimum=MIN_VOLUME_SIZE)
            )
    if opts.password is not None and not str(opts.password):
        raise PxcsFormatError(t("crypto.password_empty"))
    if opts.kdf not in {"auto", "argon2id", "scrypt"}:
        raise PxcsFormatError(t("crypto.unknown_kdf_name", name=opts.kdf))
    from .. import jxl as _jxl
    from ..limits import resolve_threads

    _jxl.set_enabled(bool(getattr(opts, "jpegxl", True)))
    threads = resolve_threads(opts.threads)

    if opts.group_mode in {"resolution", "regex"}:
        # 分组模式：按组并行；natural 模式继续使用下面的逐张相似度搜索。
        from .grouped import create_grouped_archive
        return create_grouped_archive(output, inputs, opts)

    from .natural import create_natural_archive
    return create_natural_archive(output, inputs, opts)

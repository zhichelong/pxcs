"""Source discovery, image probes, and initial grouping."""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional
from PIL import Image
from pxc_core.config import MODE_SPECS
from pxc_core.i18n import t
from pxc_core.image_io import is_supported_image_path, png_requires_original
from .container import PxcsFormatError
from .webpinfo import is_lossless_webp
from .paths import SourceFile, natural_key

from .models import ImageProbe, WorkItem


_LOSSLESS_FORMATS = {"PNG", "BMP", "TIFF", "TIF"}
_RAW_IMAGE_FORMATS = {"JPEG", "JPG", "WEBP"}
_VARIANT_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[_-]p\d+$", re.IGNORECASE)
_PXCS_ARTIFACT_RE = re.compile(r"^.*\.pxcs(?:\.\d{3,})?$", re.IGNORECASE)


def _variant_key(path_text: str) -> str:
    stem = Path(path_text).stem
    match = _VARIANT_SUFFIX_RE.match(stem)
    return match.group("base").casefold() if match else ""


def _is_pxcs_artifact(name: str) -> bool:
    """输入目录里已有的 .pxcs（含分卷）不应再被当成输入。"""
    return bool(_PXCS_ARTIFACT_RE.match(name))


def _is_archive_artifact(name: str, output_name: str) -> bool:
    """判断输入目录里的文件是不是同一个归档的临时文件/旧分卷。"""
    if not name.startswith(output_name):
        return False
    if name == output_name:
        return True
    suffix = name[len(output_name):]
    if not suffix.startswith("."):
        return False
    rest = suffix[1:]
    return rest.isdigit() and len(rest) >= 3 or rest.startswith("tmp-")


def _probe_image(path: Path) -> Optional[ImageProbe]:
    """只读图片头，用于按尺寸/模式分组，不加载整张像素。"""
    if not is_supported_image_path(path):
        return None
    try:
        with Image.open(path) as img:
            if int(getattr(img, "n_frames", 1) or 1) > 1:
                return None
            if bool(getattr(img, "is_animated", False)):
                return None
            if img.mode not in MODE_SPECS:
                return None
            fmt = (img.format or path.suffix.lstrip(".")).upper()
            if fmt == "PNG" and png_requires_original(path):
                return None
            if fmt == "JPG":
                fmt = "JPEG"
            if fmt == "TIF":
                fmt = "TIFF"
            lossy = fmt in _RAW_IMAGE_FORMATS
            if fmt == "WEBP":
                # WebP 既可能是无损也可能是有损：按 RIFF 块判断，不能只看扩展名。
                lossless = is_lossless_webp(path)
                if lossless is not None:
                    lossy = not lossless
            return ImageProbe(
                format=fmt,
                width=int(img.width),
                height=int(img.height),
                mode=str(img.mode),
                lossy=lossy,
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _order_work_items(
    sources: list[SourceFile],
    *,
    group_mode: str = "resolution",
    group_regex: str = r"\d+_p",
    group_regex_fallback: str = "resolution",
    scan_callback: Optional[Callable[[int, int], None]] = None,
) -> list[WorkItem]:
    """按所选模式分组并自然排序。

    resolution：精确 (w,h,mode,lossy) 一组，组内自然序，默认模式。
    regex：文件名命中正则的捕获/匹配串 + 分辨率一组；未命中的每张单独一组。
    natural：保留旧行为，仍按分辨率聚在一起，后续做跨图相似度搜索。
    """
    if group_mode not in {"resolution", "regex", "natural"}:
        raise PxcsFormatError(t("archive.group_mode_unknown", mode=group_mode))
    regex = None
    if group_mode == "regex":
        try:
            regex = re.compile(group_regex)
        except re.error as exc:
            raise PxcsFormatError(
                t("archive.group_regex_invalid", regex=group_regex, reason=exc)
            ) from exc
        if regex.search("") is not None and regex.pattern == "":
            raise PxcsFormatError(t("archive.group_regex_empty"))

    groups: dict[tuple, list[tuple[SourceFile, ImageProbe]]] = defaultdict(list)
    files: list[WorkItem] = []
    regex_hits = 0
    for scan_index, source in enumerate(sources, 1):
        if scan_callback is not None and (
            scan_index == 1 or scan_index % 100 == 0 or scan_index == len(sources)
        ):
            try:
                scan_callback(scan_index, len(sources))
            except Exception:
                pass
        probe = _probe_image(source.path)
        if probe is None:
            files.append(WorkItem(source=source, group_key=("file",), probe=None))
            continue
        if regex is not None:
            match = regex.search(Path(source.rel).stem)
            if match:
                regex_hits += 1
                token = (
                    match.group(1)
                    if regex.groups and match.lastindex
                    else match.group(0)
                )
            else:
                token = None
            if token is None:
                # 未命中的图片不强行合并，避免把不同作品塞进一个 key。
                key = ("regex_none", source.rel, probe.width, probe.height, probe.mode)
            else:
                key = (token, probe.width, probe.height, probe.mode, probe.lossy)
        else:
            key = (probe.lossy, probe.width, probe.height, probe.mode)
        groups[key].append((source, probe))

    if regex is not None and regex_hits == 0:
        if group_regex_fallback == "error":
            raise PxcsFormatError(t("archive.regex_no_match", regex=group_regex))
        if group_regex_fallback == "resolution":
            # 每个文件一个 key 会把 1200 张图变成 1200 组；回退分辨率更安全。
            return _order_work_items(
                sources,
                group_mode="resolution",
                group_regex_fallback=group_regex_fallback,
                scan_callback=scan_callback,
            )

    ordered: list[WorkItem] = []
    for key, members in sorted(
        groups.items(),
        key=lambda kv: (kv[0], -len(kv[1])),
    ):
        for source, probe in sorted(members, key=lambda item: natural_key(item[0].rel)):
            ordered.append(WorkItem(source=source, group_key=key, probe=probe))
    ordered.extend(sorted(files, key=lambda item: natural_key(item.source.rel)))
    return ordered


def _source_ext(path: Path) -> str:
    return path.suffix.lower()


def _source_format(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        return "JPEG"
    if ext == ".tif":
        return "TIFF"
    return ext.lstrip(".").upper()

"""Sampling and size estimates before creating an archive."""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Iterable, Optional
from pxc_core.errors import PxcError
from pxc_core.i18n import t
from .container import ArchiveReader, PxcsFormatError
from .paths import SourceFile, collect_source_files

from .models import CreateOptions, EstimateStats, WorkItem
from .scan import _order_work_items, _is_archive_artifact, _is_pxcs_artifact
from .creation import create_archive


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _count_duplicate_files(sources: list[SourceFile]) -> tuple[int, int]:
    """按 (大小, SHA-256) 精确统计重复；只对同尺寸文件算哈希。"""
    by_size: dict[int, list[SourceFile]] = defaultdict(list)
    for source in sources:
        try:
            by_size[source.path.stat().st_size].append(source)
        except OSError:
            continue
    seen: set[str] = set()
    count = 0
    saved = 0
    for size, group in by_size.items():
        if len(group) < 2:
            continue
        for source in group:
            try:
                digest = _file_sha256(source.path)
            except OSError:
                continue
            if digest in seen:
                count += 1
                saved += size
            else:
                seen.add(digest)
    return count, saved


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return float(ordered[index])


def estimate_archive(
    output: Path,
    inputs: Iterable[str],
    options: Optional["CreateOptions"] = None,
    *,
    sample_bytes: int = 256 * 1024 * 1024,
    sample_files: int = 800,
) -> EstimateStats:
    """创建前分析：数量/分组/重复 + 抽样实际编码后的体积区间。

    优先保留整组，超出预算的组取可容纳的前缀。样本保留原路径和文件名，
    避免改变 regex 分组与跨组引用范围。中心估计按源字节加权，包含容器开销；
    分位范围表示样本差异，不是总体大小的统计置信区间。
    """
    from .limits import resolve_memory_budget, resolve_threads

    opts = options or CreateOptions()
    if sample_bytes <= 0 or sample_files <= 0:
        raise ValueError("sample_bytes and sample_files must be positive")
    input_paths = list(inputs)
    sources = collect_source_files(
        input_paths, recursive=opts.recursive, exclude=output
    )
    sources = [
        item for item in sources
        if not _is_archive_artifact(item.path.name, output.name)
        and not _is_pxcs_artifact(item.path.name)
    ]
    if not sources:
        raise PxcsFormatError(t("paths.no_files"))
    items = _order_work_items(
        sources,
        group_mode=opts.group_mode,
        group_regex=opts.group_regex,
        group_regex_fallback=opts.group_regex_fallback,
    )
    stats = EstimateStats(
        files=len(items),
        images=sum(1 for i in items if i.probe is not None),
        threads=resolve_threads(opts.threads),
        memory_bytes=resolve_memory_budget(opts.memory_limit_mb),
        encryption_ignored=bool(opts.password),
    )
    stats.others = stats.files - stats.images
    stats.original_bytes = sum(i.source.path.stat().st_size for i in items)
    groups: dict[tuple, list[WorkItem]] = defaultdict(list)
    for item in items:
        groups[item.group_key].append(item)
    stats.groups = len({k for k, v in groups.items() if v[0].probe is not None})
    stats.duplicates, stats.duplicate_bytes = _count_duplicate_files(sources)

    # Prefer whole groups, but enforce both limits even for a single giant group.
    budget = min(int(sample_bytes), max(1, stats.original_bytes))
    chosen: list[WorkItem] = []
    sampled = 0
    for _key, members in sorted(
        groups.items(),
        key=lambda kv: -sum(m.source.path.stat().st_size for m in kv[1]),
    ):
        for item in members:
            size = item.source.path.stat().st_size
            if sampled + size > budget or len(chosen) >= sample_files:
                break
            chosen.append(item)
            sampled += size
        if sampled >= budget or len(chosen) >= sample_files:
            break
    stats.sampled_files = len(chosen)
    stats.sampled_bytes = sampled

    ratios: list[float] = []
    sample_size = 0
    # 放在系统临时目录：dry-run 不应该顺手创建输出目录。硬链接失败时
    # （跨卷）退回复制，样本上限由 sample_bytes 控制。
    tmp_root = Path(tempfile.mkdtemp(prefix="pxcs-est-"))
    try:
        sample_dir = tmp_root / "sample"
        sample_dir.mkdir()
        name_to_size: dict[str, int] = {}
        for item in chosen:
            source = item.source.path
            size = source.stat().st_size
            target = sample_dir.joinpath(*item.source.rel.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
            name_to_size[item.source.rel] = size
        sample_opts = replace(
            opts,
            quiet=True,
            progress=False,
            details=False,
            verbose=False,
            show_groups=False,
            self_check=False,
            volume_size=None,
            password=None,
            overwrite=True,
        )
        sample_archive = tmp_root / "sample.pxcs"
        try:
            create_archive(sample_archive, [str(sample_dir)], sample_opts)
            sample_size = sample_archive.stat().st_size
            with ArchiveReader(sample_archive) as reader:
                for entry in reader.entries:
                    original = name_to_size.get(entry.path)
                    if original:
                        ratios.append(entry.stored_length / original)
        except (PxcError, OSError):
            ratios = []
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    low = _percentile(ratios, 0.10)
    # A file-count median overweights tiny files. The aggregate ratio weights
    # files by source bytes and includes the header, index, footer, and padding.
    mid = sample_size / sampled if sample_size and sampled else 1.0
    high = _percentile(ratios, 0.90)
    stats.estimated_bytes = int(stats.original_bytes * mid)
    stats.estimated_low = int(stats.original_bytes * min(low, mid))
    stats.estimated_high = int(stats.original_bytes * max(high, mid))
    return stats

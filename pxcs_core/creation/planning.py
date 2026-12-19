"""Thumbnail clustering and reference-tree planning."""
from __future__ import annotations

import concurrent.futures as cf
from pathlib import Path
from typing import Optional
import numpy as np
from PIL import Image
from pxc_core.config import MODE_SPECS
from pxc_core.i18n import t
from ..format import MAX_DEPTH

from ..models import WorkItem


_SIMILAR_THUMB = 32
_SIMILAR_THRESHOLD = 10.0
_SIMILAR_MIN_GROUP = 8
TREE_MAX_DEPTH = 6
TREE_MAX_DEPTH_LOSSLESS = 8
TREE_MAX_CHILDREN = 8
_LOSSY_SOURCE_EXTS = {".jpg", ".jpeg", ".webp"}


def _file_thumbnail(path: Path) -> Optional[np.ndarray]:
    """32x32 灰度缩略图；解码失败返回 None（该图自成一组）。"""
    from PIL import Image

    try:
        with Image.open(path) as img:
            try:
                img.draft("L", (_SIMILAR_THUMB * 4, _SIMILAR_THUMB * 4))
            except Exception:  # 非 JPEG 格式没有 draft
                pass
            thumb = img.convert("L").resize(
                (_SIMILAR_THUMB, _SIMILAR_THUMB), Image.BILINEAR
            )
            return np.asarray(thumb, dtype=np.int16)
    except Exception:  # noqa: BLE001 - 单张读不了不应该影响分组
        return None


def _cluster_by_thumbnail(
    group: list[WorkItem], thumbs: list[Optional[np.ndarray]]
) -> list[list[WorkItem]]:
    """按缩略图的平均绝对差做贪心聚类，簇内成员保持自然序。"""
    clusters: list[tuple[Optional[np.ndarray], list[WorkItem]]] = []
    for item, thumb in zip(group, thumbs):
        target = None
        if thumb is not None:
            best = _SIMILAR_THRESHOLD
            for rep, bucket in clusters:
                if rep is None:
                    continue
                dist = float(np.abs(rep - thumb).mean())
                if dist <= best:
                    best = dist
                    target = bucket
        if target is None:
            clusters.append((thumb, [item]))
        else:
            target.append(item)
    return [bucket for _, bucket in clusters]


def _thumbnail_batch_size(
    group: list[WorkItem], threads: int, memory_bytes: int = 1 << 30
) -> int:
    """按解码工作集和调用方预算限制缩略图并发；至少处理一张。"""
    probe = group[0].probe
    if probe is None or probe.width <= 0 or probe.height <= 0:
        return max(1, min(int(threads), 4))
    channels = int(MODE_SPECS.get(probe.mode, {}).get("channels", 3) or 3)
    # 解码缓冲 + 一份临时副本 ≈ 每样本 2 字节，不要按 4 估——会把
    # 一波的并发压得太低（12 MP JPEG 只剩 7 张并发）。
    per_image = max(1, int(probe.width) * int(probe.height) * channels * 2)
    allowed = max(1, max(1, memory_bytes) // per_image)
    return max(1, min(int(threads), allowed))


def _split_similar_groups(
    groups: list[list[WorkItem]], threads: int, enabled: bool = True,
    *, method: str = "legacy", size: int = 120, minimum: float = 0.5,
    tolerance: int = 3, memory_bytes: int = 1 << 30,
) -> tuple[list[list[WorkItem]], int, dict[Path, np.ndarray]]:
    """把同分辨率的大组按内容切开，返回 (新分组, 被切开的组数, 缩略图)。

    缩略图按源路径一起返回：参考树规划要用它们，重新解码一遍太贵。
    """
    if not enabled:
        return groups, 0, {}
    from functools import partial
    from . import similarity
    load_thumbnail = (
        partial(similarity.thumbnail, size=size) if method == "adaptive" else _file_thumbnail
    )
    cluster = (
        partial(similarity.cluster, minimum=minimum, tolerance=tolerance)
        if method == "adaptive" else _cluster_by_thumbnail
    )
    out: list[list[WorkItem]] = []
    split_count = 0
    thumb_map: dict[Path, np.ndarray] = {}
    def load_thumbs(members: list[WorkItem]) -> list[Optional[np.ndarray]]:
        """算一批缩略图。

        缩略图要解码整张图（JPEG 有 draft 捷径，PNG 没有），一次解 24 张
        4K RGBA 就是好几个 GB。按"一波约 1 GiB"分批，避免峰值失控。
        """
        batch = _thumbnail_batch_size(members, threads, memory_bytes)
        thumb_list: list[Optional[np.ndarray]] = []
        with cf.ThreadPoolExecutor(max_workers=batch) as pool:
            for start in range(0, len(members), batch):
                chunk = members[start:start + batch]
                thumb_list.extend(
                    pool.map(load_thumbnail, [item.source.path for item in chunk])
                )
        return thumb_list

    for group in groups:
        if len(group) < _SIMILAR_MIN_GROUP:
            # 低于门槛不做相似度切分，但组内参考树仍然要靠缩略图选参考。
            # 跳过这里会让所有小组静默退回星形，白白丢掉参考树的收益。
            if len(group) > 1:
                for item, thumb in zip(group, load_thumbs(group)):
                    if thumb is not None:
                        thumb_map[item.source.path] = thumb
            out.append(group)
            continue
        thumbs = load_thumbs(group)
        for item, thumb in zip(group, thumbs):
            if thumb is not None:
                thumb_map[item.source.path] = thumb
        clusters = cluster(group, thumbs)
        if len(clusters) > 1:
            split_count += 1
        out.extend(clusters)
    return out, split_count, thumb_map


def _split_groups(items: list[WorkItem]) -> list[list[WorkItem]]:
    groups: list[list[WorkItem]] = []
    current_key = None
    current: list[WorkItem] = []
    for item in items:
        if current_key is None or item.group_key != current_key:
            if current:
                groups.append(current)
            current_key = item.group_key
            current = [item]
        else:
            current.append(item)
    if current:
        groups.append(current)
    return groups


def _local_plan_depth(plan_depth: int, key_depth: int) -> int:
    """组内参考树还能用几层；给跨组 key 已占用的深度留余量。"""
    remaining = MAX_DEPTH - max(0, int(key_depth))
    if remaining <= 0:
        return 0
    return max(1, min(int(plan_depth), remaining))


def _cross_ref_modes_ok(
    parent_mode: str,
    parent_alpha: Optional[int],
    child_mode: str,
    child_alpha: Optional[int],
) -> bool:
    """跨 mode 引用只允许“同 mode”或“RGB 父 -> 常数 alpha 的 RGBA 子”。"""
    if parent_mode == child_mode:
        return True
    return (
        parent_mode == "RGB"
        and child_mode == "RGBA"
        and child_alpha is not None
        and parent_alpha is None
    )


def _group_is_lossy(items: list[WorkItem]) -> bool:
    """组内是否走有损差分：看源像素本身是否已经有损。

    JPEG 一律有损；WebP 要按编码方式判断（无损 WebP 量化会改像素）。
    探针缺失时才退回扩展名判断。
    """
    if not items:
        return False
    probe = items[0].probe
    if probe is not None:
        return bool(probe.lossy)
    return items[0].source.path.suffix.lower() in _LOSSY_SOURCE_EXTS


def _plan_reference_tree(
    thumbs: list[Optional[np.ndarray]],
    key_index: int,
    max_depth: int = TREE_MAX_DEPTH,
    max_children: int = TREE_MAX_CHILDREN,
) -> list[int]:
    """按缩略图距离规划组内参考树，返回 ``parents``（成员下标 -> 父下标）。

    只允许参考编号更小的成员：条目严格按成员序写入，``ref`` 必须指向
    已经存在的条目。找不到合法父节点时回退到 key。

    距离用 32x32 灰度缩略图的平均绝对差。实测它与全分辨率逐像素相同率
    单调对应（99.8% 相同 ≈ 0.08，91% ≈ 5.5），足够选出正确的前驱。

    ``max_children`` 只约束非 key 父节点：找不到合法父节点时一律回退到 key，
    key 常驻内存、重复解码代价低，允许它超过上限。
    """
    n = len(thumbs)
    parents = [-1] * n
    if n <= 1 or key_index < 0:
        return parents
    if any(t is None for t in thumbs):
        # 有图读不出缩略图：退回星形，行为与旧版一致。
        for i in range(n):
            parents[i] = key_index if i != key_index else -1
        return parents

    grid = np.stack([t for t in thumbs if t is not None]).astype(np.int16)
    # 逐行算距离，不一次性生成 (n, n, 32, 32) 的四维差矩阵：
    # n=1000 时旧写法要 2 GB 临时量，n=4000 时 32 GB，一个组就能把进程打死。
    # 每行只需要 (n, 32, 32) 的临时量，n=4000 也就 8 MB。
    depths = [0] * n
    children = [0] * n
    for i in range(key_index + 1, n):
        row = grid[i]
        dist_i = np.abs(grid[key_index:i] - row).mean(axis=(1, 2))
        best_parent = key_index
        best_dist = float(dist_i[0])
        for j in range(key_index, i):
            if depths[j] >= max_depth or children[j] >= max_children:
                continue
            d = float(dist_i[j - key_index])
            if d < best_dist:
                best_parent, best_dist = j, d
        parents[i] = best_parent
        depths[i] = depths[best_parent] + 1
        children[best_parent] += 1
    return parents

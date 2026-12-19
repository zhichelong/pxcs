"""Internal encoding results and group dependency state."""
from __future__ import annotations

import concurrent.futures as cf
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path
import numpy as np
from pxc_core.image_io import ImageData
from ..format import CODEC_RAW

from ..models import WorkItem


@dataclass
class _Result:
    item: WorkItem
    payload: bytes = b""
    payload_path: Optional[Path] = None
    codec: str = CODEC_RAW
    kind: str = "image"
    reason: str = ""
    quant: int = 0
    centered: bool = False
    lossy: bool = False
    approx_hash: str = ""
    source_sha: str = ""
    raw_crc: int = 0
    image_format: str = ""
    constant_alpha: Optional[int] = None
    width: int = 0
    height: int = 0
    mode: str = ""
    image: Optional[ImageData] = None
    error: str = ""
    meta: Optional[dict] = None
    # 有损量化后与原始像素的偏差（只在选中候选上算一次）。
    max_error: int = 0
    psnr: float = 0.0


@dataclass
class _GroupState:
    key: tuple
    members: list[WorkItem]
    key_id: int = -1
    key_image: Optional[ImageData] = None
    key_sha: str = ""
    key_depth: int = 0
    futures: dict[cf.Future, int] = field(default_factory=dict)
    results: list[Optional[_Result]] = field(default_factory=list)
    group_bytes: int = 0
    # 实际用作 key 的成员在 members 中的下标；前面那些是读不了被跳过的。
    key_index: int = 0
    # 组内参考树：parents[i] 是第 i 个成员的参考帧下标（-1 = 无）。
    parents: list[int] = field(default_factory=list)
    depths: list[int] = field(default_factory=list)
    # 成员下标 -> 已写条目的 id，供后续成员写 ref 时查父条目。
    entry_of_member: dict[int, int] = field(default_factory=dict)
    # 聚类阶段算好的缩略图（legacy 32x32 / adaptive 等比例），用来规划参考树，避免重复解码。
    thumbs: list[Optional[np.ndarray]] = field(default_factory=list)
    # 有子节点的成员要保留重建像素，供下一层差分当参考。
    has_children: dict[int, bool] = field(default_factory=dict)
    # 按深度分好的层；层内并行，层间串行。
    layers: list[list[int]] = field(default_factory=list)
    layer_pos: int = 0
    # 成员下标 -> 解码时会得到的像素（有损差分下不等于原始像素）。
    approx: dict[int, ImageData] = field(default_factory=dict)
    # 成员下标 -> 编码时**实际**用作参考的成员下标（可能是 key）。
    # 写条目时必须按这个来，不能重新从规划树推导：父节点失败/回退后
    # 规划树上的 parent 可能与编码时用的参考图不是同一张。
    ref_member: dict[int, int] = field(default_factory=dict)

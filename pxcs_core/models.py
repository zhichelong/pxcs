"""Operation options, results, and scanned input records."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from .format import (
    DEFAULT_KEYFRAME_INTERVAL,
    DEFAULT_RESIDUAL_CODEC,
    DEFAULT_TILE_SIZE,
    DEFAULT_ZLIB_LEVEL,
)
from .paths import SourceFile


@dataclass
class CreateOptions:
    recursive: bool = True
    algorithm: str = "auto"  # auto | pixel | passthrough
    tile_size: int = DEFAULT_TILE_SIZE
    zlib_level: int = DEFAULT_ZLIB_LEVEL
    keyframe_interval: int = DEFAULT_KEYFRAME_INTERVAL
    reference: str = "auto"  # auto | chain | anchor | none
    keyframe_codec: str = "auto"  # auto | pxc | webp | jxl
    webp_method: int = 4  # 0..6
    search_window: int = 24
    threads: int = 0  # 0=用满所有核心
    # 并发任务的内存预算（MiB）；0=按可用物理内存自动计算（见 limits.py）。
    memory_limit_mb: int = 0
    progress: bool = True
    details: bool = False
    detail_lines: int = 3
    progress_refresh_seconds: float = 0.2
    overwrite: bool = False
    quiet: bool = False
    # resolution=按分辨率一组一个 key（默认）；regex=按文件名正则分组；
    # natural=保留旧的逐张相似度搜索。
    group_mode: str = "resolution"
    group_regex: str = r"\d+_p"
    # regex 一个都不命中时：resolution=回退分辨率分组（推荐）；singleton=逐张 key；error=报错。
    group_regex_fallback: str = "resolution"
    # 有损残差量化步长；0=像素无损。只用于 JPEG/有损 WebP 组。
    delta_quant: int = 12
    delta_quant_max: int = 16
    # 显式量化档位（--quant-list）；非空时覆盖 delta_quant/delta_quant_max。
    quant_list: tuple[int, ...] = ()
    jpeg_pixel_lossless: bool = False  # JPEG differences use q=0 only
    # 跨组 key 引用：新组的 key 如果和已写入的 key 足够像，就写成它的差分。
    # folder=只和同目录比（默认）；resolution=同分辨率跨目录；off=关闭。
    key_ref_scope: str = "off"
    key_ref_distance: float = 5.0
    key_ref_min_saving: float = 0.80
    # 是否为每个有损条目计算 max|diff|/PSNR。默认关闭：整图逐像素比较
    # 在 4K 图上要 0.5s 以上，会让默认创建慢 30% 以上。
    report_quality: bool = False
    # 量化残差中 128（零差分）比例低于该值时，直接回退 raw，避免 zlib 处理高熵数据。
    residual_min_zero_fraction: float = 0.40
    # 8-bit 残差默认用 zlib。auto 保留按量化档选择的旧策略。
    residual_codec: str = DEFAULT_RESIDUAL_CODEC
    # 同一分辨率的大组按内容切分（每个子簇一个 key）。
    # 关掉就是旧行为：整组只对着首图做差分。
    cluster_similar: bool = True
    # adaptive uses proportional descriptors and multiple cluster representatives;
    # legacy preserves the 1.7 fixed 32x32 / first-representative decisions.
    similarity_method: str = "adaptive"
    similarity_size: int = 120
    similarity_match: float = 0.5
    similarity_tolerance: int = 3
    # 组内参考树的最大深度。0=按编码类别自动（有损 6 / 无损 8）。
    # 调小可以缩短解码链（提取单张更快），调大可以继续压缩（上限 255）。
    tree_depth: int = 0
    # JPEG 关键帧/散图是否走 JPEG XL 无损重打包（1.4 格式特性）。
    # 关掉可以保持 1.2 兼容（旧 exe 能读）。
    jpegxl: bool = True
    parallel_groups: int = 0  # 0 = 与线程数一致
    show_groups: bool = False
    # 逐个文件打印被跳过的原因（默认只在摘要里列出前若干项）。
    verbose: bool = False
    # finish() 之后重开归档做一次结构自检；失败说明写入不可信。
    self_check: bool = True
    # raw 直通（JPEG/WebP 关键帧）是否仍完整解码一次。
    # 默认关闭：raw 存的就是源文件字节，字节级 SHA-256 已完整覆盖完整性；
    # 解码只为确认"能解出像素"并取到 constant_alpha，而这两个信息对 raw
    # 条目的重建没有任何作用。实测这一步占这类归档创建耗时四成以上。
    # 组内多于一张或 --decode-raw 时会强制解码（前者需要参考图）。
    decode_raw: bool = False
    # 加密：口令为空表示不加密。口令只保存在内存里，不写日志、不进 argv。
    password: Optional[str] = field(default=None, repr=False)
    encrypt_filenames: bool = True
    kdf: str = "auto"  # auto | argon2id | scrypt
    kdf_memory_kib: int = 262144
    kdf_iterations: int = 3
    kdf_lanes: int = 4
    # 分卷：None/0 表示单文件；否则每卷最大字节数。
    volume_size: Optional[int] = None


@dataclass
class CreateStats:
    files_total: int = 0
    images: int = 0
    files: int = 0
    keyframes: int = 0
    deltas: int = 0
    raw_images: int = 0
    dups: int = 0
    image_dups: int = 0
    file_dups: int = 0
    fallbacks: int = 0
    original_bytes: int = 0
    archive_bytes: int = 0
    elapsed: float = 0.0
    groups: int = 0
    keys: int = 0
    lossy_deltas: int = 0
    max_pixel_error: int = 0
    psnr_sum: float = 0.0
    quality_reported: int = 0
    max_depth: int = 0
    mean_depth: float = 0.0
    volumes: int = 0
    # 进程峰值常驻内存（真实 RSS，不是内部 lease 计数）。
    peak_rss_bytes: int = 0
    # 读不到/写不进而被跳过的文件数；>0 时 create 的退出码是 3。
    skipped: int = 0
    errors: list[str] = field(default_factory=list)

    def __repr__(self) -> str:  # 汇总信息里不含口令
        return (
            f"CreateStats(files_total={self.files_total}, images={self.images}, "
            f"archive_bytes={self.archive_bytes}, volumes={self.volumes})"
        )


@dataclass
class ExtractStats:
    extracted: int = 0
    skipped: int = 0
    failed: int = 0
    bytes: int = 0
    peak_rss_bytes: int = 0
    errors: list[str] = field(default_factory=list)
    originals: int = 0
    pixels: int = 0
    reencoded: int = 0
    archive_lossy: int = 0


@dataclass
class EntryVerification:
    path: str
    payload: str = "not_requested"
    pixels: str = "not_requested"
    original: str = "not_requested"
    error: str = ""


@dataclass
class VerifyStats:
    checked: int = 0
    failed: int = 0
    peak_rss_bytes: int = 0
    errors: list[str] = field(default_factory=list)
    structure_verified: bool = False
    archive_lossy: int = 0
    entries: list[EntryVerification] = field(default_factory=list)
    coverage: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class EstimateStats:
    """创建前估算的结果；所有数字都来自"扫描 + 抽样实际编码"。"""

    files: int = 0
    images: int = 0
    others: int = 0
    groups: int = 0
    duplicates: int = 0
    duplicate_bytes: int = 0
    original_bytes: int = 0
    estimated_bytes: int = 0
    estimated_low: int = 0
    estimated_high: int = 0
    sampled_files: int = 0
    sampled_bytes: int = 0
    threads: int = 0
    memory_bytes: int = 0
    encryption_ignored: bool = False


@dataclass
class ImageProbe:
    format: str
    width: int
    height: int
    mode: str
    lossy: bool


@dataclass
class WorkItem:
    source: SourceFile
    group_key: tuple
    probe: Optional[ImageProbe] = None

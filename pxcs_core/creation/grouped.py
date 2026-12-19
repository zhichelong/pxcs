"""Grouped creation orchestration and dependency scheduling."""
from __future__ import annotations

import concurrent.futures as cf
import re
import time
from pathlib import Path
from typing import Iterable, Optional
from pxc_core.config import MODE_SPECS
from pxc_core.i18n import t
from pxc_core.utils import human_size
from ..container import ArchiveEntry, ArchiveWriter, PxcsFormatError, compute_flags
from ..format import DEFAULT_KEYFRAME_INTERVAL
from ..progress import ProgressDisplay
from ..paths import collect_source_files

from ..models import CreateOptions, CreateStats, WorkItem
from ..scan import _order_work_items, _is_archive_artifact, _is_pxcs_artifact

from ..limits import (
    MemoryBudget,
    cap_parallel_groups_by_memory,
    estimate_key_retention,
    peak_rss_bytes,
    resolve_memory_budget,
    resolve_parallel_groups,
    resolve_threads,
)

from .entry import _crypto_params, _self_check_archive, _print_summary
from .types import _Result, _GroupState
from .planning import (
    _split_similar_groups,
    _split_groups,
    _local_plan_depth,
    _group_is_lossy,
    _plan_reference_tree,
    TREE_MAX_DEPTH,
    TREE_MAX_DEPTH_LOSSLESS,
)
from .encoding import _encode_key, _encode_delta, _DeltaRef
from ..format import RESIDUAL_CODECS


from .commit import GroupCommitter
from .payloads import PayloadBuffer


MAX_KEY_CANDIDATES = 8
DEFAULT_SEARCH_WINDOW = 24




class GroupedCreator:
    """Own futures, group dependencies, and creation resource lifetimes."""

    def __init__(self, output: Path, inputs: Iterable[str], opts: CreateOptions):
        self.output = output
        self.inputs = inputs
        self.opts = opts

    def committed(self, entry: ArchiveEntry, encoded: bool = False) -> None:
        self.processed_bytes += entry.size
        self.done_entries += 1
        if encoded:
            self.tasks_done += 1
            self.tasks_bytes += entry.size
        self.update_progress(entry.path)

    def update_progress(self, name: str = "") -> None:
        if name:
            self.current_name = name
        self.progress.update(
            min(len(self.work_items), max(self.done_entries, self.tasks_done)),
            self.current_name or "...",
            max(self.processed_bytes, self.tasks_bytes),
            self.writer.position(),
        )

    def record_skipped(self, item: WorkItem, message: str) -> None:
        """记录一个被跳过的文件：不让整次归档失败，但必须让用户看见。"""
        self.stats.errors.append(f"{item.source.rel}: {message}")
        self.stats.skipped += 1
        self.done_entries += 1
        self.tasks_done += 1
        try:
            self.tasks_bytes += item.source.path.stat().st_size
        except OSError:
            pass
        if self.opts.verbose and not self.opts.quiet:
            print(t("create.skipped_line", path=item.source.rel, reason=message))
        self.update_progress(item.source.rel)

    def encode_group_key(
        self,
        state: _GroupState,
    ) -> tuple[
        int, Optional[WorkItem], Optional[_Result], list[tuple[WorkItem, str]]
    ]:
        """在工作线程里挑 key 候选并编码。

        组内第一个成员读不了时向后最多试 ``MAX_KEY_CANDIDATES`` 个候选取一个
        当 key，避免一个坏文件让整组退化成 raw。

        注意：这里**不能**碰 entries / stats / progress，它们只有主线程能写。
        候选失败只收集错误文本，回到主线程再统一 ``record_skipped``。
        """
        need_image = len(state.members) > 1
        limit = min(len(state.members), MAX_KEY_CANDIDATES)
        failures: list[tuple[WorkItem, str]] = []
        for offset in range(limit):
            candidate = state.members[offset]
            result = _encode_key(
                candidate, self.opts, need_image=need_image, budget=self.budget
            )
            if not result.error:
                return offset, candidate, result, failures
            failures.append((candidate, result.error))
        return -1, None, None, failures

    def collect_future(self, fut: cf.Future, state: _GroupState, index: int) -> None:
        try:
            result = fut.result()
        except Exception as exc:  # worker 内已经尽量兜底；这里防止线程崩溃
            result = _Result(item=state.members[index], error=str(exc))
        state.results[index] = result
        if result.image is not None:
            state.approx[index] = result.image
            # Transfer pixel ownership to the dependency cache. Keeping another
            # reference in results would retain every previous layer until commit.
            result.image = None
        self.payloads.retain(result)
        self.detail_done += 1
        self.tasks_done += 1
        try:
            self.tasks_bytes += result.item.source.path.stat().st_size
        except OSError:
            pass
        self.update_progress(result.item.source.rel)

    def submit_next_layer(self, state: _GroupState) -> None:
        """提交下一层差分。

        第 d 层的参考帧必须是第 d-1 层"解码后会得到的像素"：有损量化下
        拿原始像素当参考，会让每层的量化误差各自独立，解码结果与 index
        里记录的重建哈希对不上（verify 会失败）。
        """
        if state.layer_pos >= len(state.layers):
            return
        # 下一层只参考上一层，更早层的重建像素没人再用，提交前丢掉。
        for key in [
            k for k in state.approx if state.depths[k] < state.layer_pos
        ]:
            del state.approx[key]
        for index in state.layers[state.layer_pos]:
            parent = state.parents[index]
            if parent in state.approx:
                ref_image = state.approx[parent]
                ref_member = parent
            else:
                # 父节点的重建图不可用（失败/被跳过）：退回 key。
                # 必须记住这个事实，否则写条目时会错误地指向 parent。
                ref_image = state.key_image
                ref_member = state.key_index
            state.ref_member[index] = ref_member
            fut = self.executor.submit(
                _encode_delta,
                _DeltaRef(image=ref_image),
                state.members[index],
                self.opts,
                self.budget,
                state.has_children.get(index, False),
            )
            state.futures[fut] = index
        state.layer_pos += 1

    def run(self) -> CreateStats:
        """并行创建 resolution/regex 分组归档。"""
        if self.opts.group_mode not in {"resolution", "regex"}:
            raise ValueError(t("create.group_mode_only"))
        if self.opts.group_regex:
            import re
            try:
                re.compile(self.opts.group_regex)
            except re.error as exc:
                raise ValueError(t("create.group_regex_invalid", regex=self.opts.group_regex, reason=exc)) from exc

        if not self.opts.quiet:
            # 这三个选项只被 natural 模式读取；分组模式下静默忽略最坑人，明确告警。
            ignored: list[str] = []
            if self.opts.reference in {"chain", "anchor"}:
                ignored.append("--reference")
            if self.opts.search_window != DEFAULT_SEARCH_WINDOW:
                ignored.append("--search")
            if self.opts.keyframe_interval != DEFAULT_KEYFRAME_INTERVAL:
                ignored.append("--keyframe")
            if ignored:
                print(t("create.option_ignored", options=", ".join(ignored)))

        # threads=0 → 用满所有核心；预算默认取可用内存的 60%（见 limits.py）。
        self.threads = resolve_threads(self.opts.threads)
        self.budget_bytes = resolve_memory_budget(self.opts.memory_limit_mb)
        self.budget = MemoryBudget(self.budget_bytes)
        if self.opts.memory_limit_mb and not self.opts.quiet:
            # 显式给小预算以前会被静默抬到 512 MiB；现在按用户值执行，但要提醒后果。
            if self.budget_bytes < 512 * 1024 * 1024:
                print(
                    t(
                        "create.memory_small",
                        budget=human_size(self.budget_bytes),
                    )
                )

        set_level = None
        from ..codec import set_zlib_level as set_level  # local import keeps startup light
        set_level(self.opts.zlib_level)

        self.started = time.perf_counter()
        self.input_paths = list(self.inputs)
        from ..paths import collect_source_files
        self.sources = collect_source_files(
            self.input_paths, recursive=self.opts.recursive, exclude=self.output
        )
        skipped_artifacts = [
            item for item in self.sources
            if _is_archive_artifact(item.path.name, self.output.name)
            or _is_pxcs_artifact(item.path.name)
        ]
        if skipped_artifacts and not self.opts.quiet:
            print(
                t("create.skip_artifacts", count=len(skipped_artifacts))
            )
        self.sources = [
            item for item in self.sources
            if not _is_archive_artifact(item.path.name, self.output.name)
            and not _is_pxcs_artifact(item.path.name)
        ]
        if self.opts.group_mode == "regex":
            import re as _re
            try:
                pat = _re.compile(self.opts.group_regex)
                hits = sum(1 for s in self.sources if pat.search(Path(s.rel).stem))
            except _re.error:
                hits = 0
            if hits == 0 and not self.opts.quiet:
                print(
                    t(
                        "create.regex_no_match",
                        regex=repr(self.opts.group_regex),
                        fallback=self.opts.group_regex_fallback,
                    )
                )
        scan_callback = None
        if not self.opts.quiet:
            print(t("scan.start", count=len(self.sources)), flush=True)

            def scan_callback(done: int, total: int) -> None:
                print(f"\r[SCAN] {done}/{total}", end="", flush=True)

        self.work_items = _order_work_items(
            self.sources,
            group_mode=self.opts.group_mode,
            group_regex=self.opts.group_regex,
            group_regex_fallback=self.opts.group_regex_fallback,
            scan_callback=scan_callback,
        )
        if not self.opts.quiet:
            print()
        groups = _split_groups(self.work_items)
        self.image_groups = [
            g for g in groups if g and g[0].probe is not None
        ]
        self.image_groups, split_groups, group_thumbs = _split_similar_groups(
            self.image_groups, self.threads, enabled=bool(self.opts.cluster_similar),
            method=self.opts.similarity_method, size=self.opts.similarity_size,
            minimum=self.opts.similarity_match, tolerance=self.opts.similarity_tolerance,
            memory_bytes=min(1 << 30, self.budget_bytes)
        )
        if split_groups and not self.opts.quiet:
            print(t("create.similar_split", groups=split_groups))
        self.parallel_groups = resolve_parallel_groups(self.opts.parallel_groups, self.threads)
        if self.image_groups:
            # 每个活跃组会常驻一张参考图。这里按 90 分位（而不是最大值）估算：
            # 用最大值会被个别超大图带偏，把并行度压到 1-3，反而跑不满 CPU。
            key_sizes = sorted(
                estimate_key_retention(
                    g[0].probe.width,
                    g[0].probe.height,
                    int(MODE_SPECS.get(g[0].probe.mode, {}).get("channels", 3) or 3),
                    2 if g[0].probe.mode.startswith("I;16") else 1,
                )
                for g in self.image_groups
                if g[0].probe is not None
            )
            if key_sizes:
                index = min(len(key_sizes) - 1, int(len(key_sizes) * 0.9))
                self.parallel_groups = cap_parallel_groups_by_memory(
                    self.parallel_groups, self.budget_bytes, key_sizes[index]
                )
        self.file_groups = [
            g for g in groups if g and g[0].probe is None
        ]
        self.total_source = 0
        for _source in self.sources:
            try:
                self.total_source += _source.path.stat().st_size
            except OSError:
                # 扫描后被删/不可访问的文件不应该让整次创建直接崩掉；
                # 真正读取失败时会在 worker 里记为 skipped。
                continue
        self.stats = CreateStats(
            files_total=len(self.sources),
            groups=len(self.image_groups),
            original_bytes=self.total_source,
        )
        self.title = str(self.input_paths[0]) if self.input_paths else str(self.output)
        self.progress = ProgressDisplay(
            self.title,
            len(self.sources),
            self.total_source,
            enabled=bool(self.opts.progress and not self.opts.quiet),
            details=bool(self.opts.details and not self.opts.quiet),
            detail_lines=self.opts.detail_lines,
            refresh_seconds=self.opts.progress_refresh_seconds,
        )
        if not self.opts.quiet and not self.opts.progress:
            print(
                t(
                    "create.info",
                    count=len(self.sources),
                    size=human_size(self.total_source),
                    group_mode=self.opts.group_mode,
                    groups=len(self.image_groups),
                    workers=self.threads,
                    parallel_groups=self.parallel_groups,
                    quant=self.opts.delta_quant,
                    memory=human_size(self.budget_bytes),
                )
            )
            if self.parallel_groups < self.threads:
                # 不是 bug，是内存预算把并行度压下来了；说清楚原因。
                print(
                    t(
                        "create.memory_limited",
                        groups=self.parallel_groups,
                        threads=self.threads,
                        memory=human_size(self.budget_bytes),
                    )
                )
        if self.image_groups and not self.opts.quiet and not self.opts.show_groups:
            largest = max(self.image_groups, key=len)
            probe = largest[0].probe
            print(
                t(
                    "create.groups_summary",
                    groups=len(self.image_groups),
                    width=probe.width,
                    height=probe.height,
                    count=len(largest),
                )
            )
        if self.opts.show_groups and not self.opts.quiet:
            for index, group in enumerate(self.image_groups, 1):
                probe = group[0].probe
                print(
                    t(
                        "create.group_line",
                        index=index,
                        width=probe.width,
                        height=probe.height,
                        mode=probe.mode,
                        count=len(group),
                        key=group[0].source.rel,
                    )
                )
        self.progress.start()

        self.writer = ArchiveWriter(
            self.output,
            overwrite=self.opts.overwrite,
            zlib_level=self.opts.zlib_level,
            password=self.opts.password,
            encrypt_filenames=self.opts.encrypt_filenames,
            crypto_params=_crypto_params(self.opts),
            volume_size=self.opts.volume_size,
        )
        self.executor = cf.ThreadPoolExecutor(max_workers=self.threads)
        self.payloads = PayloadBuffer(self.budget_bytes // 4)
        # 运行中的组由调度器持有；已写 key 和条目表归提交器所有。
        self.states: list[_GroupState] = []
        self.next_group = 0
        self.done_entries = 0
        self.processed_bytes = 0
        self.tasks_done = 0
        self.tasks_bytes = 0
        self.current_name = ""
        self.detail_done = 0


        self.committer = GroupCommitter(self.writer, self.opts, self.stats, self.progress, self.record_skipped, self.committed)
        try:
            # key 编码原本在主线程串行执行：PNG 组的 webp_lossless 单张要 9 秒，
            # 几百个小组就是几百秒单核（实测只跑出 2.5 核）。现在提交到线程池，
            # 但**严格按提交顺序**落条目，所以条目顺序与串行版本完全一致。
            pending_keys: list[tuple[_GroupState, cf.Future]] = []
            while self.next_group < len(self.image_groups) or self.states or pending_keys:
                # 1) 提交新组的 key 编码，受并行窗口约束
                while (
                    len(self.states) + len(pending_keys) < self.parallel_groups
                    and self.next_group < len(self.image_groups)
                ):
                    group = self.image_groups[self.next_group]
                    self.next_group += 1
                    state = _GroupState(
                        key=group[0].group_key,
                        members=group,
                        thumbs=[group_thumbs.get(item.source.path) for item in group],
                    )
                    state.results = [None] * len(group)
                    pending_keys.append(
                        (state, self.executor.submit(self.encode_group_key, state))
                    )

                # 2) 按提交顺序落 key：保证条目顺序可复现
                while pending_keys and pending_keys[0][1].done():
                    state, key_future = pending_keys.pop(0)
                    try:
                        packed = key_future.result()
                    except Exception as exc:  # worker 已兜底，这里只防线程崩溃
                        packed = (-1, None, None, [(state.members[0], str(exc))])
                    if not self.committer.commit_group_key(state, packed):
                        # 整组都读不了：成员已逐个记为跳过，不提交差分。
                        continue
                    state.entry_of_member[state.key_index] = state.key_id
                    if self.opts.tree_depth > 0:
                        # 用户显式指定：有损/无损都按同一个上限规划。
                        plan_depth = int(self.opts.tree_depth)
                    else:
                        plan_depth = (
                            TREE_MAX_DEPTH
                            if _group_is_lossy(state.members)
                            else TREE_MAX_DEPTH_LOSSLESS
                        )
                    # 跨组引用的 key 可能已经很深；组内局部深度必须留出
                    # 255 - key_depth 的余量，否则最终条目 depth 会越界。
                    plan_depth = _local_plan_depth(plan_depth, state.key_depth)
                    if self.opts.similarity_method == "adaptive" and self.opts.cluster_similar:
                        from .similarity import plan_tree
                        quant = (
                            (self.opts.quant_list[0] if self.opts.quant_list else self.opts.delta_quant)
                            if _group_is_lossy(state.members)
                            and not (
                                self.opts.jpeg_pixel_lossless and state.members[0].probe
                                and state.members[0].probe.format == "JPEG"
                            ) else 0
                        )
                        state.parents = plan_tree(
                            state.thumbs, state.key_index, plan_depth,
                            quant=quant, tolerance=self.opts.similarity_tolerance,
                        )
                    else:
                        state.parents = _plan_reference_tree(
                            state.thumbs, state.key_index, plan_depth
                        )
                    state.depths = [0] * len(state.members)
                    for index in range(state.key_index + 1, len(state.members)):
                        parent = state.parents[index]
                        state.depths[index] = state.depths[parent] + 1
                        state.has_children[parent] = True
                    for depth in range(1, max(state.depths, default=0) + 1):
                        layer = [
                            i
                            for i in range(state.key_index + 1, len(state.members))
                            if state.depths[i] == depth
                        ]
                        if layer:
                            state.layers.append(layer)
                    state.approx[state.key_index] = state.key_image
                    self.states.append(state)
                    self.submit_next_layer(state)

                # 3) 队首组完成即写它的条目（保持组顺序稳定）
                while (
                    self.states
                    and not self.states[0].futures
                    and self.states[0].layer_pos >= len(self.states[0].layers)
                ):
                    finished = self.states.pop(0)
                    self.payloads.release_group(finished.results)
                    self.committer.finish_state(finished)

                # 4) 等任意一个未完成的工作
                for state in self.states:
                    if not state.futures and state.layer_pos < len(state.layers):
                        self.submit_next_layer(state)
                all_futures = [f for st in self.states for f in st.futures]
                if pending_keys:
                    all_futures.append(pending_keys[0][1])
                if not all_futures:
                    # 窗口为空但还有组没提交（parallel_groups 小于组数时会发生）：
                    # 回到第 1 步继续提交，不能在这里直接收工。
                    if self.next_group < len(self.image_groups):
                        continue
                    break
                done, _ = cf.wait(all_futures, return_when=cf.FIRST_COMPLETED)
                for state in self.states:
                    for fut in list(state.futures):
                        if fut in done:
                            index = state.futures.pop(fut)
                            self.collect_future(fut, state, index)
                    if not state.futures and state.layer_pos < len(state.layers):
                        self.submit_next_layer(state)

            if self.next_group != len(self.image_groups):
                # 漏提交/提前退出会让归档静默缺条目。宁可当场失败，也不要写出一个
                # 看起来正常、实际少了文件的归档。
                raise PxcsFormatError(
                    t(
                        "create.groups_incomplete",
                        done=self.next_group,
                        total=len(self.image_groups),
                    )
                )

            for group in self.file_groups:
                self.committer.write_files(group)

            # 全部条目写完后收尾。
            flags = compute_flags(self.committer.entries)
            final_path, archive_size = self.writer.finish(self.committer.entries, flags)
            if self.opts.self_check:
                # 刚写完的归档立刻重开：宁可当场报错，也不要留下一个读不出来的文件。
                _self_check_archive(final_path, len(self.committer.entries), self.opts.password)
            self.stats.archive_bytes = archive_size
            self.stats.volumes = len(self.writer.output_files)
            # 引用深度只统计差分条目：key/raw 的 depth=0 会把均值稀释得没意义。
            residual_depths = [
                e.depth for e in self.committer.entries if e.codec in RESIDUAL_CODECS
            ]
            self.stats.max_depth = max(residual_depths, default=0)
            self.stats.mean_depth = (
                sum(residual_depths) / len(residual_depths) if residual_depths else 0.0
            )
            self.stats.elapsed = time.perf_counter() - self.started
            # 真实进程峰值，用来和 budget.peak（内部记账）对照。
            self.stats.peak_rss_bytes = peak_rss_bytes()
            self.progress.update(len(self.work_items), self.current_name or str(self.input_paths[0]),
                            self.total_source, archive_size)
            self.progress.finish()
            if self.opts.verbose and not self.opts.quiet:
                # 让用户能看到内存护栏是否真的生效，而不是只看到一句"上限"。
                print(
                    t(
                        "create.memory_stats",
                        peak=human_size(self.budget.peak),
                        budget=human_size(self.budget.total),
                        waits=self.budget.waits,
                    )
                )
        except BaseException:
            self.writer.abort()
            raise
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.payloads.close()

        if not self.opts.quiet:
            _print_summary(self.stats, final_path, self.opts)
        return self.stats


def create_grouped_archive(output: Path, inputs: Iterable[str], opts: CreateOptions) -> CreateStats:
    return GroupedCreator(output, inputs, opts).run()

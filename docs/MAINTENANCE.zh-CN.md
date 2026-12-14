# 核心代码维护说明

`pxcs_core.archive` 是稳定的对外入口。内部实现直接导入所属模块，不能反向导入
`archive.py` 或 `grouped_create.py`。这两个文件保留兼容导出，便于现有 CLI、脚本
和使用者继续调用。

## 模块职责

| 模块 | 职责 |
|---|---|
| `models.py` | 创建配置、操作统计、扫描记录；不执行归档操作 |
| `scan.py` | 图片头探测、初步分组、输入产物过滤 |
| `restore.py` | 引用链解析、解码缓存、原始字节恢复 |
| `extract.py` | 输出格式、路径冲突、文件提取与并发 |
| `verify.py` | metadata/quick/full/source 校验与任务分配 |
| `listing.py` | list/info 的文本与 JSON 展示 |
| `estimate.py` | 抽样、重复统计、体积估算 |
| `creation/__init__.py` | 创建参数检查、创建引擎分派 |
| `creation/natural.py` | natural 模式的历史搜索策略 |
| `creation/planning.py` | 缩略图聚类、参考树规划；不写归档 |
| `creation/encoding.py` | 单个 key/差分的编码任务；不修改索引 |
| `creation/types.py` | 编码结果与组依赖状态 |
| `creation/grouped.py` | `GroupedCreator`：线程任务、依赖层、资源生命周期 |
| `creation/commit.py` | `GroupCommitter`：写条目、去重、最终引用、跨组 key 引用 |
| `creation/payloads.py` | 限制待写 payload 的内存占用，必要时临时落盘 |
| `creation/entry.py` | 条目构造、创建摘要、结构自检 |

容器布局由 `container.py` / `format.py` 管理，分卷由 `volumes.py` 管理。
图片的模差分和 RGB/RGBA 引用转换归 `codec.py`；不要在调度器里重复实现。

## 创建时的状态所有权

1. Worker 只返回编码结果，不写 `entries`、进度或共享统计。
2. 调度器拥有 Future、组状态和供子节点使用的重建像素。收集结果时把像素
   所有权转交给依赖缓存，结果对象不再持有它；旧层失去用途后应可立即释放。
3. 提交器拥有 writer、条目表、去重表和跨组 key 表。成功提交后通过回调报告
   进度；调度器不能自行拼接条目引用。
4. 规划父节点和编码时实际使用的父节点是两件事。必须保留 `ref_member`，并在
   提交时处理父节点失败、raw 回退和子树回退，不能从规划树重新猜实际引用。
5. `ref < id`、真实链深度、跨 mode 的常数 alpha 规则始终由写入和读取端共同守住。

## 内存和临时空间

Worker 工作集继续使用 `MemoryBudget`。待写 payload 另有独立缓冲，最多使用配置
预算的四分之一；超出后写入系统临时目录中的私有 `pxcs-payloads-*` 目录，提交时
只读取当前条目的内容。正常退出和异常退出都会清理这些临时文件。

这不是进程 RSS 的硬上限：解码库、索引、参考像素、工作线程和单张超预算图片
仍有额外占用。暂存路径受系统 `TEMP`/`TMP` 配置影响，需要可用磁盘空间。
目前仍按依赖层调度和按组提交；改为逐节点调度应作为单独的行为变更验证。

## 估算的边界

抽样保留源相对路径与文件名，避免改变 regex 分组及 `folder` 引用范围。
优先保留整组，超大组取能容纳的前缀，严格限制样本文件数和源字节数。
中心值按样本总归档字节 / 样本总源字节外推，包含容器开销。

样本范围体现压缩比差异，并非总体归档大小的统计置信区间。局部抽样仍可能
遗漏其他类型的图片或参考关系；没有可容纳的样本时保守按源大小报告。
加密开销与分卷开销仍不纳入试算。

## 验证修改

```powershell
python -X utf8 -m tools.check
python -X utf8 -m unittest tests.test_pxcs_optimization
```

黄金向量在相同 zlib 版本下要求字节一致；不同版本下验证解码后的像素及元数据。
不得通过重新生成向量掩盖格式回归。

性能修改还应在同一份 SSD 样本、相同参数和 Python 环境下与旧版对照，用
`tools.pxcs_compare` 比较 payload、引用和元数据，并执行完整校验和提取像素比较。
整个归档含随机 `archive_id`，不能要求整文件 SHA-256 相同。

内部测试的 mock 必须作用于实际查找符号的模块。例如编码故障注入作用于
`creation.encoding` 或调度器的调用点，写入故障作用于 `creation.commit`，
结构自检作用于 `creation.entry`。兼容导出的别名不会转发 monkey-patch。

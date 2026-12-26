<p align="center">
  <img src="docs/assets/icon.png" width="120" alt="PXCS 图标">
</p>

# PXCS — Picture eXtreme Compression Set

[English](README.md) | **简体中文**

PXCS 把一个图片集合打包成单个 `.pxcs` 归档，并且让"近似重复"的图片变得很便宜：
同一作品的所有变体共享一张参考图，其余的只存相对它的差分。

它是按图集真实的样子设计的——一张画配 40 个差分、一个角色 90 套衣服、一堆只差 seed 的
AI 输出。通用压缩工具（7z / zip / tar）把每张 PNG 当成独立数据块，对这类内容基本无能为力；
PXCS 先解码成像素，找到参考图，只存变化的部分。

**命名。** PXCS = *Picture eXtreme Compression Set*，指归档格式（`.pxcs`）；PXC 是格式
内部的关键帧编码器，不是独立产品。

```
图集目录/                        PXCS 归档
  ├─ 001_a.png   ┐
  ├─ 001_b.png   ├─ 组 (lossy, 1200×1800, RGB)
  └─ 001_c.png   ┘   关键帧 = 001_a.png  → webp_lossless / pxc keyframe
                     b, c  → 相对关键帧的差分 → pxc_residual / zlib_residual
  ├─ 002.png         单张成组 → 自己就是关键帧
  └─ notes.txt       非图片文件 → deflate
```

## 效果

压缩率 = 归档大小 / 源大小，越低越好。9 个图集，2026-11-20，
对比已发布的 1.4.0 与 1.4.1 的组内参考树：

| 图集 | 规模 | 1.4.0 | 1.4.1 |
|---|---:|---:|---:|
| PNG 差分集（全集 53.9 GiB） | 53.9 GiB | — | **16.3%** |
| PNG 差分集（单个角色） | 1.3 GiB | 26.8% | **10.2%** |
| JPEG 差分集（中等） | 10.6 GiB | 66.7% | **59.3%** |
| PNG 差分集（混合） | 2.1 GiB | 42.0% | **37.2%** |
| JPEG 差分集（中等） | 2.7 GiB | 16.1% | **11.8%** |
| JPEG 差分集（大） | 13.8 GiB | 31.1% | **28.6%** |
| JPEG 散图（无差分） | 3.1 GiB | 80.8% | 80.6% |

散图几乎没变化——没有邻居可以差分。收益集中在"多张变体共享同一底图"的集合并随变体密度增长。

更大的 15 图集语料（84.2 GiB / 14 590 张）见
[docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md)，包含耗时与按 codec 的字节构成。

收益主要来自三件事：**按内容分组**（同分辨率不等于同一作品，所以用 32×32 缩略图再切一刀）、
**组内参考树**（每张变体参考"最像的已规划成员"，而不只是一张关键帧），以及
**JPEG 无损重打包**（没有邻居可差分的 JPEG 用 JPEG XL 转码，通常是原大小的 79%）。

## 功能

- **组内参考树差分**：每张变体参考"最像的已规划成员"（有损深度 6、无损 8），
  而不是只对着一张关键帧。JPEG / PNG / TIFF / WebP / RGBA 都支持。
- **逐条目选编码器**：差分不比原图小就立刻回退 `raw`，分组分错了最多浪费一次尝试，不会变大。
- **跨组 key 引用（可选）**：新组的 key 如果和已经写入的同分辨率 key 足够像，就写成
  它的差分，避免同一作品因为 RGB/RGBA 或聚类边界被拆成两份 key。**默认关闭**；
  `--key-ref-scope folder` 只比同目录，`resolution` 可跨目录。
- **JPEG XL 无损重打包**（`jpegxl` codec）：JPEG 转成 JXL，提取时**逐字节还原**原始文件，
  通常小 20–27%。
- **分卷**：拆成 `.001/.002/...`，从任意一卷提取。
- **加密**：AES-256-GCM + Argon2id，可选加密文件名，每条消息独立 nonce 并绑定归档 id。
  见 [SECURITY.zh-CN.md](SECURITY.zh-CN.md)。
- **压缩预设与试算**：`--preset lossless|balanced|max|custom`；
  `--dry-run` 先扫描、精确统计重复、整组抽样实际编码，给出体积区间与建议线程/内存。
- **校验等级**：`verify --level metadata|quick|full|source`。`quick` 只验 payload
  CRC/SHA，不重建图片；`full` 才真正解码并比对像素哈希。
- **读取加固**：有界 zlib 解压、引用链深度校验、KDF 参数读侧上限
  （高开销参数需 `--allow-expensive-kdf`）。见 [SECURITY.zh-CN.md](SECURITY.zh-CN.md)。
- **大文件流式**：≥64 MiB 的非图片文件按块读写，抽样判断是否值得压缩，不整块读入。
- **并行 create / verify / extract**；创建阶段按工作集预算控制并发，摘要会打印真实
  峰值 RSS。预算不等于进程 RSS 硬上限，详见维护说明。
- **中英双语界面**：`--language chinese_simp|english`。

## 快速开始

**只想用工具？** [Releases](https://github.com/zhichelong/pxcs/releases) 页有预编译的
Windows 单文件版，不需要装 Python。

从源码运行需要 Windows + Python 3.10 以上（其它平台未测试，见下文）。

```powershell
git clone <本仓库> pxcs
cd pxcs
python -m pip install -e ".[all]"

# 手边没有图？先造一组合成样本
python tests\make_samples.py C:\pxcs-demo

# 创建
python pxcs.py create -i C:\pxcs-demo -o C:\pxcs-demo\demo.pxcs

# 查看
python pxcs.py list C:\pxcs-demo\demo.pxcs --long

# 校验
python pxcs.py verify C:\pxcs-demo\demo.pxcs

# 取回
python pxcs.py extract C:\pxcs-demo\demo.pxcs -o C:\pxcs-restored
```

全部在本地完成，这个项目没有任何联网代码。

两点安装说明：界面默认简体中文，加 `--language english`（或在 `config/config.json` 里把
`"language"` 改成 `english`）切到英文；`language/` 和 `config/` 是从源码树读的，所以要
在仓库目录里运行，或者用上面的可编辑安装（`-e`）——普通的 wheel 安装不会带上这两个目录。

## 命令

直接运行 `pxcs "C:\pictures\[作品]差分"` 时，会在输入目录的同级生成
`C:\pictures\[作品]差分.pxcs`，不受当前工作目录影响。名称保留方括号、空格及点；
旧配置中的 `normal_mode.name_parts` 不再参与命名。

| 命令 | 作用 |
|---|---|
| `create -i DIR [DIR...] -o OUT.pxcs` | 创建归档 |
| `list ARCHIVE [--long] [--json]` | 列出条目、编码器、大小 |
| `extract ARCHIVE [-o DIR] [--name PATTERN...]` | 提取文件 |
| `verify ARCHIVE [--quick]` | 完整校验或只校验 CRC |
| `info ARCHIVE` | 头部、版本、分卷信息 |

`create` 常用参数：

| 参数 | 作用 |
|---|---|
| `--threads N` | worker 线程数（默认用满所有核） |
| `--parallel-groups N` | 同时在跑的组数（默认自动） |
| `--memory-limit 4G` | 创建任务的内存预算（默认可用物理内存的 60%） |
| `--residual-codec zlib\|pxc\|auto` | 差分残差压缩方式，默认 `zlib`。详见下方实测。 |
| `--fast` | 显式选择 zlib，优先于 `--residual-codec` |
| `--no-cluster` | 关闭按缩略图的组内切分 |
| `--no-jxl` | 关闭 JPEG XL 重打包及 PNG 的无损 JXL 回退 |
| `--volumes --volume-size 4G` | 分卷 |
| `--ask-password` / `--password-file PATH` | 加密归档 |
| `--group-mode resolution\|regex\|natural` | 分组方式 |

### 差分编码：创建速度与归档体积

在两套 PNG 变体集（共 253 张、8 线程）上，1.9.0 优化后 PXC 创建总耗时
从 **646.64 秒降至 222.24 秒**，条目载荷逐字节一致，完整校验从 173.04 秒
降至 117.09 秒。两套图逐张还原后与源 PNG 像素一致。

另一组 663 张图（9.94 GiB）的实测，开启 2000 MiB 分卷，两个归档都没有有损差分：

| 残差编码 | 实际文件总大小 | 占原始体积 | 卷数 |
|---|---:|---:|---:|
| 优化后 PXC | 1.72 GiB | 17.32% | 1 |
| zlib | 2.57 GiB | 25.86% | 2 |

PXC 在这组图上少占 **33.0%**。PXC 运行日志的 5 分 06 秒来自进度条，
zlib 的 116.23 秒包含扫描和收尾，两者采用不同的计时口径。

批量打包优先用默认的 `zlib`。如果长期保存更在意空间，可以试
`pxcs create -i "图集" -o "图集.pxcs" --residual-codec pxc`。普通模式从
`config.json` 的 `create.residual_codec` 读取设置。若同时指定 `--fast`，
程序优先选 zlib。16 位残差使用 PXC，`natural` 模式也沿用 PXC。

是否量化由量化设置和输入类型决定。两种编码都能精确保存 `q=0` 的残差。

### 提取方式和校验报告

| 用法 | 行为 |
|---|---|
| `extract` 或 `--restore auto` | 优先恢复原文件字节。重建的 JPEG/WebP 写为 PNG 或 TIFF，其他可无损保存的输出沿用原格式。 |
| `--restore original` | 要求所有选中条目可恢复原字节。发现不可恢复条目时在写入前报错。 |
| `--restore pixels` | 写出图像重建像素，使用 PNG 或 TIFF。旧 `--lossless` 是兼容别名。 |
| `--restore reencode` | 显式有损重编码 JPEG/WebP，默认质量参数 95。单独指定 `--quality` 也会进入此模式。 |
| `--restore legacy` | 沿用 1.7 的默认提取策略。 |

提取前按实际输出扩展名检查同名冲突。用 `--on-conflict error/skip/rename`
选取处理方式。恢复摘要分别显示归档时已量化和提取时有损重编码的数量。

`verify --json` 按条目报告载荷、重建像素哈希和原始字节哈希的覆盖。
`verify --level source` 会与归档记录的源文件 SHA-256 核对。某条目没有可恢复
的原始码流或历史文件未记录源哈希时，报告该项无法提供。全部检查正常时退出
0，有实际失败时退出 1，源字节验证覆盖不足时退出 3。

`create --preset pixel-lossless` 关闭差分量化，原 `lossless` 名称继续可用。
`--jpeg-pixel-lossless` 只约束 JPEG 的解码像素，适用于 `resolution` 和
`regex` 分组。JPEG 原文件、无损重打包 JXL 和可用的像素载荷按体积择优。
PNG 的 WebP 关键帧超出 16383 像素单边限制或编码失败时，尝试像素无损 JXL，
并作解码回验。JXL 不适用或不节省空间时保存原文件。当前 Pillow 无法保留的
多通道 16-bit PNG 也以原始文件保存。

## 格式与规格

| 文档 | 内容 |
|---|---|
| [docs/FORMAT.zh-CN.md](docs/FORMAT.zh-CN.md) | 容器布局、头/尾、索引、分卷、加密封装 |
| [docs/CODEC.zh-CN.md](docs/CODEC.zh-CN.md) | PXC tile 编码器：模式、比特布局、黄金向量 |
| [docs/BENCHMARKS.zh-CN.md](docs/BENCHMARKS.zh-CN.md) | 语料、压缩率、耗时、字节构成 |
| [docs/VALIDATION.zh-CN.md](docs/VALIDATION.zh-CN.md) | 每轮优化的工程记录 |

英文版本：[FORMAT.md](docs/FORMAT.md)、[CODEC.md](docs/CODEC.md)。

`pxcs.py` 是上面文档里描述的归档 CLI；`pxc.py` 是更早的单图工具（裸 `.pxc` codec 流，
已被 `.pxcs` 取代），保留它是为了让旧文件还能读。

格式版本：读取端支持 minor 0–7。默认写出 `1.2`（加密时 `1.3`，含 `jpegxl` 条目时 `1.4`；
跨 mode 残差引用为 `1.5`；zlib 残差带 `entry.meta` 元数据为 `1.6`，PNG 像素无损 JXL 关键帧为 `1.7`），
所以普通归档旧读取程序仍然能打开，只有用到新语义的归档才要求新版。

## 正确性保证

项目的优先级顺序是：**正确性 > 压缩率 > 速度**。

- payload 是确定性的：同样输入和参数产出逐字节相同的 payload。整个归档不是确定的
  （带随机 `archive_id`），所以对比要用 `tools/pxcs_compare.py` 比 payload。
  条目的**物理顺序**取决于并行完成顺序，不属于格式契约。
- 差分失败会回退 `raw` 并记录 `reason`，不会静默丢弃；组提交失败会中止整个归档，
  绝不写出一份少条目的归档。
- `verify` 会解码而不只是算哈希，篡改的 payload 能被发现（`tests/test_pxcs_resilience.py`）。
- 黄金向量锁死 codec 的字节布局，重构不会悄悄改变格式（`tests/test_pxc_golden.py`）。

## 平台

目前只支持 Windows：代码用 `ctypes`/Win32 读峰值工作集，并假设 NTFS 路径语义。
Linux/macOS 上 create/list/extract 大多能跑但没有测试覆盖，`GetProcessMemoryInfo` 还没有回退实现。

在 Windows 11 + Python 3.11.9 上测试。

## 状态

Beta。格式已经稳定到可以存真实档案（作者自己的图集就在里面），但仍在小版本迭代。
向后兼容是硬性要求：读取端必须能打开历史上写出的一切。

## 许可

MIT，见 [LICENSE](LICENSE)。第三方组件及其许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

维护模块划分与验证约定见 [维护说明](docs/MAINTENANCE.zh-CN.md)。

1.8 开发分支的分组策略、参数与限制见 [分组开发记录](docs/GROUPING-1.8.zh-CN.md)。

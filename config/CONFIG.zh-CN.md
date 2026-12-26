# PXCS 配置说明

适用于 **PXCS 1.9.0**。本说明对应同目录的 `config.json`。英文版见 [CONFIG.en.md](CONFIG.en.md)。

用文本编辑器修改 `config.json`，保存为 UTF-8。JSON 的键和字符串用双引号，布尔值写成 `true` 或 `false`。不要在 JSON 中添加注释或尾逗号。表中的默认值指程序未收到其他设置时使用的值。

同一个键出现在多个配置文件时，优先级从高到低为 `PXCS_CONFIG` 指定的文件、当前工作目录的 `config/config.json`、程序目录的 `config/config.json`、内置默认值。源码运行还会读取仓库内的默认配置。显式命令行选项通常覆盖对应的配置默认值，创建预设还会设置量化和参考深度等参数。**普通模式**指直接运行 `pxcs <文件夹>` 或把文件夹拖到程序上。

## 界面与进度

| 参数 | 默认值 | 用途 |
|---|---|---|
| `language` | `"chinese_simp"` | 界面语言。随程序提供的语言为简体中文 `chinese_simp` 和英文 `english`，也可填已有语言包的代码。单次运行可用 `--language english` 覆盖。 |
| `progress.enabled` | `true` | 显示创建时的进度。用 `false` 或 `create --no-progress` 关闭进度显示。 |
| `progress.details` | `false` | 在创建进度中显示单个文件的处理明细。打开后可看到参考图、差分或原样保存等信息。对应 `create --details`。 |
| `progress.detail_lines` | `3` | 同时保留的最近明细行数。填非负整数，`0` 隐藏明细。需要开启进度和明细。对应 `--detail-lines`。 |
| `progress.refresh_seconds` | `0.2` | 普通模式进度刷新的最小间隔，单位为秒。配置下限为 `0.05`。 |
| `normal_mode.pause_on_finish` | `true` | 普通模式结束后等待回车，方便从资源管理器启动时查看结果。自动化使用可设为 `false`。 |
| `normal_mode.show_groups` | `true` | 普通模式是否列出各分组的图片数和首张候选图。 |

## 创建与分组

| 参数 | 默认值 | 用途 |
|---|---|---|
| `create.group_mode` | `"resolution"` | `resolution` 先按宽、高、像素模式和来源类别分桶，再按内容分组。`regex` 还用文件名正则分桶。`natural` 使用旧版的按文件顺序搜索参考图方式。对应 `--group-mode`。 |
| `create.group_regex` | `"\\d+_p"` | `regex` 模式下匹配不带扩展名的文件名。优先使用第一个捕获组，否则使用整个匹配结果。表中是 JSON 可直接填写的写法，其中 `\\` 解析后是一个反斜杠。对应 `--group-regex`。 |
| `create.group_regex_fallback` | `"resolution"` | **整批图片都未命中正则时**的处理方式。`resolution` 回到分辨率分组，`singleton` 每张单独成组，`error` 报错。有图片命中时，未命中的图片各自成组。对应 `--group-regex-fallback`。 |
| `create.similarity_method` | `"adaptive"` | `adaptive` 用等比例缩略图和多个代表图判断相似度。`legacy` 使用 1.7 的固定 32×32 灰度缩略图策略。用于 `resolution` 和 `regex`。对应 `--similarity`。 |
| `create.similarity_size` | `120` | `adaptive` 缩略图的长边像素数，`32–256`。只影响分组和参考图选择，归档保留图像原尺寸。对应 `--similarity-size`。 |
| `create.similarity_match` | `0.5` | `adaptive` 分组要求的最低相近像素比例，大于 `0` 且不超过 `1`。`0.5` 表示至少 50%，程序还会检查边缘区域。对应 `--similarity-match`。 |
| `create.similarity_tolerance` | `3` | `adaptive` 比较缩略图时容许的灰度和透明度差值，`0–32`。RGB 有单独的颜色检查。对应 `--similarity-tolerance`。 |
| `create.tree_depth` | `0` | `create` 命令中分组参考树的最大深度，`0–255`。`0` 按来源自动选择，有损来源为 6，无损来源为 8。值越大，单张图片可能需要还原更多参考图。对应 `--tree-depth`。普通模式使用自动深度。 |
| `create.key_ref_scope` | `"off"` | 跨组关键帧引用范围。`off` 关闭，`folder` 搜索同一目录下已写入的同尺寸关键帧，`resolution` 允许跨目录搜索同尺寸关键帧。程序还会检查像素模式和是否适合无损差分。对应 `--key-ref-scope`。 |
| `create.key_ref_distance` | `5.0` | 跨组参考候选允许的最大缩略图平均绝对差，`0–64`。值越小，候选要求越严格。对应 `--key-ref-distance`。 |
| `create.key_ref_min_saving` | `0.8` | 跨组差分可接受的大小比例，`0.1–1.0`。默认要求差分载荷小于原候选关键帧大小的 80%，也就是节省超过 20%。对应 `--key-ref-min-saving`。 |
| `create.show_groups` | `false` | `create` 命令是否列出分组信息。对应 `--show-groups`。普通模式使用 `normal_mode.show_groups`。 |

## 编码、性能和分卷

| 参数 | 默认值 | 用途 |
|---|---|---|
| `create.delta_quant` | `12` | JPEG、有损 WebP 等适用条目的差分量化步长，`0–255`。`0` 保留源图解码后的像素。更大的正数允许更大的近似误差。对应 `--delta-quant`，可被预设或 `--quant-list` 调整。 |
| `create.delta_quant_max` | `16` | 初始有损差分压缩不划算时可尝试的第二个量化步长，`0–255`。只有初始步长大于零且此值更大时才会尝试。对应 `--delta-quant-max`。 |
| `create.jpeg_pixel_lossless` | `false` | 设为 `true` 后，JPEG 差分始终使用 `q=0`，即使传入非零量化列表。程序比较差分、像素编码和可恢复原 JPEG 的存法。适用于 `resolution`、`regex`。可手动加入配置，或用 `--jpeg-pixel-lossless`。 |
| `create.residual_codec` | `"zlib"` | `resolution` 和 `regex` 分组的差分载荷编码。默认对 8 位残差使用 `zlib`，16 位使用 PXC。`auto` 保留旧策略，量化残差优先 zlib，无量化残差使用 PXC。可显式指定 `pxc`，或用 `--fast` 选择 zlib。`natural` 沿用 PXC 残差。 |
| `create.residual_min_zero_fraction` | `0.4` | 采用 zlib 的有损残差中，要求零差值所占的最低比例，`0–1`。低于阈值的候选会被放弃。`0` 关闭筛选。对应 `--residual-min-zero`。 |
| `create.preset` | `"custom"` | `create` 命令的可选预设。`custom` 使用单项设置，`balanced` 使用均衡设置，`max` 尝试更多编码设置，`pixel-lossless` 关闭量化。`lossless` 是 `pixel-lossless` 的兼容别名。可手动加入配置，或用 `--preset`。 |
| `create.decode_raw` | `false` | 对原样保存的图片关键帧仍尝试完整解码检查。单张 JPEG/WebP 原样保存时默认可略过完整解码，作为差分参考的图片仍会解码。对应 `--decode-raw`。 |
| `create.threads` | `0` | 创建时的工作线程数，配置范围 `0–256`。`0` 使用系统报告的逻辑 CPU 数。对应 `--threads`。 |
| `create.parallel_groups` | `0` | 同时处理的分组数，配置范围 `0–256`。`0` 以线程数为初始上限。实际并发还受线程数和内存预算限制。对应 `--parallel-groups`。 |
| `create.memory_limit_mb` | `0` | 普通模式的创建任务内存预算，单位 **MiB**。`0` 使用可用内存的约 60%，自动预算最低 512 MiB。正值的有效预算最低 16 MiB。这是调度预算，实际进程内存可能更高。显式 `create` 命令请用 `--memory-limit 2G` 等选项。 |
| `create.volumes` | `false` | 是否将一个归档分成多个文件。显式 `--volumes` 或 `--no-volumes` 可以覆盖配置。单独传入 `--volume-size` 也会启用分卷。 |
| `create.volume_size` | `4294967296` | 分卷启用时，每卷的最大大小，单位 **字节**，最小 1024。出厂值为 4 GiB。可用 `--volume-size 4G` 覆盖。 |

### 差分编码实测（`create.residual_codec`）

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

## 加密

加密选项用于显式 `create` 命令在提供归档口令时。请使用 `--ask-password` 或该命令支持的口令输入选项。配置文件中无需填写口令。

| 参数 | 默认值 | 用途 |
|---|---|---|
| `crypto.kdf` | `"auto"` | 用于归档口令的密钥派生方式。`auto` 优先用可用的 Argon2id，否则选 scrypt。也可显式指定 `argon2id` 或 `scrypt`。对应 `--kdf`。 |
| `crypto.encrypt_filenames` | `true` | 加密归档时是否加密索引和条目文件名。设为 `false` 时索引可见，载荷仍按加密归档保存。对应 `--encrypt-names` / `--no-encrypt-names`。 |
| `crypto.kdf_memory_kib` | `262144` | Argon2id 的内存成本字段，单位 **KiB**，默认等于 256 MiB。当前版本会解析这个键，但 `create` CLI 未传递该值。 |
| `crypto.kdf_iterations` | `3` | Argon2id 的迭代轮数。当前版本会解析这个键，但 `create` CLI 未传递该值。 |
| `crypto.kdf_lanes` | `4` | Argon2id 的并行度参数。当前版本会解析这个键，但 `create` CLI 未传递该值。 |

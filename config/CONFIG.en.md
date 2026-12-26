# PXCS configuration reference

For **PXCS 1.9.0**. This guide describes the `config.json` in this folder. See [CONFIG.zh-CN.md](CONFIG.zh-CN.md) for Chinese.

Edit `config.json` as UTF-8 in a text editor. Use double quotes for keys and strings, and write booleans as `true` or `false`. JSON does not allow comments or trailing commas. The tables give the program defaults.

When several configuration files provide the same key, the highest priority is the file named by `PXCS_CONFIG`, followed by `config/config.json` in the working directory, then `config/config.json` beside the executable, then the built-in defaults. Running from source also loads the repository configuration. Explicit command-line options generally override the corresponding configuration defaults. Creation presets can set quantization, reference depth, and other options. **Normal mode** means running `pxcs <folder>` or dropping a folder onto the executable.

## Interface and progress

| Setting | Default | Effect |
|---|---|---|
| `language` | `"chinese_simp"` | Interface language. Bundled choices are `chinese_simp` and `english`. You can also select another installed language pack by its code. Use `--language english` for a single run. |
| `progress.enabled` | `true` | Show progress while creating an archive. Set it to `false` or use `create --no-progress` to hide the progress display. |
| `progress.details` | `false` | Show individual file operations in the progress display, such as reference selection, delta encoding, and original-byte storage. Corresponds to `create --details`. |
| `progress.detail_lines` | `3` | Number of recent detail lines displayed at once. Use a nonnegative integer. `0` hides details. Requires progress and details to be enabled. Corresponds to `--detail-lines`. |
| `progress.refresh_seconds` | `0.2` | Minimum interval between progress updates in normal mode, in seconds. The configuration minimum is `0.05`. |
| `normal_mode.pause_on_finish` | `true` | Wait for Enter after a normal-mode run so the result remains visible when launched from File Explorer. Set to `false` for unattended use. |
| `normal_mode.show_groups` | `true` | List the image count and first candidate image for each group in normal mode. |

## Creation and grouping

| Setting | Default | Effect |
|---|---|---|
| `create.group_mode` | `"resolution"` | `resolution` first buckets by width, height, pixel mode, and source type, then groups by image content. `regex` also buckets by a filename pattern. `natural` uses the older file-order reference search. Corresponds to `--group-mode`. |
| `create.group_regex` | `"\\d+_p"` | Pattern matched against the filename without its extension in `regex` mode. The first capture group supplies the key when present. Otherwise the whole match supplies it. The table shows JSON syntax, where `\\` decodes to one backslash. Corresponds to `--group-regex`. |
| `create.group_regex_fallback` | `"resolution"` | Action when **no image in the batch** matches. `resolution` falls back to resolution grouping, `singleton` puts each image in its own group, and `error` aborts. If some images match, each unmatched image gets its own group. Corresponds to `--group-regex-fallback`. |
| `create.similarity_method` | `"adaptive"` | `adaptive` compares proportional thumbnails and multiple representatives. `legacy` uses the 1.7 fixed 32×32 grayscale thumbnail strategy. Used by the `resolution` and `regex` engines. Corresponds to `--similarity`. |
| `create.similarity_size` | `120` | Long edge of an `adaptive` thumbnail, in pixels, from `32` to `256`. Affects grouping and reference selection while the archived image retains its original dimensions. Corresponds to `--similarity-size`. |
| `create.similarity_match` | `0.5` | Minimum fraction of matching thumbnail positions for `adaptive` grouping, greater than `0` and at most `1`. `0.5` means at least 50%. Edge regions are checked as well. Corresponds to `--similarity-match`. |
| `create.similarity_tolerance` | `3` | Allowed grayscale and alpha differences in `adaptive` comparisons, from `0` to `32`. RGB has a separate color check. Corresponds to `--similarity-tolerance`. |
| `create.tree_depth` | `0` | Maximum depth of the grouped reference tree for the `create` command, from `0` to `255`. `0` selects 6 for lossy sources and 8 for lossless sources. Greater depth can require decoding more references to restore one image. Corresponds to `--tree-depth`. Normal mode uses automatic depth. |
| `create.key_ref_scope` | `"off"` | Scope for cross-group keyframe references. `off` disables the feature. `folder` searches previously written, same-size keyframes in the same directory. `resolution` permits that search across directories. Pixel mode and lossless delta eligibility still apply. Corresponds to `--key-ref-scope`. |
| `create.key_ref_distance` | `5.0` | Maximum mean absolute thumbnail difference for a cross-group reference candidate, from `0` to `64`. Lower values require a closer match. Corresponds to `--key-ref-distance`. |
| `create.key_ref_min_saving` | `0.8` | Maximum size ratio for an accepted cross-group delta, from `0.1` to `1.0`. At the default, the delta must be smaller than 80% of the candidate keyframe payload, a saving of more than 20%. Corresponds to `--key-ref-min-saving`. |
| `create.show_groups` | `false` | List group details with the `create` command. Corresponds to `--show-groups`. Normal mode uses `normal_mode.show_groups`. |

## Encoding, performance, and volumes

| Setting | Default | Effect |
|---|---|---|
| `create.delta_quant` | `12` | Delta quantization step for eligible sources such as JPEG and lossy WebP, from `0` to `255`. `0` preserves the decoded source pixels. Larger positive values allow more approximation. Corresponds to `--delta-quant`. Presets and `--quant-list` can change the candidates. |
| `create.delta_quant_max` | `16` | Second quantization step to try when an initial lossy delta is too large, from `0` to `255`. Used only if the initial step is positive and this value is greater. Corresponds to `--delta-quant-max`. |
| `create.jpeg_pixel_lossless` | `false` | When enabled, JPEG deltas use `q=0`, including when a nonzero quantization list is given. The writer compares pixel payloads with options that can restore the original JPEG. Applies to `resolution` and `regex` groups. Add this key manually or use `--jpeg-pixel-lossless`. |
| `create.residual_codec` | `"zlib"` | Delta payload codec for `resolution` and `regex` groups. The default uses zlib for 8-bit residuals and PXC for 16-bit residuals. `auto` keeps the earlier strategy of zlib for quantized deltas and PXC for unquantized deltas. Select `pxc` explicitly, or use `--fast` for zlib. The `natural` engine uses PXC residuals. |
| `create.residual_min_zero_fraction` | `0.4` | Minimum fraction of zero differences in a lossy zlib delta candidate, from `0` to `1`. Candidates below the threshold are discarded. `0` disables the filter. Corresponds to `--residual-min-zero`. |
| `create.preset` | `"custom"` | Optional preset for the `create` command. `custom` uses individual settings, `balanced` selects balanced settings, `max` tries more encoding options, and `pixel-lossless` disables quantization. `lossless` is a compatibility alias for `pixel-lossless`. Add this key manually or use `--preset`. |
| `create.decode_raw` | `false` | Attempt a full decode check for keyframes stored as original bytes. Standalone JPEG/WebP keyframes can otherwise skip the full decode. Images needed as delta references are decoded. Corresponds to `--decode-raw`. |
| `create.threads` | `0` | Number of creation worker threads, with a configuration range of `0–256`. `0` uses the logical CPU count reported by the system. Corresponds to `--threads`. |
| `create.parallel_groups` | `0` | Number of groups to process concurrently, with a configuration range of `0–256`. `0` starts with the thread count as the limit. The thread count and memory budget can reduce actual concurrency. Corresponds to `--parallel-groups`. |
| `create.memory_limit_mb` | `0` | Normal-mode creation task budget in **MiB**. `0` uses about 60% of available memory with a minimum automatic budget of 512 MiB. A positive value has a minimum effective budget of 16 MiB. This is a scheduling budget and process memory can exceed it. With the explicit `create` command, use an option such as `--memory-limit 2G`. |
| `create.volumes` | `false` | Split an archive across multiple files. Explicit `--volumes` or `--no-volumes` overrides the setting. Supplying `--volume-size` alone also enables splitting. |
| `create.volume_size` | `4294967296` | Maximum size of each volume when splitting is enabled, in **bytes**, with a minimum of 1024. The default is 4 GiB. An option such as `--volume-size 4G` can override it. |

### Residual codec comparison (`create.residual_codec`)

Across two PNG variant sets (253 images, eight workers), the 1.9.0 PXC encoder
reduced total creation time from **646.64 s to 222.24 s**, with byte-identical
entry payloads. Full verification went from 173.04 s to 117.09 s. All 253
reconstructed images matched the source PNG pixels.

In a separate run with 663 images (9.94 GiB) and 2,000 MiB volumes, both archives
contained zero lossy deltas:

| Residual codec | Total on-disk size | Share of input | Volumes |
|---|---:|---:|---:|
| Optimized PXC | 1.72 GiB | 17.32% | 1 |
| zlib | 2.57 GiB | 25.86% | 2 |

PXC saved **33.0%** on this collection. The PXC log's 5 min 06 s comes from
the progress display. The 116.23 s zlib summary includes scanning and finalization.

Use the default `zlib` for fast batch creation. If storage matters more, try
`pxcs create -i "images" -o "images.pxcs" --residual-codec pxc`. Passing a folder
directly reads `create.residual_codec` from `config.json`. When supplied, `--fast`
selects zlib. The writer uses PXC for 16-bit residuals and in `natural` mode.

Quantization depends on the quantization settings and input type. Both codecs
preserve `q=0` residuals exactly.

## Encryption

Encryption settings apply when supplying an archive password to the explicit `create` command. Use `--ask-password` or another password input option supported by the command. The configuration file does not need to contain the password.

| Setting | Default | Effect |
|---|---|---|
| `crypto.kdf` | `"auto"` | Password key derivation method. `auto` selects Argon2id when available and otherwise uses scrypt. You may explicitly choose `argon2id` or `scrypt`. Corresponds to `--kdf`. |
| `crypto.encrypt_filenames` | `true` | Encrypt the index and entry names when the archive is encrypted. With `false`, the index is visible and payloads are still stored encrypted. Corresponds to `--encrypt-names` / `--no-encrypt-names`. |
| `crypto.kdf_memory_kib` | `262144` | Argon2id memory cost field in **KiB**, defaulting to 256 MiB. This version parses the key, but the `create` CLI does not pass the value to the writer. |
| `crypto.kdf_iterations` | `3` | Argon2id iteration count. This version parses the key, but the `create` CLI does not pass the value to the writer. |
| `crypto.kdf_lanes` | `4` | Argon2id parallelism setting. This version parses the key, but the `create` CLI does not pass the value to the writer. |

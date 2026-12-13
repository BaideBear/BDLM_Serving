# LLaDA 2.0-mini Mixed-Q 运行时提速（2026-12-13）

优化复用已提交 KV 前缀的槽位索引和紧凑 FA2 元数据，合并 logits 有限性标志与采样结果的设备读回，并用原生扩展扫描 KV token 账本。前缀冲突、设备所有权、缓存 prompt 和脏 token 核对仍在执行。优化以冻结源码覆盖补丁和显式运行配置归档。仓库默认发布入口沿用既有配置。

## 结果

ShareGPT、WildChat 和 LongBench 各覆盖 BS1/2/4/8/16/32/64/128/256，共 27 项优化版结果。其中 25 项是本轮测速，LongBench BS128、BS256 沿用已验收的实验结果。优化版统一使用 0% 时间余量、关闭软 Q 上限、MASK 阈值 0.95、关闭 T2T、2B 的 head MASK 门槛为 0，最多输出 512 个新 token。

| LongBench 同卡、0% 余量配对 | 原版全局 tok/s | 优化版全局 tok/s | 全局变化 | Decode CUDA 变化 |
| --- | ---: | ---: | ---: | ---: |
| BS64 | 1,272.61 | 1,496.84 | +17.6% | +0.56% |
| BS128 | 1,478.61 | 1,843.54 | +24.7% | +0.68% |
| BS256 | 1,625.65 | 2,194.05 | +35.0% | +0.40% |

三组配对的交付 token 数、decode forward 数和实际 Q 一致。BS256 的 1,024 条输出 token 指纹和逐波工作量指纹也一致。BS256 相对同卡、同为 512 条预热的 FOCUS（1,955.49 tok/s）领先 12.2%。

相对历史 Mixed-Q 档案，27 项中有 23 项全局吞吐更高。三个 BS1 点下降 0.2%–2.3%。其余 24 个旧版对照使用 10% 时间余量。FOCUS 的历史曲线使用 0 条显式预热，27 个对照中 17 个跨卡。图中的空心菱形标记 LongBench BS256 的同卡、同预热 FOCUS 复测。

| 内容 | 数据 | 图 |
| --- | --- | --- |
| 优化前后 27 项 | [全局与 Decode CUDA 吞吐、设备、余量及指纹](results/llada20-speed-optimized-headroom0.csv) | [三套负载吞吐图](figures/llada20-speed-optimized-headroom0.png) |
| 优化版与 FOCUS 的 27 项全局吞吐 | [完整对照及预热口径](results/llada20-optimized-vs-focus-global-throughput.csv) | [FOCUS 全局吞吐对比](figures/llada20-optimized-vs-focus-global-throughput.png) |
| LongBench 高并发诊断 | [逐臂结果](results/llada20-longbench-focus-gap.csv) · [阶段计时](results/llada20-longbench-focus-gap-phases.csv) · [0% 余量旧版流水](results/llada20-longbench-soft-q-headroom-0.csv) | [BS256 同卡对比与耗时](figures/llada20-longbench-focus-gap.png) |

BS1–8 计时测前 256 条，BS16–256 测全部 1,024 条。Mixed-Q 在 BS≤64 预热 `4×BS` 个请求，BS128 预热 256 个，BS256 预热 512 个。全局吞吐用交付的非特殊 token 除以测量窗口墙钟，Decode CUDA 吞吐用同一分子除以 decoder forward 的 CUDA 事件时间。阶段拆分中把 logits 检查、设备读回和采样结算合计观察，因为优化把部分等待移入了采样读回。

## 复现

源码基线是 `7ccf09176227bdd22676f7b7645ec55745ad9e6c`。 [FIFO 覆盖补丁](source-overlays/fifo-profile.patch)提供 LLaDA 2.0 profile 和计量回执。 [KV 账本覆盖补丁](source-overlays/native-kv-ledger.patch)、[原生扩展源码](reproduce/kv_ledger.c)和[优化开关](reproduce/ledger.env)构成最终候选。 [实测源码 SHA-256](source-overlays/tested-files.sha256)对应两个节点上使用的源码。

需要 LLaDA 2.0-mini checkpoint、支持 KV-only prefill 的 SGLang 检出（实测提交 `5c8bd8b51b53b9b39eb1edec582ee43b21002106`）、对应模型环境，以及归档的冻结负载和 LLaDA 2.0 TPF atlas。Atlas 来自 `llada20/atlas180`，需要原始 `index.json`、`response-llada20-180.json` 和 `gain-table-180.npz`。在集群工作区保留实验输入和原始答卷，发布包使用[输入 SHA-256](reproduce/atlas-inputs.sha256)校验 atlas。负载清单 SHA-256 已记录在测速 CSV 内。

将以下变量置为绝对路径。 `ARCHIVE` 指向本归档目录，`CHECKOUT` 指向从源码基线单独检出的目录，`NATIVE_DIR` 指向编译输出目录，`PYTHON` 使用测速环境的 Python。测速在已获准使用的空闲单卡上运行，`GPU` 使用该卡的 UUID。另需设置 `MODEL`、`SGLANG_CHECKOUT`、`ATLAS` 和 `MANIFEST`。

```bash
git -C "$CHECKOUT" apply "$ARCHIVE/source-overlays/fifo-profile.patch"
git -C "$CHECKOUT" apply "$ARCHIVE/source-overlays/native-kv-ledger.patch"
(cd "$CHECKOUT" && sha256sum --check "$ARCHIVE/source-overlays/tested-files.sha256")
"$PYTHON" "$ARCHIVE/reproduce/build-native.py" "$CHECKOUT" "$NATIVE_DIR" --optimized
bash "$ARCHIVE/reproduce/run.sh" optimized 256 /absolute/path/to/new-result
```

要复现 `control` 或 `prefix`，使用仅应用 FIFO 覆盖补丁的独立检出，编译时省略 `--optimized`，并给 `run.sh` 对应的 arm 名称。 `prefix` 使用[前缀组合开关](reproduce/prefix.env)。计时回执位于传入的输出目录下的 `1-tuned_decoder_moe/summary.json`。

在本归档目录运行 `shasum -a 256 -c SHA256SUMS` 可核验代码、结果和图表。

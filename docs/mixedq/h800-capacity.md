# H800 上同样多的 Q 要花多少时间？

以下 B32 测量仅覆盖 LLaDA 2.1-mini。数据在[逐形状 CSV](h800-capacity.csv)，每行含原始回执的 SHA-256。Gemma 的独立 B256 测量见本页下方。

**原生均匀全块 B32 forward。** 同卡同 checkpoint，每请求独立 prefill 并常驻其前缀；每形状 10 次预热、30 次 CUDA event 计时，包括所有模型层和 logits。共 44 条形状测量、42 个不同 `(前缀长度, 请求数)`，两次独立运行中的重叠形状保留。

| 每请求前缀 | 请求数 | 实际总 Q | 完整 forward 中位数 |
|---:|---:|---:|---:|
| 512 | 32 | 1024 | 29.28 ms |
| 2048 | 32 | 1024 | 39.35 ms |
| 8192 | 32 | 1024 | 81.58 ms |
| 512 | 256 | 8192 | 133.05 ms |

前缀 512，下探上限的独立运行中，224→256 请求仅从 61.45k 增至 61.57k **计算 Q 行/秒**；这里不是解码 token/秒，也不证明找到了硬件极限。

**同输入 attention 后端。** 七组实验固定请求数、实际总 Q、KV 内容、物理页和合法 QK 对数，在 `[16,16,16,16]` 与 `[32,16,8,8]` 的重复组合间切换；每对 50 次预热、200 次随机交错计时。每次包括创建输出，不包括 KV 写回或元数据构建。以 32 请求、总 Q512、每请求前缀 2048 为例：

| 后端 | 均匀 µs | 混合 µs |
|---|---:|---:|
| 原版 Optimus | 137.74 | 137.42 |
| SGLang Triton | 578.75 | 578.26 |
| FlashInfer FA2 | 99.74 | 99.63 |
| SGLang FA3 | 113.90 | 114.64 |
| FlashInfer Unified | 131.20 | 131.74 |

**硬件标定。** 实测 BF16 dense GEMM 四个方阵档的最高值 527.74 TFLOP/s；512 MiB 顺序读和复制分别为 1.93、1.83 **逻辑** TB/s。Nsight Compute 权限错误 `ERR_NVGPUCTRPERM`，没有本工作负载的 HBM 字节或 achieved-FLOP 硬件计数，不作 compute-bound 判定。

集群根为 `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`。本批原始文件位于 `uniform-forward-1796141473/`、`capacity-long-1796141757/`、`capacity-high-1796141883/`、`capacity-roof-1796141677/` 和 `optimus-matched-1796142034/`；这些单次记录不可替代跨档模型或整请求回归。

## Gemma B256

H800-0，原生 Transformers 5.12.0、BF16、SDPA、`grouped_mm`。每个请求有不同的 prompt 和 canvas；用独立 encoder KV，一次 batched decoder forward 实际物化 `[n,256,完整词表]`。计时不含 prefill，不返回生成 token。每档 3 次预热、10 次 CUDA event 计时。两组的最高实测点不同，不视为有证明的硬件极限。

| 前缀 | 批量 1 / 8 / 16 的中位延迟 (ms) | 处于观测峰值 95% 以内的连续已测批量 | 最大成功批量（中位延迟） | 下一个已试点 |
|---:|---|---|---|---|
| 64 | 46.13 / 169.22 / 317.89 | 16、24、32、48 | 48（911.76 ms；13.48k 计算 Q 行/秒） | 64：OOM |
| 512 | 47.30 / 179.62 / 340.74 | 16、24、32 | 32（659.44 ms；12.42k 计算 Q 行/秒） | 48：OOM |

OOM 发生在这套完整可行性测试中，未单独隔离 encoder/decoder；未细扫中间的每个整数，不把“最大已测成功”写成精确上限。原始 17 个成功形状及 2 个 OOM 记录、逐次时间与 batch 排列对照见 `gemma-capacity-h0-1796144983/capacity.json`，SHA-256 `9034bf4bd7550425ab6902938b0c3afeb8bdb8a4402226f1a9e51af9de54f32a`。不是 SGLang 实测或算力受限证明。

## B32 近区配对

**新增前缀 512 边界复查。** 在 H800-4，LLaDA SGLang 全模型 B32 forward
一次运行扫描 26 个批量（1 至 512），每档 10 次预热、30 次计时；均成功。
峰值在 448 请求，62,681 计算 Q 行/秒。达到该峰值 95% 的已测请求数是
288、320、352、384、416、448、480、512。512 请求、16,384 行的中位数
为 262.99 ms。随后在同卡、同一前缀、同一计时口径下独立测了
544、576、608、640、672、704、736、768 请求，全部成功。此区间实算
Q 吞吐为 61.4k–61.8k 行/秒；768 请求即 24,576 行，延迟 398.66 ms
（61,646 行/秒）。**768 是最大已测成功点，不是显存上限。**
原始 `uniform-upper768-h4-1796196573/512.json`
(`9f81d32bc5cb4f70ff4ece89d035f1be224e5c1e8e8f2fa8f80208f3c7b453be`)。

在 H800-0，Gemma 原生 Transformers B256 完整 forward 以相同的 512-token
前缀细扫 33 至 45，33 至 44 全部成功。44 请求（11,264 行）的中位数为
901.17 ms，12,499 计算 Q 行/秒；45 请求申请 11.25 GiB 时 OOM，当时剩余
11.08 GiB。边界针对本次执行方式、分配器状态和全词表 logits，不适用于一般服务。
结果目录：`uniform-closed512-h4-1796192088/512.json`
(`ad47259456d87c35fec207c9b43bb5ebda04ae4fdb10660d20467d566b0783c4`)
及 `gemma-cap-edge512-h0-1796192089/capacity.json`
(`7faabe1e59609df3836b6d075da5acca76f43238446f9cd9d839756355f27f4c`)。

![相同驻留前缀下，完整 decoder forward 的实际总 Q 与耗时](uniform-q-cost.png)

横轴是批内实际计算的 Q 行数，纵轴是完整 decoder forward 中位延迟，两轴均为
对数。每条线只连接同次实验；竖虚线只标记 OOM 所在的总 Q，没有对应延迟。
右图用 Transformers，左图用 SGLang；本图不能用于比较两套框架的速度，也
不是混合预算成本曲线。[绘图脚本](../../tools/mixedq_plot_uniform_cost.py)直接读取本页 CSV。

H800-4，前缀 512，384 个请求，`S=6144`，均匀 Q16 对比混合 `381×Q16 + 2×Q8 + 1×Q32`。三组是同一分布的不同排列，而不是三种分布。每个后端内部每组 50 次预热、200 对交错 CUDA event；两臂使用相同 KV 张量，均为单层 attention，不包括 KV 写回与建表。

| 后端 | 三种排列的混合中位时间 (µs) | 各自配对的混合/均匀中位比 |
|---|---|---|
| FlashInfer FA2 | 288.62、290.72、291.10 | 1.00256、1.00287、1.00227 |
| 原版 Optimus | 649.95、651.44、651.81 | 0.99681、0.99875、0.99914 |

原始 `shape-head-h4-1796145131/flashinfer_fa2.jsonl`（SHA-256 `f9d7185bfcfc0cec40d067e0057cbe3a47aaafd1348bb74198732cd08d88a492`）和 `optimus_native_ragged_paged.jsonl`（`4057db4127431fdd4e48dc34891cb531c405656eb219efaf3754b9e873771582`）。后端之间分开运行，不报跨后端配对比。这批点不覆盖 Q64 跨块或全分布。[矩阵、分层范围与复现](shape-grid.md)。

## 相同总 Q 的完整 forward

H800-4，LLaDA，4 请求、64 个真实 Q，每请求 32 个可见 KV。均匀 `[16,16,16,16]` 对混合 `[32,16,8,8]`。`paired-speed` 不因超过历史 SGLang 数值容差而取消计时，原 `paired` 仍可复现。每臂都先检查完整 logits 为有限值、所有层实投影 64 行、只改写选定 KV；每次计时前恢复 KV。8 次预热、30 对交错重复，CUDA event 包围真实的 `ModelRunner.forward`，不含组批或建表。

| 后端 | 均匀 / 混合中位数 (ms) | 混合 / 均匀的配对中位比 | 相对 **SGLang 原生全块对应行** 的 top-1 不同数（均匀 / 混合，各 64 行） |
|---|---:|---:|---:|
| SGLang Triton | 12.720 / 12.750 | 1.0025 | 0 / 0 |
| FlashInfer FA2 | 12.371 / 12.369 | 1.0011 | 2 / 3 |
| FlashInfer Unified | 12.150 / 12.144 | 0.9990 | 2 / 3 |
| SGLang FA3 | 12.407 / 12.407 | 1.0013 | 2 / 3 |

这是一个 B32 形状、一个合成输入上的完整模型速度对照，不是生产吞吐、对 Transformers 的逐题比较或全部形状定型。原始 `paired-speed-h4-1796145300/paired-speed.json`，SHA-256 `5a10759fe76e404e14ce5191062e774dcc7a607929f4d9cfbf2161f2face1b89`。

## Gemma 五档均匀算子扫描

每个请求使用独立、对齐、已驻留的 BF16 KV。每请求 Q512 使用已开后块的合成快照，Head
256 行读前缀和当前块，Tail 256 行额外读后块。Sliding 只保留最近至多 1,023 行 encoder
KV。每形状做 20 次预热和 100 次 CUDA Event 计时，包含创建输出。形状先用 FP32 参考校验。

下表以可见 QK 对数（含 Q heads）除以单层延迟衡量吞吐。单元格为**已测平台开始的请求数 / 最大已测成功请求数**。
平台遵循 90% 吞吐、尾段至少 3 点且覆盖 1.5 倍范围、最后 3 点之间差距 ≤5% 的规则。

| 层 / 后端 / 前缀 | Q32 | Q64 | Q128 | Q256 | Q512 |
|---|---:|---:|---:|---:|---:|
| Sliding / FA2 / 512，H800-0 | 48 / 128 | — / 128 | — / 128 | 8 / 128 | 6 / 128 |
| Sliding / FA2 / 2048，H800-0 | 48 / 128 | — / 128 | 12 / 128 | — / 128 | 8 / 128 |
| Full / Optimus / 512，H800-4 | 24 / 128 | 16 / 128 | 12 / 128 | 6 / 128 | 1 / 127 |

“—”表示本次网格未满足平台规则。Q512 的 Optimus 平台先用完整扫描和已确认的 launch
上界确定，起点 1 说明该算子在这个几何下首个点就进入观察平台。127 是独立边界复核点，
与原扫描的时延分布分别保留。平台只适用于这里的单层算子。完整 decoder 的可行性数据见上文，
硬件计数器仍因 `ERR_NVGPUCTRPERM` 缺失。

| H800-4，full，512-token 前缀 | 总 Q | Optimus P50 / P95 (ms) | Triton P50 / P95 (ms) |
|---|---:|---:|---:|
| 127 × Q512 | 65,024 | 26.551 / 27.667 | 38.516 / 38.527 |
| 128 × Q512 | 65,536 | CUDA launch invalid argument | 38.812 / 38.826 |

原版 Optimus 的 `ragged_paged_attention_fwd` 将中间归约按 `(num_heads, total_q)` 发射。
CUDA 的 grid-y 最大为 65,535。128×512 正好是 65,536，两次都在
`_reduce_split_kernel` 报错。Triton 在相同 GPU 和几何的独立进程成功。
由 launch 维度可知，此版本的单次调用最多接收 65,535 行，因此该固定均匀 Q512
形状的最大批量为 127。
[CUDA 技术规格](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#features-and-technical-specifications-technical-specifications-per-compute-capability)。

[214 条聚合 CSV](gemma-uniform-attention.csv) 含所有成功格的 P50/P95、有效 QK 对数、FP32
算子误差，以及两次独立失败。原始目录为 `gemma-uniform-{sliding-h0,full-h4}-1796205930/`、
`gemma-uniform-sliding-long-h0-1796211933/` 与 `gemma-edge-full-h4-1796211933/`。

## Gemma 同工作量的均匀与混合对照

前缀 512。Sliding 在 H800-0 同进程对照 FA2 和 FA3。Full 在 H800-4 同进程对照
Optimus 和 Triton。每层型有 207 对，覆盖 3–128 个请求、总 Q 512–16,384。
两臂共享驻留 KV 表和逐请求的 Q 输入。计时包含创建输出，每臂 12 次预热和
50 次 CUDA Event 计时，后端和形状的执行顺序在每两个重复间反转。

102 对只用当前块。请求数、实际 Q、逐请求可见区、QK 对数和去重 KV 字节全部相同。
105 对在混合侧包含 Q512。每开一个后块就多读取 256 个独占 KV 槽，并多产生
`16×256×256` 个可见 QK 对。CSV 保留这 105 对的实际工作量及绝对耗时，
混合开销比留空。所有点使用已驻留的合成快照，FP32 算子参考的最大逐行相对 L2 误差 <2%。

| 层 / 后端 | 相对自身均匀 中位 / P95 | 相对本组最快均匀 中位 / P95 | S2048–6144 相对自身均匀 中位 / P95（45 对） |
|---|---:|---:|---:|
| Sliding FA2 | 1.000 / 1.007 | 1.116 / 1.309 | 0.999 / 1.006 |
| Sliding FA3 | 1.084 / 1.334 | 1.120 / 1.341 | 1.096 / 1.336 |
| Full Optimus | 1.005 / 1.021 | 1.005 / 1.021 | 1.005 / 1.022 |
| Full Triton | 1.958 / 3.847 | 2.849 / 6.232 | 1.950 / 3.856 |

先在每个形状对齐重复轮次求比值中位数，再跨形状取中位数与 P95。
最快均匀按同形状、同一进程中两个候选的均匀 P50 选取。整页驻留测试中 Full Optimus
达到计划的算子门槛（相对自身均匀 median ≤1.05、P95 ≤1.10）。Sliding FA2
相对自身也过线，面对较快的均匀候选时 P95 为 1.309，超过 1.15 的门槛。
例如 128 请求、总 Q16,384 的一组升序混合，P50 为 FA2 1,187.79 µs、FA3 989.39 µs。
真实 KV 碎页、建表、完整 Attention path、decoder 和冻结质量回归需各自验收。
S2048–6144 是观察窗口。正式极限区需按各档独立锚点重新分层。
若干高负载单元只抽了 3 个直方图，最终覆盖率仍需扩充。

[逐形状 CSV](gemma-matched-attention.csv) · [采集脚本](../../tools/mixedq_gemma_load_grid.py) ·
[统计脚本](../../tools/mixedq_backend_stats.py)。
原始回执目录为 `gemma-paired-{sliding-h0,full-h4}-1796212444/`。复算命令用
`tools/mixedq_backend_stats.py ROOT --gemma-paired-glob 'gemma-paired-*-1796212444/*:paired.json'`。

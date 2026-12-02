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

### 原生 LLaDA 全块显存边界复查

H800-4、前缀 512、全块 Q32、BF16 resident KV，分别用新进程探测较大批量。
两个批次的前缀都完成建立，随后在 SGLang LM head 将完整词表 logits 转成
FP32 时 OOM。两个批次都是实际试过的点。

| 批量 | 实际总 Q | FP32 logits 申请 | OOM 时设备剩余 |
|---:|---:|---:|---:|
| 1,024 | 32,768 | 19.19 GiB | 17.00 GiB |
| 1,536 | 49,152 | 28.78 GiB | 1.44 GiB |

`n=896` 在独立进程完成 3 次预热和 8 次计时，实算 Q28,672，完整前向中位
440.46 ms，65.10 千 Q 行/s。`n=960` 首个完整 forward 和 finite 检查通过，
随后预热的 17.99 GiB logits 申请失败，当时设备剩余 1.07 GiB。因此重复前向的
成功下界为 **896**，最小已测失败为 **960**。显存限制与完整词表 logits、
resident KV 和当前分配器共同相关，区间只约束这一套执行配置下试过的形状。

原始 `llada21-uniform-edge-n896-p512-h4-1796232686/512.json`
SHA-256 `6214f7097aadaa64244e08b6cf6e0e734f4fdd4459f7cd0b9549ff4f2afa8839`，
`llada21-uniform-edge-n960-p512-h4-1796232686/512.json`
SHA-256 `c6edece64b9fa17c70f7f187cbcc0dbedf0cd778558675a768a8bceeb7fc896b`，
`uniform-b32-n1024-h4-1796232686/512.json`
SHA-256 `c10e1ea5d8e3a4394146a16b0e08a60c81393dc44052dbd02d6abe80527eda9a`，
`uniform-b32-n1536-h4-1796232686/512.json`
SHA-256 `34364bfa2e519400cce9210ff0d95ca727e26e74d3e99c831502ccf7e2ca15d0`。

### LLaDA 五档均匀 SGLang packed decoder

前缀 512，H800-4。每档完成 A1 的全部 14 个整数批量（1、2、3、4、6、8、12、16、
24、32、48、64、96、128），共 70 个同形状 FA2/FA3 对。每路两次预热，
五次随机交错计时。每个成功 arm 实际物化了对应的完整词表 logits 行。
以下是各档 `n=128`，也是各自本次最高吞吐点。

| 每请求 Q | 实算总 Q | FA2 / FA3 完整 forward（ms） | FA2 / FA3（千 Q 行/s） |
|---:|---:|---:|---:|
| 4 | 512 | 21.657 / 21.828 | 23.64 / 23.46 |
| 8 | 1,024 | 28.053 / 28.047 | 36.50 / 36.51 |
| 16 | 2,048 | 38.846 / 38.846 | 52.72 / 52.72 |
| 32 | 4,096 | 62.413 / 61.103 | 65.63 / 67.04 |
| 64 | 8,192 | 109.369 / 108.211 | 74.90 / 75.70 |

Q64 执行合法构造的 open-tail fixture，每个请求两组各 32 行，保持块间因果。
其余各档逐请求只投影该档。所有档位的本轮上界都是扫描设定，峰值落在末点，
该网格未独立闭合各档吞吐平台。上方的原生 Q32 显存探点使用 native Triton，
不能填成本表 FA2/FA3 的显存上限。

[逐形状 CSV](uniform-decoder.csv)中的本批记录来自
`llada21-uniform-five-lanes-p512-h4-1796232686/llada21.jsonl`，SHA-256
`2c488f24d6625d1185eaa4e0a928078ee1ca42ebcaaccae9d7caed0ed78e9595`。
通过占卡脚本设置 `DECODER_UNIFORM_Q` 和 `DECODER_BATCH_SIZES` 复算。
在集群上用 `python -m tools.mixedq_archive_capacity --decoder-uniform <原始JSONL>` 导出。

### LLaDA 前缀 2,048 与 8,192

前缀 2,048 的五档各完成 14 个整数批量。与短前缀一样使用 H800-4、相同真权重、
独占 resident KV、统一五档的 GPU 快照政策。取各档 `n=128` 的完整前向。

| 每请求 Q | 实际总 Q | FA2 / FA3 前向（ms） | FA2 / FA3（千 Q 行/s） |
| ---: | ---: | ---: | ---: |
| 4 | 512 | 25.433 / 25.644 | 20.13 / 19.97 |
| 8 | 1,024 | 32.321 / 32.040 | 31.68 / 31.96 |
| 16 | 2,048 | 43.347 / 42.986 | 47.25 / 47.64 |
| 32 | 4,096 | 66.868 / 64.841 | 61.26 / 63.17 |
| 64 | 8,192 | 119.289 / 114.278 | 68.67 / 71.68 |

Q64、128 请求从前缀 512 扩到 2,048，FA2 的中位时延增加约 9.1%，FA3 增加
约 5.6%。完整前向包含所有模型层和 logits，两条曲线都需要更高批量的支持点
才能判断高位吞吐平台。原始 `llada21-uniform-five-lanes-p2048-h4-1796232686/llada21.jsonl`
SHA-256 `8e3bd90ee03b30dc7d1772d07078eacc5d722242a868ee91504c572afa0b7a00`。

前缀 8,192 的首轮以 128 请求建立全套常驻 fixture，SGLang 池拒绝分配，整轮
无形状封存。所需槽位为 128×(8,192+64)。独立作业从 1 扫至 64 请求，每档
12 个 n，共 60 个实际形状。n64、Q64 的实算总 Q4,096，FA2 / FA3 前向为
87.28 / 76.71 ms。首轮失败只登记到 128 请求的整组 fixture。该原件
`llada21-uniform-five-lanes-p8192-h4-1796232686/llada21.jsonl`
SHA-256 `853676ac65270cb9f4a557f5502b36fc8d2f4e3a3c38341a137fdbaabe2645ca`。
成功补扫为 `llada-uniform5-p8192-n64-h4-1796232686/llada21.jsonl`，SHA-256
`a5631c6fcf2c7fc330ef69beb258b4d157ab8b659ae3273d4c8b09024862eab5`。
单块 fixture 停用快照后，FA2 的独立 Q32 探点在 96 请求、实算 Q3,072 时完成，
P50/P95 为 69.72/70.12 ms。`llada-uniform-edge-p8192-n96-h4-1796232686/llada21.jsonl`
SHA-256 `482d682efcb691b8fd07e99dd3dedfaeb5ca9514f29ef08ef8041612593834c1`。

### Gemma 前缀 512 的 packed decoder

H800-0，sliding 用 FA2 或 FA3，full 固定 SGLang Triton，使用同一套分 canvas MoE。
首轮封存了 44 个实际形状，两臂均完成对应计时。各档最高已封存的批量如下。

| 每请求 Q | 请求数 | 实际总 Q | FA2 / FA3 完整前向（ms） |
| ---: | ---: | ---: | ---: |
| 32 | 24 | 768 | 985.28 / 1,009.01 |
| 64 | 24 | 1,536 | 1,066.50 / 1,116.63 |
| 128 | 24 | 3,072 | 898.69 / 1,221.35 |
| 256 | 24 | 6,144 | 1,488.45 / 1,499.64 |
| 512 | 16 | 8,192 | 1,814.37 / 1,827.86 |

下一形状 Q512、24 请求在重复调用完整词表 LM head 时申请 12.00 GiB，
当时可用 1.89 GiB，原进程退出。32 请求的各档需要独立复查，Q512 的失败点
也安排了独立复测。源文件 `gemma-uniform-five-lanes-p512-h0-1796232686/gemma.jsonl`
SHA-256 `edfab740a0f13db545dccad705192316a55f9d908858cf6224cbab60a55a3c6e`。

Q256 的两个独立边界进程固定 FA2 sliding / Triton full，并用单块 fixture 停用
canvas 快照。**48 请求**实算 Q12,288，完成重复前向，P50 / P95 为
3,003.17 / 3,059.26 ms。**64 请求**在 decoder 的 FP32 logits 申请时 OOM，
申请 16.00 GiB，当时可用 11.62 GiB。两者限定这一套完整词表和显存配置。
源文件分别为 `gemma-uniform-edge-n48-p512-h0-1796232686/gemma.jsonl`（SHA-256
`2d4496760aa9bac5e8675cea0665d3f266ce8e4b6a943c26d2d7163d7132c192`）以及
`gemma-uniform-edge-n64-p512-h0-1796232686/gemma.jsonl`（SHA-256
`b4231b0cdbace91082931863e5e24311f3fbbf676847d0fe1e25a581bf7c6002`）。

短前缀 Q512 的独立双块进程停用快照后，24 请求、实算 Q12,288 在两路均完成重复前向，
FA2 P50/P95 为 2,547.19/2,868.33 ms，FA3 为 2,518.93/2,547.88 ms。
较早的 OOM 发生在同时为小档预留快照的进程，两个结果对应不同的驻留显存配置。
原始 `gemma-uniform-q512-n24-p512-h0-1796232686/gemma.jsonl` SHA-256
`8cc4ece27203ed13d8dda900fa9ce31c1374f568d8f9039243f359c661c8bafa`。

单块 32 请求的独立进程已补齐短前缀的 Q32、Q64、Q128、Q256，八个路由臂均通过。
Q256 的实算 Q8,192，FA2 / FA3 的完整前向为 1,881.39 / 1,873.52 ms。
`gemma-uniform-head-n32-p512-h0-1796232686/gemma.jsonl` SHA-256
`6afcb78126e34f2f5d0f71a77d39f34acfd3832ac9837353c30d3779010e16af`。

### Gemma 前缀 2,048 与 8,192

前缀 2,048 的均匀网格封存 40 个形状的两路计时。Q256 达到 24 请求，实算 Q6,144
的 FA2 / FA3 前向为 2,337.43 / 2,051.76 ms。Q512 在 12 请求完成两路计时，
16 与 24 请求在完整前向中均 OOM，分别请求 8 与 12 GiB。Q32、Q64、Q128 的 24
请求形状在早先 OOM 后被 KV 所有权检查拒绝。检查发现回放仅恢复了张量，缺少失败后
的所有权记录恢复。这六个失败 arm 归为测试夹具错误，对应的计时当时没有形成。
原始 `gemma-uniform-five-lanes-p2048-h0-1796232686/gemma.jsonl` SHA-256
`2833b019eb8a48d1b857c565acbdb72bd78f257adde0dbe49d24f1afc8ee083a`。

修正夹具后在 H800-4 独立复测，24 请求下 Q32、Q64、Q128 双路均完成，Q512 双路仍
在申请 12 GiB 时 OOM。16 请求 Q512 在该独立运行中也成功，P50 为 2,209.20 / 2,204.42 ms。
第一次补测先完成小档再遇到 24 请求 OOM。原始
`gemma-p2048-oom-recovery-h4-1796235183/gemma.jsonl` SHA-256
`03cf604ef37a92c175bb73d3738597a7ea4b79f0c19b1338c55c328d56ea7db2`。
又在同一进程将 Q512 放在 Q32 前，保持 24 请求和 2,048 前缀。两路 Q512 均 OOM，
紧接着两路 Q32 均完成，验证了失败后重新恢复 KV 与所有权的顺序。原始
`wave-phase-http-h4-1796235830/oom-then-small/gemma.jsonl` SHA-256
`3c773f78e2e70f94fa9b1c76cbf84188be62733bc4554654b211759de94c202b`。

前缀 8,192 的首轮 24 请求夹具在构建 encoder KV 时 OOM，剩余 34.62 MiB、申请
88 MiB，没有 decoder 计时。`gemma-uniform-five-lanes-p8192-h0-1796232686/gemma.jsonl`
SHA-256 `1f09cdc2517d0cec9cecb945db93d64fb74cc5d2fd576a44c03fb686c697f957`。

两模型所有已封存的 uniform arm 见 [逐形状 CSV](uniform-decoder.csv)。
[A1 整模型覆盖矩阵](coverage_matrix.csv)使用冻结的 14 个 n、五档、两个路由
及三个前缀；同一几何可由不同同型号 H800 提供可行性记录。单独记录已试、有效计时、失败尝试和未封存 n。尚未经验证的 S_ref
保持未标定，计时通过表示几何和前向时序有效。`planned_S` 是已校验的布局，
`actual_S` 有完整 logits 行数见证才填。用
`python -m tools.mixedq_archive_capacity --uniform-coverage docs/mixedq/uniform-decoder.csv`
复算覆盖表。

### Gemma 原生 Transformers 的边界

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

### Full 层前缀扩展到 2048

H800-4 复用 207 对分布与批大小、预热、重复规则。两后端仍在同一进程交错。
102 个严格配对形状里，Optimus 的混合/自身均匀中位数、P95 为 **1.0013、1.0049**，
Triton 为 **1.9844、3.9198**。S2048–6144 的 45 对分别是 1.0014 / 1.0038 和
1.9841 / 3.9253。以同形状最快均匀为分母，跨 102 对的 Triton 中位数
和 P95 为 4.1189 / 9.5470。

| 前缀 2048，full，严格配对 | 负载 | Optimus 均匀 / 混合 P50 | Triton 均匀 / 混合 P50 |
|---|---|---:|---:|
| 96 请求，S6144，固定种子排列 | 46×Q32 + 33×Q64 + 14×Q128 + 3×Q256 | 4.208 / 4.220 ms | 10.271 / 40.274 ms |
| 128 请求，S16,384，升序 | 2×Q64 + 125×Q128 + 1×Q256 | 11.008 / 11.048 ms | 27.447 / 54.211 ms |

本轮仍使用独立对齐页。下一项真实路径验证要记录每层可直接表示的 KV 可见范围，
同时计入页表构建和 KV 写回。原始回执
`gemma-paired-full-long-h4-1796212830/full:paired.json`，SHA-256
`78fb1969b81f7dd17240a6f0865194619b838c4148f4776f441dc83efd40305e`。

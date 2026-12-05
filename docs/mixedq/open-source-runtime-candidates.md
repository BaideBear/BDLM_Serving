# Mixed-Q：开源算子与执行器选型

目标是在相同实际 decoder Q 下，把完整波次墙钟压到冻结 Optimus 的 80% 以下。
先保持 BF16、Request 行为、FIFO 和对照不变；算子微基准用来筛选候选，不代替整波验收。

| 候选 | 借鉴或接入方式 | 验证边界 |
| --- | --- | --- |
| FlashInfer 0.5.3 BF16 CUTLASS MoE | n164 已安装；固定 SGLang checkout 已有 unquantized 路径。已用相同权重、router 输出跑宽度扫描。Triton FC1 是 `[Gate, Up]`，CUTLASS 是 `[Up, Gate]`，重排不进入计时。 | H800-0 八档均慢，不接入。结论仅针对该版本、默认 tactic 与 LLaDA 路由专家。 |
| FlashInfer SM90 CuTe DSL BF16 MoE | 独立环境预检 Hopper 构建；用相同路由扫描宽度。支持 SwiGLU 和 GeGLU-Tanh，分别对应这里要验证的 LLaDA 和 Gemma 路径。先测确定性归并，再独立测原子归并。 | 保持权重 BF16；FC1 的交错重排须前置。环境、真实模型配置和数值兼容未验证，不能替换 pinned FlashInfer。 |
| SGLang 分段 CUDA Graph | 评估按实际总 Q 分桶，用稳定缓冲区捕获逐波模型子图；FA2/FA3 的动态页表计划先留在图外。以 eager 路径支持未命中的批形状。 | 记录真实 Q、padding Q、replay 覆盖率、GPU/墙钟及显存。虚行不能写真实 KV、进入采样或改变专家归并。当前 Mixed-Q 不能直接靠开启原生选项接入。 |
| Diffulex | 借鉴 Block Buffer 的固定地址、块状态与物理页表解耦，优先移植机制。文档列出了 LLaDA 2.1 Edit 与 DiffusionGemma。 | `main` 要求 CUDA 13；n164 当前环境 `/usr/local/cuda` 是 12.6，PyTorch 为 cu128。CUDA 12 的 `mbd-lms` 是论文复现分支，不能假设支持同样的两个模型、策略和异形每请求 Q。 |
| DLMRT | 两模型的单请求路径可作轻载诊断。它还有专门的 Gemma 批处理执行器：在 GPU 上推进 prompt、canvas、commit，参考其设备状态和专用提交行；LLaDA 可额外参考其小 M 分块和融合 SwiGLU 的专家路径。 | 批处理按 canvas 边界换长度，不等于 Mixed-Q 每波逐请求选 Q。公开 Gemma 批处理性能使用 B200、NVFP4 和 ORL，不能外推到 H800 BF16。 |

优先级：保留[既有 MoE 证据](llada-moe-width.md)，下一轮测 SM90 CuTe DSL；
整波优先研究分段 replay 和 KV 元数据准备。现有同形状结果中，LLaDA 的 MoE 分块优化只节省
0.90–1.10 ms 的完整 forward，而高并发 20% 门槛仍差约 47 ms/波。因此新 MoE
后端即使明显更快，也必须同时削减模型外的同步、动态布局与补入开销。

晋级顺序：真实模型输入的完整 forward（包括专家路由和共享专家）、逐步决策和 KV
一致性、冻结 90 题，再做各负载同卡的同期 Optimus 32+32 波。先冻结预算策略，任何
因数值变化而改变的 TPF 或实算 Q 都单独报告。

## H800 初筛：FlashInfer 0.5.3 CUTLASS

LLaDA 2.1-mini 第 1 层（从零计数），H800-0，BF16 checkpoint 权重，同一输入 fingerprint
和同一 top-8 路由。每臂每档预热三次，九组随机交错，每组五次。表中是单层 CUDA
时延中位数（ms），不含路由或共享专家。Triton 对照用现用 tile 的 out-of-place
路径，避免把每次输入拷贝当成候选的收益；CUTLASS 输出缓冲预分配，未开启 autotune。

| 实算 Q | 冻结 Optimus | SGLang Triton | FlashInfer CUTLASS |
| ---: | ---: | ---: | ---: |
| 32 | 0.561 | 0.557 | 2.099 |
| 128 | 0.861 | 0.859 | 3.098 |
| 512 | 0.958 | 1.021 | 3.209 |
| 1,024 | 1.012 | 1.002 | 3.166 |
| 1,536 | 1.069 | 1.055 | 3.123 |
| 2,280 | 1.197 | 1.145 | 3.294 |
| 3,072 | 1.295 | 1.216 | 4.080 |
| 4,096 | 1.432 | 1.373 | 4.956 |

CUTLASS 的 GPU 耗时是 Triton 的 2.88–3.77 倍。Q=2,280 的主机提交由 0.156 降到
0.095 ms，但没有抵消 CUDA 侧退化。输出抽样有限，对当前 Triton 的最大绝对差不超过
0.00391；相对冻结 Optimus 的抽样 L2 误差为 0.423%–0.434%，不是整模型精度证据。
不替换正式后端，也不把结果外推到 SM90 CuTe DSL 或 Gemma。

[完整宽度表](scheduler32/llada-moe-cutlass-h0.csv)用原复算脚本新增的 `--compare-cutlass`
生成。n164 原始回执 `moe-cutlass-20261205-h0-aot-v2`。从官方 FlashInfer
`0.5.3+cu128` wheel 只提取 `fused_moe_90.so` 和包入口，到独立路径加载，wheel RECORD
和远端 SHA-256 均核对。模块 SHA-256：
`6a6188ab4a57b5a6ce818fe45b0e7b11d67b3d1ad0eda4d46ab9508111226dfd`。
用 `--flashinfer-cutlass` 开启实验臂；`MOE_WIDTH_FLASHINFER_AOT` 只影响 SGLang 臂，
不进入 Optimus 的 Python 环境。

## H800 初筛：固定地址的 CUDA Graph 回放

使用 Optimus 留下的八个 LLaDA 2.1-mini 真实混合 Q 形状。每波有 128 个请求，
Q 为 1,017–1,229；原始 query ID 和不等长 KV 几何不变，KV 内容由 fixture 重建。
H800-0 测 FA2，H800-4 测 FA3，均为同卡同后端的 eager/replay 对照，每形状 12 对
随机换序。两臂使用相同 SGLang MoE 分块。每形状用原始 ID 和改写后的 ID 做两次
一致性审计：16 形状轮次乘两种 ID，32 次均通过全词表 logits、top-1、所有层被写入
的 K/V 行逐位比较。没有补齐虚行，但这不是动态地址或跨形状复用验证。

| 实际总 Q | FA2 同步模型墙钟：eager → graph (ms) | FA3 同步模型墙钟：eager → graph (ms) |
| ---: | ---: | ---: |
| 1,229 | 26.790 → 25.356 | 26.418 → 25.095 |
| 1,063 | 24.775 → 23.602 | 24.736 → 23.424 |
| 1,152 | 26.526 → 25.288 | 26.189 → 24.989 |
| 1,088 | 25.560 → 24.469 | 25.334 → 24.170 |
| 1,123 | 25.676 → 24.509 | 25.478 → 24.335 |
| 1,017 | 24.422 → 23.313 | 24.308 → 23.146 |
| 1,019 | 24.841 → 23.708 | 24.624 → 23.456 |
| 1,155 | 26.109 → 24.984 | 25.864 → 24.683 |

FA2 省 1.09–1.43 ms，FA3 省 1.14–1.32 ms，约为已绑定模型墙钟的 4%–5%。
主机提交从 13.33–13.66 ms 降至 0.036–0.044 ms，但这部分原本大多与 GPU 执行
重叠，不能加到墙钟收益里。当前逐形状预热加捕获约 1.16–7.80 秒，也不进稳态计时。
计时不含构建布局、绑定与重新规划页表、KV 恢复、填充、采样、结算或补入。
两卡不作 FA2 vs FA3 绝对时延排序。这不是 20% 整波验收。

不在服务热路径为每个精确形状抓整图。后续优先用固定缓冲区捕获可复用子图，并明确
哪些状态只改内容、哪些变化必须重新规划；先在同形状换 KV 地址的回放中核验所有权，
再量动态组批的 replay 命中、补齐开销，以及释放的 CPU 时间是否能用来准备下一波。

复测入口：`tools/mixedq_h800_screen.sh`，设 `DECODER_FIXED_ADDRESS_GRAPH=flashinfer_fa2`
或 `sgl_fa3`，`DECODER_OPTIMUS_SHAPES` 指向
`scheduler-optimus-recheck-20261205-h4/diagnostic/elastic/forward-shapes.json`，
`DECODER_LLADA_MOE_CONFIG` 使用上一轮的 `moe-candidate.json`。FA2 的环境需包含原有
`fastenv/bin`，便于 FlashInfer 在未命中缓存时调用 `ninja`。
原始 JSONL 留在 n164，下面记录文件 SHA-256：

| 回执目录 | `llada21.jsonl` SHA-256 |
| --- | --- |
| `graph-screen-20261205-fa2-h0-v2` | `60a3d4913d5481a50579afe68563aea90e812fdeb6a19850f729bed68429ddf0` |
| `graph-screen-20261205-fa3-h4-v1` | `404e9ae364cd5d1a8c640feaf5ff07229cebad06002a5e6dafbb42b5045fc681` |

上游资料：[FlashInfer CUTLASS API](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cutlass_fused_moe.html)、
[FlashInfer SM90 BF16 API](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cute_dsl.cute_dsl_fused_moe_bf16.html)、
[SGLang Graph 配置源码](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/model_executor/cuda_graph_config.py)、
[Diffulex](https://github.com/SJTU-DENG-Lab/Diffulex)、
[DLMRT 模型实现](https://github.com/Introspective-Diffusion/DLMRT/blob/main/docs/models.md)、
[DLMRT Gemma 批处理](https://github.com/Introspective-Diffusion/DLMRT/blob/main/docs/batched.md)。

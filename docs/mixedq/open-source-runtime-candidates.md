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

初筛之后的取舍见[下一轮接入顺序](#下一轮哪些开源实现值得实接)。
保留[既有 MoE 证据](llada-moe-width.md)：LLaDA 的已测 MoE 分块优化节省
0.90–1.10 ms 的同形状完整 forward。单层和整波结果分开归档。

## 扩展选型：优先接执行机制，其次换 MoE

128 并发的[双卡换序实验](scheduler-32round.md#把私有-kv-空闲表移到主机)显示，保持
Q、采样及输出不变，只移除私有 KV 分配器的设备往返就能明显缩短整波墙钟；
但两张卡的第二窗减时分别只有 27.36% / 1.91%，需要继续分段确认。这组证据比
单层 MoE 微基准更直接地指向整波关键路径。

| 候选 | 下一步 / 不直接迁移的理由 |
| --- | --- |
| [SGLang Breakable CUDA Graph](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/breakable_cuda_graph.mdx) | 保留现在的 SGLang、FA2/FA3 和 Request 语义。借鉴分段捕获与稳定输出缓冲；动态页表计划和必要检查留在图外，先验证同 bucket 更换实际 Q 布局和 KV 地址时能否正确复用，而非为每个精确形状重新抓图。先量包括组批、绑定、回读和结算的墙钟，再决定是否移植。 |
| [FlashInfer SM90 BF16 CuTe DSL](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cute_dsl.cute_dsl_fused_moe_bf16.html) | 接收现有 top-k ID 和权重，支持 SwiGLU / GeGLU-Tanh；与 0.5.3 CUTLASS 不是同一执行路径。现已完成 LLaDA 默认 tactic 的确定性归并筛选，八档均慢于 tuned Triton，维持退选。 |
| [SonicMoE / QuACK](https://github.com/Dao-AILab/sonic-moe) | 第二个 Hopper 候选，尤其用于 LLaDA 小 Q 的不均衡专家负载。用真实路由检查每专家有效行、tile 补齐和归并开销。文档的训练成绩不作为线上依据；Gemma 的 `gelu_pytorch_tanh` 及当前依赖组合先做兼容性核验。 |
| [DLMRT](https://github.com/Introspective-Diffusion/DLMRT/blob/main/docs/batched.md) / [Diffulex](https://github.com/SJTU-DENG-Lab/Diffulex) | Gemma 借鉴设备上的 denoise/commit 状态和专用提交行；LLaDA 可试 [DLMRT](https://github.com/Introspective-Diffusion/DLMRT/blob/main/docs/models.md) 的小 tile 融合 SwiGLU。Diffulex 借鉴逻辑块与分页 KV 地址解耦。DLMRT 的 Gemma 批处理不是现成的连续服务，使用连续 KV arena；Diffulex `main` 的 CUDA 13 升级和两套引擎的 Mixed-Q 适配都不是低风险替换。 |
| [TensorRT-LLM CUTLASS](https://nvidia.github.io/TensorRT-LLM/developer-guide/moe-perf-guide.html) / [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | 保留为独立算子参照，不先迁框架。前者有未量化 CUTLASS 路径，但不是当前 Request 执行器；后者的 grouped GEMM 只解决专家矩阵乘的一部分，路由、重排、激活和归并必须一并计时。DeepGEMM `main` 还要求 CUDA Toolkit ≥12.9。 |

环境实查：n164 H800 0/4 的驱动为 `565.57.01`，默认 Toolkit 为 CUDA 12.6；
现有依赖为 PyTorch 2.9.1、FlashInfer 0.5.3、CuTe DSL 4.2.1。
[FlashInfer 0.7.6 的 cu12 extra](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6/pyproject.toml)
要求 CuTe DSL ≥4.8；[SonicMoE 主线](https://github.com/Dao-AILab/sonic-moe/blob/main/requirements.txt)
要求 PyTorch ≥2.11、QuACK ≥0.6.4。依赖不满足不等于 H800 不支持；先在独立环境核验
版本、编译和实际 CUDA launch，不升级冻结的 `fastenv`，也不使用通用后端结果替代实测。

筛选用冻结的 checkpoint、路由 ID 和不等长 KV 形状：先看完整 MoE，再看完整模型
forward，最终看完整波次。算子至少覆盖低 Q、约 1,150 Q 和约 2,280 Q；同卡同形状
对照走现有 tuned Triton。没有稳定的完整 forward 收益，不进入 90 题与同期 Optimus
验收。验收不改预算策略或 Optimus，两个 32 波窗分别按实际 decoder Q 相差 ≤0.5%
和完整墙钟减少 ≥20% 判定；单列 P95、质量及交付吞吐。

晋级顺序：真实模型输入的完整 forward（包括专家路由和共享专家）、逐步决策和 KV
一致性、冻结 90 题，再做各负载同卡的同期 Optimus 32+32 波。先冻结预算策略，任何
因数值变化而改变的 TPF 或实算 Q 都单独报告。

## 补充选型：用原生执行器和真实波次定位收益

LLaDA 同期等 Q 的 Host KV 对照：128 并发 109.47 vs 91.13 ms/波，
256 并发 149.22 vs 114.97 ms/波。按整体均值换算，距 Optimus 墙钟的 80% 分别差
36.57 和 57.24 ms/波；验收仍按各 32 波窗单独判断。固定地址图回放只在已绑定模型
forward 上省过约 1.1–1.4 ms，不能把主机提交降幅算作整波降幅。补入长尾在一组
诊断中落在分配调用边界，尚未证明是 allocator、RMSNorm 算子或线程调度引起的。
因此先找执行器路径上的结构性收益，同时独立筛选 MoE；不预设任何开源组件能单独达标。

| 优先级 | 开源实现 | 可直接验证的增量 |
| --- | --- | --- |
| 1 | SGLang dLLM 上游：[跨轮复用 KV 与请求槽](https://github.com/sgl-project/sglang/pull/27877)、[JointThreshold 向量化与跳过冗余 attention 初始化](https://github.com/sgl-project/sglang/pull/21094)、[Breakable CUDA Graph](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/breakable_cuda_graph.mdx) | 先核对 pinned checkout 和自定义 runner 实际路径，避免重复实现已有优化。分别测试槽位/缓冲复用、保持阈值与 tie-break 不变的设备侧后处理、单独的图回放。重点量补入/结算与主机同步次数，以及短、不等长 KV 的真实波次 P95。不能靠把每波编成一个精确形状来换命中率。 |
| 2 | [vLLM 原生 DiffusionGemma](https://vllm.ai/blog/2026-06-10-diffusion-gemma) 和 [ModelState 实现](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/diffusion_gemma.py) | 首选的 Gemma 第二框架对照。它能在同一批中表达因果的 prompt/acceptance 和双向 canvas，模型状态代码还提供固定地址的输入缓冲。先测固定 BF16 的原生路径，再评估能否用相同输入、Q 位置、attention mask 和物理写 KV 布局回放同一波；后者做不到就只报告原生参考值，不能计入等 Q 胜负。对 `head_dim=512` 优先验证官方提供的 Triton 路由，不假定 FA4 在当前 H800 软件栈可直接启用。 |
| 3 | [FlashInfer SM90 BF16 CuTe DSL](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.cute_dsl.cute_dsl_fused_moe_bf16.html)、[SonicMoE / QuACK](https://github.com/Dao-AILab/sonic-moe) | FlashInfer 先走确定性归并，核对真实 expert 维度、缩放语义、激活和权重布局；SonicMoE 先做 LLaDA，重点看窄波及专家行数不均衡。对照包括同一路由/共享专家的完整 MoE，不只计 GEMM。以真实窄、中、宽 Q 波次复验完整 forward，再决定是否整合进 SGLang。 |

Diffulex 保留为两个模型的第三框架备选：借鉴 Block Buffer，不为做一次速度对照先升级
生产工具链。DLMRT 则适合检验低负载下把去噪循环、采样与提交留在 GPU 的潜力；它的
单请求循环或原生批处理结果不能替代 Mixed-Q 等 Q 证明。FP8 可以另立速度/质量实验，
不混入这轮 BF16 执行器对照。

### 决定下一步接什么

- **LLaDA 整波先重叠准备，不重复合并模型前向。** 我们已在
  [真实 32 轮](scheduler-32round.md#延迟入场下的真实-32-轮混合前向)合并 prefill
  和旧请求 decoder：热窗墙钟短约 6%–7%，交付吞吐增 2.84% / 5.46%，但两臂轨迹
  分叉，实际工作量变化，[完整 90 题](scheduler-32round.md#混合前向的完整-90-题与尾请求)
  中同一题在两卡由对转错且明显拖尾。因此保留分开的模型前向，优先把独立的 CPU
  准备和页表元数据传输安排到 prompt 正执行的区间。保持原 decoder 顺序、所有实际
  Q、最终绑定和所有权校验，以时间线验证关键路径变短。SGLang
  [#27877](https://github.com/sgl-project/sglang/pull/27877)
  的槽位复用已合入上游，其自报 H200 bs=4/16 吞吐收益只有 3.2%/0.7%；不能单独
  当作 20% 的来源。[#40756](https://github.com/sgl-project/sglang/pull/40756)
  的 FDFO overlap 截至本次核验仍未合入，可供审计槽位所有权与事件顺序，不直接替换 FIFO。
- **Gemma 对比两套原生 BF16 执行器。** SGLang [#34061](https://github.com/sgl-project/sglang/pull/34061)
  已合入原生 DiffusionGemma，分开发射因果 context encoder 和双向 canvas，带 decode
  CUDA Graph、批量 denoiser 后处理和 fused QKV norm。vLLM 原生实现允许不同请求的
  因果 prompt/acceptance 和双向 canvas 同次前向，是有结构差异的对照。先固定 BF16
  并锁版本，以两套开源原生方案定位瓶颈；仅在能保持相同选行、掩码与提交时纳入 Mixed-Q 比较。
- **MoE 采用轻载和常规负载分别筛选。** SM90 BF16 CuTe DSL 是已测常规臂；
  下一项改试 SonicMoE，保持 top-k 和共享专家，加载时一次性转权重。另一个独立候选
  [Frost Low Latency](https://docs.flashinfer.ai/generated/flashinfer.fused_moe.FrostLowLatencyConfig.html)
  限整批输入行默认 2、可调到 8，只测真正的末尾或极低负载，不能因为单个请求
  预算小就用于有上千实际 Q 的波次。`MonoMoE` 的公开 SM90 接口特化固定 FP8
  形状，不进入 BF16 验收。整个 MoE 至少按真实 Q=32、128、512、约 1,150、约 2,280、
  4,096 复现，不能只计专家 GEMM；快档不能让慢档强制换后端或在热路径转换权重。
- **进入正式验收的条件。** 首先保留同输入下的 mask、写 KV 范围和 90 题输出核验；
  再按有/无补入分别定位墙钟，报告 P50、P95 和交付吞吐。任何不支持同一选行、
  T2T 和提交行为的框架只作为原生参照。公开的 vLLM H100/H200 FP8 单请求成绩不是
  H800 BF16 Mixed-Q 的速度证据。本轮[合并校验 A/B](scheduler-32round.md#合并-prefill-与-decoder-发射前的校验)
  不支持继续以缩短单次回读作为主攻方向。

## 下一轮：哪些开源实现值得实接

**先换执行机制，不先换框架。** 已绑定的固定地址图回放只节省约 1.1–1.4 ms；
同期等 Q 的 128 / 256 并发距 20% 减时目标约差 36.6 / 57.2 ms/波
（仅作量级估计，正式仍逐窗验收）。即使某个优化能将一项开销完全消除，该项也须占
当前整波约 33% / 38% 才能单独填到目标。这不是 MoE 占比测量，不能用来排除 MoE；
它说明单层结果不能代替整波归因。补入路径中的一次设备分配曾碰到长尾，但重做
allocator 配置、RMSNorm 缓冲和 prompt 元数据上传均未稳定提速，不把长尾归因为
某一个算子或某一种拷贝。

| 优先级 | 候选 | 接法及停止条件 |
| --- | --- | --- |
| 1 | [vLLM Model Runner V2](https://docs.vllm.ai/en/latest/design/model_runner_v2/) 的常驻请求槽、`StagedWriteTensor` 与设备侧输入构建；用 [SGLang dLLM overlap](https://github.com/sgl-project/sglang/pull/40756) 对照状态和事件顺序 | 在现有 SGLang runner 内先做 **旧请求独立准备**：把稳定的页表行和请求槽保留跨波，记录增量写，把不依赖新 prompt 结果的准备移到独立 prefill 正在执行时；全局选档仍等完整 roster，绑定前验证槽位代际，decoder launch 前仍等新 prompt KV 和核验。先用 NVTX/CUDA 时间线证实 CPU 工作确实移出了关键路径，再用不插桩的同卡 A/B 验证。现有末组延后回读已做过，不能算新的对照；不直接移植 FDFO 调度或改 FIFO。 |
| 2 | [SonicMoE](https://github.com/Dao-AILab/sonic-moe) 的 Hopper 融合专家路径，参考 [Transformers 适配源码](https://github.com/huggingface/transformers/blob/main/src/transformers/integrations/sonicmoe.py) | **先测 LLaDA**。适配已有外部 `top_k_index` 和 `top_k_weights`，不换 router 或共享专家；权重布局在加载时转换。Transformers 适配会把路由权重转成激活 dtype，不能假定与现行精度语义相同；先核对权重 dtype、归并及输出，再测窄、中、宽整批 Q。在真实波次取同层激活及同一路由，统计分派、GEMM、激活和归并，不只测 GEMM。Gemma 的 `gelu_pytorch_tanh` 不在该适配的激活映射中，不直接套用。 |
| 3 | [SGLang 原生 DiffusionGemma](https://github.com/sgl-project/sglang/pull/34061) 与 [vLLM 原生 DiffusionGemma](https://vllm.ai/blog/2026-06-10-diffusion-gemma) | Gemma 先做两套隔离 BF16 执行器的诊断，查看原生 decode graph、批量去噪后处理与上下文更新分别花多少时间。不能复现我们的异形选行、掩码、提交和 KV 写回时，结果标为原生参照；上游 H200 TP2 或 H100/H200 FP8 数据不能代替 n164 单卡等 Q 验收。 |
| 备选 | [TensorRT-LLM 未量化 CUTLASS 专家](https://github.com/NVIDIA/TensorRT-LLM/blob/main/tensorrt_llm/_torch/moe/fused_moe/MOE_DEVELOPER_GUIDE.md)；[Hopper BF16 grouped GEMM](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/cute/hopper/kernel/grouped_gemm/grouped_gemm.py) 作诊断参照 | 先按真实形状核验运行时选择的内核、激活、权重布局和归并，避免静默 fallback。仅在完整专家路径有可重复收益时才接整模；grouped GEMM 本身不包含重排、激活和归并。已完成的 FlashInfer SM90 默认 tactic 比 tuned Triton 慢，不扩大同配置，不将其他 CUTLASS 实现视为同一结果。 |

执行器和 MoE 分开开关，单项确实降低全波墙钟才叠加。MoE 首轮至少取
实际整批 Q=32、128、512、约 1,150、约 2,280、4,096，覆盖较均衡和偏斜路由；
低 Q 指整批物理行数，不是单请求预算。整波筛选覆盖轻载、128、256，并分开报告
有补入和无补入波、P50/P95、实际 prompt Q 与 decoder Q。保持请求语义、掩码、
KV 写回与预算策略；以冻结 90 题检查轨迹和质量，以同卡 Optimus IBS+T2T 的
两个 32 波窗分别检查 decoder Q 相差 ≤0.5%、完整墙钟减少 ≥20%。本节是接入顺序，
不是新增 H800 实测。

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

## H800 初筛：FlashInfer 0.7.6 BF16 CuTe DSL

复用 LLaDA 专家层宽度脚本，H800-4，实算 Q 为 32、128、512、1,024、1,536、
2,280、3,072、4,096。输入是固定种子的合成激活与真实 checkpoint router 产生的
top-8 路由，不是实波激活。对照保留冻结 Optimus 和现有 SGLang Triton；候选采用
确定性归并，权重重排不计时，另外记录完整输出相对当前 Triton 的 L2 和最大差。
只计路由专家，不包含 router、共享专家或完整波次。候选开关
`--flashinfer-cutedsl` 只用于诊断，生产环境不升级。

FlashInfer 0.7.6、CuTe DSL 4.8.0 的五个 wheel 按官方 SHA-256 校验后放入 n164 上
的独立环境。`moe-sm90-20261205-h4-v1` 的 Optimus 完成 8 档，候选在首次编译前
因 NVIDIA BMM 头文件下载超时退出；该臂无有效计时，退出后 holder 已恢复。
`moe-sm90-20261205-h4-v2` 使用相同测试，把官方 manifest 和 17 个导出头文件
逐个验证后预置到隔离缓存，成功进入 JIT 编译，但旧启动环境的 `PATH` 缺少 `ninja`，
候选仍无有效计时，holder 已恢复。`moe-sm90-20261205-h4-v3` 使用已预置的隔离
缓存和 `fastenv/bin/ninja`；启动脚本已将 `ninja` 路径检查移到释放 holder 之前。
`v3` 进到实际编译，默认 CUDA 12.6 缺少共享 `moe_utils` 使用的
`__nv_fp4_e2m1` 类型；BF16 路径也依赖该共享模块，候选未执行。`v4` 改用从 NVIDIA
官方发布包校验并解压的项目内 CUDA 12.8 工具链
（nvcc 12.8.93，cudart / CCCL 12.8.90），仅 SGLang 实验进程使用该 Toolkit。
集群默认 toolkit 和冻结 Optimus 不改。

`v4` 完成 8/8 档并退出 0。每臂预热 3 次、每档交错 9 组、每组 5 次。
表内为单层 CUDA 时间中位数（ms），Triton 使用设定分块的 out-of-place 路径；
CuTe DSL 使用 FlashInfer 默认 tactic 和确定性归并。本轮不做 tactic 搜索。

| 实算 Q | 冻结 Optimus | SGLang Triton | BF16 CuTe DSL |
| ---: | ---: | ---: | ---: |
| 32 | 0.561 | 0.558 | 0.616 |
| 128 | 0.862 | 0.861 | 0.949 |
| 512 | 0.960 | 0.993 | 1.031 |
| 1,024 | 1.014 | 0.998 | 1.069 |
| 1,536 | 1.069 | 1.058 | 1.107 |
| 2,280 | 1.194 | 1.146 | 1.178 |
| 3,072 | 1.292 | 1.239 | 1.279 |
| 4,096 | 1.434 | 1.383 | 1.397 |

与现用 Triton 相比，CuTe DSL 八档 CUDA 计时慢 0.98%–10.41%，同步墙钟也全部
更高。完整输出有限，同一输入重跑逐位相同；与现用 Triton 的全张量相对 L2 为
0.459%–0.464%，绝对最大差 0.125。它在 2,280 及以上三档略快于冻结 Optimus
的路由专家，但现用 Triton 已更快，不晋级整模或默认路径。这个结论不外推到
自动调参、原子归并、Gemma 或真实请求的路由直方图。n164 的 4 卡已恢复 holder。
复算入口 `python -m tools.mixedq_moe_width_report moe-sm90-20261205-h4-v4 --compare-cutedsl`；
原始 JSONL 与 `summary.csv` 留在该目录，其 SHA-256 分别为：

| 文件 | SHA-256 |
| --- | --- |
| `optimus.jsonl` | `10a8395c46c2b6e8aa601153e7297c69b1efe025e89c2379b478cff2b5258803` |
| `sglang.jsonl` | `a86c27739b03b38ace1b37860077d81b8484fa327a55a59f909a46e81991b8b1` |
| `summary.csv` | `e429e86c2904cbb0d6ff72aa236824b619c4e595d1401387a78fcde235e6200a` |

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

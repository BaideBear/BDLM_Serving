# LLaDA 2.1-mini：同实算 Q 的 MoE 专家回放

## 测了什么

在 n164 的 H800-0、H800-4 各做一次同卡配对。用 checkpoint 第一个稀疏层的
BF16 专家权重（模型索引 1；256 个路由专家、每 token top-8、hidden 2048、
expert intermediate 512），并用同一层的 FP32 router 权重和 bias 对固定伪随机
hidden states 做一次共同路由。两臂对 hidden states、路由权重及 ID 核对 SHA-256。
每点三次预热，12 组，每组串行执行 6 次算子。已加载权重；不含路由、共享专家或模型
其他部分。`Q` 是实际进专家层的 input rows，专家分派行数是 `8Q`。用 CUDA Event
区间的中位数，包括分派、gate/up GEMM、SiLU 与乘法、down GEMM、归并。
只对 SGLang 的 in-place 路径额外重置输入，并独立测量该拷贝，不从表格扣除。
主机提交与同步墙钟另列于 CSV，不与 CUDA 时间相加。

这不是端到端负载，也不是采自真实请求的 hidden states。跨卡独立复测各宽度，不跨卡比较
绝对时间。该证据不适用于 DiffusionGemma、真实 router/top-k 耗时、共享专家、所有层、
开块/收尾策略或 prompt 端到端前向。

## 两边的计算路径

| 环节 | 当前 SGLang | 冻结 Optimus IBS＋T2T |
| --- | --- | --- |
| 模型路由 | `LLaDA2MoeGate` + `TopK`，两边用 FP32 router 和有偏置的分组选择 | `LLaDA2MoeGate` 内显式 sigmoid、分组 top-k、取分数与归一；本轮共同路由，不计时 |
| 分派 | 原生 `moe_align_block_size`，把每个专家的路由行补到 M tile 的倍数 | LMDeploy `_get_sorted_idx` 用专家 mask、累计和及区间索引 |
| GEMM 发射 | 原生 Triton `fused_moe_kernel`，按实际行数选择当前配置表锚点 | 按输入行数的二次幂配置 GEMM grid，每个专家的空块和超范围块提前返回。发射的 grid 行数不等于有效矩阵乘行数 |
| 激活和归并 | SiLU 与乘法；路由权重和归并放在 down 路径与 `moe_sum_reduce` | SiLU 与乘法；down 后用 `moe_reduce` 乘权重并归并 |
| 共享专家 | 两边均保留独立的共享专家；本轮未计时 | 同左 |

源码核对使用的固定 checkout：SGLang `sglang-llada-prefill-kv-1204-v1` 的
`sglang/srt/models/llada2.py` 和 `layers/moe/fused_moe_triton/fused_moe.py`；
Optimus `optimus-t2t-ibs-7343a37-calibration-1204-v3` 的
`lmdeploy/pytorch/models/llada2.py` 和 `lmdeploy/pytorch/kernels/cuda/fused_moe.py`。
未改 Optimus 源码、配置或执行策略。

## 实测

CUDA ms / 单层路由专家调用，先列 Optimus，再列当前 SGLang。完整 16 档：
[H800-0](scheduler32/llada-moe-width-h0.csv) · [H800-4](scheduler32/llada-moe-width-h800.csv)。

| 实际 Q | H800-0 Optimus → SGLang | H800-4 Optimus → SGLang | 两卡变化 |
| ---: | ---: | ---: | ---: |
| 16 | 0.375 → 0.369 | 0.375 → 0.369 | 快 1.5%–1.7% |
| 128 | 0.856 → 0.858 | 0.860 → 0.860 | 持平附近 |
| 512 | 0.955 → 1.019 | 0.956 → 0.998 | 慢 4.4%–6.8% |
| 1,024 | 1.009 → 1.004 | 1.011 → 0.998 | 快 0.5%–1.2% |
| 2,048 | 1.112 → 1.130 | 1.111 → 1.130 | 慢 1.6% |
| 2,280 | 1.198 → 1.159 | 1.192 → 1.155 | 快 3.1%–3.2% |
| 4,096 | 1.467 → 1.425 | 1.440 → 1.409 | 快 2.2%–2.9% |
| 6,144 | 2.012 → 1.798 | 1.956 → 1.760 | 快 10.0%–10.7% |
| 8,192 | 2.341 → 2.284 | 2.302 → 2.265 | 快 1.6%–2.4% |

在 Q=2,280，真实路由行 18,240，现用 `M=64` 对齐后 26,176 行，约多 43.5%；
但单独改 `M=32` 后 H800-4 从 1.155 ms 升到 1.259 ms，通用配置为 1.678 ms。
对齐少不是更快的充分条件，仍需分辨 GEMM 利用率、专家权重重用和 CTA 发射成本。
那个宽度上 H800-4 单独输入拷贝约 0.010 ms；主机提交约 0.158 vs 0.214 ms
（SGLang vs Optimus），仅针对测试循环，不含同步等待或服务层。采样输出相对
Optimus L2 差约 0.48%–0.49%；比较的是归并结果的抽样，不是完整 logits 或生成质量。

在该宽度下，当前路由专家并不比 Optimus 慢。与在线同 Q 参考中的约 40 ms 整波差距
不能直接做加减。继续深入 MoE 时应先回放真实请求不同层的输入和路由，量出 router、共享专家、
分派、两段 GEMM、归并各自的耗时及发射数；整波另拆 prompt 补入、布局/KV 绑定和采样结算。
对齐行数或延迟转折都不能单独支持硬件瓶颈的判断。

## SGLang 分块候选

只换原生 Triton kernel 的分块配置，保持专家、路由、权重格式和结合策略不变。
扩展回放在 H800-4 用模型索引 1、seed 31415，在 H800-0 换模型索引 10、seed 27182。
逐点取对当前配置的采样输出逐元素相等的候选，完整表见
[H800-4](scheduler32/llada-moe-tiles-h4.csv) 和 [H800-0](scheduler32/llada-moe-tiles-h0.csv)。

- Q=384、512、640：两层最优都由 M=16 改为 M=64，较当前配置快 2.4%–5.2%。
  在第一轮使用相同层的双卡 Q512 配对中，降幅 3.7%–6.1%。
- Q=2,048–2,560：两层都支持保留 M=64、使用 N=128，但最佳分组和 warp 数不完全一致。
  Q=2,280 时同层最快候选比各自当前配置快 2.5%–2.7%。这个幅度尚不能从单层线性外推为整波收益。
- 高宽没有稳定新增收益。Q=8,192 保持当前配置；Q=6,144 虽已快于 Optimus，
  新选项在两个层上的收益不一致。

候选首次整模型回放只修改配置表的 512 和 2,048 两个锚点；其中 2,048 锚点使用
`M=64, N=128, K=64, GROUP_SIZE_M=8, num_warps=8, num_stages=3`。
两臂在同一 checkpoint、同一短而不等长的 KV 和同一 FA2 上交错，核查全词表 logits。

H800-4 上用 256 并发 Optimus 日志中的 8 个真实形状和 query token ID 重建输入，均
命中 2,048 锚点；因此以下是这个锚点的整模型确认，不是 512 锚点或在线吞吐验收。
每形状预热 4 轮，随机交错配对计时 12 轮。

| 实际 Q | 同步整模型 forward：当前 → 候选（ms） | 计划到 GPU 完成：当前 → 候选（ms） |
| ---: | ---: | ---: |
| 2,072 | 34.580 → 33.680 | 91.761 → 90.751 |
| 2,138 | 34.831 → 33.881 | 89.586 → 88.856 |
| 2,200 | 35.463 → 34.471 | 93.124 → 92.185 |
| 2,216 | 35.410 → 34.420 | 88.676 → 87.241 |
| 2,257 | 36.034 → 35.008 | 90.759 → 89.519 |
| 2,262 | 35.940 → 35.028 | 86.625 → 85.721 |
| 2,272 | 36.207 → 35.250 | 89.009 → 87.884 |
| 2,491 | 38.180 → 37.078 | 86.436 → 85.478 |

同步整模型 forward 每个形状减少 0.900–1.102 ms，约 2.5%–2.9%；
8 组全词表 logits 最大绝对差和 top-1 差异均为零。单次诊断的 19 个稀疏 MoE block
合计少 0.786–0.967 ms。回放不含准入、交付或 HTTP，不能当作连续调度的整波墙钟。
候选仅接入可显式开启的回放入口，未替换默认配置。原始日志
`moe-full-replay-20261205-h4-v1/llada21.jsonl`，SHA-256
`5450269b5f8e7502cdc13c48c8a2aabe38b6fbe173a3426f4d987e0f88833bac`。

## 复现

原始记录在 n164 的 `mixedq-srt-1201/moe-width-20261205-h{0,4}-v2`；
原始逐次耗时、输入对拍摘要、专家直方图、输出抽样和卡交接回执均留集群。
扩展配置回放位于同名 `-v3` 目录。
入口 [mixedq_h800_screen.sh](../../tools/mixedq_h800_screen.sh) 设
`MIXEDQ_ENTRY=tools.mixedq_moe_width`，参数为 `--widths ...`。
用 [配对复算入口](../../tools/mixedq_moe_width_report.py) 读各卡目录生成 CSV。
完整模型回放可在 `DECODER_OPTIMUS_SHAPES` 指定上述冻结形状，并分别设置
`DECODER_LLADA_MOE_REFERENCE_CONFIG` 和 `DECODER_LLADA_MOE_CONFIG`。候选表
位于集群 `moe-full-replay-20261205-src/moe-candidate.json`。
微基准仅用于选候选；任何变更启用前仍需分别过真实形状完整 forward、冻结 90 题、
同实算 Q 的端到端 32＋32 波。运行时基线是否变化以独立的端到端回执为准。

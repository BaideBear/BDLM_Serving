# BDLM Serving

本次归档覆盖 LLaDA 2.1-mini 与 SDAR-8B-Chat-b32 的 Mixed-Q 质量恢复、默认运行配置和三套服务吞吐矩阵。基础服务测试在单张 H800 PCIe 上运行，新增 TP2 测速在 n164 的两张 NVLink H800 上运行。下载 HTML 后可离线阅读。

[HTML 报告](docs/quality-recovery-20261211.html) · [数据与运行身份](release/quality_recovery_20261211/) · [完整发布入口](release/README.md) · [研究交接](docs/research-handoff.md)

[TP2 优化与测速](release/tp2_20261217/)覆盖 SDAR-30B-A3B、LLaDA 2.1-mini 以及三套负载的原生 SGLang 对照，完整 108 点通过审计。[单卡吞吐与 SLO 复测](release/tp1_retest_20261218/)覆盖 LLaDA 2.0-mini 和 2.1-mini 的 54 个固定吞吐点与 60 个 SLO 窗口。两类 Mixed-Q 测试均使用 0% 时间余量；SLO 使用专门的 `slo-pd-burst` 路径与 128 并发准入水位。

[2026-12-16 LLaDA 2.1-mini 阈值平台](release/llada21_threshold_plateau_20261216/)归档六档 M2T 阈值在八个测试集上的 240 格质量、ShareGPT 九档 BS 的 54 点吞吐，以及各测试集组合和容忍度下的质量平台判定。论文主图的质量轴取 Minerva-Algebra、MBPP+、IFEval 三集等权，这是看到数据后为让高阈值一侧更平而选的子集；该口径下相对 0.95 的损失不超过 1 个百分点的平台覆盖 0.80–0.95，八集等权同一容忍度下也覆盖 0.80–0.95，三个任务族各自不超过 1 个百分点时覆盖 0.85–0.95；0.85 的八集损失为 +0.31 个百分点（95% 区间 -0.12 到 +0.74）。

[2026-12-13 LLaDA 2.0-mini 运行时提速](release/llada20_runtime_speed_20261213/)归档三套负载的 27 项吞吐、与 FOCUS 的全局吞吐对照、阶段计时和可选优化配置。LongBench BS64/128/256 的同卡、同 0% 余量配对，全局吞吐分别提高 17.6%、24.7%、35.0%。

[2026-12-12 实验归档](release/flowblock_20261212/)包含固定双块 FlowBlock、四个质量负载的 Mixed-Q 吞吐与评分、历史质量复评、Q64 软预算配对和复现入口。

<a id="flowblock-mixedq-retest-20261212"></a>

## FlowBlock / Mixed-Q 补测（2026-12-12）

本轮完成 FlowBlock 的 8 项质量复测，以及 Mixed-Q 去掉软 Q 上限前后的 54 组同卡对照。吞吐矩阵覆盖两个模型、ShareGPT、WildChat、LongBench 和 BS 1/2/4/8/16/32/64/128/256。 [运行协议与数据归档](release/flowblock_mixedq_retest_20261212/)

### FlowBlock BS16 质量

两个模型均使用固定双块 SGLang 适配，开块阈值 0.60、输出上限 512 token，预热 64 请求。LLaDA 解码阈值 0.70、T2T 阈值 0.50，SDAR 解码阈值 0.90、关闭 T2T。每题只计首次正式输出。代码题的原文与提取代码两列均执行原测试。

| 数据集 | 评分口径 | 题数 | LLaDA | SDAR |
|---|---|---:|---:|---:|
| GSM8K | 官方严格 / 数字归一 | 1,319 | 1,196 / 1,204 | 63 / 1,070 |
| HumanEval | 原文 / 提取代码 | 164 | 0 / 126 | 57 / 79 |
| MBPP full | 原文 / 提取代码 | 500 | 1 / 303 | 47 / 146 |
| IFEval | Prompt strict / loose | 541 | 412 / 422 | 252 / 265 |

[质量 CSV，含历史同 BS 的 Mixed-Q 比较](release/flowblock_mixedq_retest_20261212/results/bdlm-flowblock-quality-bs16-threshold-rerun.csv)

### Mixed-Q 有、无软 Q 上限

两臂在同一物理 H800 PCIe 上按同一冻结顺序运行。BS1–8 每臂测 256 条，BS16–256 每臂测 1,024 条，沿用各 BS 的预热和 512 token 输出上限。LLaDA 保留 10% 时间余量，SDAR 保留 0%。实验仍受 TimeDB 定价及物理行数边界约束。下表以有软上限的同卡计时为基线。

| 模型 | 全局吞吐中位变化 | Decode CUDA 吞吐中位变化 | 全局吞吐上升的测点 |
|---|---:|---:|---:|
| LLaDA 2.1-mini | -0.03% | +0.06% | 12/27 |
| SDAR-8B-Chat-b32 | -8.11% | -10.56% | 2/27 |

LLaDA 的明显收益集中在 BS256。三套数据的全局吞吐提高 7.96%–9.22%，Decode CUDA 吞吐提高 16.18%–23.18%。LongBench BS256 同卡反序复核分别提高 +9.30% 和 +23.01%。SDAR 只有 WildChat BS1 和 LongBench BS1 的全局吞吐上升。

[54 组同卡对照 CSV](release/flowblock_mixedq_retest_20261212/results/bdlm-mixedq-no-soft-q.csv) · [LongBench BS256 反序复核 CSV](release/flowblock_mixedq_retest_20261212/results/bdlm-mixedq-longbench-bs256-confirmation.csv)

![Mixed-Q 有、无软 Q 上限的全局吞吐及逐档变化率](release/flowblock_mixedq_retest_20261212/figures/bdlm-mixedq-no-soft-q-global.png)

![Mixed-Q 有、无软 Q 上限的 Decode CUDA 吞吐及逐档变化率](release/flowblock_mixedq_retest_20261212/figures/bdlm-mixedq-no-soft-q-decode-cuda.png)

<details>
<summary>ShareGPT · 18 组逐档吞吐</summary>

吞吐单位为 tok/s，每格依次为有软上限 → 无软上限。Q 为每次 decode forward 的平均实际 query 行数。

| 模型 | BS | 全局吞吐 | 变化 | Decode CUDA 吞吐 | 变化 | 实际 Q/forward |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1-mini | 1 | 84.2 → 83.9 | -0.4% | 91.6 → 91.3 | -0.4% | 29.0 → 29.0 |
| LLaDA 2.1-mini | 2 | 180.9 → 183.8 | +1.6% | 204.8 → 208.4 | +1.8% | 61.5 → 61.5 |
| LLaDA 2.1-mini | 4 | 337.1 → 340.0 | +0.9% | 399.9 → 403.8 | +1.0% | 121.9 → 121.9 |
| LLaDA 2.1-mini | 8 | 538.2 → 537.8 | -0.1% | 674.7 → 673.7 | -0.1% | 240.6 → 240.6 |
| LLaDA 2.1-mini | 16 | 873.4 → 873.2 | 0.0% | 1,180.8 → 1,179.6 | -0.1% | 438.8 → 438.8 |
| LLaDA 2.1-mini | 32 | 1,347.3 → 1,355.5 | +0.6% | 2,053.2 → 2,055.8 | +0.1% | 653.0 → 653.0 |
| LLaDA 2.1-mini | 64 | 1,960.4 → 1,951.3 | -0.5% | 3,495.4 → 3,478.2 | -0.5% | 927.2 → 927.2 |
| LLaDA 2.1-mini | 128 | 2,606.2 → 2,604.4 | -0.1% | 5,727.8 → 5,704.0 | -0.4% | 1,345.8 → 1,293.3 |
| LLaDA 2.1-mini | 256 | 2,755.5 → 2,984.3 | +8.3% | 6,782.1 → 7,938.0 | +17.0% | 2,919.4 → 2,093.5 |
| SDAR-8B-Chat-b32 | 1 | 105.0 → 100.2 | -4.6% | 114.7 → 108.9 | -5.0% | 7.1 → 29.4 |
| SDAR-8B-Chat-b32 | 2 | 205.0 → 190.0 | -7.3% | 228.0 → 210.7 | -7.6% | 14.7 → 53.2 |
| SDAR-8B-Chat-b32 | 4 | 391.6 → 356.4 | -9.0% | 451.8 → 407.6 | -9.8% | 32.8 → 83.2 |
| SDAR-8B-Chat-b32 | 8 | 676.7 → 624.1 | -7.8% | 819.3 → 746.6 | -8.9% | 68.4 → 143.7 |
| SDAR-8B-Chat-b32 | 16 | 1,132.4 → 1,032.5 | -8.8% | 1,472.2 → 1,316.7 | -10.6% | 139.9 → 235.7 |
| SDAR-8B-Chat-b32 | 32 | 1,654.5 → 1,453.8 | -12.1% | 2,361.4 → 1,990.6 | -15.7% | 267.0 → 341.0 |
| SDAR-8B-Chat-b32 | 64 | 1,848.4 → 1,627.4 | -12.0% | 2,716.8 → 2,279.8 | -16.1% | 476.8 → 648.3 |
| SDAR-8B-Chat-b32 | 128 | 1,933.9 → 1,743.2 | -9.9% | 2,896.2 → 2,454.7 | -15.2% | 923.8 → 1,128.5 |
| SDAR-8B-Chat-b32 | 256 | 1,972.2 → 1,701.9 | -13.7% | 2,818.4 → 2,341.1 | -16.9% | 1,575.4 → 2,037.1 |

</details>

<details>
<summary>WildChat · 18 组逐档吞吐</summary>

吞吐单位为 tok/s，每格依次为有软上限 → 无软上限。Q 为每次 decode forward 的平均实际 query 行数。

| 模型 | BS | 全局吞吐 | 变化 | Decode CUDA 吞吐 | 变化 | 实际 Q/forward |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1-mini | 1 | 75.9 → 74.9 | -1.3% | 82.6 → 81.4 | -1.4% | 29.0 → 29.0 |
| LLaDA 2.1-mini | 2 | 168.7 → 166.4 | -1.4% | 191.4 → 188.3 | -1.6% | 61.3 → 61.3 |
| LLaDA 2.1-mini | 4 | 308.3 → 313.7 | +1.7% | 364.9 → 372.3 | +2.0% | 121.8 → 121.8 |
| LLaDA 2.1-mini | 8 | 512.4 → 510.8 | -0.3% | 640.8 → 639.3 | -0.2% | 239.8 → 239.8 |
| LLaDA 2.1-mini | 16 | 786.6 → 786.0 | -0.1% | 1,065.5 → 1,066.1 | +0.1% | 443.7 → 443.7 |
| LLaDA 2.1-mini | 32 | 1,243.7 → 1,242.1 | -0.1% | 1,898.8 → 1,904.3 | +0.3% | 662.1 → 662.1 |
| LLaDA 2.1-mini | 64 | 1,797.3 → 1,785.0 | -0.7% | 3,203.4 → 3,203.5 | 0.0% | 917.5 → 917.5 |
| LLaDA 2.1-mini | 128 | 2,328.1 → 2,352.3 | +1.0% | 5,228.4 → 5,287.1 | +1.1% | 1,350.3 → 1,330.0 |
| LLaDA 2.1-mini | 256 | 2,467.0 → 2,663.3 | +8.0% | 6,335.4 → 7,360.6 | +16.2% | 3,060.4 → 2,182.9 |
| SDAR-8B-Chat-b32 | 1 | 107.2 → 109.6 | +2.2% | 116.7 → 119.0 | +2.0% | 7.1 → 29.8 |
| SDAR-8B-Chat-b32 | 2 | 204.5 → 200.7 | -1.8% | 227.3 → 221.7 | -2.4% | 14.7 → 54.2 |
| SDAR-8B-Chat-b32 | 4 | 391.5 → 372.4 | -4.9% | 447.6 → 422.6 | -5.6% | 32.8 → 84.5 |
| SDAR-8B-Chat-b32 | 8 | 677.2 → 635.2 | -6.2% | 812.1 → 752.7 | -7.3% | 68.2 → 145.2 |
| SDAR-8B-Chat-b32 | 16 | 1,148.7 → 1,038.1 | -9.6% | 1,479.0 → 1,308.5 | -11.5% | 139.9 → 236.0 |
| SDAR-8B-Chat-b32 | 32 | 1,642.8 → 1,451.0 | -11.7% | 2,291.7 → 1,961.3 | -14.4% | 267.5 → 344.5 |
| SDAR-8B-Chat-b32 | 64 | 1,862.6 → 1,606.4 | -13.8% | 2,672.4 → 2,213.5 | -17.2% | 489.9 → 675.6 |
| SDAR-8B-Chat-b32 | 128 | 1,943.3 → 1,734.9 | -10.7% | 2,829.2 → 2,426.5 | -14.2% | 1,000.4 → 1,212.5 |
| SDAR-8B-Chat-b32 | 256 | 1,920.8 → 1,643.4 | -14.4% | 2,799.5 → 2,286.3 | -18.3% | 1,753.9 → 2,327.3 |

</details>

<details>
<summary>LongBench · 18 组逐档吞吐</summary>

吞吐单位为 tok/s，每格依次为有软上限 → 无软上限。Q 为每次 decode forward 的平均实际 query 行数。

| 模型 | BS | 全局吞吐 | 变化 | Decode CUDA 吞吐 | 变化 | 实际 Q/forward |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1-mini | 1 | 68.3 → 68.7 | +0.5% | 75.0 → 75.5 | +0.6% | 29.1 → 29.1 |
| LLaDA 2.1-mini | 2 | 151.0 → 151.1 | +0.1% | 174.9 → 175.7 | +0.5% | 61.7 → 61.7 |
| LLaDA 2.1-mini | 4 | 275.8 → 275.5 | -0.1% | 342.3 → 341.5 | -0.3% | 122.2 → 122.2 |
| LLaDA 2.1-mini | 8 | 453.3 → 453.3 | 0.0% | 619.1 → 617.2 | -0.3% | 242.6 → 242.6 |
| LLaDA 2.1-mini | 16 | 678.7 → 681.1 | +0.4% | 1,049.3 → 1,050.6 | +0.1% | 442.1 → 442.1 |
| LLaDA 2.1-mini | 32 | 1,012.8 → 1,008.4 | -0.4% | 1,865.3 → 1,863.9 | -0.1% | 650.0 → 650.0 |
| LLaDA 2.1-mini | 64 | 1,377.1 → 1,381.5 | +0.3% | 3,150.0 → 3,141.4 | -0.3% | 871.3 → 871.3 |
| LLaDA 2.1-mini | 128 | 1,654.7 → 1,637.3 | -1.1% | 4,970.4 → 5,075.5 | +2.1% | 1,337.7 → 1,292.6 |
| LLaDA 2.1-mini | 256 | 1,636.0 → 1,786.8 | +9.2% | 5,495.1 → 6,768.7 | +23.2% | 2,645.3 → 2,107.9 |
| SDAR-8B-Chat-b32 | 1 | 124.1 → 125.4 | +1.0% | 138.1 → 139.2 | +0.8% | 7.1 → 29.0 |
| SDAR-8B-Chat-b32 | 2 | 231.8 → 224.5 | -3.1% | 268.6 → 258.8 | -3.7% | 14.5 → 53.0 |
| SDAR-8B-Chat-b32 | 4 | 426.3 → 386.9 | -9.2% | 526.6 → 474.5 | -9.9% | 32.8 → 85.7 |
| SDAR-8B-Chat-b32 | 8 | 693.7 → 638.9 | -7.9% | 933.1 → 855.7 | -8.3% | 68.3 → 148.7 |
| SDAR-8B-Chat-b32 | 16 | 1,042.0 → 976.5 | -6.3% | 1,624.6 → 1,498.6 | -7.8% | 141.0 → 242.0 |
| SDAR-8B-Chat-b32 | 32 | 1,321.5 → 1,200.6 | -9.1% | 2,346.7 → 2,020.1 | -13.9% | 265.9 → 351.7 |
| SDAR-8B-Chat-b32 | 64 | 1,408.5 → 1,302.4 | -7.5% | 2,658.7 → 2,292.3 | -13.8% | 474.1 → 671.1 |
| SDAR-8B-Chat-b32 | 128 | 1,355.4 → 1,297.1 | -4.3% | 2,759.1 → 2,413.8 | -12.5% | 854.9 → 1,173.0 |
| SDAR-8B-Chat-b32 | 256 | 1,216.5 → 1,117.9 | -8.1% | 2,759.9 → 2,322.7 | -15.8% | 1,410.0 → 1,874.2 |

</details>

## 质量恢复方案

Mixed-Q 在每轮对各请求的合法预算报价，使用收益表预测 MASK→token（M2T），用 TimeDB 给整波的实际行数与阶段定价。调度器在软 Q 目标和时间预算内选档，合并执行一次物理 decoder forward。`q` 是报价预算，实际计算行数由 MASK、冷 KV、脏 KV 与收尾债务决定。

| 项目 | LLaDA 2.1-mini | SDAR-8B-Chat-b32 |
|---|---|---|
| 单块 `B=32` | `q ∈ {4, 8, 16, 32}`。脏 KV 优先付费，按头块排序选 MASK，沿用已提交前缀与既有 T2T 规则。干净前缀的预留份额为 1/8。小 Q 有合格右侧干净驻留行时，用一个已选 MASK 槽刷新其 KV。 | `q ∈ {4, 8, 16, 32}`。MASK-only、greedy，置信度使用未过滤 softmax，阈值严格 `>0.9`，必要时每个合格物理块至少选一个 MASK。正式测速的默认配置关闭右侧 KV 刷新。 |
| 头尾联合 `2B` | **`h=0`**。头块余 MASK 为零且后块合法时允许 `Q64`，联合付费收尾并冷启动后块。已产生的 EOS 写回按专用收尾规则处理。 | **关闭新 2B 采样**。动态模式在四档内分配，固定质量可运行 `q32`。既存 EOS/KV 收尾可以跨块付费，收尾阶段不采样。 |
| 时间余量 | **10%**，`SCHEDULER_PRICE_TIME_HEADROOM=1.10` | **0%**，`--headroom-percent 0`，保留软 Q 预算 |
| 收益与耗时 | [180 题 Atlas 与收益表](release/inputs/llada21/atlas180/) · [稠密 TimeDB](docs/mixedq/timedb/per-batch-200-step4-16/llada21/) · [定价与收尾回退](docs/mixedq/timedb-pricing-20261211.md) | [响应 Atlas、收益表与 TimeDB](release/inputs/sdar/)，使用已校验的 SDAR 输入文件 |

LLaDA 的付费选行及联合作用在[请求控制器](bdlm_serving/runtime/mixedq_llada_v1.py)、[覆盖规则](bdlm_serving/methods/t2t/active_coverage.py)和[调度器](tools/mixedq_scheduler32.py)。SDAR 的合法档位、采样和 EOS 清理在[Atlas 请求](experiments/sdar-serving/atlas_sampler.py)、[预算波](experiments/sdar-serving/budget_wave.py)和[实际执行波](experiments/sdar-serving/srt_wave.py)。[固定档位规则与核验](release/fixed_quality/policy.py)沿用实际执行报价。FlowBlock 的重采样母路径也采用 h=0。 [算法及采样原始归档](docs/final-results-20261211.md)

LLaDA 发布入口集中打开原生数值菜单、批量报价、原生预算校验、packed paid head、读所有权复用、紧凑账本、唯一 prompt 所有权和测量期 GC 优化。SDAR 包装默认 `SDAR_SINGLE_BLOCK=1`、`SDAR_RIGHT_KV_REFRESH=0`、`SDAR_GC_OFF=1`、`SDAR_FAST_VALIDATE=1`、`SCHEDULER_SDAR_FAST=1`、`SCHEDULER_SDAR_BATCH_SAMPLE=1`、`SDAR_LAZY_QUOTE=1`、`SDAR_PLAN_DP=0`。逐波结构、revision、KV 可见性与真实投影结算均有核验。TimeDB 的收尾带边界和缺失报价处理见[定价规则](docs/mixedq/timedb-pricing-20261211.md)。

## 质量结果

固定预算质检使用 BS64、512 新 token 上限。每道题的第一次正式续写单独评分，凑齐批次的重复请求只用于执行队列。表中数值为正确数，IFEval 用 prompt-level。LLaDA 的 Q64 是允许时执行的 `q32-2b`，闸门为 h=0。

| 模型 | 数据集（分母） | Q4 | Q8 | Q16 | Q32 | Q64 (h=0) |
|---|---|---:|---:|---:|---:|---:|
| LLaDA | GSM8K /1319 | 1172 | 1174 | 1173 | 1187 | 1200 |
| LLaDA | HumanEval /164 | 127 | 130 | 124 | 126 | 132 |
| LLaDA | MBPP full /500 | 312 | 319 | 310 | 294 | 321 |
| LLaDA | IFEval strict /541 | 412 | 422 | 426 | 414 | 417 |
| LLaDA | IFEval loose /541 | 428 | 437 | 437 | 424 | 426 |
| SDAR | GSM8K /1319 | 1183 | 1177 | 1162 | 1174 | — |
| SDAR | HumanEval /164 | 123 | 118 | 122 | 123 | — |
| SDAR | MBPP full /500 | 271 | 261 | 258 | 243 | — |
| SDAR | IFEval strict /541 | 304 | 296 | 300 | 291 | — |
| SDAR | IFEval loose /541 | 326 | 313 | 313 | 307 | — |

### 2B 闸门对照

| 数据集 | LLaDA Q32 | LLaDA 2B 无闸门 | LLaDA 2B h=0 |
|---|---:|---:|---:|
| GSM8K /1319 | 1187 | 1197 | 1200 |
| HumanEval /164 | 126 | 114 | 132 |
| MBPP /500 | 294 | 315 | 321 |
| IFEval strict /541 | 414 | 411 | 417 |

HumanEval 闸门扫描的 LLaDA `Q32 / 无闸门 / h=8 / h=4 / h=0` 分别为 **126 / 114 / 120 / 121 / 132**，h=0 两次独立运行逐题一致。SDAR 分别为 **123 / 111 / 111 / 111 / 115**，h=0 的 TPF 为 88.5，Q32 为 84.4。正式 SDAR 采用单块档位。 [质量恢复原始记录](docs/final-results-20261211.md#23-2b-方案消融llada)

评分沿用 lm-evaluation-harness v0.4.9.2 的冻结模板。GSM8K 为 5-shot、作者 `is_correct`；HumanEval 为 0-shot、作者测试 pass@1；MBPP full 为 3-shot、原版三个断言并由 HF code_eval 执行；IFEval 为 0-shot、作者的 prompt/instruction strict/loose。评分进程离线运行，使用推理实际交付的续写。详细入口和历史动态对照见[正式协议](release/benchmark-protocol.md) · [GSM8K](release/GSM8K_PROGRESS.md) · [HumanEval](release/HUMANEVAL_PROGRESS.md) · [MBPP](release/MBPP_PROGRESS.md) · [IFEval 与 80 组归档索引](docs/research-handoff.md)。

### 180 题 TPF 重采样

frozen90 加 extension90（MMLU 60、MBPP 30）。LLaDA 与 DiffusionGemma 各完成 540/540 条母路径，两者共 126,183 个状态-预算样本。SDAR 使用 native 与 uniform 两条母路径，完成 360/360 条、55,946 个样本。在每个结算状态扫描下一步合法档位，得到单步 M2T 收益。下表 TPF 为完整母路径逐题的交付 token / 物理 decoder forward 的均值。

| 模型 | 母路径 | frozen90 新 TPF | frozen90 旧 TPF | extension90 新 TPF |
|---|---|---:|---:|---:|
| LLaDA | Native | 4.929 | 5.685 | 1.757 |
| LLaDA | FlowBlock W2，h=0 | 6.396 | 9.651 | 2.421 |
| LLaDA | Uniform | 3.238 | 3.342 | 1.490 |
| DiffusionGemma | Native | 26.799 | 25.510 | 5.646 |
| DiffusionGemma | FlowBlock W2，h=0 | 26.976 | 25.441 | 5.451 |
| DiffusionGemma | Uniform | 10.592 | 10.400 | 2.274 |
| SDAR | Native | 5.264 | — | 5.491 |
| SDAR | Uniform | 3.202 | — | 3.047 |

[分桶、覆盖与样本位置](docs/final-results-20261211.md#3-tpf-重采样结果) · [历史固定预算 90 题与基线](experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)

## 三套吞吐测试

- **ShareGPT** 使用冻结的 1,024 条顺序。**WildChat-1M** 从 shard 1 按英文、双轮、纯文本和长度条件筛选，按 prompt 去重，要求两个 tokenizer 下的 prompt 均不超过 512 token，用种子 `20261210` 抽 1,024 条。**LongBench v1** 从 GovReport、MultiNews、QMSum、VCSum 各取 200，DuReader 130，SAMSum 94，优先取长参考输出。沿用任务模板，两个 tokenizer 套 chat template 后输入均限制在 736 token，裁剪时保留上下文首尾。1,013 条发生裁剪，LLaDA/SDAR 的实际输入中位数分别为 735/718 token。 [冻结清单身份与选择口径](release/quality_recovery_20261211/PROVENANCE.md)
- 同一数据集、同一模型的三臂对齐冻结 prompt 顺序，**BS1/2/4/8 用前 256 条，BS16/32/64/128/256 用全部 1,024 条**。单卡有限 FIFO，BS 是并发上限，补位并排空，cap 为 512，正常 EOS 生效。Mixed-Q 先预热，BS≤64 为 `4×BS`，BS128 为 256，BS256 为 LLaDA 512 / SDAR 256。预热完成后开始独立计时窗口。
- **全局吞吐**为交付的非特殊 token ÷ 正式墙钟，墙钟包含 prompt prefill、主机调度、请求补位和排空。**decode CUDA 吞吐**使用同一交付 token 作为分子，分母累计含 decode 的 forward CUDA 事件，包含混合 prefill/decode forward。不同引擎对 forward 的计时边界有实现差异，跨实现主要看全局。WildChat/LongBench CSV 附各臂平均输出 token，WildChat 还附历史可对齐的原生全局列。
- LongBench SDAR 的 FOCUS 在 BS64/128/256 仅 EOS 空输出分别为 **316/314/312 / 1,024**。BS64 平均交付 FOCUS 106.0、Mixed-Q 160.8、原生 149.9 token。对照吞吐时同时查看实际交付长度。

### 测试入口与上游配置

| 测试臂 | 已测配置和复现入口 |
|---|---|
| Mixed-Q LLaDA | [FIFO 和固定质量入口](release/quality_recovery_20261211/llada.py)，使用 SGLang KV-only prefill 分支、FA2 decoder、tuned decoder MoE。首次需要构建[原生价库与报价扩展](docs/mixedq/scheduler-32round.md#原生价格求解与预算校验)。 |
| Mixed-Q SDAR | [本轮运行配置](release/quality_recovery_20261211/run_sdar.sh)，走 [SGLang launcher](release/sdar_gsm/run_gsm_mixedq.sh) 与 [正式 runner](release/sdar_gsm/runner_mixedq.py)。Triton KV-only prefill 每微批最多 16 请求，FlashInfer FA2 decoder，配对 FIFO KV 池，静态显存比例 0.80。 |
| FOCUS | 固定上游 `277f1d158b977867425a50ed17a6218466139c9e` 的 SGLangFOCUS，BF16、TP=1、FlashInfer、LowConfidence、FOCUS alpha 1.5、delayed cache、radix cache 关闭、CUDA Graph 关闭、0 条预热。LLaDA 阈值 0.8，SDAR 0.9；LLaDA BS1 的 KV 池设为 16,384 行。 [上游版本](https://github.com/sands-lab/FOCUS/tree/277f1d158b977867425a50ed17a6218466139c9e) · [测试包装](release/sharegpt_main_20261210/focus/PROTOCOL.md) · [runner](release/sharegpt_main_20261210/focus/focus_native_runner.py) |
| 原生 SGLang | 固定的 SGLang 0.5.9。LLaDA 为 JointThreshold B32、threshold 0.5、edit threshold 0.0、最多 16 次后编辑，小档 BS<16 为 eager。SDAR 为 LowConfidence B32/0.9 greedy，关闭 overlap schedule 和 radix cache，正式计时保留 CUDA Graph。WildChat/LongBench SDAR 的 BS128/256 在 n33 用 2 GiB FlashInfer workspace 通过，BS32 用默认值。 [LLaDA native](release/llada_gsm/native_lane.sh) · [SDAR native](release/sdar_gsm/run_gsm_native.sh) |

```bash
# LLaDA 服务吞吐，准备已固定版本的权重、SGLang checkout 和编译库后运行。
python -m release.quality_recovery_20261211.llada \
  --manifest "$MANIFEST" --checkpoint "$LLADA_CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \
  --gpu "$IDLE_GPU_UUID" --batch 64 --output "$OUT" \
  --price-library "$PRICE_LIBRARY" --quote-extension "$QUOTE_EXTENSION"

# LLaDA 固定质量的 Q64 h=0，运行后按 outputs.jsonl 的 task_id 离线评分。
python -m release.quality_recovery_20261211.llada \
  --manifest "$QUALITY_MANIFEST" --checkpoint "$LLADA_CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \
  --gpu "$IDLE_GPU_UUID" --batch 64 --output "$OUT" --fixed-arm q32-2b

# SDAR n164 动态吞吐和固定 Q32 质量，SDAR_ROOT 与 SDAR_RUNTIME 需指向准备好的运行环境。
bash release/quality_recovery_20261211/run_sdar.sh 0 64 "$MANIFEST" "$OUT"
BDLM_FIXED_Q_ARM=q32 bash release/quality_recovery_20261211/run_sdar.sh 0 64 "$QUALITY_MANIFEST" "$QUALITY_OUT"
```

原生和 FOCUS 的逐档启动方法见[对照运行说明](release/quality_recovery_20261211/PROVENANCE.md#对照复现)。使用 n164 的 0/4 卡时由 GPU holder 包装负责紧接用卡和归还。后续新测试优先用 n164 的 0、4 卡。n33 使用空闲卡动态运行，测完释放。

ShareGPT 原缺的 LLaDA FOCUS BS1 已补测，256 条共交付 89,357 token，全局 **52.60 tok/s**、decode CUDA **60.60 tok/s**。 [补测回执](release/quality_recovery_20261211/sharegpt-focus-llada-bs1-receipt.json)

每格为 **全局 tok/s / decode CUDA tok/s**。

### ShareGPT

[机器可读 CSV](release/quality_recovery_20261211/sharegpt.csv)

| 模型 | BS | 请求数 | Mixed-Q | FOCUS | 原生 SGLang |
|---|---:|---:|---:|---:|---:|
| LLaDA | 1 | 256 | 72.4 / 78.0 | 52.6 / 60.6 | 106.4 / 110.9 |
| LLaDA | 2 | 256 | 163.8 / 182.8 | 70.5 / 82.5 | 176.3 / 188.0 |
| LLaDA | 4 | 256 | 295.8 / 343.6 | 116.8 / 138.5 | 275.2 / 302.5 |
| LLaDA | 8 | 256 | 527.5 / 656.3 | 215.0 / 261.6 | 411.4 / 472.0 |
| LLaDA | 16 | 1024 | 872.0 / 1175.3 | 407.7 / 524.6 | 547.1 / 628.6 |
| LLaDA | 32 | 1024 | 1346.9 / 2040.9 | 710.3 / 992.0 | 748.2 / 899.0 |
| LLaDA | 64 | 1024 | 1956.2 / 3462.3 | 1172.8 / 1823.9 | 1000.5 / 1269.2 |
| LLaDA | 128 | 1024 | 2617.2 / 5693.9 | 1599.0 / 2777.9 | 1211.6 / 1631.0 |
| LLaDA | 256 | 1024 | 2741.5 / 6778.1 | 2130.4 / 4354.9 | 1303.0 / 1778.4 |
| SDAR | 1 | 256 | 103.9 / 113.3 | 62.0 / 74.1 | 84.3 / 124.3 |
| SDAR | 2 | 256 | 209.6 / 233.4 | 80.5 / 96.6 | 149.1 / 175.2 |
| SDAR | 4 | 256 | 385.9 / 444.7 | 141.5 / 173.1 | 249.4 / 284.2 |
| SDAR | 8 | 256 | 670.6 / 812.1 | 245.3 / 308.5 | 382.4 / 456.2 |
| SDAR | 16 | 1024 | 1141.1 / 1490.2 | 435.8 / 590.6 | 466.4 / 559.2 |
| SDAR | 32 | 1024 | 1661.1 / 2374.5 | 762.3 / 1141.2 | 508.4 / 614.4 |
| SDAR | 64 | 1024 | 1847.2 / 2700.8 | 1281.8 / 2147.2 | 513.2 / 620.4 |
| SDAR | 128 | 1024 | 1923.3 / 2866.5 | 1599.5 / 2884.9 | 520.6 / 619.8 |
| SDAR | 256 | 1024 | 1946.3 / 2808.1 | 1871.5 / 3495.5 | 529.9 / 622.0 |

### WildChat-1M

[机器可读 CSV](release/quality_recovery_20261211/wildchat.csv)

| 模型 | BS | 请求数 | Mixed-Q | FOCUS | 原生 SGLang |
|---|---:|---:|---:|---:|---:|
| LLaDA | 1 | 256 | 66.0 / 71.1 | 48.8 / 56.2 | 90.8 / 94.7 |
| LLaDA | 2 | 256 | 146.4 / 163.2 | 75.6 / 87.7 | 154.4 / 165.0 |
| LLaDA | 4 | 256 | 271.5 / 314.8 | 141.6 / 167.2 | 244.9 / 271.2 |
| LLaDA | 8 | 256 | 487.3 / 605.1 | 293.3 / 361.7 | 380.2 / 441.0 |
| LLaDA | 16 | 1024 | 780.8 / 1052.9 | 441.4 / 567.7 | 504.9 / 586.8 |
| LLaDA | 32 | 1024 | 1233.1 / 1884.4 | 812.4 / 1155.9 | 689.8 / 844.9 |
| LLaDA | 64 | 1024 | 1772.0 / 3180.4 | 1322.9 / 2164.9 | 924.7 / 1208.9 |
| LLaDA | 128 | 1024 | 2350.2 / 5198.6 | 1871.8 / 3595.6 | 1109.4 / 1529.2 |
| LLaDA | 256 | 1024 | 2468.7 / 6354.1 | 2360.6 / 5403.7 | 1206.0 / 1683.2 |
| SDAR | 1 | 256 | 104.8 / 114.0 | 64.7 / 76.8 | 97.5 / 122.6 |
| SDAR | 2 | 256 | 201.7 / 224.4 | 83.0 / 98.7 | 166.5 / 186.1 |
| SDAR | 4 | 256 | 396.1 / 453.4 | 157.6 / 191.2 | 271.7 / 304.8 |
| SDAR | 8 | 256 | 677.2 / 813.3 | 267.9 / 333.4 | 398.3 / 474.3 |
| SDAR | 16 | 1024 | 1140.3 / 1466.7 | 463.8 / 610.0 | 474.6 / 568.5 |
| SDAR | 32 | 1024 | 1656.7 / 2313.7 | 799.9 / 1151.9 | 518.9 / 627.7 |
| SDAR | 64 | 1024 | 1871.2 / 2684.9 | 1313.8 / 2206.8 | 520.0 / 628.7 |
| SDAR | 128 | 1024 | 1944.8 / 2831.2 | 1676.3 / 2970.2 | 529.2 / 627.3 |
| SDAR | 256 | 1024 | 1909.0 / 2798.5 | 1872.2 / 3471.3 | 538.4 / 630.9 |

### LongBench v1

[机器可读 CSV](release/quality_recovery_20261211/longbench.csv)

| 模型 | BS | 请求数 | Mixed-Q | FOCUS | 原生 SGLang |
|---|---:|---:|---:|---:|---:|
| LLaDA | 1 | 256 | 60.0 / 65.3 | 44.6 / 56.4 | 80.0 / 96.5 |
| LLaDA | 2 | 256 | 131.8 / 149.9 | 87.8 / 111.9 | 125.3 / 168.1 |
| LLaDA | 4 | 256 | 242.3 / 292.7 | 169.5 / 219.3 | 187.7 / 275.4 |
| LLaDA | 8 | 256 | 427.4 / 571.2 | 319.2 / 428.7 | 285.2 / 465.3 |
| LLaDA | 16 | 1024 | 674.3 / 1034.7 | 561.2 / 829.0 | 435.5 / 632.0 |
| LLaDA | 32 | 1024 | 1009.8 / 1852.4 | 935.4 / 1518.8 | 598.8 / 898.8 |
| LLaDA | 64 | 1024 | 1371.8 / 3113.8 | 1288.0 / 2389.1 | 804.8 / 1250.6 |
| LLaDA | 128 | 1024 | 1653.0 / 4946.5 | 1643.0 / 3506.0 | 964.1 / 1493.6 |
| LLaDA | 256 | 1024 | 1629.7 / 5458.9 | 1976.1 / 4806.2 | 1087.8 / 1637.4 |
| SDAR | 1 | 256 | 119.9 / 133.1 | 61.4 / 86.1 | 70.8 / 144.2 |
| SDAR | 2 | 256 | 232.0 / 268.7 | 119.8 / 169.7 | 127.5 / 198.2 |
| SDAR | 4 | 256 | 428.4 / 529.6 | 233.0 / 336.8 | 204.8 / 293.7 |
| SDAR | 8 | 256 | 698.7 / 939.5 | 403.9 / 608.3 | 270.9 / 425.0 |
| SDAR | 16 | 1024 | 1053.9 / 1650.0 | 644.2 / 1136.8 | 342.9 / 499.0 |
| SDAR | 32 | 1024 | 1333.8 / 2361.6 | 906.9 / 1830.0 | 402.9 / 548.8 |
| SDAR | 64 | 1024 | 1398.0 / 2634.1 | 1057.6 / 2372.9 | 425.8 / 553.4 |
| SDAR | 128 | 1024 | 1390.6 / 2760.0 | 1180.7 / 2787.5 | 435.6 / 555.8 |
| SDAR | 256 | 1024 | 1290.8 / 2786.4 | 1218.8 / 2882.2 | 445.8 / 559.1 |

## 历史 30 题对照

同一批 30 题上，单请求解码每次 forward 交付多少 token，实际计算多少 Q，最终答对多少题？以下结果与正式 90 题分开对比。

| 结果 | 覆盖范围 | 直接查看 |
|---|---|---|
| [全部基线](experiments/baselines/) | LLaDA 2.0-mini、2.1-mini、SDAR、DiffusionGemma；Native、FlowBlock W1–4、B3，及已测的 Optimus IBS/OBS | [数值图](experiments/baselines/figures/comparison.svg) · [汇总](experiments/baselines/summary.csv) |
| [FlowBlock 前缀 KV](experiments/flowblock-prefix/) | 2.0、2.1、SDAR；同一模型、同一 W 的原版 FlowBlock 与前缀 KV，两者都列实测值，W=2/3/4 | [数值图](experiments/flowblock-prefix/figures/comparison.svg) · [配对差值](experiments/flowblock-prefix/comparisons.csv) |
| [Optimus OBS 掩码](experiments/optimus-masked-obs/) | 2.1、SDAR；同一固定窗口的原 IBS、原 OBS、OBS+B32，窗口 4/8/16/32；直接对照是原 OBS | [数值图](experiments/optimus-masked-obs/figures/comparison.svg) · [配对差值](experiments/optimus-masked-obs/comparisons.csv) |
| [预测下一轮 T2T](experiments/t2t/) | LLaDA 2.1 与 DiffusionGemma 的原生轨迹、预算分配与对照；离线命中率不等于在线性能 | [LLaDA 排名](experiments/t2t/llada21-rankings.csv) · [Gemma 排名](experiments/t2t/gemma-rankings.csv) |
| [Hard-v1 在线配额](experiments/t2t/hard/) | LLaDA 2.1 B32 与 DiffusionGemma B256；只收已完成的冻结 30 题组，按同模型、同名义窗口与原始 IBS/OBS 对照 | [LLaDA SVG](experiments/t2t/hard/figures/llada21-hard-study.svg) · [Gemma SVG](experiments/t2t/hard/figures/gemma-hard-study.svg) · [宏平均与配对](experiments/t2t/hard/macro-paired.csv) |

每组均为 GSM8K、MATH-500、HumanEval 各 10 题，不换题、不剔除失败与截断。TPF 是逐请求 `N/F` 的均值；token efficiency 是 `ΣN/ΣQ`；质量是正确数 `/30`。只计实际执行的解码 forward 和 Q，不计纯 prompt prefill；物理 Q（含批内 padding）另列。不同模型的 tokenizer、采样器与每次 forward 的成本不同，不能把 TPF 当作墙钟速度。

前三项归档共 **84 组独立实测、2,520 次请求**，不含单独更新的 T2T 在线研究。同一次基线可以在两张表展示，但只计一次执行。真实重测保留各自的数值、运行来源与配对关系，不平均。LLaDA 2.0 的 Native B32 主基线是已完成块缓存 KV 的实测；HF 无缓存结果只作参考。

**DiffusionGemma 26B-A4B（B=256）：[20 组基线合并图](experiments/baselines/figures/gemma-baselines.svg) · [对照表，含实测 Q/F](experiments/baselines/#diffusiongemma-26b-a4b) · [绘图 CSV](experiments/baselines/gemma-baselines.csv)**。图中并列 Native、FlowBlock W=1–4、B3，以及 4/8/16/32/64/128/256 七档固定窗口下的 Optimus IBS 和 OBS；同一窗口的两种模式相邻。

### 复现与核验

`python tools/render_report.py --check` 仅用标准库即可从历史逐题记录核验当前三份报告及图中标注，无需权重或 GPU。安装 `matplotlib` 后运行 `python tools/render_report.py` 可重新生成表和图。运行、评分和环境说明见[复现文档](docs/reproduce.md)。

### 手填数据画图

在集群仓库根目录使用[绘图脚本](tools/plot_summary.py)和 [Gemma Optimus 空模板](tools/templates/gemma-optimus.csv)，不用 GPU、权重或原始答卷：

```bash
python -m pip install matplotlib
# 从已发布的 20 组数值重画 Gemma 基线总图：
python tools/plot_summary.py experiments/baselines/gemma-baselines.csv --out /tmp/gemma-baselines --title "DiffusionGemma 26B-A4B: all baselines"
# 仅对比 Optimus，也可从空模板开始：
cp tools/templates/gemma-optimus.csv /tmp/gemma-optimus.csv
# 在 CSV 填入各组冻结 30 题的汇总，再运行：
python tools/plot_summary.py /tmp/gemma-optimus.csv --out /tmp/gemma-optimus --title "DiffusionGemma: Optimus IBS vs OBS"
```

输出同名 `.png` 和 `.svg`，图上直接标注三个数值。`row`、`series` 是显示标签，按首次出现顺序排列，可增加窗口、方法或模型。`tpf` 填逐题 `N/F` 的均值；`token_efficiency_pct` 填 `100 × ΣN/ΣQ`（如 `8.42`，不带 `%`）；`correct` 填 30 题中答对的整数题数。整组未测就留三格空，图上显示 `-`；真实零值填 `0`。手填图不更新 `experiments/` 的正式报告。

| 目录 | 用途 |
|---|---|
| [experiments](experiments/) · [T2T](experiments/t2t/) | 按实验问题保存运行脚本、逐题计数、对照表和图 |
| [docs/ablations](docs/ablations/) | 从单项消融到固定算法，再到预算响应的报告索引 |
| [tools](tools/) | 校验、统计与绘图脚本 |
| [archive](archive/) | 按原始运行保留配置、原始数值和历史图，供追溯 |
| [third_party](third_party/README.md) | 固定版本的 FlowBlock 和 Optimus 上游源码、许可与哈希 |
| [methods](bdlm_serving/methods/) · [runtime](bdlm_serving/runtime/) | 控制器与模型执行适配；B3 是论文推导版本，非官方实现 |
| [evaluation](bdlm_serving/evaluation/) · [benchmarks](benchmarks/) · [tests](tests/) | 冻结题单、checkpoint 身份、评分器及回归测试 |

公开仓库不包含权重、原始答卷或集群日志。

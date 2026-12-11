# BDLM Serving

**Serving 发布入口：** [代码、baseline、测试脚本、采样依赖与结果](release/README.md)。[新版测速协议与 k-shot](release/benchmark-protocol.md)和历史 FIFO 测速分开归档。

本仓库归档块扩散模型的单请求解码实验，重点是 LLaDA 2.1 与 DiffusionGemma。`T2T_experiments` 的代码、结果和历史已整合到 `main`，原文件路径保留。

| 要查什么 | 入口 |
|---|---|
| **2026-12-11 最终算法、质量与 TPF 重采样** | [算法差异（2B h=0 / SDAR 关 2B）、四数据集五档质量、180×3 与 180×2 TPF](docs/final-results-20261211.md) |
| **ShareGPT 主结果与主配置（2026-12-10）** | [两模型 9 档吞吐、执行配置与 FOCUS 对照](release/sharegpt_main_20261210/README.md) · [SGLangFOCUS 测试协议](release/sharegpt_main_20261210/focus/PROTOCOL.md) |
| **固定算法与正式分数** | [算法细节](experiments/t2t/serving_slots/ordered_p/fixed-request-v1.md) · [调用示例](docs/single-request.md) · [十档固定预算各 90 题：质量、TPF、token efficiency 与基线](experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md) |
| **为什么选这版算法** | [消融图解（下载后离线打开）](docs/ablations/request-ablation-brief.html) · [完整消融](docs/ablations/README.md) · [机读数表：全 90、原 30、新 60](docs/ablations/core-metrics.csv) |
| **预测下一步的预算收益** | [180 题 Q–M2T 曲线图册（下载后离线打开）](docs/ablations/first-step-response/tpf-response-180.html) · [复算与数据口径](docs/ablations/first-step-response/atlas180.md) · [采样与验收](docs/request-tpf-review-checklist.md) |
| **历史方案与研究交接** | [T2T 实验总目录](experiments/t2t/README.md) · [Live Profile v1](docs/live-profile-v1.md) · [共识、实验路线与资源说明](docs/research-handoff.md) |
| **SGLang 真实推理架构（开发分支）** | [接入范围、H800 attention 后端实测与未完成项](docs/mixedq/README.md) · [完整实施计划](docs/mixedq/plan-2026-12-01.md) |

## 2026-12-11 定稿摘要

**算法差异（相对上一版）：** q<B 不变；LLaDA 的 2B 改为 **h=0**（头部剩余 MASK=0 才允许联合，
不再按 FlowBlock 80% 提前开块）；**SDAR 关闭 2B**，固定 q32。完整说明、证据与实现位置见
[最终算法、质量与 TPF 重采样归档](docs/final-results-20261211.md)。

**质量（BS64，cap 512，首遍评分；LLaDA Q64 为 2B h=0）：**

| 模型 | 数据集 | Q=4 | Q=8 | Q=16 | Q=32 | Q=64(2B h=0) |
|---|---|---:|---:|---:|---:|---:|
| LLaDA | GSM8K /1319 | 1172 | 1174 | 1173 | 1187 | **1200** |
| LLaDA | HumanEval /164 | 127 | 130 | 124 | 126 | **132** |
| LLaDA | MBPP /500 | 312 | 319 | 310 | 294 | **321** |
| LLaDA | IFEval strict /541 | 412 | 422 | 426 | 414 | **417** |
| SDAR | GSM8K /1319 | 1183 | 1177 | 1162 | 1174 | 不启用 |
| SDAR | HumanEval /164 | 123 | 118 | 122 | 123 | 不启用 |
| SDAR | MBPP /500 | 271 | 261 | 258 | 243 | 不启用 |
| SDAR | IFEval strict /541 | 304 | 296 | 300 | 291 | 不启用 |

2B 消融（LLaDA，HumanEval）：q32 126 / 无闸门 114 / h=8 120 / h=4 121 / **h=0 132**；
SDAR：q32 123 / 无闸门 111 / h=8、h=4 均 111 / h=0 115。

**TPF 重采样（180 题；FlowBlock 母路径改为 h=0；SDAR 只采 native+uniform）：**

| 模型 | 路径 | frozen90 TPF | 旧图册 |
|---|---|---:|---:|
| LLaDA | native | 4.929 | 5.685 |
| LLaDA | FlowBlock W2 (h=0) | 6.396 | 9.651 |
| Gemma | native | 26.799 | 25.510 |
| Gemma | FlowBlock W2 (h=0) | 26.976 | 25.441 |
| SDAR | native | 5.264 | — |
| SDAR | uniform | 3.202 | — |

覆盖：LLaDA 540/540、Gemma 540/540、SDAR 360/360；状态-档位样本 126,183 + 55,946。

固定版 90 题分数是整请求成绩：每题从头到尾使用单一预算，TPF 的分子为最终交付 token。180 题图册是在同一状态下试不同预算，主指标是**当轮 MASK→token（M2T）**，不是最终交付量，也不是墙钟速度。图册的 `2B` 准入由 FlowBlock 门控决定；2026-12-11 重采样已把该门控改为 h=0（见上），旧图册数值仅作历史对照。它不替换固定版历史的 `2B` 准入或成绩。已有的[切档试验与历史交付曲线](docs/ablations/first-step-response/README.md)另列。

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

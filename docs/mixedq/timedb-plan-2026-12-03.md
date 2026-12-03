# BDLM Mixed-Q Runtime 与 TimeDB 构建规范

> **交付对象：负责 BDLM Serving 实现和实验的 Research / Coding Agent**  
> **版本：2026-12-03 · Runtime 主线收敛版**  
> **项目：`BaideBear/BDLM_Serving`**  
> **定位：以已有 SGLang Mixed-Q 原型为基础，建立可用于在线预算分配的实测时间数据库。不是重新设计 Request 算法，也不是重新开展 kernel 搜索。**

## 0. 必须先理解的任务

本阶段的目标是把此前已经独立开展的两条工作接起来：

1. **Request / TPF 工作**：对于处在不同解码状态的单个请求，研究给它多少 Q 预算，预期能够取得多少解码进展，且保证既定质量约束。
2. **Runtime / TimeDB 工作**：对于一批请求，如果给它们分别分配不同的 Q 预算，使用同一次物理模型前向执行这些行，需要多少真实时间。

最终 Serving 调度器需要联合回答这两个问题，而不是仅仅寻找 GPU 上 Q 越大越快的区域，也不是给所有请求统一选一个 Q。

```text
                  单请求的当前解码状态 x_i
                            │
                已有 Request 策略 / TPF 数据库
                            │
               各个合法 Q 档位对应的收益估计
                            │
                            ▼
活跃请求集合 ────────► Batch Budget Scheduler ◄────── TimeDB
                            │                         ▲
                   预算向量 (q_1,...,q_n)              │
                            │                  离线主动 Shape Sweep
                            ▼                         │
                   Request 生成实际执行计划      固定配置的 SGLang
                            │                  Mixed-Q Runtime
                   Mixed-Q Packed Forward             │
                            │                         │
                       采样 / KV 更新 ───────── 实际时间与形状记录
                            │
                       请求状态进入下一轮
```

**本阶段必须交付可运行的 Runtime、可复现的离线时间数据库，以及独立真实服务轨迹上的预测验证。** 不要在这一阶段把主要研究精力转向复杂的动态拟合、GPU 计数器、重写所有 attention kernel 或增加大量调度规则。没有可靠时间数据库，就不要宣称全局预算算法已完成。

### 0.1 已确定的约束与本文的工程默认值

| 项目 | 本阶段要求 | 状态 |
|---|---|---|
| 基座 | SGLang Mixed-Q 现有实现 | 沿用已有工作 |
| 硬件/运行模式 | H800 PCIe，单卡 TP1、BF16、eager；两模型分别校准 | 沿用已有工作 |
| LLaDA 2.1-mini | B=32；Q 档 4/8/16/32/64；batch 扫描至 256 | 已确定 |
| DiffusionGemma | B=256；Q 档 32/64/128/256/512；batch 扫描至 32 | 已确定 |
| 执行后端 | LLaDA FlashInfer FA2；Gemma sliding FlashInfer FA2、full 原生 SGLang Triton；MoE 复用 SGLang fused 路径 | 之前讨论收敛的目标配置；须实际确认开关 |
| 时间数据来源 | 独立、受控、固定输入长度的主动采样，不用原来的 180 条题作为 TimeDB 建库数据 | 已确定 |
| 时间估计 | 实测查表；优先采用 `TimeDB[n,S]`，不再以分段拟合函数作为主线 | 已确定的方向；预测有效性须验证 |
| 固定长度数值 | 主实验暂取 prompt 32、输出 cap 512，参考 Optimus；合法状态及其他长度见 §5 | 本文给出的可修改工程默认值，并非已确认的历史决定 |
| 采样密度、重复次数、插值规则 | §6–§8 给出可直接执行的最小方案 | 本文提出的工程默认值 |

**说明**：已恢复最后讨论中的主要决策和 2026-12-03 独立审查内容，但未恢复最后一条历史回答的完整原文。因此不要把本文新增的具体固定长度、采样密度、误差处理策略视为此前已批准的唯一方案。Agent 可在发现合法性问题后提出最小变更，登记原因，不可自行悄悄改变实验口径。

## 1. 我们为什么要重做时间数据库

### 1.1 BDLM 的执行预算是调度变量

对于 AR decode，一个活跃请求通常每步只提供一行有效 Q。对于 BDLM，一个请求的本轮执行行数可变：

- 小预算：仅执行当前头块里有必要计算的部分 Q；
- 原生 block 预算：执行当前头块的合法有效位置；
- 大预算：在合法状态下同时执行头块和后块，提前进行后块去噪。

低负载时，扩大 Q 可能利用未被占用的 GPU 资源，提高每次 forward 的有效解码进展；高负载时，增加 Q 可能让模型承担大量低收益计算。不同请求在同一个时刻的边际收益不相同。因此我们要支持异构预算，而不是只做 uniform-Q 调度。

研究的核心不是提高单个 kernel 的理论峰值，而是提高真实服务中的有效 token/s，在质量约束下扩大可承载负载。

### 1.2 为什么不能只用总 Q 的拟合函数

旧工作尝试用 `T=f(S)`，其中 `S` 是当前物理波的总实算 Q，拟合若干段连续折线。2026-12-03 审查给出了以下反例（完整 decoder forward 和整轮墙钟是两种不同口径）：

| 模型/受控条件 | 请求数变化 | 完整 forward | 重建回放墙钟 |
|---|---:|---:|---:|
| LLaDA FA2，S=8192，匹配可见 QK 工作量 | 256→1024 | 103.42→110.59 ms | 220.66→551.42 ms |
| Gemma FA2 sliding，S=2048，匹配可见 QK 工作量 | 8→64 | 153.33→254.50 ms | 190.72→455.65 ms |

即使总 Q 及总可见位置对数保持一致，请求数量、独立 KV 工作集、metadata、采样及状态维护仍会改变实际成本。以上部分并发超出本阶段计划上限，它们是反例，不是当前真实服务已支持的并发承诺。

旧的真实服务留出验证也没有达到此前设置的误差目标（median ≤5%、P95 ≤10%）：例如 LLaDA 64 路两个独立 90 题集合双向留出，纯 S 模型的完整 forward 中位相对误差为 22.86% / 47.56%，P95 为 83.53% / 83.42%。Gemma 24 路增加 n 后，部分整轮误差下降，但仍很大；单独增加可见 QK 对数 P 也没有稳定解决问题。

**因此本阶段不是继续寻找更复杂的拟合特征，而是重新用主动控制的样本覆盖运行空间，然后检查一个简单的实测查找表是否足够准确。**

### 1.3 为什么不用原来的 180 条题直接采样建库

此前 180 题是为 TPF/质量以及真实服务回放设计的，不是均匀的硬件 shape 样本。历史真实 HTTP 样本的 prompt 长度 P50/P95 约为 LLaDA 107/313、Gemma 95/291 token。自然形成的波会集中在部分 n、Q 和上下文长度，且把请求阶段、动态退出、后块资格、准入和 host 抖动混在一起。

如果直接用这些波建库，最需要调度的反事实动作（例如在相同状态下把某个请求从 8 增到 32）可能没有对应数据。增加题目数量也不能自动保证覆盖目标形状。

- **TPF 数据库**继续使用原有真实任务、冻结 Request 策略及状态样本。
- **TimeDB**使用新的固定形状、独立生成的输入及合法解码状态，主动规定 n 和 Q。
- **真实服务验证**继续保留原来的 180 题及独立新请求，不能让它们参与 TimeDB 校准又用于无泄漏的最终误差验证。

这三类数据有不同目的。不得混为一类数据库。

## 2. 从 Optimus 学什么，不学什么

### 2.1 论文的基本思路

Optimus: *Elastic Decoding for Efficient Diffusion LLM Serving*，arXiv:2605.24832。它把解码 chunk 大小作为控制变量，以当前活跃 batch 为输入，结合解码收益和 GPU 时间，选择能提高吞吐的 chunk 大小。论文 §5.1–5.3 将主要前向成本与 `batch_size × chunk_size` 联系起来，使用离线 profiling 构建系统时间估计，并讨论算法端 token utilization 的估计。

其论文中使用的分段时间模型只是方法之一。**我们参考其受控离线 profiling 和吞吐量目标，不复制它的函数拟合，更不假定异构预算与公共 chunk 在成本上天然等价。**

### 2.2 公开实现实际怎样建立时间估计

以下信息已根据 Optimus 公共仓库的 `scheduler/build_fwd_estimator.sh` 和 `scheduler/build_fwd_estimator.py` 核对（2026-12-03）：

| 维度 | 默认配置 |
|---|---|
| Batch | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| Chunk | 1, 4, 8, 12, 16, 24, 32 |
| 原生 block | 32 |
| 输入 | 固定 32 个 token，代码使用重复 token ID 1 |
| 生成上限 | 512 token；忽略 EOS |
| 重复 | 每个组合 2 次；每个 chunk 的 engine 先用 batch=1 预热 |
| 执行 | TP1、eager、启用 chunked decode 和 delayed cache |
| 形状数量 | 9×7=63 个默认配置，不含 warmup/repeats |
| 数据文件 | `fwd_profile_<model_key>.csv` |
| 调度工件 | `fwd_<model_key>.json` |

实现按 chunk 创建 engine，在同一个 engine 内遍历 batch。`_time_batch()` 实际测量并发 sessions 从开始到全部结束的 wall time（含初始 prefill、生成及 session 结束等路径），然后保存名义 `batch_size*chunk_size` 和总输出 token 数等信息，并交给 estimator builder。这里**不是直接测量单次模型 forward**。原代码的 `mean_tokens_per_fwd` 也是名义 workload 值，不是针对我们的实际选行、写回和后块资格统计。

本项目不能直接把整批耗时除以 512，就声称得到一次 BDLM forward 的时间：每个请求每次 forward 的生成进展并不固定为一个 token，真实物理波数也不等于 512。

### 2.3 我们的对应设计

| Optimus | 本项目 |
|---|---|
| 同批公共 chunk `c` | 每请求自己的预算 `q_i` |
| 主要 workload `n*c` | 实际总 Q `S=sum(r_i)`，保留请求数 `n` |
| 固定长度合成 I/O | 固定长度受控输入、合法 KV 状态与主动 shape sweep |
| 全批完成耗时转 estimator | 直接记录物理 forward 及整轮的真实时间 |
| 分段线性模型 | 有覆盖信息和误差统计的离线实测 TimeDB |
| 最大化预计 committed tokens/time | 基于同批异构预算的预计有效进展/time |

参考代码：

- 论文：https://arxiv.org/abs/2605.24832
- 官方仓库：https://github.com/dubcyfor3/Optimus
- profiling shell：https://github.com/dubcyfor3/Optimus/blob/main/scheduler/build_fwd_estimator.sh
- profiling Python：https://github.com/dubcyfor3/Optimus/blob/main/scheduler/build_fwd_estimator.py
- README 中的两个 estimator：https://github.com/dubcyfor3/Optimus#3-build-scheduler-estimators

## 3. Runtime 的固定执行架构

### 3.1 不再做一轮全后端搜索

| 模型/组件 | 本阶段主路径 | 说明 |
|---|---|---|
| LLaDA 2.1-mini Attention | FlashInfer FA2（现有 `flashinfer_fa2` 路由） | 复用合法 paged/ragged KV 与现有 indexed adapter |
| LLaDA MoE | 原生 SGLang FusedMoE | 保留原模型、router、权重和激活语义 |
| Gemma Sliding Attention | FlashInfer FA2 | 按实际 sliding mask 与可见 KV 执行 |
| Gemma Full Attention | SGLang 原生 Triton | 固定为可支持实际 head dim 的合法路线；不用可选 Q-tile 新改造作为主线 |
| Gemma MoE | SGLang fused experts 路径（原 router、top-8 ID/权重、tanh GELU） | 检查 `BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh` 等实际配置 |
| 两模型 Dense/投影/LM head | 复用当前 SGLang / 对应模型执行逻辑 | 不为 TimeDB 另写模型层 |
| 对手 | FA3、Optimus，其他已完成后端实验 | 作为已有或按需复现的比较，不再作为主时间库的混合来源 |

已有证据支持在许多形状下 FA2 与 FA3 的完整模型时间十分接近，且 Gemma full 实际 512 head dim 对若干其他后端存在兼容性限制。Gemma 当前为 25 个 sliding 层、5 个 full 层（以实际加载模型复核）。MoE/MLP 及 host overhead 在完整执行中不可忽略，故只测 attention kernel 不足以提供调度成本。

注意：上述是**目标冻结配置**，不是声称所有开关已无条件通过所有质量及容量验收。Gemma 原来的默认 experts 可能仍为 HF 路径，Agent 必须显式设置并验证 fused 配置；若关键配置因正确性失败不得切换后端而不重建对应数据库。

### 3.2 物理 forward 语义

定义：

- `n`：真正进入这一物理 decoder 波且至少有一行执行的请求数；服务 active 数另记为 `n_active`。
- `q_i`：调度器给请求 i 的 nominal offer/budget。
- `r_i`：由冻结 Request 规则实际选中的执行行数（含必要计算/写回）。
- `S_nom = sum(q_i)`；`S = sum(r_i)`；`S_phys` 为线性层真正处理的物理行数。
- `g`：实际 attention group 数；单个请求的头、尾块可能分成不同组。
- `K_g`：该组的真实合法可见 KV 长度/范围，不能简单等同于 prompt 长度。

```text
例：LLaDA 三个活跃请求，一轮调度

Request A: q=8   → 实际 r=8  ─┐
Request B: q=32  → 实际 r=27 ─┼─► Packed ForwardBatch [39, hidden]
Request C: q=4   → 实际 r=4  ─┘       │
                                       ├─ Dense / MoE：全 39 行共同执行
                                       ├─ Attention：按请求/块分组的 Q 与 KV
                                       └─ Logits：按 scatter map 返回 8/27/4 行

n=3, S_nom=44, S=39；无 padding 时 S_phys=39。
```

不能为了满足 q 档位而强行添加假 Q，也不能把每个请求 pad 到 batch 最大预算。不得把不同请求拆成五个独立模型 forward，再把时间相加，作为 Mixed-Q 的主执行方式。

### 3.3 数据流和 KV 约束

每轮物理执行顺序：

1. SGLang scheduler 做准入、维护请求及资源状态；已有外部预算接口提供本轮 offers。
2. 冻结 Request 逻辑产生合法 `RequestPlan`：真实 input token、绝对位置、选中行、采样位置、必要 KV 写回及后块资格。
3. Mixed-Q planner 建立一个全批执行计划，按行压紧模型输入，并产生 attention group、读槽/写槽、layer type、scatter map 等 metadata。
4. 一次物理 decoder forward：线性层、MoE 共同处理 packed rows；attention 按请求/块的合法可见域访问 resident KV；返回所需 logits。
5. 按 scatter map 恢复请求行序。执行原本的采样、T2T/M2T、验证、KV 欠账及 block/epoch 推进规则。
6. 处理结束、取消、资源回收以及下一轮 admission。下一轮重新获取合法计划。

必须保证：请求间绝不互读 KV；同一个 block 内双向、block 之间单向；头块不能读后块，后块读取合法头块 KV；Gemma 区分 sliding/full；未稳定或因采样改写而失效的 KV 不能错误晋升到 immutable prefix。q=2B 只在合法头尾块状态执行，后块暂停/恢复保留 epoch、槽位及未偿还 KV 欠账。

Gemma 的生成期 encoder/self-conditioning、block 验证或初始化等额外路径可能不等同于 decoder 的正常一轮。必须单列并正确计费，不能把它们无条件折算成某个 `r_i`。

### 3.4 复用的代码入口（以固定快照为准）

项目固定快照：`5d9838c8eb6fd34bbef6f4407265e996c6e7096e`；SGLang `v0.5.6.post2`，SHA `5c8bd8b51b53b9b39eb1edec582ee43b21002106`。这是审查文档记录的版本，不代表之后没有提交。

| 模块 | 主要查验入口 |
|---|---|
| Request | `bdlm_serving/methods/t2t/fixed_request_v1.py` |
| LLaDA Scheduler / budget | `bdlm_serving/runtime/mixedq_scheduler.py`、`mixedq_budget_input.py` |
| Mixed-Q plan / SGLang | `bdlm_serving/runtime/mixedq_plan.py`、`mixedq_srt.py` |
| Backend | `bdlm_serving/runtime/mixedq_backends.py` |
| Gemma | `integrations/sglang/gemma_scheduler.py`、`gemma_runner.py`、`gemma_expert_groups.py`；`bdlm_serving/runtime/mixedq_gemma_packed.py`、`mixedq_gemma_dynamic.py` |
| 现有回放及时间诊断 | `tools/mixedq_live_workload.py`、`tools/mixedq_cost_fit.py`、`tools/mixedq_frozen_eval.py` |

先检查当前分支和实际存在的代码入口，复用已有计划、回放、测量、质量验收能力。本文后面提出的新文件名是目标接口，不是已经实现的事实。

## 4. 我们究竟要测量什么

### 4.1 四个时间口径不能混用

| 指标 | 定义 | 用途 |
|---|---|---|
| `T_attn` | attention kernel GPU 时间 | 诊断 |
| `T_path` | 完整 attention 路径，包括必要 metadata、indexed KV write、reorder 等 | 诊断 |
| `T_fwd` | 一次 packed decoder 模型调用，从模型输入进入到完整所需 logits；同流 CUDA events 计时 | TimeDB 主 GPU 成本列 |
| `T_iter` | 一轮真实运行的 wall time，从本轮计划/选行开始到状态更新完成；包含 CPU、launch、采样、写回结算，按实际发生路径计入额外 encoder 等 | Serving 真实成本列 |

另存 `T_plan`、`T_sample/update`、`T_encoder`、初始 prefill、admission 和排队时间（具备可信边界时），但不要把这些时段不加区分地相加：异步执行时可能重叠。`T_fwd` 不等同于 GPU kernel 活动时间之和，CUDA event 跨越 GPU idle/提交空档时也可能体现 launch gap。

**主数据库的单元必须同时保存 `T_fwd` 和无新准入的常规 `T_iter`。** Scheduler 目标是有效 tokens/实际时间，最终优先用通过验证的 `T_iter`；如果只有 `T_fwd` 可靠，则先做 GPU-only 预算估计和 shadow 验证，不得把它包装成已经验证的真实 Serving 成本。

### 4.2 为什么采用 `TimeDB[n,S]`

最简可检验的假设：在指定模型、后端、设备、执行模式和标准上下文/阶段下，常规 decoder 波的时间主要由 `n` 与 `S` 决定。同 n、S 的不同合法 Q 分布，应当具有足够接近的成本，至少不至于改变预算选择。

初版：

```text
TimeDB[model/config][n][S] = {
    T_fwd:  {p50_ms, p95_ms, count, ...},
    T_iter: {p50_ms, p95_ms, count, ...},
    coverage, support, composition_dispersion, ...
}
```

这里不声明总 Q 等价已经成立。`n,S` 是主索引；K、phase、g、Q 分布、KV 页数等完整保存在 raw 数据里，作为失配诊断和未来最小分层的依据。

`T_iter` 的常规波和 admission/prefill/encoder 等不同类型必须区分。除非验证证明可以合并，否则它们不进入同一个时间单元。GPU 前向与整轮墙钟分开查表，绝不能互换。

## 5. 固定长度 profiling 数据集

### 5.1 数据集构建原则

采用 Optimus 的思想：**输入长度固定是受控变量，不再从 180 条真实题中随机抽样。** 这里固定的是 tokenized length（包括必要的模型特殊 token），不是字符串字符数。每个 shape 的所有请求使用相同规定长度，且独立分配 KV，避免 prefix cache sharing 把 `n` 个请求变成一个共享 KV 工作集。

用户此前提出希望长度采样均匀，随后强调学习 Optimus 的固定长度设计。两点并不冲突：主 profiling 固定一个长度；若需要校验上下文敏感性，在独立的固定长度档上重复同一实验，档与档均衡覆盖，而不是从自然任务长度分布无控制地采样。

### 5.2 主输入及生成 cap（工程默认值）

初版先直接对齐 Optimus，便于复现与解释：

| 参数 | LLaDA | Gemma |
|---|---:|---:|
| 固定 prompt 长度 `L_in` | 32 | 32 |
| 固定最大生成长度 `L_out` | 512 | 512 |
| EOS | 性能专用运行忽略 EOS，或用等效受控快照 | 同左；保留模型合法状态 |
| 运行模式 | 固定模型与 sampling 设置、eager、TP1 | 同左 |

以上 32/512 是本规范建议的首轮值，不是已经从最后一次聊天确认的唯一自有实验长度。**不要把 `L_in=32` 当作每轮 `K=32`。** 生成期间 prefix 逐渐增长；后块、驻留 KV、Gemma sliding/full 的合法可见长度也会不同。必须在主实验中登记具体 generation stage 和可见 KV。

若 Gemma 的 512-token cap 使部分 2B/后块状态无法合法构造，只对该类状态另开固定 1024 cap 的 shape cohort，记录配置差异，不得混入主样本冒充同一条件。若 32-token prompt 不符合模型实际最小合法输入，选最短合法固定长度并记录真实长度；同模型所有该组样本使用相同值。

### 5.3 内容的选择：固定长度、独立内容、可复现

Optimus 的 `[1]*L_in` 可以做一个小的兼容性 smoke，对我们来说不宜作为唯一数据：两模型有 MoE，重复相同 token/相同请求可能使专家路由分布异常集中。

主 profile 使用独立、可复现的 token 序列，推荐从非评测的自然文本 token 流中按固定长度切片，并用对应模型的 tokenizer/特殊 token 规则整理到准确的长度；或者从合法 token 集按固定种子生成。若使用随机 token，避免 MASK/EOS/PAD/保留 token 等非法初态，并对专家负载做 sanity check。两种内容不必同时全量扫，优先选择一种可信、可复现的数据源；重复 token 只是对齐参考的小规模消融。

为 LLaDA 生成至少 256 个独立 request identities，为 Gemma 至少 32 个，建议额外准备独立内容集合用于留出；不能只是复制一个 KV 缓冲的引用。每个输入记录 `prompt_id`、token IDs/哈希、seed、实际 token length、生成 cap。不要为了绕开 prefix cache 而改变实际注意力语义；关闭共享复用或保证独立驻留，并验证实际独立页数。

### 5.4 从固定输入得到可复用的合法状态

不能随机填充 Q/K/V 张量就声称完整 runtime profiling 完成。需由真实模型、真实 Request 状态机构建合法 KV。优先沿用现有同状态回放或冻结快照能力：

1. 为每个独立请求运行合法 prefill，初始化 canvas 和 KV。
2. 使用冻结 Request 的 reference 策略推进到预登记的可执行状态；保存 token、绝对位置、真实 KV、状态机、采样器/RNG、epoch、dirty rows 等。
3. 生成两个小型基础 state cohorts：常规单块/头块；以及合法双块/后块可执行。主采样中明确标记。不要把缺乏后块资格的 request 用假行凑到 2B。
4. 每次计时前恢复同一合法初态。restore 发生在被测 iteration 之外；本来运行时就需要的 planning、KV write、sampling 等开销仍然留在被测边界内。
5. 同一个 state 可以提出多个合法 action，以捕获调度器要选择的反事实 Q，而不是被动等待真实服务碰巧产生某种 shape。

固定输入长度并不意味着永远只用第一步 decode。主 profile 选可复现的标准阶段（建议先选择稳定的 head-active 状态；涉及 2B 时另建合法 head+tail 状态）；记录具体 prefix/阶段，不允许默默混合明显不同的 encoder/验证路径。另用早、中、晚阶段的 holdout 检查时间能否迁移。

### 5.5 上下文长度覆盖的最小补充实验

首轮不创建完整 `n×S×K×phase×...` 高维表。先完成固定 32-token prompt 的主 sweep。随后用受控固定 prompt/prefix 的短、中、长档（工程建议 `512, 2048, 8192` tokens，参考已有计划），每档采用同一套代表 shape，观察真实可见 KV、full/sliding 的差异。若超过模型/资源限制，标注并用实际可行边界；必要时用合法生成状态构造指定 resident prefix，而不是直接等同于 prompt。

补充实验选择低、中、高并发与小、中、大总 Q，优先覆盖真实 holdout 中发生较大误差的点。只有当某个上下文档有稳定且影响决策的误差，才将最小 context tier 维度加入 TimeDB；详见 §8.4。

## 6. 离线主动 Shape Sweep 设计

### 6.1 Stage A：Uniform-Q，覆盖全部预算档和目标 batch 上限

| 模型 | `n` 主网格 | 每请求 `q` | 目标组合数 |
|---|---|---|---:|
| LLaDA | 1,2,4,8,16,32,64,128,256 | 4,8,16,32,64 | 45 |
| Gemma | 1,2,4,8,16,24,32 | 32,64,128,256,512 | 35 |

Gemma 的 n=24 是根据已有真实 24 路执行记录增加的锚点，其余为 Optimus 风格的倍增网格。LLaDA 最高 256、Gemma 最高 32 是本阶段目标，不是承诺每个长度/预算点均可运行。

对于 uniform 满档样本，要求每个 `r_i=q_i`，故 `S=n*q`。若冻结策略只允许更少的实算行，应记录为裁剪/真实状态样本，不能算作该满档校准点。不可为凑满档改变模型语义。

```text
例：LLaDA n=64 的 uniform 锚点
q=4   -> S=256
q=8   -> S=512
q=16  -> S=1024
q=32  -> S=2048
q=64  -> S=4096（需要 64 个合法 2B request plans）
```

最大名义 S：LLaDA 256×64=16384；Gemma 32×512=16384。真实合法显存、logits、encoder、自条件化和行数准入约束可能限制可执行范围。**不得用仅 attention microbench 能跑的 shape 替代完整 decoder/serving 的容量证明。**

### 6.2 Stage B：Mixed-Q 填充 `n,S` 的中间区域

如果只使用 uniform grid，会在同一个 n 下产生 5 个 S 锚点，而真实异构预算可落在锚点之间。需要直接测量 mixed shapes，不能默认仅插值就准确。

对于每个 n≥2，令相邻预算档 `a,b`。先通过 k 个请求取 b、n-k 个请求取 a，构造：

`S = n*a + k*(b-a)`，`k` 优先取最接近 n/4、n/2、3n/4 的合法整数，去重且跳过两端。

示例：LLaDA n=16，q=8/16：

| `k`（q=16 请求数） | q=8 请求数 | S |
|---:|---:|---:|
| 4 | 12 | 160 |
| 8 | 8 | 192 |
| 12 | 4 | 224 |

由此每个 n 上每个相邻档区间最多增加 3 个 S 点，且不会指数枚举所有预算向量。n=1 不做 mixed；n=2 等小 n 的合法点自然较少。

实现可先运行每区间的中点，若覆盖/误差不足再补 1/4、3/4 点。本文不要求第一天遍历所有排列组合。

### 6.3 Stage C：同 n、S 的不同组成，检验查表是否成立

固定 `n,S`，构造至少两种不同的合法 Q 直方图，覆盖代表性的低、中、高负载。例：LLaDA `n=16,S=256`：

```text
Uniform: 16 × 16
Mixed A: 8 × 8  + 4 × 16 + 4 × 32 = 256
Mixed B: 8 × 4  + 2 × 16 + 6 × 32 = 256
```

以上三种都不涉及 2B，因此更适合严格比较。注意控制可见 KV、当前阶段、独立驻留布局及内容集合；同一批的 Q 排列可以打散，但不能用新排列替代独立的 composition。对于包含 2B 的样本，head/tail 的可见工作不同，不能因 S 一样就标为严格等价，需另外记录 P、group 与阶段。

推荐用很小的整数 DP 或枚举 `hist[q]` 来寻找同 n、S 的替代组成：约束 `sum(hist)=n`、`sum(q*hist[q])=S`，先最小化/最大化分布宽度，再从已有真实状态筛掉不合法组成。若不存在第二个合法组成，记录，不造假。

目标是检验 Mixed-Q 的额外执行开销和同键时间分散度，不是研究新的组合优化算法。

### 6.4 Stage D：填补真实调度所需的不规则 n / 实算 Q

Uniform/满档 mixed 点只提供一套基础网格，真实状态存在裁剪、写回及不在五档的 `r_i`。使用新固定输入状态回放生成部分不规则 `n`（如 LLaDA 12/24/48/96/192、Gemma 3/6/12/20/28，按缺口优先），以及实际裁剪产生的 S。第一轮只在插值失败、高负载拐点、明显 tile 台阶或高频真实形状附近补点。

**先粗后细，按误差补洞，不做全维穷举。** 最终登记覆盖图：成功、合法但未测、不可行/OOM、状态不合法、测量失败各自不同。

## 7. Profiling 执行协议

### 7.1 冻结配置与测量条件

- 固定模型权重 revision、GPU UUID/型号、SGLang/项目 SHA、所有补丁、CUDA/PyTorch/FlashInfer 版本、dtype、TP、eager、后端及资源配置。
- GPU 独占按现有实验守护规则操作；审查时实验仍处于暂停状态。Agent 先进行只读检查和 CPU 测试；GPU 实验须获得原有暂停解除和资源授权，不自动开启新任务或触发失败重试。
- 禁止在不同 GPU/不同配置之间直接合并绝对时间。即使都是 H800，确认频率、负载、版本和统计口径后才能判断是否共享 DB。初版每模型/每配置独立校准。
- 模型权重、预分配 KV 池等初始化不进入单波时间；实际运行时必需的每轮 metadata/plan、写回、采样等不能删掉。
- 前向必须确实消费 `ForwardBatch`，完整路径包括模型各层及必要的 logits 计算；不要以纯 attention 或单个 dense GEMM 时间替代。

### 7.2 每个 case 的标准流程

```python
# 示意接口；按现有真实代码实现，不是现存可运行函数。
for case in shuffled_shape_manifest:
    if not capacity_guard(case):
        record_failure(case, reason="precheck_capacity")
        continue
    state = build_or_load_legal_snapshot(case)
    # 对同一个 case 的 warmup 和计时，都恢复等价初态。
    for rep in range(warmup_repeats + measure_repeats):
        restore(state)                 # 不计入本轮，等待 restore 完成
        synchronize_for_offline_measurement()
        t0 = monotonic_clock()
        plan = build_legal_mixedq_plan(state, case.offers)
        start.record(model_stream)
        logits = run_packed_decoder(plan)
        end.record(model_stream)
        # 依赖 GPU 结果的采样按真实路径执行；不改变原模型语义。
        apply_original_sampling_and_state_update(state, logits)
        wait_until_this_iteration_really_finishes()
        t1 = monotonic_clock()
        assert plan_and_kv_semantics_ok(plan)
        record(case, actual_plan=plan, fwd_ms=event_elapsed(start, end),
               iter_ms=(t1-t0)*1000, warmup=(rep < warmup_repeats))
```

这是受控单波计时；offline 的同步边界用于准确获得完成时间，线上不能每轮为了测量额外全局同步。真实服务通过低扰动 instrumentation 记录同样的逻辑边界，CUDA event 异步回收，并做 instrumentation on/off 检查。离线和在线的 `T_iter` 口径有差异时必须先验证可迁移性。

建议首轮每 shape 3 次以上 warmup、10 次有效 repeat；实际统计不足或尾部不稳定，补至 30 次以上。Optimus 默认仅 2 次 repeat，但本项目已观察到 Gemma host 长尾，因此不把两次均值当可靠的 P95。10 次重复的 P95 仅作初筛，不能当稳定尾部统计；P95 验收应使用充足的独立测试波和可靠的统计量。预热次数/重复次数为可调工程参数，写入 manifest。

计时顺序随机化/交错，避免大批永远在设备更热的时刻运行。同一个 state/shape 的重复不跨训练与验证集合；内容差异、KV 分布差异和重复测量抖动需要分别汇报。不得无依据删掉慢样本，若确认为环境干扰则留存原始记录和排除依据。

### 7.3 处理容量失败与 Gemma 特殊阶段

已有审查中 Gemma 的实际服务验证达到 24 路，部分旧配置 16 路后因 logits/self-conditioning/encoder OOM 失败；快路径的行数准入曾约束 `sum(actual_q) ≤ sum(offer) ≤ sum(active_cap) ≤ 8192`。目标 n=32 与 q=512 同时使用时 nominal S=16384，可能超过当前服务行上限。

需要区分三种边界：

1. 单算子能够运行；
2. 完整 decoder 在离线合法 resident KV 下能够运行；
3. 当前服务配置（包含真实 encoder、logits、KV lease、活跃/预留上限等）可以安全运行。

TimeDB 的在线可用范围是第 3 种。可保留第 2 种作为未来扩容参考，但不能用于在线预算分配。若需要提升服务上限，应单独进行显存与完整服务验证，不得静默提高 cap。LLaDA 目标 256 在长上下文也可能受 KV 容量限制，失败同样是有效边界记录。

Gemma 常规 decoder、带生成期 encoder 的波、验证/初始化波分开记录。首轮先完成常规 decoder 的 2D 表；若额外路径是必然发生且可在 action planner 中明确知道，必须计入该 action 成本，不能用普通 decoder 时间替代。先以同配置实测单列/独立 phase 表；额外路径与其他阶段若可能重叠，以实际联合波测量或保守 fallback 处理，不假定时间简单相加。

## 8. TimeDB 的生成、格式与查询

### 8.1 数据分层

```text
results/timedb/<run_id>/
    environment.json         # 版本/模型/后端/设备/配置及哈希
    input_manifest.jsonl     # 独立输入、固定长度、seed、state IDs
    shape_manifest.jsonl     # n、目标 S、offers、composition、phase
    raw_iterations.jsonl     # 每次物理波原始计时和实际状态统计
    capacity.csv             # 已成功点/失败点/服务准入约束
    timedb.json              # 按 n,S 聚合的运行时查找工件
    coverage.csv             # 主网格覆盖与插值支持
    heldout_predictions.csv  # 逐波真实时间、估计、误差、fallback
    validation_report.md     # 预测误差、同键分布、决策后悔度、限制
```

不要把图片或一个拟合参数文件当数据库。调度工件必须可以直接从原始测量重新生成；原始失败、repeat 与配置均可审计。可以使用现有 JSONL/CSV 规范，不引入 DBMS。线上使用内存中的稀疏表/数组，无磁盘访问、网络调用或 GPU profiler。

### 8.2 原始记录与聚合项

每条 raw 至少包含：

```text
run_id, config_hash, model_id, state_ids, seed, case_id, repeat_id
n_active, n_executed, q_offers[], actual_q[], S_nom, S, S_phys
q_histogram, g, layer_type, prompt_len[], prefix_len[]
visible_k / visible_QK_pairs, resident_pages / logical_KV_bytes (if available)
phase_flags, encoder_calls, init_or_verify_calls, admission_count
T_fwd_ms, T_iter_ms, T_plan_ms, ... (only measured values)
quality/semantic_check, warmup, status, failure_reason
```

必须保留真实行数和真实 n，禁止把名义 offer 当成执行量。`visible_QK_pairs` 是可见位置对数，不等于 HBM 流量；没有硬件计数就不要伪造实际带宽。本阶段不依赖 NCU 权限，GPU 计数器是可选诊断。

查表工件示意（数值不在此虚构）：

```json
{
  "schema_version": 1,
  "config_hash": "<immutable hash>",
  "model": "<exact model revision>",
  "scope": "steady_decode_primary_fixed_input",
  "cells": [
    {
      "n": 16, "S": 256, "status": "valid",
      "fwd": {"p50_ms": null, "p95_ms": null, "count": 0},
      "iter": {"p50_ms": null, "p95_ms": null, "count": 0},
      "composition_count": 0, "between_composition_spread": null,
      "service_eligible": false, "case_ids": []
    }
  ]
}
```

示意中的 null/false 不代表实测值。只有成功且满足配置、语义、计时和服务容量检查的真实采样才能进入 valid online cells。建议先分别按 case 聚合重复测量，再在同键按独立 composition/state 公平聚合（不让重复次数最多的 case 获得不合理权重）。保存 P50、P95、样本数、跨 composition 中位数范围和原始样本引用。保留时间抖动与 composition 失配两个不同来源。

### 8.3 Runtime 查表规则

采用尽量简单而明确的规则：

1. **精确命中** `(n,S)`，且 profile 配置、阶段、容量均匹配：返回实测 P50 及覆盖/误差信息。
2. 同 n 下缺失 S：若有相邻合法 S 点包住目标且区间内未跨明确失败/明显不连续区，使用局部线性插值。
3. n 不在采样网格：对相邻 n 行分别查询相同 S（各自都需合法包络），再对 n 做局部插值。不要跨越 `S_min(n),S_max(n)`、服务容量或未验证的 phase。
4. 缺失关键锚点、未覆盖长度/阶段、配置不匹配、超出范围：返回 `unsupported`，使用安全可行的默认策略或已覆盖基线。不允许把最远点无限外推，也不将 OOM 点当作无限时延混入数值插值。
5. 在真实在线日志中记录精确命中/插值/fallback 比例和相邻锚点。高频 miss 或大误差位置进入下一次离线补测清单，而不是在线即时拟合一个新函数。

离散 tile/launch 跳变处，局部线性也可能不准，因此 interpolation 必须有独立 holdout 证明。建议最初只允许最近相邻实测点的区间，不越过有实测反例的边界；失配就补点。**局部查表插值不是全局拟合模型。**

### 8.4 何时允许增加一个维度

`TimeDB[n,S]` 是第一假设，不是不可更改的教条。只有以下实验证据才触发最小扩展：

- 固定 n,S，在不同 context tier 的实测时间出现稳定、显著的偏差，且能导致错误的预算选择：增加少量 `K_tier`，按实际可见 KV 统计选择，而非简单 prompt length。
- 常规 decoder 与可预测的特殊 phase 时间不同：按 phase 分开，或为特殊路径建立独立实测代价（以真实组合计时验证）。
- 同 n,S,phase,K 时不同 Q 组成仍有大差异：先检查 packing、KV 布局和测量问题；必要时选一个可在线廉价取得的分布特征，如 2B group 比例，并用独立留出证明。不要立即引入全部 q histogram 维度。

对候选扩展，一次只增加一个因素，与纯 2D 表做同一 holdout 对照；只有真实误差和决策后悔度均改善才保留。若仍不够准确，就报告目前模型边界并限制适用范围，不掩盖失败。

## 9. 与现有 TPF 曲线的接入

### 9.1 统一收益和成本的语义

已有 TPF 工作在不同 Request 状态下比较五个 Q 档位。审查记录指出，较新的图册纵轴是一次外部决策的实际 M2T 总量，允许两个块的 M2T 相加；较早的 `dN/F` 指不可撤回交付的有效 token/forward。两者不是同一个指标。

设 `x_i` 为 request 当前可观测状态，`a_i(q)` 为冻结 Request 在 offer q 下形成的合法 action，`r_i(a_i)` 为实际执行行数预测/精确值。由已有 TPF 数据估计收益：

`G_i(x_i,q) = E[本轮可比较的有效解码进展 | x_i,q]`。

应沿用现有 TPF 采样纵轴、状态定义和质量门槛，先核实其统计口径。如果 TPF 只预测 M2T，则调度器的第一版目标是预计 M2T/s，是代理指标，不等同最终交付 token/s：后块提前生成可能被撤回，T2T/验证/写回可能产生零 M2T。必须用最终 committed/delivered token/s 和质量重新验收。

若一轮外部决策包含多个物理 forward，不能用单个物理波时间除以整个外部动作的 M2T；要么使 action 预测/执行口径统一为一个物理波，要么把必要的后续模型调用、encoder、写回等正确计入。禁止重复计数一次物理批时间。

### 9.2 优化目标

对给定 active batch，定义：

```text
q_i ∈ Q_model ∩ LegalOffers(x_i)
r_i = planned_actual_rows(x_i, q_i)
S   = sum(r_i)
n   = count(r_i > 0)
```

常规 decode 波的目标可写为：

`maximize  [sum_i G_i(x_i,q_i)] / T_hat(n,S)`

其中 `T_hat` 首选通过验证的 `TimeDB.iter`；受控 GPU-only 实验可用 `TimeDB.fwd`，但明确标注。约束包括每请求合法状态和 quality guard、当前实际可用的 KV/行数/显存、不可省略的初始化/写回/验证，以及已验证的 DB 支持范围。首版所有 active request 均执行合法正预算，除非原状态机确有等待/特殊阶段；不要混入新的请求饥饿或 admission 策略。

低负载可以给边际收益高的请求更多 Q；高负载 GPU 已接近有效吞吐平台时，应更重视单位额外 Q 带来的进展。但不应该硬编码“必须进入 compute-bound”或直接用理论 roofline 决定 Q；实测时间才是成本。

### 9.3 一个便于实现和验证的初版调度接口

在 Runtime 增加廉价、无副作用的 plan preview，得到每个可选 action 的实际行数/必要阶段。不要为每个候选向量构造完整 GPU attention metadata 或执行模型；最终选定向量后才 build packed plan。

```python
# 设计接口（示意），TPF 曲线和 runtime 来自已有实现。
options_i = []
for q in model_q_buckets:
    if request.is_legal_offer(q):
        p = request.preview(q)            # 无状态修改、无 GPU forward
        gain = tpf_db.estimate(request.observable_state, q)
        options_i.append((q, p.actual_rows, gain, p.phase, p.resource_need))

# 选中向量之后：
# scheduler -> legal Request plans -> one packed decoder wave
#           -> sampling/KV update -> log actual S/gain/time
```

若当前 Request 的实际行数必须在模型执行后才能确定，则 preview 使用执行前可知的实选行或保守上界，记录预计/实际差；不能使用本轮尚未知的未来 logits/结果进行调度预测。

先建立两个简单基线：

- **Uniform**：对合法公共 Q 档枚举，使用同一套收益估计和 TimeDB，选择预测比值最大的档位。它是我们自己的公平同 runtime 对照，不等同原版 Optimus。
- **Mixed greedy**：从每个请求最小合法 action 开始；计算相邻档升级所增加的 `Δgain`、`Δactual_Q`；按 `Δgain/Δactual_Q` 形成候选升级顺序并逐步构造向量。每次升级检查整批 TimeDB 和容量约束，在所有已探索候选中保留吞吐目标最大的合法向量（而不是一遇到局部下降就一定停止）。对于 0 行数增量、阶段变化等单独处理；跳过非正收益升级除非为合法性所必需。

这个 greedy 只是便于接通接口的初版，不宣称全局最优。离线小 batch 可枚举所有合法 action，或在固定 n 和同质 phase 下用 multiple-choice knapsack / DP 按总 S 求最大收益，然后枚举 `G_best[S]/T_hat(n,S)`，作为 oracle 对照。若 `r_i`、收益或资源状态依赖其他请求，不可直接套用独立可加 DP 假设。

不要在 TimeDB 未通过独立验证前引入复杂的 scheduler。先让相同 state 下的预测时间与真实时间对齐，再讨论进一步预算算法。

## 10. 如何证明 TimeDB 在真实运行中有参考价值

### 10.1 验证必须分三层

| 验证 | 数据来源 | 核心问题 |
|---|---|---|
| V1：受控 shape holdout | 独立固定长度输入、不规则 n/S、同键不同 composition | 查表/插值是否准确？同 n,S 是否可共享成本？ |
| V2：真实服务 holdout | 完整 HTTP、独立请求集合；原 180 题可用于回归，另准备新 workload | 真实波的 n,S、phase、context 是否覆盖？预测是否迁移？ |
| V3：反事实 action 验证 | 同一合法状态的多个预算向量，配对重放真实 runtime | 查表是否能正确决定哪一个 action 更快/吞吐更好？ |

V1 不能以同一 shape 的重复测量拆训练测试。V2 不用测试集反复调参后再报告为最终 holdout：从真实轨迹发现问题可用于指导新的受控补测，但最终用独立第三批真实请求重新验收。V3 同初态下比较，使用相同的 gain 估计时先检验纯时间模型造成的选择偏差，再与实际收益联合验证。

真实 HTTP 流量保持 quiet、steady、burst、skew 等已有场景，包含低压、接近饱和和高负载。必须报告真正观测到的 active n、实际 `S`、排队和到达，而不是把逻辑 tick 当作真实请求每秒。真实服务允许 prompt 长度变化、EOS、不同请求阶段、prefill/admission 和队列变化；这些不应用来污染主建库数据。

### 10.2 逐波日志与误差指标

每轮记录：

```text
pred_n, pred_S, actual_n, actual_S, actual_context, actual_phase
lookup_status, matched_cells, predicted_fwd_ms, predicted_iter_ms
actual_fwd_ms, actual_iter_ms, estimated_gain, actual_M2T, delivered_tokens
admissions, encoder_calls, queue_depth, config_hash, fallback_reason
```

将执行前 `(pred_n,pred_S)` 的真实在线估计，与执行后使用 `(actual_n,actual_S)` 的 oracle-shape 查表分开：前者包含 action/row-count 预测误差，后者用于定位 TimeDB 自身误差。

沿用已有误差验收目标：

- 相对误差 `abs(T_hat-T_real)/T_real` 的 median ≤5%、P95 ≤10%（对 `T_fwd` 与 `T_iter` 分别报告）；同时报告有符号误差/偏差、绝对 ms、n/S/phase 分层。
- 覆盖率单独统计。未支持、OOM、fallback、含特殊阶段的样本不得悄悄删掉；明确报告全轨迹中多少波进入稳态表、多少波只能 fallback。
- 在相同数据划分上与旧 `T=f(S)`、可获得的 `T=f(S,n)` 旧模型进行比较。不能只展示训练集拟合效果。
- 同 n,S 不同组成的实际中位时间范围和对应的可达到最小误差界（如需要）。若时间表的单键表示存在固有冲突，则必须最小分层或限制适用范围。

### 10.3 直接检验对调度选择的价值

时间预测即使误差不大，也可能在候选 action 很接近时改变决策；反过来少量时间误差不一定影响吞吐选择。V3 对每个独立状态测少量候选向量（uniform、mixed greedy、同 S 不同组成、不同 S），计算：

- 使用同一个 `G_hat` 和 TimeDB 选出的动作 `a_db`；
- 使用同一个 `G_hat` 和逐动作实测时间选出的 `a_time_oracle`；
- 对应 `G_hat/T_real` 的排名、选择一致率及相对 regret；
- 进一步用各动作真实推进量 `G_real` 和实测时间做收益与成本联合 oracle 比较。

例如以 `R(a)=G_hat(a)/T_real(a)` 定义时间估计相关 regret：`[R(a_time_oracle)-R(a_db)]/R(a_time_oracle)`（oracle 分母大于零）。阈值应在实验前登记，不为当前数据事后修改。工程建议首轮要求 median regret ≤2%、P95 ≤5%，并报告尾部 failure；这是新增建议，不是历史已经通过的标准。

随后做 shadow scheduler：实时生成建议 Q 向量并记录，不改变当前 Serving 执行。验证候选可行性和开销后才实际启用 mixed 调度。端到端与固定档位、最佳合法 uniform 策略、可对齐 FlowBlock/Optimus 基线比较，报告有效输出 tok/s、请求延迟、p95/p99、质量与资源使用。不能只报告 M2T/s 或总 Q/s。

## 11. Agent 实施顺序与停止条件

以下是按奥卡姆剃刀原则收敛的实施路线。每一项先完成必要条件，再做下一项；不要同时打开所有探索分支。

### P0：冻结 Runtime 并验证合法路径

- [ ] 查验现有 SHA、SGLang 补丁、模型、设备和配置；后端按 §3 固定。
- [ ] 确认真实 Mixed-Q single packed forward，而不是分桶多个模型 forward；对齐 `S/S_phys`。
- [ ] 复用现有单请求/混合批/KV/2B 暂停恢复的 correctness tests。
- [ ] 记录 Gemma 的实际 fused MoE、full Triton、容量及 encoder 路径配置。
- [ ] 不自行解除原有 GPU 实验暂停。

### P1：实现固定输入和计时 harness

- [ ] 新建独立固定长度输入 manifest，验证每个 token length、独立 request/KV。
- [ ] 合法状态生成、snapshot/restore、plan preview 及计时边界。
- [ ] 每模型 1～2 个 uniform 和 mixed smoke，核对实际形状和结果。
- [ ] 校验 warmup、失败记录、同步边界、同状态重复的时间/语义稳定性。

### P2：建立主 TimeDB

- [ ] Stage A 主 uniform 网格：LLaDA 到 n=256、Gemma 到 n=32；记录合法失败边界。
- [ ] Stage B 加最少 mixed 中间点，再按需要细化。
- [ ] Stage C 检验同 n,S 不同组成；不以不匹配的 2B 工作冒充严格比较。
- [ ] 实测表生成、版本校验、精确/插值/fallback 测试和覆盖图。

### P3：真实运行验证

- [ ] V1/V2/V3 分开完成，报告 median/P95、coverage、误差来源、时间口径。
- [ ] 对受控长上下文、特殊 phase 和实际裁剪做最少补测。
- [ ] 未通过则先补点、最小分层或缩小支持范围；不继续升级拟合复杂度。
- [ ] 对 Gemma host 长尾与 encoder 成本单列；必要时修 runtime，而不是让数据库吸收不可预测抖动。

### P4：接入已有 TPF 与初版 Scheduler

- [ ] 核对 TPF 数据的 M2T/committed token、逻辑决策/物理 forward 口径，沿用质量约束。
- [ ] 实现 cheap preview、TimeDB lookup 及合法 budget action。
- [ ] 先 uniform / mixed greedy shadow，再同 state 反事实验证，最后真实在线 A/B。
- [ ] 比较 end-to-end 有效吞吐、延迟、质量和调度额外开销，明确能加速的负载区间。

### Go / No-Go

- 若 TimeDB 在独立真实服务波上无法达到可靠误差/决策指标，不能把它作为正式全局调度成本。先诊断主因；如果成本本身因非受控 host 阶段不稳定，优先修复执行路径或保守 fallback。
- 若不同 Q 组成导致极大成本差异，说明现有混合执行的简单 `n,S` 抽象不成立。需要证明最小扩展有效或限制适用范围，不能用平均值隐藏差异。
- 若完整服务不能达到目标 n，则保留失败原因和已验证边界；容量优化单独立项，不用非法形状掩盖。
- 若 Mixed-Q 的收益不足以抵过其 planning/采样/执行开销，或者质量超出既定阈值，则报告负结果。GPU kernel 利用率提高不等于 Serving 论文贡献成立。

## 12. 最终交付物和禁止事项

Agent 最终应提交：

1. 固定配置及版本 manifest，合法 Mixed-Q 的 correctness 回执。
2. 可独立复跑的固定长度输入与 shape 生成器、profiling harness（提供真实 CLI 和 README）。
3. 原始计时、失败回执、覆盖图、每模型独立的 `timedb.json`，以及可复算的聚合脚本。
4. `TimeDB.lookup(n,S,...)` 的最小线上接口、配置校验、插值/unsupported 测试。
5. V1/V2/V3 验证报告，含旧模型对照、预测误差、同键失配、真实请求覆盖、决策 regret。
6. 与现有 TPF 的对接说明及最简单的 shadow 调度器；只有 P3 通过后才启用正式调度实验。

禁止：

- 把原 180 条任务作为唯一 TimeDB 建库数据。
- 再从头搜索全部 kernel 或设计新的稀疏 attention 算法。
- 混用 FA2、FA3、Optimus、HF experts 与 fused experts 的时间记录建立同一张表。
- 将 nominal `q`、实际 `r`、物理 `S_phys` 混用；将全请求完成时间除以生成长度充当 BDLM forward time。
- 用 padding、无效 Q、越界 KV 或无资格的后块凑出形状；将 OOM 记录伪装为成功。
- 以 GPU-only timing 冒充服务墙钟；把 encoder、验证、KV 欠账等必要路径漏掉。
- 用多变量黑盒回归或在线学习代替尚未完成的主动 shape sweep；把 compute-bound 当作必须达到的前提。
- 把预测值当实测结果，把实现计划当已存在的代码，把较好受控误差当真实 serving 已通过。

## 13. 资料与当前证据边界

本规范根据“BDLM滑动窗口论文”最后阶段讨论、已有项目交接文档以及 Optimus 公开代码整理。

- 项目快照：https://github.com/BaideBear/BDLM_Serving/tree/5d9838c8eb6fd34bbef6f4407265e996c6e7096e
- 原 Runtime 计划：https://github.com/BaideBear/BDLM_Serving/blob/5d9838c8eb6fd34bbef6f4407265e996c6e7096e/docs/mixedq/plan-2026-12-01.md
- 验收状态：https://github.com/BaideBear/BDLM_Serving/blob/5d9838c8eb6fd34bbef6f4407265e996c6e7096e/docs/mixedq/validation-status.md
- 旧时间模型报告：https://github.com/BaideBear/BDLM_Serving/blob/5d9838c8eb6fd34bbef6f4407265e996c6e7096e/docs/mixedq/total-q-cost.md
- LLaDA 跨 n 反例：https://github.com/BaideBear/BDLM_Serving/blob/5d9838c8eb6fd34bbef6f4407265e996c6e7096e/docs/mixedq/workload/llada-cross-n.json
- Gemma 跨 n 反例：https://github.com/BaideBear/BDLM_Serving/blob/5d9838c8eb6fd34bbef6f4407265e996c6e7096e/docs/mixedq/workload/gemma-cross-n.json
- 本地交接文件：`SGLang_MixedQ_运行时工作_独立审查.md`（2026-12-03）、`BDLM_SGLang_MixedQ_Runtime_H800_Agent_Unified.md`（2026-12-01）。上面的项目现状、时间反例、容量及代码入口来自这些已归档审查材料，并未在本次重新执行 GPU 实验或重新验证当前仓库分支。
- Optimus 公开脚本及论文见 §2.3。

---

**一句话执行指令：保留现有冻结 Request 与 SGLang Mixed-Q 执行路径，使用固定长度、独立且合法的合成请求状态，对目标 n 和 Q 主动扫描，构建每模型独立的 `TimeDB[n, sum(actual_Q)]`；在独立真实运行中验证其成本预测和动作选择价值，之后才与既有 TPF 曲线联合进行异构预算分配。**

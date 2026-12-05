---
title: "BDLM Mixed-Q：Runtime 预算与块阶段策略推进方案"
subtitle: "LLaDA 通用块计算次数抽象、Runtime 总 Q 包络、TPF/MUD 联合预算与 Optimus 对照"
lang: zh-CN
---

# 1. 文档目的

本文整理当前 Mixed-Q 调度工作的下一步推进方案，重点解决四个问题：

1. LLaDA 不适合使用 `U>0` 或 `U=0` 作为通用阶段信号；
2. 当前算法对 Q 的选择偏多，额外 Q 的收益可能低于其 Runtime 成本；
3. Runtime、TPF、MUD 和预算划分需要形成一个简单、可执行的联合框架；
4. 需要优先确认 Ours 与 Optimus 的同工作量 Runtime 差距，再决定后续优化重点。

本文遵循克朗姆剃刀原则：不引入策略学习、强化学习或复杂阶段分类器。第一版只保留确定性的 Runtime profile、合法候选、简单阶段倾向和多选背包选择。

---

# 2. 当前判断

## 2.1 主要问题不是“Q 不够大”，而是总 Q 没有受到 Runtime 约束

已有 LLaDA Runtime profile 在 `n=256` 时给出以下整轮墙钟：

| 实算总 Q | 整轮墙钟 | 完整 CUDA 前向 |
|---:|---:|---:|
| 1024 | 223.80 ms | 32.66 ms |
| 2048 | 239.69 ms | 41.45 ms |
| 4096 | 273.32 ms | 61.42 ms |
| 8192 | 341.20 ms | 106.05 ms |

Q 增加会增加墙钟，但墙钟增长并不等价于有效交付收益增长。大量固定开销来自输入准备、布局、绑定、采样、状态提交、同步和队列处理。因此：

- 不能只按单请求 TPF 或 MUD 收益增加预算；
- 不能把每个请求的高报价直接相加；
- 不能把名义 `n × B` 当作 Runtime 成本；
- 必须用实际总 Q 建立全局预算包络。

当前 `n=256` 的平均 Q 已约为 3946，接近过去的 3963 cap。继续把 cap 写成 3963 本身不会产生新的算法收益。下一步应判断 2300、3000、3500、3950 等点位哪个处在吞吐拐点附近。

## 2.2 当前与 Optimus 的差距需要先做同边界归因

最新 LLaDA `n=256`、连续 128 个 decoder wave 的紧凑回执结果约为：

| GPU | Ours token/s | 历史 Optimus token/s | Ours TPF | Optimus TPF |
|---|---:|---:|---:|---:|
| H800-0 | 4228.31 | 4390.53 | 1170.555 | 533.45 |
| H800-4 | 4252.80 | 4377.14 | 1170.211 | 531.75 |

Ours 的交付吞吐仍低约 2.8%–3.7%，按当前波长换算，追平历史 Optimus 还需要每波节省约 5.5–7.2 ms。

这组结果的执行边界和实际 Q 还没有完全对齐，不能直接断言模型前向本身比 Optimus 慢。当前更需要检查：

- prefill 和输入准备；
- decoder layout/bind；
- KV ownership、地址和可见性校验；
- attention wrapper、CSR 和 workspace 的复用；
- sample/commit；
- 同步、队列和 GC；
- 是否充分使用异步准备和预取。

因此，Optimus 同边界 Runtime 对照是最高优先级。

## 2.3 阶段信号必须从 LLaDA 语义中抽象出来

`U>0`、`U=0` 是 LLaDA 当前状态中的特定语义，不能承担通用阶段定义：

- 某轮没有解码出 token，不等于块处于中间态；
- 不同 BDLM 模型对块的状态变量定义不同；
- `M` 小也不等价于 successor 已经合法；
- 阶段策略不能绕过执行器对 `2B` 的合法性 gate。

需要使用一个所有模型都能提供的生命周期信号：块已经被真正计算了多少次。

---

# 3. 简化后的总体架构

预算选择拆成三个层次：

```text
Runtime profile
    ↓
全局总 Q 包络 / cap
    ↓
每个请求的合法预算候选
    ↓
TPF + MUD 收益与阶段软倾向
    ↓
多选背包或简单 greedy
    ↓
最终物理布局与执行
```

三个层次的职责必须分开：

| 层次 | 负责内容 | 不负责内容 |
|---|---|---|
| Runtime | 估计总 Q 的时间成本，给出 cap | 不决定每个请求具体选哪个 Q |
| 状态/阶段 | 提供块计算次数、收尾合法性和少量倾向 | 不直接强制所有请求使用固定 Q |
| 预算算法 | 在 cap 内组合请求预算，最大化整体收益 | 不绕过 Runtime 或执行器合法性 |

第一版只要求实现以下契约：

1. 有一个按负载给出的 Runtime 总 Q 包络；
2. 每个请求只暴露合法动作；
3. 有 `w_open=1` 或 `2` 的开块保护窗口；
4. 满足全局总 Q 约束；
5. 预算选择可用 greedy 或多选背包完成。

阶段权重、MUD 的组合方式、尾部阈值以及 DP 的离散粒度都作为实验接口保留，不在总框架中写死。

---

# 4. 通用阶段定义

## 4.1 块计算次数

对每个当前块 `b` 维护：

```text
r_b = 该块从打开以来，已经完成并提交的有效 decoder 计算次数
```

计数更新必须绑定到 executor 的统一事件：一次真正完成并提交的 forward/commit 计数一次。预取、重试、失败回滚和仅生成候选菜单都不能重复增加 `r_b`。

块打开时：

```text
r_b = 0
```

成功完成一次有效计算并提交后：

```text
r_b += 1
```

这个定义不依赖 `U`、`M` 或某个特定模型的 token 解码语义。

## 4.2 开块保护窗口

设置一个很小的保护窗口：

```text
w_open ∈ {1, 2}
```

从 0 开始计数时：

```text
r_b < w_open  →  开块保护窗口
```

含义只有一个：刚打开的块不应因为短期收益尚未显现就被立即压到最小预算。

保护窗口不规定必须选择 `B` 或 `2B`，只给较大预算一个软倾向。最终选择仍受到全局 cap、TPF/MUD 收益和合法性的限制。

## 4.3 中间状态

中间状态定义为：

```text
r_b >= w_open 且当前块尚未 close_ready
```

这里不能使用 `U=0` 作为定义。对于已经超过保护窗口、但没有可靠收尾信息的块，统一视为可调节状态，由预算收益决定是否继续投入。

## 4.4 收尾状态

使用通用的 `close_ready` 接口，而不是把 LLaDA 的某个字段直接推广为全模型规则。

`close_ready` 可以由当前控制器综合判断：

- 剩余工作量是否足够小；
- 是否满足打开 successor 的条件；
- 当前头块是否已经完成必要的 gate；
- 是否存在未清偿的 mandatory 动作。

`M` 可以参与该判断，但 `M` 小本身不能直接放行 `2B`。

只有同时满足以下条件时，`2B` 才能成为候选：

```text
successor_legal == true
且
global_budget_slack 足够
```

如果 successor 尚未合法，即使 `M` 已经很小，也只能选择当前块的合法小预算或执行必要的 gate 动作。

## 4.5 阶段倾向而不是固定规则

建议只保留以下语义：

| 状态 | 倾向 | 硬约束 |
|---|---|---|
| 开块保护窗口 | 较大预算优先级略高 | 不得违反总 cap 和合法性 |
| 中间状态 | 不额外奖励大预算 | 不使用 `U=0` 定义 |
| 收尾且 successor 合法、有 slack | `2B` 优先级略高 | `2B` 必须经过合法性 gate |
| 预算紧张或 successor 不合法 | 小预算和必付项优先 | mandatory 必须完成 |

这张表是策略接口，不是最终预算表。具体偏好由实验决定，算法可以选择无阶段、只保护开块或加入收尾倾向作为不同实验臂。

---

# 5. Runtime 总 Q 包络

## 5.1 实际 Q 是唯一 Runtime 成本主变量

每轮使用：

```text
n = 实际活跃请求数
S = Σ_i q_i = 所有请求实际选中 Q 的总行数
```

不能用名义 `n × B` 替代 `S`，也不能因为预算档位是 `B` 就认为每个请求实际执行了同样的行数。

Runtime 查询表使用：

```text
T_hat(n, S, stage)
```

其中 `stage` 可区分普通 decoder、混合 prefill 和收尾边界。第一版不需要增加更多维度。

## 5.2 局部插值

Runtime profile 采用局部插值：

1. 查找同一模型、设备、执行配置和阶段下相邻的 `(n,S)` 实测点；
2. 先沿 `S` 做局部线性插值；
3. 再沿 `n` 做局部插值；
4. 如果跨越阶段边界、超出采样域或缺少相邻点，则回退到保守档位；
5. 不做远距离外推。

每个查询结果应带有覆盖状态：

```text
measured / local_interpolation / conservative_fallback
```

这样没有精确命中点时不会伪造一个高置信度的 Runtime 值。

## 5.3 cap 的确定方式

先使用粗粒度 cap 扫描，而不是立即拟合复杂函数：

```text
n = 256:
C ∈ {2300, 3000, 3500, 3950, 4500}
```

其他并发量使用相同方法建立少量档位，例如 `n=32、64、128、256`。

每个 cap 记录：

- token/s；
- 每波墙钟；
- actual Q；
- TPF；
- EOS 截断；
- pending inventory；
- 完成波数；
- 90 条请求的最终质量和收尾。

cap 的选择目标是：

```text
选择最低的 cap，使交付吞吐达到最大值的 99% 以内，
且质量、收尾和尾部指标不明显退化。
```

cap 是上限，不是必须填满的目标。DP 可以在 cap 内留出 slack。

## 5.4 cap 不可行时的回退

如果 mandatory 动作已经使总 Q 超过 cap：

1. 先执行 mandatory；
2. 取消可选的高预算动作；
3. 记录本轮 cap violation；
4. 不通过非法截断或绕过状态检查解决问题。

这保证 Runtime 预算不会破坏正确性和状态一致性。

---

# 6. TPF、MUD 与预算选择

## 6.1 合法动作集合

每个请求 `i` 只生成当前状态下真正可执行的动作：

```text
A_i = {q_min, B, 2B, ...}
```

其中：

- 非法动作不进入集合；
- `2B` 必须由 successor gate 放行；
- EOS、KV 写回和状态清偿等动作可标记为 mandatory；
- 阶段策略不能把非法动作加入候选。

## 6.2 确定性收益

候选动作收益表示为：

```text
V_i(q) = TPF/M2T 增益 + MUD 感知收益 + 阶段倾向
```

第一版不训练预测器。收益直接来自：

- 现有 TPF/M2T 查表；
- 当前状态可观测的 MUD 信息；
- 已建立的 Runtime/TPF profile；
- 简单的阶段优先级或 tie-break。

阶段倾向不需要设计成复杂的连续概率模型。可以只用于候选排序：

- 开块保护期：较大 Q 排序略前；
- 中间态：不额外奖励大 Q；
- 合法收尾且有 slack：`2B` 排序略前；
- 预算紧张：必付项和小预算排序靠前。

## 6.3 多选背包

对请求按固定顺序执行多选背包：

[
DP[j,S] = \max_{q\in A_j}
        \left(DP[j-1,S-q]+V_j(q)\right)
]

其中 `S` 是当前组合的实际总 Q。对每个可达的 `S`，使用 Runtime 局部插值估计整轮成本，最后选择：

[
\arg\max_S
\frac{DP[N,S]}{\widehat{T}(n,S,stage)}
]

如果 DP 的开销在当前实现中不值得，可以先使用同一收益定义的 greedy 作为基线。DP 不是必须的复杂度来源，而是用于验证“全局组合是否优于逐请求贪心”。

## 6.4 三类算法对照

至少比较：

1. 当前 scheduler；
2. `Runtime cap + greedy TPF/MUD`；
3. `Runtime cap + 多选背包 + TPF/MUD`。

阶段策略分别使用：

- no-phase；
- `w_open=1`；
- `w_open=2`；
- 开块保护加合法收尾倾向。

不引入训练策略、不做大规模参数搜索。

---

# 7. Optimus 同边界 Runtime 对照

## 7.1 目标

最高优先级不是先证明新预算策略有效，而是确认 Ours 与 Optimus 在相同实际工作量下的 Runtime 差距。

必须固定：

- 模型和精度；
- GPU；
- 请求 trace；
- 实际活跃请求数 `n`；
- 实际总 Q；
- 输出提交和 EOS 边界；
- warmup 和正式运行波数。

不要只比较名义 batch 或名义 chunk。

## 7.2 分段计时

每个 decoder wave 记录：

| 阶段 | 内容 |
|---|---|
| input/prefill | 新请求输入准备、prompt prefill 和补入 |
| layout/bind | Q 行、KV 地址、可见性、ownership 和 ForwardBatch |
| decoder forward | attention、MoE/FFN、词表投影和 KV 写回 |
| sample/commit | 冻结采样、M2T、状态更新、提交和补位 |
| GC/queue | GC、队列等待和同步边界 |
| total wall | 从本轮准备开始到状态结算结束 |

每段同时报告 P50、P95、均值和与总墙钟的关系。由于阶段可能重叠，不能简单相加后当作总时间；需要标记排队和同步关系。

## 7.3 P0 通过条件

P0 的结果需要能够回答：

1. Ours 是否在相同实际 Q 下仍慢于 Optimus；
2. 差距主要来自模型前向还是外围 Runtime；
3. 是否能解释约 5.5–7.2 ms/波的差距；
4. 是否存在可通过持久化元数据、workspace 复用或异步准备解决的固定开销。

如果同边界差距不能闭合，不应继续用现有历史 Optimus 数字宣称 Ours 已经接近或超过 Optimus。

---

# 8. 实验执行方案与优先级

## P0：同边界 Optimus/Ours Runtime 归因

**优先级：最高。**

配置：

- `n=256`；
- H800-0、H800-4；
- 相同请求 trace；
- actual `S∈{2300,3000,3950}`；
- warmup 后连续 128 个 decoder wave。

记录：

- total wall；
- actual Q；
- CUDA time；
- prefill/layout/bind/forward/sample/GC；
- token/s、TPF；
- P50/P95；
- pending inventory；
- EOS truncation；
- 最终完成波数；
- 输出质量和逐题一致性。

**停止/转阶段条件：**同边界差距已能归因，或者确认需要先修复执行器外围路径。

## P1：Runtime 饱和前沿与全局 cap

固定当前预算算法，只扫描：

```text
C ∈ {2300, 3000, 3500, 3950, 4500}
```

并在 `n=32、64、128、256` 采样相同类型的点。

目标：

- 建立实际 `T(n,S)` 观测面；
- 找到最大交付吞吐的拐点；
- 判断 3946 左右的 Q 是否已经处于低边际收益区；
- 为线上提供每个负载档位的全局 cap。

**选择条件：**吞吐在最大值 1% 内，且质量、EOS、pending 和收尾不明显退化。建议在上线 cap 上保留 5%–10% 的安全余量，后续再通过实测回填。

## P2：块计算次数阶段消融

固定 P1 的 cap，只改变阶段接口：

| 实验臂 | 阶段策略 |
|---|---|
| A | no-phase |
| B | `w_open=1` |
| C | `w_open=2` |
| D | 开块保护 + 合法收尾倾向 |

要求：

- 不使用 `U>0` 或 `U=0` 定义阶段；
- `2B` 必须经过 successor 合法性 gate；
- 保持相同请求 trace 和 cap；
- 记录阶段分布和每类请求获得的实际 Q。

重点指标：

- TPF；
- token/s；
- 平均和 P95 actual Q；
- 完成波数；
- EOS 截断；
- pending inventory；
- 完整请求质量；
- 是否有请求长期得不到预算。

如果 `w=1` 和 `w=2` 没有稳定差异，保留 `w=1`，不继续增加阶段复杂度。

## P3：TPF + Runtime + MUD 联合预算

比较：

1. 当前 scheduler；
2. `Runtime cap + greedy TPF/MUD`；
3. `Runtime cap + 多选背包 DP + TPF/MUD`。

阶段倾向只作排序或 tie-break。DP 只有在以下条件之一成立时保留：

- 同质量下实际 Q 降低至少 5%；
- 同 Q 下交付吞吐提升至少 1%；
- 三条独立 trace 上方向一致且没有收尾退化。

否则使用更简单的 greedy。

## P4：Runtime 执行路径优化

只有 P0 确认主要差距来自 Ours 的外围 Runtime 时，才按单项 A/B 开始：

1. 持久化 host/device descriptor 和 pinned buffer，只增量更新变化行；
2. 缓存 attention wrapper、CSR 和 workspace；
3. 压缩 prompt 元数据，避免重复展开；
4. 将下一批输入准备、输出处理和 GC 与当前 decoder forward 重叠；
5. 重新做同边界 Optimus 对照。

当前规划 P50/P95 已接近 1 ms，而追平 Optimus 需要节省约 5.5–7.2 ms/波，因此不把规划器微秒级优化作为主线。

## P5：长窗质量与模型泛化

在 P0–P3 的结论稳定后，再进行：

- 90 条请求完整收尾；
- 短输出和长输出混合；
- 高负载和请求周转；
- DiffusionGemma 的独立验证；
- 不同 block size 下的同一阶段接口验证。

LLaDA 的阶段定义和 Q cap 结果不能直接外推到 DiffusionGemma，必须单独建立 Runtime profile。

---

# 9. 记录格式与验收指标

每个正式实验臂至少保存以下字段：

```text
model
hardware
trace_id
active_n
actual_q_total
per_request_q
block_visit_count
w_open
successor_legal
close_ready
runtime_cap
runtime_lookup_mode
wall_ms
cuda_ms
prefill_ms
layout_ms
bind_ms
forward_ms
sample_commit_ms
gc_queue_ms
tpf
delivered_tokens_per_sec
pending_inventory
eos_truncation
completion_wave
quality_score
output_fingerprint
```

所有结果都同时报告：

- 实际 Q，而不是名义 batch×chunk；
- TPF 和 token/s；
- 总墙钟和分段墙钟；
- 质量和逐题输出一致性；
- 尾部收尾、EOS 截断和 pending inventory。

---

# 10. 明确禁止的做法

1. 不用 `U>0` 定义开块阶段；
2. 不用 `U=0` 定义中间态；
3. 不把 `M` 小直接等同于 successor 合法；
4. 不让阶段策略绕过 `2B` 的执行器合法性 gate；
5. 不以名义 `n×B` 替代实际总 Q；
6. 不在没有相邻观测点时做长距离 Runtime 外推；
7. 不在 Optimus 执行边界不同的情况下直接宣称框架胜负；
8. 不先做复杂学习策略，再用算法掩盖 Runtime 差距；
9. 不为了填满 cap 而强行增加 Q；
10. 不把规划器从 1 ms 继续压缩作为当前主要目标。

---

# 11. 最终推进主线

最终采用下面的主线：

> Runtime 先根据实际总 Q 给出一个粗粒度的全局预算包络；算法只在包络内，根据 TPF/MUD 收益和合法性为各请求分配预算。阶段只通过“块计算次数保护窗口”和少量软倾向表达，不把 LLaDA 的 `U` 语义推广成通用阶段，也不把 `M` 小直接等同于可以执行 `2B`。Optimus 对照优先验证同工作量下的 Runtime 差距，预算算法优化放在 Runtime 边界确认之后。

这条路线不依赖策略训练，也不需要复杂的阶段模型。它先确认执行器的真实边界，再让算法在一个可信的总 Q 范围内分配预算，能够同时解释当前 TPF 高而交付吞吐不高的问题，并为后续 Kernel、布局和异步 Runtime 优化留下明确接口。

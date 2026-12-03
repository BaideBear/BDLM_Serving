# BDLM Mixed-Q Serving：预算调度算法与 32 轮快速验证规范

> **交付对象：Research / Coding Agent** ｜ 2026-12-03
>
> 当前阶段是算法探索，不是论文完整评测。已有 TPF 模型、Runtime 模型、冻结 Request 算法与 Mixed-Q 执行路径。目标是以最低实验成本不断修改预算分配算法，找到在固定 batch 压力下超过原生解码和 Optimus 的真实性能优势。未取得优势时，先分析并迭代算法，不以首轮失败作为放弃方向的依据。

> **本次追加说明（v2）：** 用户确认 Runtime 局部插值合理。新增 §10，完整记录 Runtime 局部插值、多选背包动态规划与 MUD 感知收益建模。原有贪心方案仍保留为低开销实现；算法验证优先采用 §10 的 DP 求预测最优解。若算法顺序或查表规则与旧段落存在冲突，以 §10 为准。实验仍为 Native / Optimus / Ours、固定目标 batch size、32 轮 continuous batching。

## 0. 必须遵守的任务边界

- 仅保留两个外部 baseline：**Native（原生 BDLM 解码）**、**Optimus（其真实弹性 chunk 调度）**。Ours 是待迭代算法；不要扩展 FlowBlock、五档固定 Q、Uniform-Adaptive 等完整对照矩阵。
- 先做固定目标 batch size 的实验，但保留 continuous batching：有请求结束，就从同一待处理队列补充新请求，不等待整个 batch 结束。此阶段不引入 Poisson 或动态负载。
- 每种方法、每个选定 batch size 的一个实验窗口只统计 **32 个连续生成 batch（32 轮）**。固定输入队列、随机种子、预热和统计规则；不要挑选有利的 32 轮。禁止将 32 轮理解为 32 个请求或 32 次完整生成。
- 已有 TPF / Runtime 模型直接使用。优先修改 Scheduler 的决策策略，不重建 profiling 框架、不大规模搜索 kernel、不修改模型权重、不训练新的预测模型。
- 先验证固定 batch 条件下的收益；若无收益，按证据调整贪心、MUD 阶段倾向、收尾优先级、换档等策略，使用同一套 32 轮框架复测。找到可重复的优势后，再进入真实负载实验。
- 以下 batch 网格、贪心细节、预热长度及迭代阈值属于本文给出的工程默认值，可按现有实现的合法范围微调并登记；不是已获得的实验结果。

## 1. 思路的出发点

Optimus 的核心是根据当前形成的 batch size，选择整个 batch 共享的 chunk 目标；同一 chunk 下不同请求的实际执行行数仍可能不同。它并非把每次 forward 的请求数固定住来适应负载。

我们有两项已有能力：

1. **TPF Model**：从单请求的当前状态预测五个预算档位的去噪收益。不同请求的收益曲线不同，且随 MUD 阶段变化。
2. **Runtime TimeDB**：给定当前物理 batch size 与实际总 Q，估计共同执行一轮需要的时间。Mixed-Q Runtime 能将不同实际 Q 的请求压紧至一次模型 forward，无须按档位分组执行。

原生解码通常按原生 block 推进。Optimus 的统一 chunk 可以减少低效计算，却不能根据 batch 内不同请求当前的收益曲线为它们独立分配预算。我们的目标是：**高收益请求增加 Q，低收益请求减少 Q，同时给初始化、还债、收尾等必要工作足够预算，以提高整批真实生成效率。**

固定 batch size 是为了排除负载变化干扰。若同一并发压力下，异构预算与状态感知无法带来收益，先检查优化目标和决策算法；不应急于用更复杂的在线流量掩盖问题。

```text
有充足待处理请求的 FIFO 队列
       │ 结束请求释放，按空位补充；保持目标并发
       ▼
SGLang continuous batching / admission / prefill
       │ 本轮已确定的生成请求集合 B_t
       ▼
读取每个 request 的 MUD、合法动作、实际行数与必要写回
       ├── TPF Model：不同动作的预测收益 G_i
       └── Runtime TimeDB：T(n, sum(actual_Q))
       ▼
Mixed-Q Budget Scheduler（唯一主要修改对象）
       │ 输出 q_1, q_2, ..., q_n
       ▼
已有 Mixed-Q Packed Forward → sampling / KV update / commit
       │ 更新真实 request state、记账、回收并补入新请求
       └─────────────────────────────→ 下一轮
```

## 2. 状态、动作与模型接口

### 2.1 MUD 状态：直接读取现有定义

MUD 不等于单纯的解码步数或 MASK 比例。沿用仓库 `docs/request-tpf-review-checklist.md` 的定义：每块有效生成行数为 `valid`，

| 字段 | 含义 | 调度意义 |
|---|---|---|
| M | 未解码/未接受的有效位置数 | 剩余去噪工作，可能产生 M2T |
| U | 当前上下文下尚未建立物理 KV 的位置数 | 冷态初始化工作 |
| D | 已建 KV 但欠刷新位置数 | 还债/写回、晋升或交付所需工作 |

`U` 与 `D` 互斥；`M` 可以与 `U` 或 `D` 重叠。`M+U+D` 不是实际 Q 数，`M=0` 不意味着请求可完成。Gemma 的 M 必须使用原生 accepted 状态，不可简单检查 token 是否等于 MASK ID。

读取**决策前**头块 MUD、有效行数及后块状态。附带 `open_legal`、`tail_usable`、暂停后块、强制还债/写回、EOS、收尾/验证、epoch 重建等已有字段。不要引入未来 logits、事后得知的 EOS、最终生成长度、题号或答案作为决策特征。

按已有 TPF 数据的基础分组识别阶段，不重新划分一套无法和现有模型对齐的 MUD 网格：

| 阶段 | 判定（按优先级） | 基础策略假设，待实验验证 |
|---|---|---|
| 强制状态 | Request 要求写回/验证/重建/结算 | 先保证合法动作，不受 M2T=0 的影响 |
| 无 MASK / 收尾 | M=0 | 优先完成必要刷新与结算；不能把已解 token 继续计算一概视为无用 |
| 冷态 | M>0 且 U>0 | 关注 KV 初始化与后续暖态效率；较大 Q 可能有跨轮收益 |
| 暖态前中期 | U=0 且 M>B/4 | 主要依据 M2T 的边际收益扩缩 Q |
| 暖态后期 | U=0 且 0<M≤B/4 | 避免无收益扩窗；若增大 Q 能更快清理关键欠账/收尾，则优先增大 |

`B` 是模型物理 block 大小；该阶段边界继承现有 TPF 图册。后块合法性由冻结 Request 决定，不允许用 MUD 阈值替代开块门控。LLaDA 冷态的 MASK 可能同时属于 U，可在正常选行中初始化和采样；不得硬编码“先刷完全部 U 才去噪”。

### 2.2 每请求合法动作，而非直接按名义 Q 执行

| 模型 | Block B | 外部 Q 档位 |
|---|---:|---|
| LLaDA2.1-mini | 32 | 4, 8, 16, 32, 64 |
| DiffusionGemma | 256 | 32, 64, 128, 256, 512 |

对本轮参与计算的每个请求 i，通过现有 Request 选择器生成合法菜单 `A_i(x_i)`，其中每个动作包含：`offer_q`、预计/精确 `actual_q`、必要写回/初始化、后块处理方式与容量需求。相同合法实行动作可以去重，不能删掉必要动作。

`q_i` 是外部 offer，`r_i(q_i)` 是实际执行行数。两者可能不同，例如尾部有效行不足、纯还债、非法 2B、强制初始化。不能把虚假填充行视为有效工作。候选生成必须是无副作用的：不得改 KV、推进 RNG、改写 token 或为每个候选真的执行一次模型 forward。只在预算确定后物化最终 plan。候选的实际行数如不能事前精确取得，使用已有 planner 的保守估计，并记录偏差。

### 2.3 读取两个已经构建的模型

记 `x_i` 为请求决策前状态，`G_i(a)` 为现有 TPF 模型对动作 a 的预测收益，`n` 为本轮实际参与生成的请求数，`S=sum_i r_i(a_i)`。

$$
G_i(a)=\mathbb E[\mathrm{M2T}_i\mid x_i,a],\qquad
\widehat T=T_{\rm DB}(n,S).
$$

上式以近期 M2T 图册的“每次外部决策 M2T 总量”为例。**Agent 首先核对实际 TPF 模型的 target**：如果它预测的是 dN/F、M2T/F 或其他量，按其训练标签转换到共同调度周期；不要直接混用。本轮若含多个物理 forward，记录并纳入对应的真实成本。Gemma 的生成期 encoder/验证不应隐形免费。

时间模型继续使用现有 `TimeDB[n, sum(actual_Q)]` 及其已实现的查表、局部插值和有效域。不新建高维拟合器。没有可信表项、非法动作、资源溢出的候选不参与比较；用已有安全预算（优先合法 B 或当前已验证动作）回退，记录原因与覆盖率。必要操作即使不在 TimeDB 支持域也必须执行并计时。

Runtime 模型如果只预测 decoder forward，就不能把预测值宣称为整轮墙钟；实际实验必须包含计划、调度、采样、KV 更新等耗时。若候选还包含额外模型调用而目前无成本估计，先按冻结状态机执行该强制动作，单独标记，并在后续诊断中针对该项修正，不可免费计入收益。

## 3. 第一版算法：联合预算分配

### 3.1 优化目标

本阶段不选择请求子集、不主动改变 n。固定本轮请求集合，求解：

$$
\max_{a_i\in A_i(x_i)}\;J(\mathbf a)=\frac{\sum_i G_i(a_i)}{T_{\rm DB}(n,\sum_i r_i(a_i))},
$$

满足每请求选行、KV 可见性、必要操作、行数、KV 容量与显存等约束。全局容量使用实际 Runtime 可行边界，不以硬件理论 compute-bound 为前提；也不强行填满某个总 Q。

这个目标预测的是即时去噪效率，并非保证最终 output TPS 最优；因此这是 V0 起点，不是最终算法。32 轮真实实验就是要发现它的短视问题。

### 3.2 V0：可快速实现的贪心

1. 枚举每个请求的合法动作，缓存 `G_i(a), r_i(a)`，强制动作按原状态机处理。
2. 从每请求最小合法动作组成向量出发，计算当前总收益 G、总实算行 S、时间 T 与 J。若整体资源不可行，由既有准入规则处理，不能为了凑满 n 跳过必要动作。
3. 尝试单请求换到任一合法更高档（不仅限相邻档，以免 8→16 无收益而 8→32 有收益的跳变被漏掉）。计算整批目标改变：

$$
\Delta J_i(a\rightarrow b)=\frac{G-G_i(a)+G_i(b)}{T(n,S-r_i(a)+r_i(b))}-\frac{G}{T(n,S)}.
$$

4. 选最大的正 `ΔJ` 并更新预算向量，重复到没有明显正收益、达到资源边界或达到搜索成本上限。使用固定 tie-break（例如 request ID，再按较小实际 Q）。禁止使用事后实际 M2T 做在线选择。
5. 可用现有五档共同 offer 生成若干可行的统一预算向量，取预测最好的一个作为另一个贪心起点或保底候选。这只是 Ours 内部的搜索手段，不是第三个 benchmark baseline，也不替代原版 Optimus。统一 offer 下实际 Q 仍可不同。
6. 将结果传入既有 Mixed-Q Runtime 的外部预算向量入口；每轮重新计算，不把预算锁死到请求完成。

从最小档出发的贪心可能卡在局部最优，且必要写回零收益时不易被评分捕捉。第一版优先简单，随后用 §5 迭代。

```python
# 接口示意，Agent 按实际代码适配；不是仓库已有 API。
def choose_budgets(batch, tpf, timedb, limits, policy):
    states = [read_predecision_state(r) for r in batch]
    menus = [preview_legal_actions(s, limits) for s in states]
    gains = [predict_cached(tpf, s, a, policy) for s, a in zip(states, menus)]
    n = len(batch)
    q = min_legal_vector(menus)
    if not feasible(q, limits):
        return resource_safe_fallback(batch, menus)
    best = q
    # 内部候选，仅在所有动作合法、共同资源可行时纳入
    seeds = [q] + feasible_uniform_seeds(menus, limits)
    seed = max(seeds, key=lambda v: predicted_objective(v, n, gains, timedb))
    for _ in range(policy.max_search_steps):
        move = best_single_change(seed, menus, gains, timedb, limits,
                                  allow_down=policy.allow_down)
        if move is None or move.delta_objective <= policy.epsilon:
            break
        seed = apply_move(seed, move)
    best = better_feasible_vector(seed, q, gains, timedb, limits)
    return [a.offer_q for a in best]
```

实现中所有候选收益和实际行数只计算一次；TimeDB 的 `(n,S)` 查询按 S 缓存；维护总 G/S 的增量，避免每次候选都遍历全 batch。`max_search_steps`、`epsilon` 固定在 manifest，记录实际耗时。若贪心在 host 上抵消 GPU 收益，优先减少重复扫描、使用向量化/缓存，而非提高 GPU 预算硬掩盖调度成本。

## 4. 在线执行接入

先查当前工作树和现有调度 API。2026-12-03 独立审查快照的参考入口如下（实际路径/版本可能已变）：

- `bdlm_serving/runtime/mixedq_scheduler.py`、`integrations/sglang/gemma_scheduler.py`：准入、选择生成批次。
- `bdlm_serving/runtime/mixedq_budget_input.py`：固定或外部 budget vector 接口，可复用。
- `bdlm_serving/methods/t2t/fixed_request_v1.py`：冻结 Request 语义。
- `bdlm_serving/runtime/mixedq_plan.py`、`mixedq_srt.py`：合法选行、plan、packed forward；Gemma 另有动态/packed 适配。

```text
一轮开始：释放完成请求 → FIFO 补入 → 必要 prefill
          → 确定实际 decoder batch → 读取最新 MUD
          → 查 TPF、枚举合法动作、查 Runtime、决定预算向量
          → 构建最终 Mixed-Q plan → 一次物理 decoder forward
          → 采样 / 写回 / 必要结算 → 记录真实指标 → 下一轮
```

每轮必须维护本模型正确的 KV、采样、T2T、EOS、晋升和回收逻辑。MUD 状态来自上轮真实结果，不能重用过去的预测状态。尤其是本次 forward 之后 token 被修改时，KV 可能再次变 dirty；必须保留欠账并执行必要刷新。禁止为了提高短期 M2T/s 提前宣布交付或漏掉 KV 工作。

## 5. 32 轮不占优时如何迭代算法（不是扩实验矩阵）

核心要求：**先看原因，再改变一项策略，用同一份小实验继续测。** 不把以下全部变体做成笛卡尔积，也不立即跑真实负载。每个新版本保存变更动机、参数和相同 32 轮测试结果。

### 5.1 若 V0 的收益集中在即时 M2T，检查 MUD 阶段倾向

单步贪心容易把资源给当前 M 很多、即时 M2T 很高的请求，而忽略冷态建立 KV、尾部还债、块晋升等未来收益。优先尝试两类轻量修正（按诊断顺序二选一）：

**V1-A：阶段感知起点 / 下限。** 在不改 Request 语义的前提下，根据 MUD 选择不同初始档或限制候选。冷态若观察到小 Q 导致大量初始化轮，给该阶段一个较大的软起点（例如 B/2 或 B，按合法菜单裁剪）；暖态早中期仍用 TPF 进行边际扩缩；暖态后期若收益饱和可偏向小档；若当前可清理所有必需欠账或完成关键初始化，优先考虑足以完成它的最小合法档。收尾不能因 M2T=0 永久停留在最小档。所有非强制倾向只是软起点，允许贪心降档；强制动作保持硬约束。不要把大 Q 写成某阶段的无条件规则。

**V1-B：给无即时 M2T 的必要进展计入代理收益。** 采用最小可实现的增量：

$$
\widetilde G_i(a)=G_i(a)+\beta_U\,h_U(x_i,a)+\beta_D\,h_D(x_i,a).
$$

`h_U` 与 `h_D` 只从当前已知 MUD 和候选实际选行计算：预计建立 KV 的 U 行数、预计刷新的 D 行数，可归一化为除以 valid 的进度，`β` 为 token-equivalent 权重。首版只启用一个确有证据的项；如要设置初值，可取 1 token-equivalent/block，记录后根据实际后续轮数改善调整。选中 U/D 行不等于实际持久消除 U/D（采样可能再次弄脏 KV）；它们是代理量而非保证。不得将这些 bonus 混进实际 M2T、committed 或输出 token 统计。

若证据表明 Q64/512 的大量后块 M2T 最终未兑现，可以尝试折扣后块预期收益，但仅在现有 TPF 数据能区分头块/后块时进行；不能凭空拆解一个总 M2T 预测。阶段偏好需由实测修正，而非假定所有冷态大 Q 更好、晚期小 Q 更好。

### 5.2 若是搜索器而非收益函数的问题

- 如果最小档起点长期卡住：从最佳合法统一 offer 向量开始，允许升档和降档，直接比较全局比值，不只看 `ΔG/ΔQ`。
- 如果等总 Q 的预算重新分配可以改善收益：尝试一次“给 A 升档、给 B 降档”的交换，不要求总 Q 完全相等，但必须查真实时间。先对少量边际候选做交换，不全量二次搜索。
- 如怀疑贪心上限，在已记录的少量 batch 上使用离线多选背包 DP 求预测目标最优解：按每请求合法动作与实际整数行数枚举 `F(S)=max sum G_i`，再找 `max F(S)/T(n,S)`。这是诊断 oracle，不是新 baseline，也不是实际未来收益的 oracle。若预测最优与贪心接近，则不应继续耗时打磨搜索器，转查模型或目标。

### 5.3 若是模型预测、执行或调度开销的问题

| 32 轮观察到的现象 | 下一步只做有针对性的修改 |
|---|---|
| 预测 Mixed-Q 增益也很小 | 看 MUD 分布、合法 2B 比例和跨档边际收益；先检查菜单/预测口径，再尝试阶段偏好或 DP 诊断 |
| 预测增益高，实际 M2T/s 低 | 从已有 32 轮中取 2–4 个代表性失败 batch，同状态小回放；分离 TPF 排序、TimeDB 排序和实际 Q 偏差 |
| M2T/s 高，committed tok/s 低 | 检查后块撤销、D 欠账、验证、EOS、窗口末端未交付，尝试阶段化收益，不用假吞吐冒充加速 |
| forward 更快但整轮更慢 | 先优化候选预览、查表、CPU 搜索、plan 构建；记录 scheduler 时间占比 |
| 频繁缩扩预算导致重复初始化/暂停恢复 | 尝试合法的换档滞回或对已驻留后块给予保留倾向；仅在同状态回放显示真实额外成本时加入 |
| 低预算请求长期不结算 | 确保强制写回；可选饥饿/收尾优先规则，检查质量与尾部欠账 |
| 真实 n 明显低于目标 | 排查准入、行数上限、KV 预留、prefill 与 client 补充，不能把 underfill 当成算法优势 |

每次只修改一个主要因素。若改变收益代理或增加参数，保留原始 M2T 预测、调整后收益和实际 M2T 三列。迭代允许尝试多轮，但不允许持续扩大数据规模来掩盖算法问题。

## 6. 固定 batch 实验：只做 32 轮

### 6.1 三条实验路径

| 路径 | Request / 解码逻辑 | 预算决策 | Batch 行为 |
|---|---|---|---|
| Native | 模型原生单块生成、接受/编辑、KV 提交及停止语义 | 原生 B（实际物理行数按实计） | 目标 n，continuous batching |
| Optimus | 原版 Optimus 的对应模型解码机制、KV/chunk 语义 | 原版 estimator + elastic scheduler，根据实际 n 选公共 chunk；若固定 n 下 estimator 输出稳定，保持其真实行为 | 同一目标 n，continuous batching |
| Ours | 现有冻结 Request、Mixed-Q Runtime | TPF + TimeDB，逐请求独立 Q，V0/V1/... | 同一目标 n，continuous batching |

优先复用仓库已验证的 Native/Optimus 实现与代码，不新增多个 baseline。Optimus 不应退化为任意固定 Q、不应被限制在 Ours 的五个档，也不能将使用 Ours 的 TPF + TimeDB 搜索公共预算直接命名为 Optimus。阅读原版 scheduler、estimator 与当前已移植实现，记录精确版本、配置、候选 chunk 集合、实际输出 chunk 以及 IBS/OBS 等实际使用模式。

公平性要求：同模型权重、同 GPU、精度、请求输入顺序、seed、生成上限和资源限制；能共用同一执行后端时优先共用，前提是不改变各算法的原生语义。若 Optimus 必须使用独立的原生执行后端，完整保留该差异，报告为系统级比较，不将全部差距归因于预算调度。原生/Optimus 已有实现若仅支持单请求或独立算子，不可直接当作连续组批的 baseline。必要适配先做一个小 smoke，未支持的模型/形状标为 `unsupported`，不得用替代算法冒充，也不得静默省略。

参考 Optimus 论文 https://arxiv.org/abs/2605.24832 与公开代码 https://github.com/dubcyfor3/Optimus 。之前审查显示，某些 Gemma 真实页布局不能直接由 Optimus 原版 ABI 表示；Agent 需核实最新适配和模型支持情况。首轮以具备可比较实现的 LLaDA2.1-mini 为主，不在优化循环中额外开发完整 Gemma baseline。

### 6.2 目标并发度网格：少量代表点

遵守此前 LLaDA 最大覆盖 256、DiffusionGemma 最大覆盖 32 的方向，但本阶段不扫描每个整数或每个固定 Q。

| 模型 | 首轮代表点（建议） | 扩展点（已有优势、且资源合法后） |
|---|---|---|
| LLaDA2.1-mini | 8, 32, 64, 128, 256 | 不新增密集网格；只补必要边界 |
| DiffusionGemma | 4, 16, 32 | 只在 LLaDA 找到有效策略后，且两 baseline 可比较时运行 |

执行顺序：先在 LLaDA n=32/64 跑通三条路径并进行策略迭代；再将当前最优版本及两 baseline 运行在其余代表点。若某一档超过单卡资源或 TimeDB 合法域，保留失败原因、可达 n 与实际 Q，不暗改 batch size 或精度；可补一个共同可行的最高并发点作为替代，报告真实值。n=1 可以用于功能 smoke，不作为主要收益比较点，因为它没有批内资源分配优势。

一轮算法迭代只需重新跑变更过的 Ours，基线回执在环境、输入、测量规范不变且计时稳定时可复用。切换 GPU、软件版本、kernel、数据/协议或出现明显性能漂移时才复测相应 baseline。一个代表点的一次比较是 3×32=96 个计量 batch，而非 3×32 个完整请求组；5 个代表点合计 480 个计量 batch。预热及必要操作另记。

### 6.3 Continuous batching 的准确含义

`n_target` 是目标在途活跃生成请求数/并发上限。`n_t` 是第 t 个物理生成 batch 的实际请求数，运行时用 `n_t` 查时间模型。保持请求池有足够的新请求，所有方法采用相同的 FIFO 补充规则：

```text
n_target = 4
轮 0: [A, B, C, D]
轮 1: [A, E, C, D]   B 完成，E prefill 后接入
轮 2: [A, E, F, D]   C 完成，F prefill 后接入
轮 3: [G, E, F, D]   A 完成，G 接入
...
```

实际请求成员和 MUD 随着各方法的运行自然不同。新请求的初始化不免费，记录 prefill 时延及新请求数；不人为暂停其他请求只为等待凑满批次，不重复已结束请求填行。若只凑够 29 个合法可执行请求，则该轮按实际 29 执行，记录 underfill。固定并发实验要求整体接近目标 n，而不是要求每个 batch 用 padding 恰好等于 n。若三条路径实际 n 分布明显不一致，先解释容量和准入差异，再判断结果；不能声称已实现固定实际 batch 的严格对照。

### 6.4 固定请求池与固定 32 轮窗口

直接从已有真实请求池中冻结一个按 seed 打乱的序列，复用已有数据，不新构建大型 benchmark，不要求所有 prompt 内容或长度相同。队列要足以供应最高并发及后续 32 轮的替补，必要时使用预登记的循环顺序，每个新请求使用独立 ID 和真实 KV，不能借循环重复请求触发不对等的 prefix 共享。TPF/TimeDB 的受控 profiling 数据不是这里的真实请求池。

冻结 manifest（示例字段）：

```yaml
model: llada21-mini
hardware: single-H800
precision: bf16
n_target: 64
request_pool: existing_frozen_pool
request_order_seed: 20261203
sampling_config: existing_registered_config
warmup_decode_batches: 8
measured_decode_batches: 32
max_new_tokens: existing_registered_cap
admission: fifo_continuous
methods: [native, optimus, ours]
```

预热 8 轮是可修改工程默认值，需先验证 warmup 能覆盖初始化且出现不同 MUD 阶段；如果需要调整，所有方法使用同一规则并冻结，不根据某条路径结果事后挑窗口。首批请求已按共同策略完成初始 prefill，初始填池和预热成本单独报告。

**主测试协议：32 个连续真实生成 batch。** 从预先定义的预热终点开始，计数每个主 decoder batch；选行、辅助验证、写回/生成期 encoder 等均照常执行，不因其 M2T=0 而跳过。若某次 scheduler step 触发多个物理 decoder forward，按实际批次计数，并在日志标记该轮的决策 ID 与子调用；不把若干未计时 forward 合并成一次来获益。辅助路径在时间与行数账单中明确计入；若某实现需要原子执行多调用且无法在第 32 个物理 batch 处安全截断，先统一制定决策轮边界及真实物理 F 对账规则并报告，不丢弃附加工作。

计时窗口以首个被计量 batch 的调度/必要补入操作开始前为起点，以第 32 个 batch 的必要更新和结算完成、GPU 工作完成为终点；包括窗口中所有真实的 prefill、准入、计划、采样、KV、生成期额外调用与 scheduler 工作。前后未计量的开销和状态分列。若 32 轮后仍有在途请求，不将其伪记为完成，不为每种方法额外运行不同长度的尾部并混入主窗口。保留结束状态并合法释放或继续执行（若做单独质量验证）。

这是短窗口筛查，不是长时间稳态 benchmark。不同方法的轨迹会分叉，故第 15 轮的 batch 不必由同样的请求与状态组成；公平条件是相同初始请求供给、相同并发目标、相同规则和固定窗口。若需比较同一批精确状态下的候选方案，只在问题定位时从已记录的 32 轮中抽 2–4 组、恢复可兼容的快照做配对回放；原生/Optimus 状态机不兼容时不要强行移植 KV。该诊断不能取代真实连续轨迹。

### 6.5 指标与最小日志

主要计算**比值的总量**，而不是将 32 个逐轮速率取算术平均：

$$
\text{Committed TPS}_{32}=\frac{\sum_{t=1}^{32}C_t}{T_{wall,32}},\qquad
\text{M2T/s}_{32}=\frac{\sum_{t=1}^{32}M2T_t}{T_{wall,32}}.
$$

- `C_t`：本轮新产生的不可撤回有效输出 token，不能重复计入已提交 token，不包含 prompt、padding、特殊 token、T2T 或可撤回后块草稿。跨窗口的提交与生成存在时间差，需同时报告窗口起止状态。
- `M2T_t`：真实新解码/接受位置数，遵守各模型的统计口径；Gemma accepted 与 LLaDA MASK 不可混写。M2T/s 是诊断代理，不是最终服务吞吐。
- `T_wall,32`：该 32 轮的真实墙钟，含全部必需工作；同时单列 decoder CUDA time、调度时间、prefill/encoder 与其他路径时延。另报实际总 Q、实际物理 F、实际 n（均值、最小值、满批比例）、TPF、budget histogram 与 TimeDB 覆盖率。
- 开始和结束记录总 M/U/D、未提交已解位置、已交付累计量、完成请求数和必要写回欠账。短窗口若 C 为 0 或受块交付边界影响很大，不应从 M2T 单独下结论；报告不可判定的原因，并对最终候选做小规模独立复验。不能声称 32 轮证明最终质量不下降。

每轮只需一条 JSONL batch record 加必要请求级摘要（不保存全部 logits 或每层 GPU trace）：

```json
{
  "round": 17,
  "method": "ours_v1",
  "n_target": 64,
  "n_actual": 63,
  "request_ids": ["r17", "r23"],
  "requests": [
    {"id": "r17", "head_mud_before": [9, 0, 3], "phase": "warm_middle",
     "legal_offers": [4, 8, 16, 32, 64], "predicted_gain_by_offer": {},
     "offer": 16, "actual_q": 16, "predicted_gain": 0.0,
     "m2t": 0, "committed": 0, "head_mud_after": [9, 0, 0]}
  ],
  "total_actual_q": 0,
  "physical_forwards": 1,
  "predicted_time_ms": null,
  "actual_forward_ms": null,
  "iteration_wall_ms": null,
  "scheduler_ms": null,
  "prefill_ms": null,
  "new_admitted": 0,
  "completed": 0,
  "fallback_reason": null
}
```

上述 JSON 是字段示意，不是实验记录；真实记录必须包含全部参与请求，`n_actual`、实际 Q 和计数可对账。Baseline 不具有 Ours 的字段时填 `null`，不要编造 MUD/TPF 或预测时间。每轮记录轻量标量或缓冲后异步落盘，避免日志 I/O 造成不对等的 host 时间。

## 7. 迭代执行顺序与结果判定

```text
复用现有模型 / Kernel / 两个 baseline
    ↓
小 smoke：验证 legal action、MUD 读取、32 轮计数与时间账单
    ↓
n=32 和 64：Native / Optimus / Ours-V0，各 32 轮
    ↓
检查实际 committed TPS、M2T/s、时间、MUD 与欠账
    ├─ 无优势 → 根据失败原因改一个策略 → Ours-V1 → 同窗口复测
    ├─ 预测与实测矛盾 → 少数失败 batch 配对回放 → 修正 → 复测
    └─ 有可重复优势 → 固定算法 → 其余代表 batch size
    ↓
换一个预登记请求序列/seed，再运行 32 轮确认最终候选
    ↓
少量完整请求快速质量回归 → 再做实际在线负载
```

建议将相同环境中比更强 baseline 的 committed TPS 提升约 5% 作为优先复验的信号，不当作硬性的科学通过门槛；小幅收益先检查计时噪声。首轮失败不 No-Go：优先修正 MUD 阶段倾向、贪心起点/双向搜索或代理收益。在每一轮迭代后必须保留失败记录，不能仅保存最终最优策略。如果需要持续增加参数却没有跨 seed 的收益，明确报告瓶颈与待解决问题，不宣称算法已有效。

跨 seed 确认用于防止在同一 32 轮反复调参导致的过拟合；不是每个版本都重新测全部 batch 网格。质量不能从未完成请求推断。最终进入在线阶段前，使用现有小规模带评分任务进行完整请求回归，按之前冻结的质量约束检查；不建立新的大型评测套件。真正负载阶段在确认优势之后才做，沿用三条路径和同一冻结策略，由请求真实到达决定 batch size，先测少量低/高/突发负载即可。

## 8. Agent 的最小交付物

建议只新增/修改现有 scheduler、32 轮测试驱动和报告入口；不另建整套 serving engine。文件名以下为建议，不宣称已有：

```text
budget_scheduler.py       # V0 与可选 MUD-aware 变体，复用现有代码
bench_32round.py           # 三种方法共享的短窗口驱动/adapter
results/<run_id>/
  manifest.json            # 版本、GPU、模型、seed、策略、计时边界
  rounds.jsonl             # 正好 32 个计量 decoder batch（例外说明）
  summary.json             # 计数、速度、覆盖率、时间分解、未完成状态
  iteration_note.md        # 变更动机、结果、失败原因、下一步改一项什么
```

每轮探索的汇总表保持最简：

| Model | Target n / Actual n | Method / Version | Committed tok/s | M2T/s | Wall / Fwd ms | Scheduler ms | Δ vs Native | Δ vs Optimus | Status |
|---|---|---|---:|---:|---|---:|---:|---:|---|
| 实验后生成 | | | | | | | | | |

附两张必要图即可：固定 n 下的三条真实吞吐曲线，以及 Ours 的 MUD 阶段 × 实际预算分布（可附欠账变化）。不要把预测收益曲线当作实测吞吐。所有数值来自原始日志，不手填预期加速。

## 9. 已有依据与实现前核对事项

- 上游项目 MUD 和 TPF 定义：[request-tpf-review-checklist.md（b5da5c5 固定快照）](https://github.com/BaideBear/BDLM_Serving/blob/b5da5c5ebc5a180e6c2a69a9d95629310da4b348/docs/request-tpf-review-checklist.md)，重点 R1–R9、S4、M1–M4。该文档已明确 MUD 的重叠关系、已有 TPF 分组、M2T 与最终交付的不同。
- 当前 Runtime 参考：[2026-12-03 审查快照](https://github.com/BaideBear/BDLM_Serving/tree/5d9838c8eb6fd34bbef6f4407265e996c6e7096e)；旧审查中的时间拟合留出结果不满足目标，用户现已构建新 Runtime 模型，因此此规范假设有可调用的新 TimeDB，而不假定其预测准确。先查真实接口、模型版本、支持范围及目标单位。
- 前一份 `BDLM_MixedQ_Runtime_TimeDB_Agent.md` 描述建库方式。本规范在其基础上收敛至真正在线执行和快速算法探索；此前完整 baseline/实验矩阵不属于本阶段任务。
- Optimus 实际代码/论文与所用适配在执行前固定版本、配置及支持域；不把历史算子结果、单请求 IBS 或不同硬件成绩当作当前 batch 速度。
- 未执行任何 GPU 实验，也未修改仓库。此前审查记载 GPU 实验暂停；实际复跑由 Agent 核对现场授权与资源状态，不自行解除暂停或抢占 GPU。

**最终执行指令：先实现简单的 TPF + TimeDB 联合预算贪心，固定并发 n=32/64 做 Native、Optimus 与 Ours 的 32 轮 continuous batching 实验；不占优就分析 MUD、初始化/还债、搜索与真实执行开销，针对性改算法并复测。同一框架验证出优势后才覆盖其余 batch size，最后进入真实负载。**


---

## 10. 追加：Runtime 局部插值 + 多选背包动态规划 + MUD 感知收益建模（v2）

### 10.1 本次讨论的结论与执行优先级

用户已确认 Runtime 局部插值是合理的。因此不再要求候选预算组合必须精确命中已有 TimeDB 测量点，也不为了命中而强行凑行、改变合法预算或重组 batch。

将预算优化明确拆分为三个独立模块：

| 模块 | 职责 | 初版处理 |
|---|---|---|
| Runtime lookup | 给实际 n、S 提供有支持范围的时间估计 | 同 n 的 S 方向局部线性插值；必要时再考虑 n 方向局部插值 |
| Budget solver | 给定所有候选收益和实际行数，求预算组合 | 多选背包 DP 优先作为预测最优参考；保留 §3.2 贪心作为低开销执行方案 |
| Gain model | 描述本轮计算对请求进展的价值 | 先使用现有连续化 TPF；必要时引入 MUD 阶段感知的代理收益 |

三者解耦，便于定位无加速原因。DP 只保证在当前预测模型和约束下的最优，不保证真实 Serving 最优。当前阶段不是扩展实验矩阵；继续执行 §6 的 32 轮实验。新算法无需增加任何外部 baseline。

### 10.2 Runtime：二维数据库的局部插值

TPF 模型已经连续化，可以直接输入现有状态与合法预算获得收益，不需要因为状态不精确命中而限制候选菜单。注意：收益模型连续化不意味着 Q 档位连续化；实际执行仍遵守冻结的离散档位和合法动作。

TimeDB 的两个坐标为 `n = actual decoder batch size` 和 `S = sum(actual_q)`。在一轮调度内，n 已由 admission 决定，只优化 S 和对应的预算向量。因此绝大部分候选查询集中在一条固定 n 的曲线上。

#### A. 固定 n 下的 S 方向插值（默认）

优先精确命中；若不存在精确点，查找同一 n、同一计时口径及配置下包围 S 的有效测量点 `S_l < S < S_r`：

$$
\widehat T(n,S)=T(n,S_l)+\frac{S-S_l}{S_r-S_l}\big[T(n,S_r)-T(n,S_l)\big].
$$

例：若 `T(32,512)=15 ms`、`T(32,768)=19 ms`，则 `T(32,600)=16.375 ms`。该数字仅是公式示意，不是 H800 测量值。

- 不重新拟合全局函数；仍保留原始实测表及其版本。
- 只在可信的相邻测量点之间插值；不跨越已知 OOM、配置/路径切换或未覆盖的大区间。允许的最大插值跨度由现有采样密度、留出验证决定并登记，而非写死一个未经检验的数字。
- 表项必须有限且为正。同一坐标的重复测量应使用 TimeDB 原定的统计量（如中位数）。不把异常时间、失败结果补成 0，不强制时间曲线单调，不静默平滑 tile 台阶。
- 预先为本轮实际 n 构建轻量 lookup；按 S 缓存时间及命中状态，避免搜索器反复读取磁盘/重复插值。不同配置、计时范围不能混用。

#### B. 实际 n 未命中时（continuous batching 的补充）

目标并发 n_target 不等于实际 n。固定目标并发实验中也可能因为准入、prefill、请求结束而出现中间 n。若 n 本身未测，先找相邻已测 n_l、n_r；只有 S 同时落在这两条曲线的可信支持域内时，才分别计算 T_l(S)、T_r(S)，随后：

$$
\widehat T(n,S)=T_l(S)+\frac{n-n_l}{n_r-n_l}\big[T_r(S)-T_l(S)\big].
$$

这是局部二维插值，不是全局二维拟合。相比 S 方向，n 方向更需审慎：历史同总 Q/QK 工作量实验表明，不同请求数的实际耗时可显著不同。首轮固定 batch size 实验优先使用已有 n 行；不要把 n_target 当 n，也不要为实现精确命中而等待凑批。如果相邻行不共同覆盖 S（例如 S 小于大 batch 的合法最小总 Q），不进行外推。

#### C. 仍然无法查询时怎么办？

查表返回 `(time_ms, status, brackets)`，status 至少区分 `exact`、`interp_S`、`interp_nS`、`unsupported`。非法资源形状与未测形状分开记录。

1. DP 先构建当前请求可达的全部 S；只对最终可达 S 查表，不对 DP 中间部分请求的 S 查询整批 Runtime。
2. 无可信时间的候选不参与本轮评分；从可查询的合法向量中选最优。若没有可查询向量，则使用现有已验证的安全预算，必要操作照常执行，并记 `fallback_reason`。若最小合法向量仍超容量，交回原准入规则。
3. 记录精确命中率、两类插值率、候选覆盖率及实际选中方案的回退率。若最佳候选落在覆盖边缘，或失败轮集中于某个缺口，才在原 TimeDB 协议下定向补测少量点，避免重新进行大规模 profiling。

可以额外计算“仅实测点”的预测最优结果作为诊断，观察插值是否扩大了可行搜索空间，但不作为外部 baseline，也不是当前默认策略。插值合理不等于插值误差已验证；仍需看实际执行时间和候选排序。尤其注意相同 (n,S) 下 KV 长度、实际 Q 分布、阶段等可能导致真实成本不同，DP 的最优性仍取决于当前二维近似。

### 10.3 多选背包 DP：如何实际得到一组预算

在同一已确定的 batch 内，每个请求 i 有合法菜单 A_i。为每个动作 a 预览实际 Q 行数 r_i(a)，查 TPF 得到 G_i(a)。预览不执行模型、不修改 KV 或 RNG。必需的初始化、写回、验证等硬约束由原状态机生成合法菜单。

$$
J(\mathbf a)=\frac{\sum_i G_i(a_i)}{\widehat T(n,\sum_i r_i(a_i))}.
$$

关键是 Runtime 仅通过总 Q 与各请求耦合。先求固定 S 的最大收益，再比较不同 S 的收益/时间：

$$
F(S)=\max_{a_i\in A_i,\ \sum_i r_i(a_i)=S}\sum_i G_i(a_i),\qquad
S^*=\arg\max_{S\ \mathrm{reachable}}\frac{F(S)}{\widehat T(n,S)}.
$$

注意约束是总 Q **恰好等于 S**，不是小于等于 S。否则分母可能使用了并未实际执行的 Q。

令 `DP_i(s)` 为前 i 个请求恰好执行 s 行时的最大预测收益：

$$
DP_0(0)=0,\quad DP_0(s\ne0)=-\infty,\qquad
DP_i(s)=\max_{a\in A_i}\{DP_{i-1}(s-r_i(a))+G_i(a)\}.
$$

同时保存每个可达状态的父动作，得到 F(S)=DP_n(S) 后扫描所有可达且资源可行的 S，选择 J 最大的点，再回溯得到完整 offer 向量 `(q_1,...,q_n)`。无需枚举指数级的预算组合。TPF 可以不单调，Runtime 可以有台阶，不要求凸性或凹性。

以下为接口示意，需适配现有代码：

```python
def solve_dp(batch, tpf, timedb, limits, gain_policy):
    n = len(batch)
    menus = build_legal_action_menus(batch, limits)
    # 每个动作: offer, actual_rows, base_gain, adjusted_gain, resource_info
    menus = annotate_candidates(menus, tpf, gain_policy)
    if not minimum_resources_feasible(menus, limits):
        return admission_safe_fallback(batch, menus)

    dp = {0: 0.0}
    parents = []
    for menu in menus:
        nxt, parent = {}, {}
        for s, g in dp.items():
            for a in menu:
                z = s + a.actual_rows
                if z > limits.max_actual_rows:
                    continue
                v = g + a.adjusted_gain
                if z not in nxt or v > nxt[z]:
                    nxt[z] = v
                    parent[z] = (s, a)
        dp = nxt
        parents.append(parent)

    best = None
    for s, g in dp.items():
        est = timedb.lookup_or_interpolate(n, s)
        if not est.valid or est.ms <= 0:
            continue
        score = g / est.ms
        if best is None or score > best.score:
            best = CandidateTotal(s, score, est)
    if best is None:
        return safe_fallback(batch, menus)
    actions = backtrack(parents, best.s)
    # 这里还需校验完整 KV 租约、plan 以及其它实际资源约束。
    return validate_and_finalize(actions, batch, limits)
```

上述简化 DP 的正确性依赖于合法菜单已经独立满足单请求约束，且剩余共享约束只与总 Q 有关。如果额外后块 KV、encoder workspace 等共享资源需求不由 S 唯一决定，同一 S 可能有多个资源占用不同的向量。不能仅在回溯后发现不可行就宣称 DP 全局最优；第一版优先预留合法资源使 S 足以表征剩余约束，做不到则增加必要资源维度或保留 Pareto 状态，或明确退化为近似搜索并报告。强制非普通 decoder 操作按 §2.3 单独处理，不能让多次 forward 的收益免费进入单次 decoder 成本。

复杂度为 `O(n*k*S_max)`，k≤5（不含额外特殊动作）。若实际行数全为模型最小预算单位 u 的整数倍，可按 u 归一化，最大状态约为 16n，复杂度上界约 `80*n²`。例如 n=32、64、256 时，上界分别约 81,920、327,680、5,242,880 次转移（不是实际耗时）。若有尾部裁剪等非整倍数实际 Q，使用整数真实行数，或从每个请求最小行数出发，以所有可选动作行数差的最大公约数无损压缩；禁止直接四舍五入实际 Q。可用滚动数组计算收益、紧凑父指针回溯，并用 NumPy/C++ 加速。最初无需引入复杂求解器。

举例：三个请求 A/B/C 的档位均为 4/8/16；预测收益分别为 `[1,3,6]`、`[1,2,2.2]`、`[1,1.4,1.5]`。当 S=28 时，DP 选 `(16,8,4)`，收益为 9。若假设 TimeDB 在 S=24、36 时分别为 6、7.5 ms，插值获得 S=28 的 6.5 ms，该方案得分为 `9/6.5≈1.385` token-equivalent/ms。然后与其他所有可达 S 比较，不事先指定总预算或 GPU 饱和点。这些收益和耗时仅为算法演示。

#### D. DP 与贪心/资源价格法的分工

- 当前优先实现 `raw TPF + TimeDB interpolation + DP`，验证预测最优目标是否产生实际加速。若 DP 在线开销明显，先在已记录 batch 上作同输入参考，再用 §3.2 的跨档、多起点、可升可降贪心执行。
- 可选快速候选：资源价格 λ，逐请求独立选择 `argmax_a (G_i(a)-λ*r_i(a))`，扫描少量价格后按真实 TimeDB 比值选最好向量。只在 DP 证实有潜力、搜索开销成为瓶颈时尝试；离散非凸问题中它不保证找到 DP 最优。
- DP 与快速算法的预测 gap 在同一个 batch、同一个收益函数、同一个查表支持域内计算；否则不能归因于搜索。保留实际 scheduler wall time，避免 GPU 加速被 CPU 优化抵消。

### 10.4 MUD 感知收益建模：从即时 M2T 走向真实进展

第一版收益仍是现有连续化 TPF 预测，保留其真实单位并转换到共同决策周期；不要因为采用 DP 就立即改变收益目标。若 32 轮实验说明即时 M2T 与实际交付不一致，再修改收益模型，而不是盲目继续优化搜索器。

使用 §2.1 已核实的阶段和硬约束（U/D 互斥，M 可重叠）。候选收益调整为：

$$
\widetilde G_i(a)=G_i^{\rm TPF}(a)+\alpha h_U(x_i,a)+\beta h_D(x_i,a)+\gamma h_{close}(x_i,a).
$$

| 状态 | 候选收益/预算倾向（假设） | 首选诊断 |
|---|---|---|
| 冷态 M>0,U>0 | 若小 Q 导致反复初始化，奖励合法初始化进展；允许大档但不强制 | U 净下降、进入暖态所需轮数 |
| 暖态前中期 U=0,M>B/4 | 主要使用 TPF 边际收益，避免重复加权已有信息 | 实际 M2T 与预测排序 |
| 暖态后期 U=0,0<M≤B/4 | 若能更快收尾，可增加收尾倾向；否则不浪费大 Q | 块完成率、最后 MASK 和欠账持续轮数 |
| 无 MASK M=0 | 必要写回/验证不受零 M2T 阻止；可奖励减少欠账与结算进展 | D 净下降、晋升/提交、额外 F |
| 合法双块 | 区分后块临时 M2T 与最终提交；只有现有模型支持分块收益时才折扣 | 后块撤销、暂停恢复、真实兑现率 |

`h_U`、`h_D` 最初可以使用候选中实际选中的对应集合行数除以 valid（或采用已有可靠的预计净减少量）；两者不能简单从 offer 大小推导。写回后再次改写的行仍产生欠账。`h_close` 优先使用现有状态信息能够可靠判断的结算机会；若确有收尾概率数据可用，则使用预计完成概率，否则只记录轻量的可观测代理，不为此训练新模型。α/β/γ 为 token-equivalent 权重，均从 0 开始，按证据一次只启用一个项。额外代理值不计入实测 M2T 或 committed tokens。若基础 TPF 已含某种进展，避免重复奖励。阶段优先级不改变合法开块门控或模型采样语义。

也保留 §5.1 的轻量阶段感知贪心起点作为备选：在收益尚未修正前可先诊断不同阶段是否偏好不同初始预算。但对于精确 DP，单纯修改搜索起点不改变结果；如需使 DP 的资源倾向变化，必须修改合法菜单、约束或收益函数，其中非强制阶段偏好优先通过软收益表达。

### 10.5 最小验证和迭代协议（沿用 32 轮）

固定同一批目标并发与请求序列，先执行 LLaDA n=32/64 的 Native、Optimus 和 Ours，不增加外部 baseline。每条方法每次计量 32 个连续真实 decoder batch，预热及其他计时边界按 §6。不同算法独立推进真实状态，不逐轮重置，也不人为保证 n_actual 恒等于 n_target。

| 顺序 | 内部版本 | 目的 |
|---|---|---|
| 1 | raw TPF + interpolation + DP | 首先排除搜索局部最优，验证预测目标本身 |
| 2 | 同目标的贪心/价格法（仅在需要时） | 检查搜索代价能否下降，预测差距多大 |
| 3 | MUD-aware gain + DP | 如果发现即时收益短视，针对一个阶段修正目标后复测 |
| 4 | MUD-aware gain + 快速求解器（仅在需要时） | 保持已证实的收益，降低在线开销 |

并非要求四个版本全部运行：按失败原因推进；外部 baseline 结果在配置完全一致时复用。原文 §3.2 的贪心不再是唯一的首轮算法。首次没有优势不等于 No-Go，按以下优先级检查：

- **预测搜索问题**：同输入下贪心明显低于 DP；调整搜索器。
- **模型问题**：DP 预测好但实测 M2T/s 不好；对少数代表失败 batch 做同状态配对诊断，分别查看 TPF、TimeDB 插值、实际 Q 和附加调用，必要时定向补表。
- **目标问题**：实际 M2T/s 改善但 committed TPS 未改善；看 MUD、后块未兑现、初始化、欠账、结算和短窗口边界；修正一个代理收益或阶段倾向。
- **调度开销问题**：forward 改善但 wall TPS 下降；检查 DP、候选生成、查表和 plan 的 host 开销，优化实现。

每个实测 batch 继续使用 §6.5 原日志，补充 `solver`、`gain_policy`、`reachable_total_q_count`、`scored_total_q_count`、`selected_total_q`、`runtime_lookup_status`、`runtime_brackets`、`base_gain`、`adjusted_gain`、`dp_ms`、`solver_predicted_objective`、`fallback_reason` 等必要标量。若比较内部快速算法，额外记录相同输入下的 DP 预测得分和搜索 gap；无需全量保存 DP 表或 logits。

坚持以 `sum(committed_tokens)/sum(iteration_wall_time)` 为主要实际指标，M2T/s、预测值、真实时间、MUD 变化和 scheduler overhead 用来解释结果。短窗口可能存在未交付库存，按 §6.5 报告起止状态；若无法形成结论就用少量预登记窗口复验，不扩大成完整 benchmark suite。取得可重复优势并完成小规模质量检查后才扩展到其余代表 batch size 和真实负载。

**本次追加的最终实施原则：** Runtime 局部插值是明确采用的查询方案；DP 用于建立给定预测目标下的最优预算参考，并优先尝试直接用于 32 轮实验；MUD 感知收益是保留的迭代方向，而非已经验证的加速。原有贪心及阶段偏好保留，按证据择一使用。除上述算法追加外，不改变 Native / Optimus 两个 baseline、continuous batching 和 32 轮快速迭代协议。本文未执行 GPU 实验；具体 TimeDB 插值支持域、在线 DP 开销和收益权重仍需 Agent 实测确认。

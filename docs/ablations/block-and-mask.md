# 跨块开块与注意力掩码：早期 00/10/11 与后期 S/L/D

> 范围：本文整理已归档的跨块开块、注意力掩码、独立 OPEN32/直接 2B 与 dirty/延迟晋升证据；所有数值以链接的 CSV/JSON/回执为准。

## 0. 一句话结论

- 早期 `00/10/11` 是一次“同时改开块时机、选位顺序和预算”的三臂消融。`10` 把跨块实现成两块轮流拿名额，不能据此说跨块或掩码有害；`11` 的整块建立经常超过名义 q，属于超预算换质量；`q=2B` 三臂退化到同一路径。该矩阵已终止，不作为默认执行器。
- 块因果掩码本身在后期 2B 对照中有直接证据：开掩码后 LLaDA Q64 少付 1,654 次 forward、少算 54,075 个 decoder Q，质量 +1 题；Gemma Q512 与 replay 各少付 21 次与 62 次 forward，但质量各少 1 题（85/86、83/84）。因此只能写“更省”，质量方向不一致（LLaDA +1、Gemma −1），不能写“不更差”或稳定提质。
- 后期 `S/L/D` 把“是否提前开块”（S 不开）与“在何处开”（L 尾部、D 块边界）拆开，并把独立 OPEN32 单独计费。`L` 通常降低 TPF，TE 方向依档位不同（Gemma Q256 是少数上升）；`D` 在 LLaDA B 档只是标记已付的边界调用，在 Gemma Q32 复用 S。
- 直接 2B 是独立执行器：LLaDA Q64 为 68/90、TPF 6.470、TE 6.48%，低于 Flow W2 的 74/90、10.006、11.61%；Gemma Q512 为 84/90、TPF 21.776、TE 5.63%，质量追平 W2 但 TPF 更低。2B 不能由小档规则外推。
- dirty 清理和延迟晋升的共同约束是：上轮写入必须在新版本读出前付费；`dirty > q` 时分轮还清；头块编辑会使后继可复用状态失效。允许已付费 dirty 行参与 T2T 的开关在 90 题上质量 72→73、TPF 4.231→4.100，在 6 题上 6/6→5/6，均未成为默认。

## 1. 术语、指标与样本

| 术语 | 本文含义 | 注意 |
|---|---|---|
| `B` | 一个物理画布的行数：LLaDA 2.1 为 32，DiffusionGemma 为 256 | 小档 `q<B`，B 档 `q=B`，2B 档 `q=2B` |
| 跨块开块 | 头块还有未解 MASK 时，提前让下一物理块进入投影/采样 | 与“块内稀疏选 Q”不是同一变量 |
| 块因果掩码 | 块内双向；头块永不读后块；后块可读合法前块 KV | `live`/`snapshot` 是两种读版本；不是把前块整块屏蔽 |
| dirty | 已写出、但新版本尚未被 decoder 读到的 token/行 | 必须计入待刷新；不能跳过欠账继续采样 |
| 晋升 | 头块提交后，把已停放的后块状态转为可采样 | 头块编辑、EOS、上下文版本变化都会使旧状态失效 |
| `OPEN32` | 一次独立的 32 行 decoder forward，用来提前投影后块 | 同时计 F 和 decoder Q；Gemma 晋升后还要重建 |
| `00/10/11` | 早期跨块三臂：00 不开；10 稀疏跨块逐步建 KV；11 一次整块建立后再稀疏 | `q=2B` 三臂同路径 |
| `S/L/D` | 后期固定预算三臂：S 不提前开；L 尾部 OPEN32；D 块边界 OPEN32 | L/D 不是“更多预算”，OPEN 单独付费 |
| `C` | 先付清头块欠账，再在独立 OPEN32 上解码 | LLaDA Q8/Q16 的 C/L/S 配对 |
| 直接 2B | 固定 `q=2B`，两块物理画布同时驻留，后块尽早开，无 1/4 阈值 | 独立执行器，不等同于 FlowBlock W2 |

指标口径：

| 指标 | 定义 | 读表注意 |
|---|---|---|
| 质量 | 正确题数 / 样本数 | 90、66、30、6、3 不能混写 |
| 宏 TPF | 逐请求 `N_i/F_i` 的算术平均 | 不是 `sum(N)/sum(F)` |
| decoder TE | `sum(N)/sum(decoder_Q)` | 不含 encoder Q；Gemma 的 encoder F 仍计入 TPF |
| `N` | 最终交付的非特殊 token 数 | T2T 不重复计一个新 token |
| `F` | 生成阶段所有付费 forward：采样、刷新、验证、提交/编码、重建、OPEN | 不含纯 prompt prefill |
| `Q` | 实际 decoder 读取历史 KV 的行数 | 名义 q 不等于实际 Q；11 和 2B 会越档 |

样本与分片：

| 名称 | 规模 | 用途 |
|---|---:|---|
| frozen90 | 90 题（GSM8K/MATH500/HumanEval 各 30） | 正式对照；题号 0–89，seed 17000 起 |
| original30 / new60 | 30 / 60 | 同一批 90 题的互斥切片 |
| LLaDA 00/10/11 共同队列 | 66 题（30/26/10） | 15 个配置共同完成 index 0–65；不是完整 90 |
| Gemma 00/10/11 | 15 配置 × 90 = 1,350 条 | 完整 90 |
| LLaDA 00/10/11 | 997/1,350 条 | 余 353 条不补；只用共同 66 横比 |
| 机制筛查 | 6 题（index 7/13/25/33/55/71）或 3 题（0/10/20） | 只做淘汰/归因，不外推 90 |

## 2. 早期 00/10/11：一次改动三个变量

### 2.1 协议

早期合同只跑 `00`、`10`、`11`，覆盖 LLaDA 2.1 `B=32` 的 Q4/8/16/32/64 与 DiffusionGemma `B=256` 的 Q32/64/128/256/512。`q<2B` 与 `q=2B` 的行为不同：

| 当轮预算 | 00 | 10 | 11 |
|---|---|---|---|
| `q<2B` | 当前物理块内按需选 Q | 头块剩余 MASK ≤ 其有效生成位置 1/4 时允许跨块，后块按需逐步建 KV | 同一门槛，先完整投影后块全部有效行，再跨块稀疏选 Q |
| `q=2B` | 三组相同：下一块合法时，一次块因果 forward 全量刷新当前块与下一块 | 同 00 | 同 00；不额外收一次建块 forward |

三臂都保留块因果：块内双向，前块不读后块，后块读合法前文 KV。新生成/编辑位置按绝对地址立即发布并加入 dirty；后块连续前缀独立缓存。`q=2B` 的同一路径意味着三组数字相同，不能当作三次独立证据。

### 2.2 LLaDA 2.1：同一批 66 题

每格为 **正确数 / 宏 TPF / token efficiency (%)**。`00` 关闭常规跨块与提前整建；`10` 开启常规跨块；`11` 再开启后块整建。对照为实际 decoder Q 有硬上限的 OBS，不是原版名义窗口。

| 名义 Q | 00 | 10 | 11 | 对照 |
|---:|---|---|---|---|
| 4 | 13 / 1.095 / 26.67 | 12 / 1.379 / 34.42 | 30 / 1.495 / 28.31 | OBS：51 / 1.433 / 36.22 |
| 8 | 21 / 1.411 / 15.57 | 15 / 1.640 / 17.88 | 39 / 2.179 / 21.75 | OBS：53 / 2.323 / 26.45 |
| 16 | 42 / 2.266 / 13.51 | 22 / 2.292 / 10.55 | 46 / 3.107 / 16.78 | OBS：54 / 3.384 / 19.55 |
| 32 | 55 / 3.856 / 16.51 | 44 / 4.316 / 13.56 | 49 / 3.804 / 12.57 | 原生：56 / 5.248 / 15.31；Flow W1：55 / 6.438 / 17.83 |
| 64 | 54 / 5.091 / 6.15 | 同 00 | 同 00 | 三组路径相同，不是三份独立证据 |

原始表：[LLaDA 66 题与原 30 CSV](../../experiments/t2t/serving_slots/controls/llada21-ablation-stopped.csv)；完整复盘：[BLOCK_ABLATION_POSTMORTEM.md](../../experiments/t2t/serving_slots/BLOCK_ABLATION_POSTMORTEM.md)。

### 2.3 DiffusionGemma：完整 90 题

每格为 **正确 /90 · 宏 TPF · TE**。原始 15 个配置 × 90 题共 1,350 条；下表取五个固定档。

| Q | 00 | 10 | 11 | 参考 |
|---:|---|---|---|---|
| 32 | 86 · 4.6048 · 13.46% | 79 · 4.3869 · 12.20% | 83 · 4.1005 · 10.68% | IBS capped：79 · 6.840 · 19.33% |
| 64 | 80 · 7.8725 · 12.33% | 80 · 7.6226 · 11.58% | 84 · 7.2123 · 10.27% | IBS capped：81 · 11.050 · 17.65% |
| 128 | 83 · 12.6210 · 10.97% | 83 · 12.6260 · 10.62% | 82 · 12.2737 · 9.76% | IBS capped：79 · 16.408 · 14.69% |
| 256 | 81 · 17.9660 · 9.50% | 81 · 18.2143 · 9.07% | 79 · 17.5662 · 8.64% | 原生 Q256：85 · 25.510 · 8.77%；IBS capped：79 · 23.656 · 11.10% |
| 512 | 82 · 21.6673 · 5.48% | 82 · 21.6673 · 5.48% | 82 · 21.6673 · 5.48% | 三组同路径；Flow W2：84 · 25.390 · 4.51% |

原始表：[Gemma 15 配置 × 90 CSV](../../experiments/t2t/serving_slots/controls/block-ablation-gemma-v1.csv)。

### 2.4 读数与终止原因

1. **`10` 不是纯跨块变量。** LLaDA Q16 的 `00→10` 是 42→22 题，TPF 只从 2.266 到 2.292；实现同时改变开块时机、两块选位顺序和推进速度。不能据此说跨块本身有害，更不能说因果掩码有害——掩码在这三臂不是实验变量。
2. **`11` 的整块建立经常超预算。** LLaDA Q4/8/16 的峰值 decoder Q 为 32，超过档位的 forward 次数分别为 1,292 / 1,232 / 1,071；相对硬上限 OBS，Q8 救 0 丢 14，Q16 救 3 丢 11。它是在固定档之外用额外计算换质量，不是同硬预算胜出。
3. **`00` 不是原生。** LLaDA 新路径在块无 MASK、待刷新清空、该覆盖的行已覆盖时退休，没有旧版本全块终检或独立 commit；Gemma 的 Q32 `00` 则有 7,139 次 decoder forward 中 1,638 次只清待刷新位置、1,392 次终检，共 42.4%。`00` 的差距不能直接归因于“没有跨块”。
4. **`q=2B` 退化。** LLaDA Q64 与 Gemma Q512 三组数字逐位相同，因为 `_ablation_plan` 在 `q==2B` 一律走 dense_joint。该端点只能当共同端点，不能估计 `10−00` 或 `11−10`。
5. **终止决定。** 多个有直接对照的档位被同预算 OBS/IBS/Flow 超过；该矩阵不补齐，不作为默认执行器。原始复盘明确保留“真实稀疏 Q、块间因果掩码、尾部用余量处理后块”作为未否定方向。[复盘](../../experiments/t2t/serving_slots/BLOCK_ABLATION_POSTMORTEM.md)

### 2.5 早期 00/10/11 与后期 S/L/D 的分界

| 维度 | 早期 00/10/11 | 后期 S/L/D |
|---|---|---|
| 要回答的问题 | 同时改开块时机、两块选位和预算后，能否在同档胜出 | 分开问：是否提前开、在何处开、OPEN 值不值 |
| 开块臂 | 00 不开；10 稀疏跨块；11 一次整块 | S 不开；L 尾部 OPEN32；D 边界 OPEN32 |
| 预算/计费 | 11 可超过名义 q（q<B 峰值 32）；三臂不单独计 OPEN | OPEN32 单独计 F/Q；D 可复用已付边界调用 |
| 2B | 三臂在 q=2B 退化到同一 dense_joint | 直接 2B 独立执行器，单独对照 W2 |
| 样本 | Gemma 90；LLaDA 共同 66 | 90；B/2B 的 parent 单独合格 |
| 结论 | 终止；不作为默认 | S 作主对照；L/D 多为取舍；LLaDA 2B 不及 W2，Gemma 2B 质量追平但 TPF 更低 |

因此，读后期 S/L/D 时不要用早期 00/10/11 的差值当机制效应；两者回答的是不同问题。00/10/11 的“跨块”实现混杂了选位与预算，S/L/D 才把 OPEN 与开块时机拆开。

## 3. 注意力掩码

### 3.1 可见性合同

- Q 之间没有直接注意力边；按未压缩的物理 block ID 建 mask。
- 块内双向；头块永远不读后块；后块可读合法的前块 KV 与已提交上下文。
- 后块不能读“本次 forward 结束才采样得到的新 token”；联合 forward 必须注明后块读的是哪一种版本：

| 读版本 | 后块 Q 读到什么 | 前块/本块 |
|---|---|---|
| `live` | 前块本层本轮重算位置的**新 K/V** | 前块 Q 与本块仍读本轮更新 |
| `snapshot` | 同一地址只读**轮初旧 K/V** | 前块 Q 与本块仍读本轮更新；不是屏蔽前块 |

同一地址不重复；未初始化的前块地址不可见。
- 一层内冻结输入、位置、RNG、mask 和可见地址后，扰动后块值不应改变前块输出；扰动前块本轮 K/V 只应影响 `live` 的后块；扰动前块旧 K/V 应验证 `snapshot` 路径。
- 00/10/11 三臂都保留上述块因果，因此这组实验不能用于“开/关掩码”的因果结论；开/关对照在后期 2B 与 replay 证据中单独测量。

合同与实现细节见 [fixed-family.md](../fixed-family.md)；LLaDA 2B 的前/后块扰动与 MoE 反事实见 [full2b_A2_RESULTS.md](../../experiments/t2t/serving_slots/ordered_p/full2b_A2_RESULTS.md)。

### 3.2 mask on/off 配对

`offer_mask_inventory.md` 只把“有可见跨块机会且两臂齐全”的行计为对照；`not_computable_no_visible_opportunity` 不是零效应。下表为 **质量（on/off，Δ=on−off）· 宏 TPF（on/off，Δ）· TE（on/off，Δpp）· F（on/off）· decoder Q（on/off）**。

| 配对 | 队列 | 暴露题 | 质量（on/off） | Δ质量 | 宏 TPF | TE | F | decoder Q |
|---|---|---:|---|---|---|---|---:|---:|
| Gemma Q512 | full90 | 70 | 85/86 | **−1** | 26.415 / 26.073（+0.342） | 8.32% / 7.72%（+0.60） | 1,347 / 1,368 | 380,007 / 405,026 |
| Gemma replay | full90 | 36 | 83/84 | **−1** | 19.117 / 18.751（+0.366） | 9.47% / 9.09%（+0.38） | 1,804 / 1,866 | 333,797 / 349,552 |
| LLaDA Q64 progress80 | full90 | 90 | 73/72 | **+1** | 6.561 / 5.932（+0.629） | 13.79% / 11.76%（+2.03） | 7,178 / 8,832 | 296,168 / 350,243 |

原始表：[offer_mask_inventory.md](../../experiments/t2t/serving_slots/controls/offer_mask_inventory.md)、[CSV](../../experiments/t2t/serving_slots/controls/offer_mask_inventory.csv)。LLaDA Q64 的分层 TPF 差与质量区间分析另见 [cross_block_deepseek.md](../../experiments/t2t/serving_slots/design_race/cross_block_deepseek.md) §3.2：TPF 差 +0.629，配对 95% 区间 [+0.322, +0.935]；质量 +1 题、区间跨零。该文档是设计提案，区间只作读数辅助，不是新的 90 题推理。

**能写到什么程度：** 开掩码更省 forward 和 decoder Q；质量方向不一致：LLaDA Q64 为 +1（73/72），Gemma Q512 与 replay 各为 −1（85/86、83/84）。Gemma 两处是真实各少一题，不能写成“不更差”；LLaDA 的 +1 也不能外推到 Gemma。掩码跨块读只在跨块实际发生时有定义：Q≤B 但仍单块时才不适用（不是零效应）；Gemma Q32–256、LLaDA Q4–32 的固定单块臂属于这种情况。

### 3.3 Optimus OBS 掩码：另一条历史线

这是 Optimus OBS 上的“原生 B32 块间自回归掩码”，不是统一执行器的 00/10/11 或 S/L/D。只在 LLaDA 2.1 与 SDAR-8B 上测过，Gemma 未测；每组 30 题，窗口全程固定，Q 是实际请求行。数值为 **宏 TPF · TE · 质量**，差值为 OBS+B32 减原 OBS。

| 模型 | 窗口 | 原 OBS | OBS+B32 | Δ TPF | Δ 效率 | Δ 正确 |
|---|---:|---|---|---:|---:|---:|
| LLaDA 2.1 | 4 | 1.541 · 35.98% · 22/30 | 1.519 · 36.17% · 23/30 | -0.022 | +0.19 pp | +1 |
| LLaDA 2.1 | 8 | 2.337 · 26.84% · 21/30 | 2.328 · 26.82% · 21/30 | -0.008 | -0.03 pp | 0 |
| LLaDA 2.1 | 16 | 3.395 · 17.56% · 24/30 | 3.276 · 15.50% · 22/30 | -0.119 | -2.06 pp | -2 |
| LLaDA 2.1 | 32 | 4.179 · 9.17% · 21/30 | 4.430 · 9.63% · 25/30 | +0.251 | +0.46 pp | +4 |
| SDAR-8B | 4 | 1.461 · 39.35% · 21/30 | 1.457 · 37.85% · 24/30 | -0.004 | -1.50 pp | +3 |
| SDAR-8B | 8 | 2.175 · 28.61% · 25/30 | 2.157 · 27.91% · 25/30 | -0.019 | -0.70 pp | 0 |
| SDAR-8B | 16 | 3.044 · 21.21% · 23/30 | 2.713 · 17.18% · 24/30 | -0.331 | -4.03 pp | +1 |
| SDAR-8B | 32 | 3.393 · 11.52% · 22/30 | 3.273 · 10.58% · 23/30 | -0.120 | -0.94 pp | +1 |

原始表：[optimus-masked-obs/README.md](../../experiments/optimus-masked-obs/README.md)、[summary.csv](../../experiments/optimus-masked-obs/summary.csv)、[comparisons.csv](../../experiments/optimus-masked-obs/comparisons.csv)。该页同时提醒：历史图用请求行 `N/Q`，后续 Serving 用 `N/physical_Q`；LLaDA 窗口 32 开掩码是 9.56% 物理行，而非 9.63% 请求行。不要把两套效率口径直接拼表。

### 3.4 掩码证据的边界

- 00/10/11 的掩码是常量，不是变量；不能用它判断“掩码有害/有益”。
- 掩码跨块读只在跨块实际发生时有定义；Q≤B 但仍单块时才不适用（不是零效应）。
- 掩码开/关的质量变化很小且方向不一（LLaDA +1、Gemma −1），不同执行器、不同 parent 不能合并；开掩码的主要可复现收益是少付 forward / Q。
- 联合 forward 的 `live` 与 `snapshot` 是读版本语义，不是两种 attention mask；不要把 `snapshot` 写成“屏蔽前块”。

## 4. 提前开块、独立 OPEN32 与直接 2B

### 4.1 S/L/D/C/直接 2B 的定义

| 记号 | 是否提前开块 | 开在哪里 | 额外计算 | 典型用途 |
|---|---|---|---|---|
| `S` | 否 | — | 无 OPEN | 小档四比例消融；固定 p 后的主对照 |
| `L` | 是 | 头块尾部（Gemma Q256 为 1–64 个 MASK 剩余时） | 独立 32 行 OPEN，晋升后重建 | 尾部提前开的收益/代价 |
| `D` | 是 | 物理块边界（前块提交后第一次普通调用；Gemma 在 encoder commit 后） | 独立 32 行 OPEN；若原调用已付则复用 | 隔离“开块时机” |
| `C` | 是 | 同一尾部信号 | 先付清头块欠账，再在 OPEN32 上解码 | LLaDA Q8/Q16 的欠账对照 |
| 直接 2B | 是 | 后继一存在就开，无 1/4 阈值 | 两块全行 dense_joint | 独立 2B 执行器，不是小档外推 |

协议要点：

- 小档 `S` 的四比例（0、1/8、1/4、3/8）先在禁止提前开块的模式下扫；选定 `p` 后才做 S/L/D。Gemma 固定 `p=1/4`，LLaDA 主用 `p=1/8`；S/L/D 不再重新搜 share。
- `L` 的 OPEN32 是独立 forward，计入 F 和 decoder Q；Gemma 后继晋升后还要在新 encoder 上下文下重建这 32 行。
- `D` 在 LLaDA B 档只是给已存在的边界调用贴标签，不是额外 forward；在 Gemma Q32 复用 S。B 档的 S/L/D 使用单独合格的 parent，不能与小档阈值互相外推。
- 直接 2B 的两块同时驻留，后继尽早开；它与 FlowBlock W2 不是同一执行器，也不把 W2 的 spawn 阈值搬过来。

### 4.2 LLaDA 2.1：小档、B 档与 2B

小档与 B 档（每格 **正确 /90 · 宏 TPF · TE**；B 档的 S/L/D 用强 Flow W1 parent）：

| 档位 | S | L（尾部 OPEN） | D（边界 OPEN） | C（先刷新再 OPEN） |
|---|---:|---:|---:|---:|
| Q4（小） | 73 · 1.590 · 40.29% | 38 · 1.399 · 24.57% | 70 · 2.028 · 34.55% | 47 · 1.495 · 25.13% |
| Q8（小） | 76 · 2.578 · 33.38% | 42 · 2.310 · 21.02% | 72 · 3.127 · 29.13% | 50 · 2.421 · 21.42% |
| Q16（小） | 77 · 3.705 · 24.81% | 50 · 3.662 · 17.26% | 72 · 4.280 · 23.61% | 61 · 3.772 · 17.43% |
| Q32（B） | 79 · 7.176 · 17.70% | 72 · 6.202 · 14.74% | 79 · 7.176 · 17.70%（复用 S） | — |

2B 与独立参照：

| 臂 | 正确 /90 | 宏 TPF | TE | 说明 |
|---|---:|---:|---:|---|
| 直接 2B Q64 | 68 | 6.469736 | 6.478951% | 修正 MoE isolation 后的正式因果结果 |
| 直接 2B 朴素诊断 | 66 | 6.476490 | 6.333070% | 无 MoE wrapper，只作诊断 |
| FlowBlock W2 | 74 | 10.006237 | 11.606465% | 不同执行器 |
| Q64 无第二 fallback | 71 | 7.619 | 7.82% | 同 H800 对照 |
| Q64 stock fallback | 62 | 7.099 | 6.58% | 同 H800 对照 |
| Q64 writeback T2T | 73 | 7.726 | 8.16% | 与无 T2T 的 71 / 7.619 / 7.82% 配对 |

原始表：[matrix.csv](../../experiments/t2t/serving_slots/ordered_p/paired_results/matrix.csv)、[paired_results/README.md](../../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)、[LLaDA Q64 直接 2B 结果](../../experiments/t2t/serving_slots/ordered_p/full2b_A2_RESULTS.md)、[2B 证据](../../experiments/t2t/serving_slots/ordered_p/full2b_EVIDENCE.md)、[2B 合同](../../experiments/t2t/serving_slots/ordered_p/full2b_README.md)。

读数：

- 小档 `L` 的质量与 TPF 都明显低于 `S`；`D` 的质量接近但略低于 `S`（Q4 70/90 对 73/90，Q8 72/90 对 76/90，Q16 72/90 对 77/90），TPF 反而更高；OPEN32 仍计费。
- B 档 `L` 比 `S` 少 7 题、TPF 低 0.974；`D` 与 `S` 数字完全相同，因为 LLaDA 的 D 只标记已付的边界调用。
- 直接 2B 的 68/90、6.470、6.48% 全面低于 W2 的 74/90、10.006、11.61%；修正 MoE 后仍比 W2 少 6 题、TPF 低 3.537、TE 低 5.13 pp。2B 并发不是默认高档。

### 4.3 DiffusionGemma：小档、B 档与 2B

小档与 B 档（每格 **正确 /90 · 宏 TPF · TE**）：

| 档位 | S p=1/4 | L（尾部 OPEN） | D（边界 OPEN） | 备注 |
|---|---:|---:|---:|---|
| Q32（小） | 83 · 4.846 · 15.53% | 83 · 4.690 · 14.60% | 83 · 4.846 · 15.53% | D 复用 S；无第二次 D90 |
| Q64（小） | 85 · 8.068 · 13.48% | 84 · 7.686 · 12.48% | 83 · 8.094 · 13.53% | D 同卡 58/90 跨边界，83 次边界调用；D 独对 2、S 独对 4 |
| Q128（小） | 88 · 13.047 · 11.97% | 86 · 12.400 · 11.18% | 86 · 12.727 · 11.57% | D 同卡 55/90 跨边界，77 次边界调用；D 独对 0、S 独对 2 |
| Q256（B，固定 S） | 83 · 24.252 · 8.69% | 83 · 22.676 · 8.97% | 83 · 23.520 · 9.02% | L 用同一小档 sampler，OPEN32 + 晋升重建 |
| Q256（B，at-B parent） | 84 · 25.829 · 9.25% | 84 · 23.582 · 9.08% | — | 单独合格的原生 argmax parent，不能与小档 S 合并 |

2B 与参照：

| 臂 | 正确 /90 | 宏 TPF | TE | 说明 |
|---|---:|---:|---:|---|
| 直接 2B Q512 | 84 | 21.775588 | 5.631232% | 1,586 F、574,670 decoder Q；两块全行、无阈值 |
| FlowBlock W2 | 84 | 25.390073 | 4.508833% | 1,494 F、720,896 decoder Q |
| S p=1/4 Q512 | 84 | 25.343824 | 4.983619% | 两次整块因果画布、无 OPEN grant；与直接 2B 不是同一臂 |
| 原生 Q256 | 85 | 25.510006 | 9.306136% | 单块参照 |
| IBS capped Q256 | 79 | 23.655899 | 11.095793% | 单块硬限额参照 |

原始表：[gemma_full2b_report/README.md](../../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/README.md)、[cohorts.csv](../../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/cohorts.csv)、[Q256 OPEN 明细](../../experiments/t2t/serving_slots/ordered_p/gemma_q256_open.md)、[matrix.csv](../../experiments/t2t/serving_slots/ordered_p/paired_results/matrix.csv)。

读数：

- Q256 的 S 与 L 质量相同（83/90），L 的宏 TPF 从 24.252 降到 22.676，TE 从 8.688% 升到 8.968%。S 计 1,520 次生成 forward、368,384 个 decoder 行、32,006 个交付 token；L 为 1,598、354,144、31,761。L 少了 75 次全宽 decoder 调用、少 2 次 encoder，但新增 78 次 OPEN 与 77 次重建，并丢弃 1 个已开后继；43 条输出序列改变。TE 上升不能写成 forward 变少。
- Q64/Q128 的 D 与 S 同卡：D 没有稳定质量优势（Q64 D 独对 2、S 独对 4；Q128 D 独对 0、S 独对 2）。
- 直接 2B 与 W2 质量都是 84/90，但直接 2B 多 92 次 forward（1,586 vs 1,494），宏 TPF 低 3.614；它少算 146,226 个 decoder 行，池化 TE 高 1.1224 pp。两个指标方向相反，不能只报一个。
- Q512 的 S p=1/4 与直接 2B 都是“两块”，但数字不同（25.344 vs 21.776），说明执行器/调度不同；不能把二者当同一结果的重复测量。

### 4.4 OPEN 成本的会计诊断

`paired_results/README.md` 明确：把 OPEN 从每个请求的分母中删掉只是账面诊断，不是“删掉 OPEN 后算法会得到什么质量”。下表为 **S TPF · L TPF · L 免早期 OPEN · L 免全部 OPEN 与重建**：

| 对照（90 题） | S | L | L 免早期 OPEN | L 免全部 OPEN/重建 |
|---|---:|---:|---:|---:|
| LLaDA Q32（强 W1） | 7.176 | 6.202 | 6.728 | 6.728 |
| Gemma Q256（S at B） | 25.829 | 23.582 | 24.521 | 25.558 |
| Gemma Q64（S p=1/4） | 8.068 | 7.686 | 7.802 | 8.006 |
| Gemma Q128（S p=1/4） | 13.047 | 12.400 | 12.706 | 13.125 |
| LLaDA Q4（S p=1/8） | 1.590 | 1.399 | 1.459 | 1.469 |
| LLaDA Q8（S p=1/8） | 2.578 | 2.310 | 2.468 | 2.519 |
| LLaDA Q16（S p=1/8） | 3.705 | 3.662 | 4.000 | 4.258 |

原始表：[open-cost-diagnostic.json](../../experiments/t2t/serving_slots/ordered_p/paired_results/open-cost-diagnostic.json)。读法：即使把 OPEN 全部免掉，也不是每个请求都回到 S；L 还改变了后续轨迹。该表不能用作“删除 OPEN 的收益”。

## 5. dirty 清理与延迟晋升

### 5.1 dirty 的硬约束

- 新采样/编辑的位置按绝对地址立即发布并加入 dirty；下一次 decoder 读到该地址前必须付费刷新。
- 当轮 q 不够付清全部 dirty 时，只能分轮还清；不能跳过欠账继续采样。
- 降档不清后块缓存、前缀、RNG 或未付 dirty；上轮已写 token 即使属于停放的后块也必须付费。
- 头块编辑、EOS、上下文版本变化都会使后继旧状态失效；Gemma 的 encoder 已提交上下文与 decoder 未提交 canvas KV 必须分开记，不能把 decoder bank 当 encoder KV。

来源：[fixed-family.md](../fixed-family.md) 的“固定档验收”与“顺序”部分、[Gemma encoder/decoder 说明](../../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/README.md)。

### 5.2 已付费 dirty 行参与编辑

两个开关都允许“已投影、已付费但尚未接受的 dirty 行”参与 T2T/采样；它们都不是默认。

| 实验 | 样本 | 对照 → 处理 | 质量 | 宏 TPF | TE | F | decoder Q |
|---|---|---:|---|---:|---:|---:|---:|
| LLaDA Q16 paid dirty edit | 90 题同卡；独立 84 | 刷新但不编辑 → 允许编辑 | 72 → 73（84 题：67 → 67） | 4.231 → 4.100 | 28.13% → 26.40% | +1,442 | +17,789 |
| LLaDA Q4 paid dirty edit | 6 题（H0） | 对照 → 编辑 | 6/6 → 5/6 | 1.674758 → 1.656190 | 42.97% → 42.60% | 890 → 865 | 3,419 → 3,319 |

Q16 的 48 个请求触发 143 次编辑；独立 84 题质量不变（67→67），说明 +1 只出现在部分题。Q4 的六题中编辑臂少用 25 次 forward、少算 100 个 Q，但丢 1 题；不能把“少算”单独写成收益。原始件：[Q16 90 题 JSON](../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-paid-dirty-edit90.json)、[Q4 六题 JSON](../../experiments/t2t/serving_slots/controls/frontier-window/llada-q4-paid-dirty-edit-six.json)。

### 5.3 原生写回否决：没有选中 MASK 时是否允许编辑 dirty

`llada-ibs4-no-mask-write` 在 6 对冻结题上只改一个条件：当本次 forward 没有任何被选中的未解 MASK 时，阻止原生 T2T 编辑已付费 dirty 行；不改选位、付款、其他编辑、前缀或终止规则。结果：

| 指标 | keep | block |
|---|---:|---:|
| 正确 | 5/5 | 5/5 |
| N | 1,362 | 1,380 |
| F | 926 | 1,014 |
| decoder Q | 3,582 | 3,921 |
| 宏 TPF | 1.5055 | 1.4432 |
| 池化 TE | 38.02% | 35.20% |

只有 index 13 首次出现不同写入；其余 5 对输出 IDs 完全一致。block 多用 88 次 forward、339 个 Q，全部来自这一题；12 个请求都正常 EOS，无未付欠账。该实验是归因，不是 90 题估计。[原始说明](../../experiments/t2t/serving_slots/controls/llada-ibs4-no-mask-write/README.md)

### 5.4 纯排水后的 MASK 席交换

`gemma-factors/q128-post-drain-mask` 在 A800 A3 的 6 题上，把“纯写回后的空前缀席”与“MASK 席”交换；parent 是 `dense_stop_joint_verified_eos`，不是 paid IBS。结果：

| 臂 | 正确 | N | decoder F | encoder F | 总 F | decoder Q | 宏 TPF | 池化 TE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bare | 6/6 | 1,420 | 117 | 3 | 120 | 12,451 | 12.160 | 11.40% |
| No-op | 6/6 | 1,420 | 117 | 3 | 120 | 12,451 | 12.160 | 11.40% |
| Treatment | 5/6 | 1,363 | 102 | 1 | 103 | 10,756 | 13.763 | 12.67% |

处理臂少 17 次生成 forward、少 1,695 个 decoder 行，但在 index 25 丢 1 题、没有救回；5 个请求输出 IDs 改变。决定是保留为六题 trade-off，不扩大、不启用。[原始说明](../../experiments/t2t/serving_slots/controls/gemma-factors/q128-post-drain-mask/README.md)、[receipt.json](../../experiments/t2t/serving_slots/controls/gemma-factors/q128-post-drain-mask/receipt.json)。

### 5.5 延迟晋升：什么时候可以把后块状态转正

`flow-writeback` 的只读回放给出每个档位的“首次可晋升”机会，并区分“之后确实晋升且头块没有编辑”的情况：

| 模型 | q | 候选块 | 之后晋升且头块无编辑 | 涉及请求 | 这些块上的空余 Q |
|---|---:|---:|---:|---:|---:|
| LLaDA | 4 | 982 | 933 | 90 | 2,163 |
| LLaDA | 8 | 1,120 | 1,062 | 90 | 5,294 |
| LLaDA | 16 | 1,183 | 1,122 | 89 | 12,077 |
| LLaDA | 32 | 1,175 | 1,100 | 89 | 24,779 |
| Gemma | 32 | 175 | 92 | 53 | 2,106 |
| Gemma | 64 | 175 | 89 | 58 | 4,200 |
| Gemma | 128 | 164 | 78 | 57 | 7,708 |
| Gemma | 256 | 165 | 82 | 58 | 15,073 |

关键限制：

- 这些空余 Q 只是后继第一次实际 IBS 调用行集的**真子集**；没有一个案例能覆盖整次后继调用。Gemma 还会插入一次 encoder，因此这里只数行地址，不是“可复用 KV”的证据。
- 头块在触发到晋升之间发生编辑的块不能静默复用；旧状态失效，必须重建/复核。`flow-writeback` 的晋升谓词在上下文版本缺失、请求结束、头块未退休或头块改变时 fail closed。
- `one-call-sensitivity.json` 的“每次干净边界删掉一次后继调用”的 TPF 只是算术上界：LLaDA Q4 1.395→1.441、Q8 2.364→2.500、Q16 3.375→3.696、Q32 4.495→5.190；Gemma Q32 6.840→6.918、Q64 11.050→11.276、Q128 16.408→16.874、Q256 23.656→24.716。它不是推理结果，也没有删除头块付款。
- 直接 2B 是相反端点：后继一存在就开，没有 1/4 阈值；两块全行 dense_joint。它不能用来证明“延迟晋升”或“尾部 OPEN”的收益，二者是不同执行器。

来源：[flow-writeback/README.md](../../experiments/t2t/serving_slots/controls/flow-writeback/README.md)、[boundary-sensitivity.md](../../experiments/t2t/serving_slots/controls/flow-writeback/boundary-sensitivity.md)、[one-call-sensitivity.json](../../experiments/t2t/serving_slots/controls/flow-writeback/one-call-sensitivity.json)。

## 6. 覆盖矩阵

下表的“有”指该模型/档位有已提交的正式或机制证据；“Q≤B 仍单块”指该档固定臂没有跨块读，因此掩码 on/off 不适用（不是零效应）；“仅筛查”指 6 题或 3 题，不外推 90。

| 模型 | 档位 | 00/10/11 | mask on/off | S/L/D | 直接 2B | dirty/延迟晋升 |
|---|---|---|---|---|---|---|
| LLaDA 2.1 | 小档 Q4/8/16 | 66 题（Q4/8/16） | Q≤B 仍单块 → 不适用 | 90 题 S/L/D/C | — | Q4 6 题；Q16 90 题；IBS4(Q4) 6 题；flow-writeback Q4/8/16 回放 |
| LLaDA 2.1 | B 档 Q32 | 66 题 | Q≤B 仍单块 → 不适用 | 90 题 S/L/D | — | flow-writeback Q32 回放 |
| LLaDA 2.1 | 2B 档 Q64 | 66 题（三臂同路径） | Q64 progress80 90 题 | 90 题 S 族 + 90 题直接 2B | 90 题 | —（flow-writeback 只到 Q32） |
| DiffusionGemma | 小档 Q32/64/128 | 90 题 | Q≤B 仍单块 → 不适用 | 90 题 S/L/D | — | Q128 post-drain 6 题；flow-writeback Q32/64/128 回放 |
| DiffusionGemma | B 档 Q256 | 90 题 | Q≤B 仍单块 → 不适用 | 90 题 S/L/D + at-B S/L | — | flow-writeback Q256 回放 |
| DiffusionGemma | 2B 档 Q512 | 90 题（三臂同路径） | Q512 90 题 | 90 题 S p=1/4 + 90 题直接 2B | 90 题 | —（flow-writeback 只到 Q256） |

注意：LLaDA 00/10/11 的 66 题不是完整 90；Gemma 00/10/11 是完整 90。`S` 四比例小档网格在 Gemma 上核完 1,080 条（4 share × 3 档 × 90）；LLaDA 的小档四比例也在同一批 90 上跑过，但本文只引用矩阵中齐全的格子。S/L/D 的 90 题与 00/10/11 的 66 题不能拼成同一个 90 题结论。

## 7. 协议与硬件限制

- **题目、seed、长度**：frozen90 的 index、task_id、seed、prompt、输入摘要固定；cap 2048，batch one；失败和触及长度上限的请求保留，不换题、不剔除。原 30 与新 60 是互斥切片；新增 60 不是盲测。
- **硬件**：早期复盘只记录 n164 两张实验卡并归还 holder，CSV 未写卡号。后期 S/L/D 使用 H0/H4 与 A0–A3 分片；Gemma Q512 直接 2B 的原始件在 A0，LLaDA Q64 直接 2B 在 A2（A800），Q128 post-drain 在 A800 A3，IBS4 no-mask-write 在 H4。只有文档明确写“同卡”的配对才能作同卡归因；跨机结果只作描述。
- **名义 q 与实际 Q**：`11` 在 q<B 时可能一次投影整块，峰值 32，超过名义 q；C/D 的峰值至少 B；直接 2B 两块全行。与硬限额 IBS/OBS 比较时必须按实际 Q/峰值分表，不能把“常规 q + 建块 B”写成同硬预算。
- **指标**：宏 TPF 是逐题比值平均，不是总比值；TE 的池化分母是 decoder Q，不含 encoder Q，但 TPF 的 F 含 Gemma encoder。历史 Optimus 表还有请求行 `N/Q` 与物理行 `N/physical_Q` 两种效率，不能混用。
- **00 不是原生**：LLaDA 00 的退休语义与原生块终检不同；Gemma 00 有大量纯刷新和终检。00/10/11 的差不能单独归因于跨块、掩码、T2T 或前缀重算。
- **证据边界**：6 题筛查、3 题 CPU 先导、66 题 LLaDA 00/10/11 都不是 90 题正式成绩；C/D 的“整块建立”不声称与逐批建立 KV 数值等价；直接 2B 不声称与 FlowBlock W2 采样/提交等价；所有结论都不含墙钟时延。
- **证据边界**：本页不包含新的 00/10/11 矩阵、LLaDA 余 353 条或 90 题重跑；只引用已归档结果。

## 8. 证据索引

早期 00/10/11：

- [BLOCK_ABLATION_POSTMORTEM.md](../../experiments/t2t/serving_slots/BLOCK_ABLATION_POSTMORTEM.md)：终止决定、机制与边界。
- [Gemma 15 配置 × 90 CSV](../../experiments/t2t/serving_slots/controls/block-ablation-gemma-v1.csv)：1,350 条；00/10/11 × Q32/64/128/256/512。
- [LLaDA 66 题与原 30 CSV](../../experiments/t2t/serving_slots/controls/llada21-ablation-stopped.csv)：997/1,350 条；共同 66 题。
- [fixed-family.md](../fixed-family.md)：00/10/11 合同、q=2B 退化、可见性合同。

掩码：

- [offer_mask_inventory.md](../../experiments/t2t/serving_slots/controls/offer_mask_inventory.md) / [CSV](../../experiments/t2t/serving_slots/controls/offer_mask_inventory.csv)：mask on/off 配对、Q≤B 仍单块时的不可测说明。
- [optimus-masked-obs/README.md](../../experiments/optimus-masked-obs/README.md)：LLaDA 2.1 / SDAR 的 OBS+B32，30 题 × 4 窗口。
- [optimus summary.csv](../../experiments/optimus-masked-obs/summary.csv) / [comparisons.csv](../../experiments/optimus-masked-obs/comparisons.csv)。
- [cross_block_deepseek.md](../../experiments/t2t/serving_slots/design_race/cross_block_deepseek.md)：掩码差值的配对区间分析（设计提案，不是新推理）。

提前开块 / OPEN32 / 2B：

- [paired_results/README.md](../../experiments/t2t/serving_slots/ordered_p/paired_results/README.md)：S/L/D 定义、B 档 parent、OPEN 成本诊断。
- [matrix.csv](../../experiments/t2t/serving_slots/ordered_p/paired_results/matrix.csv)：逐档原始数值。
- [open-cost-diagnostic.json](../../experiments/t2t/serving_slots/ordered_p/paired_results/open-cost-diagnostic.json)。
- [gemma_q256_open.md](../../experiments/t2t/serving_slots/ordered_p/gemma_q256_open.md)：Q256 S/L 的 90 题配对与 56/34 复用说明。
- [gemma_full2b_report/README.md](../../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/README.md) / [cohorts.csv](../../experiments/t2t/serving_slots/ordered_p/gemma_full2b_report/cohorts.csv)：Q512 直接 2B 与 W2。
- [full2b_A2_RESULTS.md](../../experiments/t2t/serving_slots/ordered_p/full2b_A2_RESULTS.md) / [full2b_EVIDENCE.md](../../experiments/t2t/serving_slots/ordered_p/full2b_EVIDENCE.md) / [full2b_README.md](../../experiments/t2t/serving_slots/ordered_p/full2b_README.md)：LLaDA Q64 直接 2B、MoE isolation、W2 对照。
- [llada_boundary32.md](../../experiments/t2t/serving_slots/ordered_p/llada_boundary32.md) / [gemma_boundary32.md](../../experiments/t2t/serving_slots/ordered_p/gemma_boundary32.md)：Q32 的 D 复用/已付边界调用。

dirty / 延迟晋升：

- [llada-q16-paid-dirty-edit90.json](../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-paid-dirty-edit90.json)：90 题；72→73、TPF 4.231→4.100。
- [llada-q4-paid-dirty-edit-six.json](../../experiments/t2t/serving_slots/controls/frontier-window/llada-q4-paid-dirty-edit-six.json)：6 题；6/6→5/6。
- [llada-ibs4-no-mask-write/README.md](../../experiments/t2t/serving_slots/controls/llada-ibs4-no-mask-write/README.md)：6 对；+88 F、+339 Q、质量不变。
- [q128-post-drain-mask/README.md](../../experiments/t2t/serving_slots/controls/gemma-factors/q128-post-drain-mask/README.md)：6 题；5/6、TPF 13.763、TE 12.67%。
- [flow-writeback/README.md](../../experiments/t2t/serving_slots/controls/flow-writeback/README.md) / [boundary-sensitivity.md](../../experiments/t2t/serving_slots/controls/flow-writeback/boundary-sensitivity.md) / [one-call-sensitivity.json](../../experiments/t2t/serving_slots/controls/flow-writeback/one-call-sensitivity.json)：晋升条件、空余 Q 的真子集、算术上界。

交接与总览：

- [docs/research-handoff.md](../research-handoff.md)：时间线、硬件交接、哪些结果已封存。
- [docs/fixed-family.md](../fixed-family.md)：固定预算合同、指标口径、历史草案与当前候选的分界。

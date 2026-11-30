# 收尾与采样器机制消融整理

本文只整理已跟踪材料中的既有结果，不新增推理、不改动结论或重新筛题。重点是 EOS/收尾、纯写回 T2T、Gemma 终端验证与停止、首次访问、自条件、噪声与 RNG。所有数字来自各来源自己的冻结 90 题或明确标注的小探针；不同来源的硬件、物理卡、`p`、执行器或对照臂不同，不能跨表相加或互相替代。

## 口径

- 三指标是**正确数 / 宏 TPF / decoder token efficiency**。宏 TPF 为逐题 `N_i/F_i` 的均值；decoder TE 为 `sum(N)/sum(decoder_Q)`。`N` 不重复计 T2T 编辑。Gemma 的生成期 encoder F 计入 F，但 encoder Q 不进 decoder TE。
- `原30`、`新60`、`冻结90` 是同一批冻结题的分组拆分；三组不是独立样本。Gemma 的锚点题也常包含在 90 题内。
- 小探针、资格题、trace replay 和 launcher 失败都不计正式 90 题成绩；失败臂只用于说明机制，不用部分分片外推。
- 比较是算力/轨迹结果，不是墙钟加速。质量升而 TPF 降，或宏 TPF 升而总 F 升，都是合法的权衡结果。

## 定版 Fixed Request v1 核心 90 题

下表只列 all90，供机制表对照固定版身份。原 30/新 60 见各 complete 文件与[结果总表](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)。

| 模型 | Q | 正确 | 宏 TPF | decoder TE | release |
|---|---:|---:|---:|---:|---|
| LLaDA 2.1 | 4 | 75/90 | 1.664 | 41.82% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-small-complete.json) |
| LLaDA 2.1 | 8 | 75/90 | 2.631 | 33.82% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-small-complete.json) |
| LLaDA 2.1 | 16 | 75/90 | 3.809 | 24.82% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-small-complete.json) |
| LLaDA 2.1 | 32 | 76/90 | 5.124 | 13.24% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-large-complete.json) |
| LLaDA 2.1 | 64 | 75/90 | 7.638 | 8.10% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-large-complete.json) |
| DiffusionGemma | 32 | 82/90 | 4.846 | 15.42% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q32-complete.json) |
| DiffusionGemma | 64 | 81/90 | 8.121 | 13.50% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q64-complete.json) |
| DiffusionGemma | 128 | 82/90 | 12.872 | 11.60% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q128-complete.json) |
| DiffusionGemma | 256 | 85/90 | 23.792 | 8.90% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q256-complete.json) |
| DiffusionGemma | 512 | 83/90 | 24.777 | 4.77% | [complete](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q512-complete.json) |

## EOS 与纯写回 T2T

### LLaDA paid EOS：Q4/8/16 的同卡实测

规则是：每个付费 forward 后只检查当前头块实际 token；在首个 MASK 前测到 EOS 才停止采样，然后按绝对位置还清所有 dirty KV，不采样、不晋升后块。`.85/.50`、`p=1/8`、MASK 选位等保持不变。来源与逐题账单见 [paid_eos](../../experiments/t2t/serving_slots/ordered_p/paid_eos.md)。

| Q | 对照 S → paid | 正确（两臂） | 宏 TPF | decoder TE | 备注 |
|---:|---|---:|---|---|---|
| 4 | S → paid | 75/90 → 75/90 | 1.5956 → 1.6604 | 40.89% → 41.80% | 90 条输出序列全同；83 次收尾付清 |
| 8 | S → paid | 75/90 → 75/90 | 2.556 → 2.631 | 33.37% → 33.82% | 82 次收尾付清；TPF 65 升/25 平/0 降 |
| 16 | S → paid | 75/90 → 75/90 | 3.735 → 3.809 | 24.65% → 24.82% | 83 次收尾付清；TPF 63 升/27 平/0 降 |

同文件另有 Q4–Q64 的 90 题 **trace replay** 预测：四个大点输出序列均与父版相同，但 replay 不是实测执行；Q32/Q64 当时只保持 replay 证据，不能当正式实测成绩。

### LLaDA 组合入口的 Q32/Q64 单因素

当前组合入口把 paid EOS 和“双块中第一次纯写回可让已投影 dirty 行参与 T2T”分开验收。写入仍付费；再次编辑再次欠账。单块 Q32 不启用该写回 T2T。逐题与分组明细见 [large mechanism](../../experiments/t2t/serving_slots/ordered_p/llada_combined_large_mechanism.json) 和 [v1 结果总表](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md#llada-paired-eos-and-writeback-ablations)。

| Q | 臂 | 正确 | 宏 TPF | decoder TE | 差值 |
|---:|---|---:|---:|---:|---|
| 32 | EOS off | 76/90 | 5.1213 | 13.240% | 基线 |
| 32 | paid EOS on | 76/90 | 5.1242 | 13.244% | ΔTPF +0.0028；输出 0 变，F 11,485→11,480，decoder Q 327,719→327,617 |
| 64 | EOS off + 纯写回不采样 | 72/90 | 7.5334 | 8.094% | 基线 |
| 64 | paid EOS on + 纯写回不采样 | 72/90 | 7.5349 | 8.087% | ΔTPF +0.0015；输出 0 变，F 少 2，decoder Q 多 411 |
| 64 | 首次写回 T2T on + EOS off | 75/90 | 7.6368 | 8.107% | 对上一行 4 得 1 失；ΔTPF +0.1034；F 少 70，decoder Q 少 4,210 |
| 64 | 首次写回 T2T on + paid EOS on | 75/90 | 7.6384 | 8.100% | 对上一行 ΔTPF +0.0015；F 少 2，decoder Q 多 394 |

结论：Q64 的质量提升来自首次写回 T2T，不是 paid EOS；EOS 在两档主要改变停止语义和少量收尾账单。31 题实际发生 97 次写回编辑，其余 59 题在该因子下完全不变。

### Gemma 纯写回行采样：Q128 确认与更小档筛题

与 LLaDA 的阈值 T2T 不同，Gemma 只能在已物理投影的位置用自己的采样/验证语义。Q128 的确认在“本应只写回”的 forward 中复用已选未解行采样，不加当轮 Q；改动后的新 token 仍产生写回义务。来源见 [frontier-window Q128](../../experiments/t2t/serving_slots/controls/frontier-window/README.md#diffusiongemma-q128-sample-unresolved-rows-during-mandatory-writeback)。

| Q | 写回 only → 采样已付行 | 正确 | 宏 TPF | TE | 判定 |
|---:|---|---|---|---|---|
| 128 | all90 | 82/90 → 82/90 | 9.894 → 11.715 | 9.86% → 10.83% | 优于同对父版，但仍低于同题历史 capped IBS 79/90 · 16.408 · 14.69% |
| 32 | 6 题筛题 | 5/6 → 5/6 | 4.562 → 4.704 | 14.90% → 15.04% | 仅筛题；未追上同六题 IBS |
| 64 | 6 题筛题 | 6/6 → 6/6 | 7.537 → 8.078 | 13.21% → 13.52% | 仅筛题；未追上同六题 IBS |

## Gemma 终端验证与停止

### 较早的 verified-EOS 单因素：A800 三档

规则：末块按顺序付费验证，冻结 ID、自条件和每个实测 argmax；只有当前分片真实测到 EOS，且此前所有位置已封存、写入已付，才能省后续整片。含 EOS 的当片整片计费；草稿 EOS 不够。来源见 [verified-eos README](../../experiments/t2t/serving_slots/controls/gemma-factors/verified-eos/README.md)。

| Q | off → on | 正确 | 宏 TPF | decoder TE | 可省位置 |
|---:|---|---|---|---|---|
| 32 | off → on | 85/90 → 85/90 | 4.669 → 4.879 | 14.98% → 15.63% | 70/90 至少省一片；F 7,156→6,874，decoder Q 218,713→209,689 |
| 64 | off → on | 83/90 → 83/90 | 7.881 → 8.176 | 13.43% → 13.96% | 68/90 至少省一片；F 4,090→3,949，decoder Q 237,671→228,647 |
| 128 | off → on | 88/90 → 88/90 | 12.794 → 13.047 | 11.69% → 11.97% | 46/90 EOS 在首片，44/90 付两片；F 2,430→2,384 |

这三次输出 ID、评分和 encoder 输入全同，是该停止规则的强行为验收；但仍是 A800 旧协议，不应与 Fixed Request v1 的当前 H0/H4 成绩混算。

### 融合收尾 off/on：Q32/64/128

这里改动是“最后 KV drain 的余量是否用于有序验证前缀”。Q32 是新的 H0/H4 成对 90；Q64/Q128 复用逐题同卡旧 90 对，且旧 `confirmed84` 布尔不作为新发布门。来源见 [gemma closing evidence](../../experiments/t2t/serving_slots/ordered_p/gemma_closing_evidence.md)。

| Q | close-off → close-on | 正确 | 宏 TPF | decoder TE | 行为 |
|---:|---|---|---|---|---|
| 32 | off → on | 79/90 → 82/90 | 4.804 → 4.846 | 15.50% → 15.42% | 89 题触发；27 条输出变，3 救回/0 损失；F 6,915→6,876，decoder Q 211,560→212,127 |
| 64 | off → on | 85/90 → 85/90 | 8.068 → 8.210 | 13.482% → 13.524% | 10 条输出变；F 4,228→4,252，decoder Q 247,314→251,435 |
| 128 | off → on | 88/90 → 88/90 | 13.047 → 13.418 | 11.966% → 11.970% | 82 条输出变；F 2,384→2,350，decoder Q 253,634→253,578 |

### 当前 H0 独立实测与 EOS 见证

Fixed Request v1 的 Gemma Q128 是 H0 上无父对的独立 90 题实测：82/90 · 12.872 · 11.602%，其中 2,614 次 generation F 含 2,533 次 decoder 和 81 次 encoder；90 题全部在实测 EOS 停止，无 cap 结束。旧 Q128 父对在首题前断言了错误 `p`，候选未被调用，不能拿来当父版等价。来源见 [combined sparse Q128](../../experiments/t2t/serving_slots/ordered_p/gemma_combined_sparse.md)。

终端行为证据：

- Q64 的 #1/#10/#20 都有实测 EOS；#20 最后一轮只投影 18 行，仍验证到块末。见 [EOS gate](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q64-eos-gate.json)。
- Q512 的 90 题都有头块实测 EOS 后截断并丢弃后块；终止轮不再编码，此前必要 encoder 仍付费。见 [EOS witnesses](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q512-eos-witnesses.json)。
- Q128 相对同卡 IBS 的阶段复现显示：固定版纯写回多 286 次，有序验证多 384 次；359 次纯写回均用满 128 行，168 次验证同时支付写回。只放宽短验证前缀的 EOS 等待，在现有轨迹上最多省 4 次 forward、+0.0141 宏 TPF。见 [Q128 TPF 分解](../../experiments/t2t/serving_slots/ordered_p/gemma_h0_ibs_q128.md)。

## 首次访问与建立 KV

### Gemma Q32：首片只建 KV、延迟采样

对照是 ordinary first-tile sampling；处理臂只把开块首片 `[0,32)` 的首个采样延后，但仍真实写 30 层 KV。延后行没有接受、自条件或 dirty；后续暖态重投影时才取当前 logits 首次采样。来源见 [first-tile-kv README](../../experiments/t2t/serving_slots/controls/gemma-factors/first-tile-kv-q32-a1/README.md)。

| off：立即采样 → on：首片只建 KV | 正确 | 宏 TPF | decoder TE |
|---|---:|---:|---:|
| original30 | 29/30 → 29/30 | 4.832 → 4.444 | 15.34% → 14.32% |
| new60 | 56/60 → 53/60 | 4.902 → 4.648 | 15.77% → 15.03% |
| frozen90 | 85/90 → 82/90 | 4.879 → 4.580 | 15.63% → 14.79% |

首片实际采样时接受率 40.96%→51.20%，但暖态轮增加；全 90 F 6,874→6,900，decoder Q 209,689→211,700，TPF 配对区间为负。保留首片正常采样。

### LLaDA 首次开后块可见性

诊断只问首次早开后块能否读前块刚写但未刷的 KV：Q4/8/16 分别有 89/88/87 个请求出现早 OPEN；隐藏前块 debt 时，stock logits 分别在 86/88/87 个请求匹配，stock writes 分别在 88/88/87 个请求匹配；把 debt 暴露给后块会改变 79/74/74 个请求的后块写入。这不是质量结论。来源见 [LLaDA first-open visibility](../../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md)。

Q8 端到端跟随臂显示早开的代价：S 无早开 76/90 · 2.578 · 33.38%；边界 grant D 72/90 · 3.127 · 29.13%；tail grant L 42/90 · 2.310 · 21.02%；先付头块 debt 再 tail grant C 50/90 · 2.421 · 21.42%。该实现不采用。

## 自条件、暖态采样资格与接受阈值

当前合同把“自条件变化”与“token/接受变化”分开：只有 ID 变化或接受翻转产生 dirty；ID 与接受不变时，仅自条件变化不产生写回债。见 [unified validation](../unified-request-validation.md) 与 [single request](../single-request.md)。但现有材料没有单独改 SC 而不动 KV/采样轨迹的因果消融；下面实验要么固定 SC，要么通过采样/刷新间接改变它。

| 来源 | 单因素 | 核心结果 | 判定 |
|---|---|---|---|
| [warm accepted-pay Q32](../../experiments/t2t/serving_slots/controls/gemma-factors/warm-accepted-pay-q32-a1/README.md) | 暖态混合轮不再把已接受 dirty 行送入采样 | 85→83/90，TPF 4.879→4.919，TE 15.63%→15.82%；88 题暴露，只有 17 条输出全同 | 不采用。省 46 F、813 Q，但 2 救 4 失，且损失 143 次编辑/427 次撤销机会 |
| [warm debt resample Q32](../../experiments/t2t/serving_slots/controls/gemma-factors/warm-debt-resample-q32/README.md) | 每头首个暖态纯 debt drain 顺带采样已解决 dirty 行 | 85→83/90，TPF 4.879→4.921，TE 15.63%→15.81%；58 次编辑、0 次 MASK admission | 不采用。F 与 Q 增加，质量下降 |
| [warm entropy Q128](../../experiments/t2t/serving_slots/controls/gemma-factors/warm-entropy/README.md) | 正常暖态采样联合熵上限 0.10→0.20 | 88→84/90，TPF 12.794→12.929，TE 11.69%→11.97%；总 F 2,430→2,572 | 不采用。0 救 4 失，净多 142 F、14,682 Q |
| [IBS prefix bridge Q32](../../experiments/t2t/serving_slots/controls/gemma-factors/ibs-prefix-bridge/README.md) | IBS 余量前缀刷新 KV 与 raw-logit SC，不在新行采样 | capped IBS 79→80/90，TPF 6.840→6.821，TE 19.33%→19.43%；1 救 0 失 | 不设默认。节省集中在错误的 #51；已筛 15 与其余 75 分开报告 |

## 噪声与写回成因

[Gemma 写回成因审计](../../experiments/t2t/serving_slots/controls/gemma-factors/README.md#which-writes-buy-a-forward)追踪每个 dirty row 的下一次真实投影。噪声不是可以单独删除的调用：

| hard Q | 付费 admission / edit / revocation | 付费冷/暖噪声 | 噪声还债 Q / 全部 decoder Q | 全噪声 drain calls |
|---:|---|---|---|---:|
| 32 | 43,879 / 334 / 465 | 29,353 / 23,680 | 25.29% | 0 / 1,576 |
| 64 | 44,363 / 132 / 331 | 31,506 / 35,673 | 29.38% | 0 / 865 |
| 128 | 43,923 / 60 / 403 | 33,039 / 62,611 | 35.04% | 0 / 486 |

该审计只记录 ID/接受迁移，不重建未记录 KV 或自条件变化；不能据此跳过 token 写回。

“保留上次被拒噪声 ID”的三档 90 题改变的是采样转移，不只是成本。off 是继续用新噪声 ID；on 是在同位再次被拒时保留旧 ID。来源与配对区间见 [rejected-noise](../../experiments/t2t/serving_slots/controls/cross-race-gemma/rejected-noise/README.md)。

| Q | off → on | 正确 | 宏 TPF | decoder TE | 决定 |
|---:|---|---|---|---|---|
| 32 | off → on | 85/90 → 83/90 | 4.666 → 4.741 | 14.98% → 15.20% | 配对 TPF +0.0745，但少 827 个非特殊 token，1 救 3 失 |
| 64 | off → on | 83/90 → 83/90 | 7.842 → 7.797 | 13.42% → 13.14% | drain 减少被更多稀疏调用抵消 |
| 128 | off → on | 85/90 → 84/90 | 12.209 → 12.482 | 11.69% → 11.82% | 只省 7 次 F；TPF 与质量区间都不支持改默认 |

三档均保持 opt-in；不能称为质量中性吞吐改进。

## RNG、可见掩码与原生停止谓词

这三组都是 Gemma Q256 的 A1 序列实验，链式控制很清楚：visibility-on 是 continuous-RNG 的 off；continuous-on 又是 predicate-only 的 off。

### 原生可见掩码

只在无 padding、单活动头、动态 cache 的不受限双向注意力上，把显式全真 SDPA mask 改为传 `None`；不跳过 WaveKV、验证、encoder 或 dirty 还账。来源见 [native-visibility README](../../experiments/t2t/serving_slots/controls/gemma-factors/native-visibility-a1/README.md)。

| off → on → 同栈 native | 正确 | 宏 TPF | TE | 与 native 精确交付 |
|---|---|---|---|---|
| original30 | 28 → 29 → 29 | 23.258 → 23.181 → 26.770 | 8.06% → 8.42% | 3 → 12 |
| new60 | 55 → 55 → 55 | 24.749 → 23.572 → 25.358 | 9.01% → 8.96% | 5 → 28 |
| frozen90 | 83 → 84 → 84 | 24.252 → 23.442 → 25.829 | 8.69% → 8.78% | 8 → 40 |

语义对齐很强，但宏 TPF 变差，不作为默认效率改动。

### 跨块连续 RNG

off 在新块用 `seed+ordinal` 私有播种；on 让同一 request-owned generator 连续供随机数。真实验证、dirty 和 encoder 不变。来源见 [continuous-rng README](../../experiments/t2t/serving_slots/controls/gemma-factors/continuous-rng-a1/README.md)。

| off → on | 正确 | 宏 TPF | TE | 与同栈 native 精确交付 |
|---|---|---|---|---|
| original30 | 29 → 29 | 23.181 → 23.415 | 8.421% → 8.577% | 12 → 23 |
| new60 | 55 → 56 | 23.572 → 23.595 | 8.957% → 8.969% | 28 → 45 |
| frozen90 | 84 → 85 | 23.442 → 23.535 | 8.778% → 8.840% | 40 → 68 |

57 个暴露请求中 40 条输出改变，1 救 0 失；宏 TPF 配对区间含零。保留为串行固定 Q256 的 opt-in native-alignment 候选，不推及其他档。

### “全部已接受”不能代替原生停止

在连续 RNG 路径上只删除本地 `accepted == FULL` 停止条件，等待真实 `FullHeadStop`。36/90 触发。来源见 [predicate-only README](../../experiments/t2t/serving_slots/controls/gemma-factors/predicate-only-a1/README.md)。

| off → on | 正确 | 宏 TPF | TE | 与 native 精确交付 |
|---|---|---|---|---|
| original30 | 29 → 29 | 23.415 → 23.120 | 8.577% → 8.626% | 23 → 23 |
| new60 | 56 → 56 | 23.595 → 21.935 | 8.969% → 8.410% | 45 → 48 |
| frozen90 | 85 → 85 | 23.535 → 22.330 | 8.840% → 8.478% | 68 → 71 |

等 57 次额外 F 换来 8 个新精确点、丢 5 个旧精确点，0 救 0 失；宏 TPF 显著下降。仍不能绕过终检：进入 encoder 的 78 个已验证块中，5 个与验证前草稿不同。

## 首次纯写回加采样时钟：Gemma 反例

这两个 90 题臂与 LLaDA Q16 的正例不同：Gemma 是让本来只还账的第一次 drain 额外走一个原生采样时钟，而不是把已投影行加入本就发生的采样。

| Q | control → cold-first retry | 正确 | 宏 TPF | decoder TE | 总账 |
|---:|---|---|---|---|---|
| 32 | verified-EOS control → retry | 85/90 → 76/90 | 4.879 → 5.067 | 15.63% → 15.83% | F 6,874→7,073，decoder Q 209,689→215,520 |
| 64 | verified-EOS control → retry | 83/90 → 80/90 | 8.176 → 7.940 | 13.96% → 12.76% | F 3,949→4,287，decoder Q 228,647→247,008 |

Q32 的 TPF/TE 上升不足以覆盖 9 题质量损失；Q64 三项全差。来源见 [Q32](../../experiments/t2t/serving_slots/controls/gemma-factors/cold-first-retry-q32/README.md) 和 [Q64](../../experiments/t2t/serving_slots/controls/gemma-factors/cold-first-retry-q64/README.md)。

## 重要小探针与失败臂

- **LLaDA Q32 单块首次写回 T2T**：H4 同卡 90 对为 77→76/90，TPF 5.3316→5.3312，TE 14.225%→14.178%；总 F 10,284→10,475，decoder Q 292,048→297,139。不把 Q64 双块收益外推到单块。见 [freeze decision](../../experiments/t2t/serving_slots/ordered_p/freeze-decision.md)。
- **LLaDA Q8 早开后块臂**：S/D/L/C 为 76/72/42/50 题；先付头债能救部分但不能证明早开。见 [first-open visibility](../../experiments/t2t/serving_slots/ordered_p/llada_open_visibility.md)。
- **Gemma Q64 保留被撤销的 accepted ID**：六题门内 4 次触发、覆盖 8 次撤销，分数仍 5/6，宏 TPF 9.5866→9.5523；不跑余下 84。见 [keep accepted](../../experiments/t2t/serving_slots/ordered_p/gemma_q64_keep_accepted.md)。
- **Gemma Q256 整块写回同轮采样**：同卡六题 6/6 保持，但宏 TPF 11.213→11.390、TE 8.56%→8.39%，F 128→145；TPF 微升不是省 F。见 [shared request planner](../shared-request-planner.md)。
- **Gemma Q32/Q64 paid-row sampler 六题筛题**：TPF 分别 4.562→4.704、7.537→8.078，但都未追上同六题 capped IBS，未扩 90。见 [frontier-window](../../experiments/t2t/serving_slots/controls/frontier-window/README.md#same-paid-row-sampler-at-two-smaller-offers-six-case-screen)。
- **reject-noise C32/C128**：虽然 C32 配对 TPF 为正、C128 宏均值上升，但质量分别 1 救 3 失、2 救 3 失，区间不支持默认启用。

## 分组与解释限制

1. **不要跨来源合并控制臂。** 例如 Gemma Q32 至少存在：较早 A800 verified-EOS control 85/90 · 4.669；融合 close-off 79/90 · 4.804；当前 Fixed v1 release 82/90 · 4.846。它们对应不同协议、设备和对照身份。
2. **原 30/新 60/全 90 不是三次独立实验。** 含筛查锚点的小样本只能用于门控或机制诊断，不构成总体质量估计。
3. **硬件混合只在规则内允许。** LLaDA Q32/Q64 正式成绩是 84 个 A800 加 6 个 H800，但同一题两臂同卡。Q16→Q32 有 67 对换卡，不能作纯预算归因。Gemma Q128→Q256 从 H0 换到 H4，也不能作纯预算归因。
4. **大档与稀疏档采样器不同。** Q256/Q512 全块路径的显式前缀、验证、encoder 边界和停止谓词不能照搬到 Q32/64/128；Q512 不是 Q256 的简单加倍。
5. **F 的组成不同。** Gemma F 包括生成期 encoder；decoder TE 不含 encoder Q。跨模型或跨阶段比较只能看同一来源声明的口径。
6. **无 SC-only 因果消融。** 噪声/写回审计未重建全部 SC；自条件变化在现有合同中不单独欠 dirty，但通过采样轨迹会影响后续 RNG、接受和长度。
7. **trace replay 不是实测。** 旧 LLaDA EOS 的 Q32/Q64 replay 只证明账单重算可行性；正式实测只覆盖 Q4/8/16，当前组合入口另有 Q32/Q64 实测。
8. **TPF 不是墙钟。** 结果中的 F/Q 和宏 TPF 是工作记账；不改输入、不重播种、不凭旧 logits 交付，也不能用未算行的 logits 判停。

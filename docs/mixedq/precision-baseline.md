# 速度优先时，怎样记录推理精度？

**本项目的模型精度基线是各 checkpoint 在 Transformers 中的正常原生推理。FP32 attention 只用于排查算子，不是模型精度上限、任务真值或后端速度排名的门槛。** 不把基础框架或算子的具体精度模式混称为“原生”。本约定更新的是后续实验口径，不追溯改写历史数字。

| 比较 | 控制什么 | 回答什么 |
|---|---|---|
| 完整请求 vs Transformers 原生生成 | 同 checkpoint 和 tokenizer、输入、种子、生成参数、长度上限及评分器；记录 dtype、库版本、有效 attention 与 MoE 实现 | 同一题最终答案是否变对或变错？同时报告任务分数、逐题翻转、TPF 和端到端时间。原生实际算多少 Q 就报告多少，不虚构“小预算原生”。 |
| 同一决策点 vs 相同状态的 Transformers 实现 | 对齐已有 token、位置、可见 KV、随机数、自条件、可采样位置、物理块及验证阶段。只改变后端，独立保存每臂写回。 | logits 差多少？同一轮 M2T 的位置和 token、T2T、撤销、EOS/验证决定真的变了吗？不能把所有行的 argmax 不一致率当作任务错误率。 |
| 单层 vs FP32 数学实现 | 同一 BF16 Q/K/V、scale 和可见位置，FP32 累加，关闭 TF32 | 检查索引、掩码或数值异常，定位误差来源；不代表整模型正确率。 |

小预算若省略冷的 KV 行，或 Q512 同时计算两个块而原生只计算一个块，本来就不是相同操作。仍可做同题质量/速度对比；要归因到 kernel，另用同一合法稀疏状态的 Transformers 对照，注明这是研究实现，不是假想的原生小预算模式。

## 真正调用 `generate()`：同卡整请求核验

2026-12-02，在 n164 同一张 H800-4 上，用各自 checkpoint 的聊天模板单独运行原生 `generate()`。两条固定提示分别问法国首都和 up 的反义词。逐题保存输入 token、生成 token、EOS 和实际 forward 行数；这两题只做连通性检查，不计入冻结 90 题质量分。输出比较按 token ID，不能按去掉特殊符号后看起来是否相似来判断。

| 模型与固定提示 | Transformers 正常生成 | SGLang Mixed-Q | 结论 |
|---|---|---|---|
| LLaDA 2.1，法国首都 | `Paris`，EOS；2 次 forward，输入行数 `[64,64]` | Q8：8 次 decoder forward，实算 `[8,8,8,8,8,8,6,6]`；另有 prefill | prompt 与全部 3 个生成 token（含结束标记）逐个相等 |
| LLaDA 2.1，反义词 | `down`，EOS；2 次 forward，输入行数 `[64,64]` | Q16：2 次 decoder forward，实算 `[14,14]`；另有 prefill | prompt 与全部 3 个生成 token（含结束标记）逐个相等 |
| DiffusionGemma，法国首都 | EOS；encoder 25 行；2 次 decoder，每次 256 行 | 尚无完整 SGLang 生成对照 | 只归档原生基线 |
| DiffusionGemma，反义词 | EOS；encoder 41 行；3 次 decoder，每次 256 行 | 尚无完整 SGLang 生成对照 | 只归档原生基线 |

**不要把这张表读成等工作量加速或注意力误差。** LLaDA 原生生成采用仓库冻结权重自带的 `generate`，Transformers 4.57.1、BF16、默认 SDPA，仅显式设置 `gen_length=96` 和 `eos_early_stop=True`。原生默认 MASK/编辑阈值为 `.95/.9`；表中 Q8/Q16 是旧版 head-only 驱动（`.90/.50`、无可选前缀、可读旧 dirty KV），不是正式冻结 Request v1（`.85/.50`、`p=1/8`、排除未更新的 dirty KV）。原生块长 32，但此实现的 forward 输入覆盖到当前块末端，两个样例都是 64 个位置。Q8/Q16 测试是同一批中的两个请求，两个输出的对齐不证明一般稀疏状态下的 logits 等价。[SGLang 两种批处理传递方式的逐轮核验](transport.md#h800-full-request-check)。

Gemma 使用 Transformers 5.12.0、BF16、SDPA、`grouped_mm`，`seed=20261202`，`max_new_tokens=256`。原生文本分别为 `thought\nParis`、`thought\ndown`，各在第 6 个输出 token（含特殊 token）处结束。原生回执未清洗这些标记，未拿它们给模型打分。

原始小样本回执只保存在 `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`：

| 回执 | SHA-256 |
|---|---|
| `hf-request-h4-1796144591/generate.json`（LLaDA 原生） | `9727d48fe424d4659e0d16bae06c0d554813bdeb4790a6eafef2a0c7f469a036` |
| `request-transport-1796144368/transport.json`（LLaDA SGLang） | `743e00abc56c0c5132072d79ceeabb104c62c7c731f509e91b67c0bbd419b31a` |
| `gemma-hf-request-h4-1796144795/generate.json`（Gemma 原生） | `67f63f7ec5a6a40f738c40e7eaeb276ebe9e887c4ef8df23c83f8c3d71f3d54d` |

两个工具均复用 `tools/mixedq_h800_screen.sh` 的 `generate` 子命令，入口分别是 `tools.mixedq_llada_hf_reference` 和 `tools.mixedq_gemma_reference`；需使用上文各自的 Transformers 环境。

**同一个 Transformers 实现也做 batch 形状对照。** 在 H800-0，先对两个独立请求的原生 B256 decoder 交换 batch 顺序，再将第一个请求的同一 prompt 和同一 canvas 单独运行。前缀 64、512 两组中，交换顺序后按请求复位均为 256/256 行 top-1 相同（两个请求皆然）；batch-one 对照分别是 232/256、228/256 相同。这是每个前缀一个固定状态的实测，不是通用容差，也不是任务正确率。[原始容量回执与条件](h800-capacity.md#gemma-b256)。

## 已有证据

- **LLaDA 2.1：Transformers vs SGLang 的完整 B32。** n164 的同一张 H800-4、相同权重分片 SHA-256、固定构造的 token 与 position ID，无历史 KV。HF 为 checkpoint 自带的 `LLaDA2MoeModelLM`、Transformers 4.57.1、BF16、默认 SDPA。SGLang 为原生 Triton，**两边每请求都算完整 32 行**。两请求输入有 4/64 行 top-1 不同；两组不同的四请求输入分别为 4/128、12/128。三个输入的最大逐行相对 L2 为 23.10%、29.77%、199.44%，是最差一行而非平均。历史标签 `uniform` 与 `mixed` 的全块输入相同，只计一次。[同卡数据](llada-transformers-h4.json)；原始 `n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/llada-same-h4-1796143762/compare.json`，文件 SHA-256 `c2b07c4b2bca982b18c8e0277debbe50dfcb7fb58449c1ed545990872bc2c431`。这是模型单步，不是原生 `generate` 整请求或稀疏状态对拍。
- **LLaDA 2.1：历史 Optimus 对照。** [同输入算子和整模型比较](optimus-model-error.md)：原版 Optimus 在 15 个单层用例中的最大逐行相对 L2 为 0.2304%（相对 FP32）。在两组 `[32,16,8,8]` 输入与 **SGLang BF16 原生全块** 对照时，最终 logits 最大逐行相对 L2 是 20.36%、49.12%，两组的 top-1 都有 2/64 行变化。这不是相对 Transformers 的结果，更不是答错 49.12%。不能将两种参照的误差相加或相减，来推算稀疏 Optimus 对 Transformers 的偏差。
- **DiffusionGemma 26B。** n164/H800-0，Transformers 5.12.0，BF16、SDPA、`grouped_mm`，单提示，19 个 prompt token，`seed=20261202`。Q256 单块全可见时，仅去掉全 True 的显式 attention mask，选行实现的全 256 行 logits 与原生 HF decoder 逐值相等；保留全 True 的 4D mask 的全块对照则有 5/256 行 top-1 不同。没有把两块之间的掩码删除。
- **Gemma 的 Q32 / Q64 / Q128。** 以相同更新后的 canvas 建齐 KV，再重算选中行，与对应的 HF 全块行对比，单例的 top-1 不同数依次为 0/32、0/64、0/128；最大绝对 logit 差依次为 4.832、9.493、8.746，并非数值相等。此实验从更新后的输入建立缓存，不覆盖跨多轮陈旧 KV 的情形。这不是 Optimus 测试，也不是 90 题结果。
- **原始回执。** Gemma 原生 full/selected-row 对拍与独立重复见[HF 数值参照](gemma-reference.md)，最终 `H0/run6/gemma.json` 文件 SHA-256 `115252416580fb3ba79e271e70c414559ff6f527817b99ec844af15db70b1815`。LLaDA 的逐输入数值和集群回执见[精度 CSV](optimus-model-error.csv)。早期报告中的“通过/未通过”保留其当时的参照和阈值。

### Gemma：换成原版 Optimus 或 SGLang Triton 时，真的会解出不同 token 吗？

在 n164/H800-4 上，以 19-token 单提示、`seed=20261202` 对齐首轮 canvas、encoder cache、实际选行和采样的 RNG。真实 30 层 decoder 全部换 attention；第 0 层（sliding）和第 5 层（full）另取相同的真实 Q/K/V 做独立比较。**全块 Q256 对普通 Transformers 原生全块：Optimus 改了 2/256 行 top-1，Triton 改了 7/256。** 这是一次 forward，不是整题。Q<B 首步的 KV 可见数不同于原生整块，不拿全块差当作 kernel 误差。

下表改用**相同稀疏可见性、相同显式 mask 的 HF/SDPA 研究路径**为参考。左数是 top-1 不同行数；右数是用同一随机数采样后，“是否接受，或接受的 token ID”不同的位置数。两者不等价；初始没有已接受 token，因此这组试验没有测 T2T。

| 冷启动实算 Q | 原版 Optimus：top-1 / 接受结果不同 | SGLang Triton：top-1 / 接受结果不同 |
|---:|---:|---:|
| 32 | 15 / 0 | 18 / 0 |
| 64 | 10 / 2 | 12 / 1 |
| 128 | 6 / 3 | 6 / 1 |
| 256 | 5 / 2 | 8 / 1 |

[逐形状、逐层数据](gemma-optimus-hf.json)。`n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/gemma-real-op-finite-1796143101/gemma.json`，文件 SHA-256 `fc89fa0a7551e9a13c11298ce4740d2897b305da914d8d8020cfccb5741bd62f`。为适配原版 Optimus，诊断脚本把已经可见的 KV 放入 32 行物理页；不是零拷贝 serving 路径。单层计时仅含包装器执行，不含页构建。正式对照用有限数 `9` 填充未用页尾；早期 `gemma-real-op-1796142844/` 用 NaN 填充，Optimus 的两个 Q32 层样本均出现非有限输出，Triton 此次缺少环境依赖，不能作对照。生产须保证有限填充或独立验证屏蔽有效。尚未测 Q512、后续编辑/EOS 或 90 题质量。

## 同一请求一直跑到 EOS：换后端后，答案和计算量是否都相同？

**LLaDA 2.1，旧版 SGLang head-only 对照。** H800-4 上的同一模型实例交替执行 SGLang Triton 和 FlashInfer Unified。Q8/Q16 两请求从入场到回收均通过；首次完整审计和后续不做 KV 快照的每次计时，输出和逐轮计算行均一致。相对同卡 Transformers 原生两题均逐 token 相同。两请求一起完成的中位耗时分别为 **166.78 和 163.89 ms**。[计时边界、10 对重复及回执](transport.md#does-a-faster-attention-backend-also-finish-these-requests-faster)。

**LLaDA 2.1，正式冻结 Request 的五档同批对照。** 同卡运行正常 `generate()`、串行 HF 冻结 Request 和 SGLang。固定 Q4、Q8 时两个 SGLang 后端都复现串行修改和最终输出。Q64 在 cap=96 的枚举样本上，串行 HF 为 9 F、Triton 为 6 F、Unified 为 58 F；相同前端算法不能保证不同数值实现走相同的生成轨迹。分别替换 prefill 与 decoder，两种替换都改变了轨迹。此处没有把 forward 次数当作实测延迟，也没有根据一个截断样本推断 90 题质量。[五档明细、交叉实验与复算命令](transport.md#frozen-request-v1-five-tiers)。

**DiffusionGemma，原生 Transformers `generate()`，仅替换 decoder attention。** 同一张 H800-4、同一模型实例、两个固定提示各自 batch=1、同 seed、原生 Q256。三臂依次使用原生 SDPA、原版 Optimus attention 和 SGLang Triton attention。替换臂验证每次 forward 都经过全部 30 个 decoder 层，encoder、采样器、自条件和停止规则仍由 Transformers 执行。替换只接受逐行可见性相同的 KV 集合，不能表示的 mask 报错。原生臂复现了先前独立运行的输入、输出、停止原因和逐轮 Q。

| 固定提示 | 原生 SDPA：解码 F / Q 行 | Optimus：解码 F / Q 行 | SGLang Triton：解码 F / Q 行 | 最终生成 token（含 EOS） |
|---|---:|---:|---:|---|
| 法国首都 | 2 / 512 | 6 / 1,536 | 2 / 512 | 三臂均与原生 6 个 token 逐一相同 |
| up 的反义词 | 3 / 768 | 3 / 768 | 3 / 768 | 三臂均与原生 6 个 token 逐一相同 |

不包括两个提示各自 25、41 行的 encoder prefill。Optimus 在第一题增加 4 次 decoder forward，即 1,024 行 Q；这不是 3 倍墙钟耗时，也不能外推为 Optimus 普遍较慢。测试只对齐单请求 Q256 的生成过程，显式整理 KV 页用于诊断，不是生产路径，也不是 SGLang 承载完整 Gemma 模型的结果。没有把两题计为冻结 90 题的质量分。

**为什么首都题多算了 4 轮？** 独立重载模型、重置相同随机种子并记录原生停止判据后，三臂两题的 token、终止原因、逐轮 Q 都复现。该版本要求本轮 256 个位置的 argmax 全部等于上轮，同时温度处理后的整块平均熵小于 `0.005`。下表的“变化位置”与该后端自己的上一步比较，位置从 0 数起；不是与另一后端比较。

| 首都题 decoder 轮次 | Optimus：变化位置 | Optimus：平均熵 | Optimus：允许停？ | 原生 SDPA 对照 |
|---:|---|---:|---|---|
| 1 | 无上轮 | 0.005921 | 否 | 无上轮，不停 |
| 2 | 5 | 0.002692 | 否 | 无变化，熵 0.002702，停 |
| 3 | 5 | 0.001301 | 否 | 已结束 |
| 4 | 5 | 0.002601 | 否 | 已结束 |
| 5 | 5 | 0.000199 | 否 | 已结束 |
| 6 | 无 | 0.002705 | 是 | 已结束 |

因此第 2–5 轮直接阻止结束的是**一个位置不稳定**，而非平均熵过高。这个位置也是最终输出的第六个 token，即 EOS 所在的位置；该记录没有区分是哪层最先造成 logits 偏差。第二题三臂都在第 2 轮仅位置 5 变化、第 3 轮变为稳定，所需 F 相同。不要用这个实例更改原生停止规则。

回执根目录：`n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`。

| 入口（`tools.mixedq_gemma_reference`） | 集群回执 | SHA-256 |
|---|---|---|
| `generate-paired` | `gemma-request-backends-h4-1796183023/generate-paired.json` | `f8718875fa839cc789a7ed6bf57e1fa84265e0827e14d971fe97e0dfb6b2adcb` |
| `generate-stop-trace` | `gemma-stop-trace-h4-1796183372/generate-stop-trace.json` | `279e8c49065aab93fc8f04eb5c60d150e4a22a695762e7dfe5bfce26bd6e5dc3` |

第一次运行 `gemma-request-backends-h4-1796182338/` 在替换臂安装钩子时失败，未产生可比较的 decoder 结果，不纳入表格。

## LLaDA SGLang 五档冻结 90 题回归

H800-4，FA2 decoder，固定 Request v1，正式 cap 2,048。五档各 90 题都从同一
SGLang HTTP 等待队列运行至 EOS 或 cap。评分沿用 GSM8K 数值匹配、MATH500
MathVerify 和 HumanEval 的隔离执行。使用原冻题和评分子集。TPF 分母是每请求
生成期实际 forward，token efficiency 分母是同一请求真正计算的 decoder Q。
Prefill 单独记账。

| 固定 Q | 正确 / 90 | 原 30 正确 | 宏 TPF | Token efficiency | EOS / cap |
|---:|---:|---:|---:|---:|---:|
| 4 | 75 | 23 | 1.670 | 42.07% | 84 / 6 |
| 8 | 74 | 24 | 2.651 | 33.99% | 83 / 7 |
| 16 | 75 | 24 | 3.802 | 25.32% | 83 / 7 |
| 32 | 74 | 24 | 5.234 | 12.97% | 84 / 6 |
| 64 | 73 | 26 | 7.717 | 8.62% | 86 / 4 |

历史 Fixed Request v1 的同题分数依次是 75、75、75、76、75。历史 Transformers
原生 Q32 是 75/90、宏 TPF 5.677、TE 15.56%。这些历史运行包含其他设备与不同
执行栈，当前回执用于可复核的运行时回归，数值差不能单独归因于 FA2。
完整的逐题精度归因需要同卡同题的 Transformers 原生对照。
[冻结基线](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)。

[运行时汇总 JSON](fixed90-llada-srt.json)保留生成、评分和逐档题单摘要、
原 30 子集的 TPF/TE、物理 wave 数、请求级 F/Q 及墙钟。逐题输出和评分转换留在
n164 的 `llada-srt-fixed90-h4-1796218410/`。两阶段均退出 0，H800-4 已恢复。

## DiffusionGemma ModelRunner 五档冻结 90 题回归

冻结 Request v1 通过 pinned SGLang ModelRunner 执行，sliding 层用 FlashInfer FA2，
full 层用 SGLang Triton。Q32 和 Q128 在 H800-0，其余在 H800-4。每档使用原题、
原种子与 2,048 token 上限，按原顺序每 15 题入队，最多 6 条活跃请求。这里的队列在
进程内。独立的 [HTTP 准入和取消实测](gemma-service.md)见服务回执。生成结束后使用原评分器；共 450
次生成，449 次到 EOS，Q32 有 1 次达到长度上限，所有题均纳入评分。

| 固定 Q | 本轮正确 | 原 30 正确 | 本轮宏 TPF | 本轮 token efficiency | 历史 v1 正确 / 宏 TPF / TE |
|---:|---:|---:|---:|---:|---|
| 32 | 82/90 | 29/30 | 4.818 | 15.48% | 82/90 · 4.846 · 15.42% |
| 64 | 86/90 | 29/30 | 8.304 | 13.72% | 81/90 · 8.121 · 13.50% |
| 128 | 81/90 | 26/30 | 12.963 | 11.65% | 82/90 · 12.872 · 11.60% |
| 256 | 85/90 | 29/30 | 23.378 | 8.66% | 85/90 · 23.792 · 8.90% |
| 512 | 82/90 | 27/30 | 24.676 | 4.78% | 83/90 · 24.777 · 4.77% |

宏 TPF 是每题有效生成 token 数除以该题实际生成期 forward 数（decoder 与生成期
encoder）的均值。TE 用全体有效生成 token 数除以实算 decoder Q；prompt prefill
单独处理。物理 decoder 波数是 SGLang ModelRunner 被调用的次数，同一物理波可同时
计入多个请求的 forward。批墙钟是六个 15 题队列各自执行时间之和，含请求 prefill。

| 固定 Q | 物理 decoder 波数 | 请求级 decoder F / Q | 生成期 encoder F / Q | 批墙钟 s |
|---:|---:|---:|---:|---:|
| 32 | 1,571 | 6,855 / 213,584 | 83 / 21,248 | 449.71 |
| 64 | 816 | 3,774 / 229,254 | 78 / 19,968 | 285.23 |
| 128 | 548 | 2,480 / 268,497 | 79 / 20,224 | 181.55 |
| 256 | 339 | 1,409 / 360,704 | 80 / 20,480 | 136.74 |
| 512 | 311 | 1,296 / 663,552 | 79 / 20,224 | 231.67 |

同卡的 Q512 比 Q256 少了 28 个物理 decoder 波，但实算 decoder 行从 36.1 万增至
66.4 万，批墙钟从 136.74 秒增至 231.67 秒。两档是不同计算工作量下的运行，
这些时间不可用来判断 FA2 和 FA3 的同工作量差距。

历史 Transformers 原生 Q256 为 85/90、宏 TPF 25.510、TE 9.31%。历史 FlowBlock
Q512 为 84/90、25.390、4.51%。历史 IBS 及其他预算在同一基线表中。历史实现与
这次运行的硬件批形和执行栈有差异，Q256 的正确题数相同也不足以证明逐题等价。
[原生、FlowBlock、Optimus IBS 与历史 v1](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)。

[汇总 JSON](fixed90-gemma-srt.json)保存两卡回执、账单和评分文件的 SHA-256。两臂
均退出 0。注册权重和 tokenizer 文件经完整 SHA-256 检查，实际 checkpoint 路径由
运行中的命令行回执核对。此次生成使用旧版收集器；新版新增的逐次 encoder 入口钩子
和 logits 非有限值检查没有在此次采集中运行。逐题输出留在 n164。

## DiffusionGemma SGLang HTTP 五档冻结 90 题回归

沿用同一份冻结题单、原种子、2,048 token 上限和评分器。每档分成六组，每组
15 个 HTTP 请求，最多六条活跃请求。sliding 层用 FlashInfer FA2，full 层用
SGLang Triton。H800-4 运行 Q32、Q128，H800-0 运行 Q64、Q256、Q512。

客户端核对题面 token 的哈希、种子、上限以及最终响应中含 EOS 的完整 token
序列。每个 decoder 波核对唯一物理 forward、原生 encoder 的实际入参长度
与生成期 encoder 账单。组末读取 SGLang 的 request row 和驻留 KV 池，
确认 6 个请求行与 16,384 个槽均释放。评分检查按题对齐原进程内运行。

| 固定 Q | HTTP 正确 / 原 30 | 宏 TPF | Token efficiency | 进程内正确 | 改对 / 改错 | 完整输出 ID 相同 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 84/90 · 29/30 | 4.808 | 15.36% | 82/90 | 2 / 0 | 35/90 |
| 64 | 87/90 · 29/30 | 8.260 | 13.54% | 86/90 | 1 / 0 | 7/90 |
| 128 | 82/90 · 26/30 | 13.145 | 11.93% | 81/90 | 3 / 2 | 22/90 |
| 256 | 85/90 · 29/30 | 23.157 | 8.52% | 85/90 | 0 / 0 | 76/90 |
| 512 | 83/90 · 28/30 | 24.682 | 4.80% | 82/90 | 1 / 0 | 79/90 |

450 条均到 EOS，评分器没有超时。Q32 有一条在旧进程内运行达到生成上限，
此次改为 EOS。历史 Transformers 原生 Q256 为 85/90、宏 TPF 25.510、TE 9.31%。
HTTP Q256 的正确题数相同，宏 TPF 低 2.353，TE 低 0.79 个百分点。
[历史原生、FlowBlock、Optimus IBS](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)。

| 固定 Q | 物理 decoder 波数 | 请求级 decoder F / Q | 生成期 encoder F / Q | 六组墙钟合计 s |
|---:|---:|---:|---:|---:|
| 32 | 1,432 | 6,592 / 205,900 | 79 / 20,224 | 366.46 |
| 64 | 1,021 | 4,122 / 248,425 | 85 / 21,760 | 326.18 |
| 128 | 493 | 2,349 / 258,766 | 76 / 19,456 | 220.72 |
| 256 | 347 | 1,435 / 367,360 | 79 / 20,224 | 138.83 |
| 512 | 308 | 1,283 / 656,896 | 79 / 20,224 | 219.73 |

两轮使用同一题单、模型、停机条件和注意力路由，执行设备和并发请求实际
入队次序可能不同。配对输出差异同时包含这些因素。墙钟含 HTTP、排队、
prefill 和审计，不能用它与进程内墙钟直接计算 HTTP 的净开销。
两卡的生成回执与缓存清理均通过。H800-4 占卡守护退出 92，单独恢复后核对
唯一 GPU 进程和递增心跳。H800-0 守护退出 0 并完成回收。保留原始守护失败，
对五档独立复核生成、trace 和题单摘要后重启 CPU 评分，评分退出 0。H800-4
较早版本的生成期 encoder 逐题账单也已用输出长度和已提交块数补做离线对账。
[各档结果、退出状态及证据摘要](fixed90-gemma-http.json)。

## 如何选后端

在预算、实算 Q、可见 KV、物理块语义和硬件对齐后，以完整 forward、最终端到端延迟和吞吐选择候选，同时附上上述精度证据。错误 KV 地址、跨请求串读、错误块间可见性、非有限值、偷偷跳过验证或不支持的形状不是可接受的浮点误差。算子延迟不折算为模型 tokens/s，未完成原生整请求对照的候选也不标“质量无损”。

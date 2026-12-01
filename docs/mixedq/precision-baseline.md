# 速度优先时，怎样记录推理精度？

**本项目的模型精度基线是各 checkpoint 在 Transformers 中的正常原生推理。FP32 attention 只用于排查算子，不是模型精度上限、任务真值或后端速度排名的门槛。** 不把基础框架或算子的具体精度模式混称为“原生”。本约定更新的是后续实验口径，不追溯改写历史数字。

| 比较 | 控制什么 | 回答什么 |
|---|---|---|
| 完整请求 vs Transformers 原生生成 | 同 checkpoint 和 tokenizer、输入、种子、生成参数、长度上限及评分器；记录 dtype、库版本、有效 attention 与 MoE 实现 | 同一题最终答案是否变对或变错？同时报告任务分数、逐题翻转、TPF 和端到端时间。原生实际算多少 Q 就报告多少，不虚构“小预算原生”。 |
| 同一决策点 vs 相同状态的 Transformers 实现 | 对齐已有 token、位置、可见 KV、随机数、自条件、可采样位置、物理块及验证阶段。只改变后端，独立保存每臂写回。 | logits 差多少？同一轮 M2T 的位置和 token、T2T、撤销、EOS/验证决定真的变了吗？不能把所有行的 argmax 不一致率当作任务错误率。 |
| 单层 vs FP32 数学实现 | 同一 BF16 Q/K/V、scale 和可见位置，FP32 累加，关闭 TF32 | 检查索引、掩码或数值异常，定位误差来源；不代表整模型正确率。 |

小预算若省略冷的 KV 行，或 Q512 同时计算两个块而原生只计算一个块，本来就不是相同操作。仍可做同题质量/速度对比；要归因到 kernel，另用同一合法稀疏状态的 Transformers 对照，注明这是研究实现，不是假想的原生小预算模式。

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

## 如何选后端

在预算、实算 Q、可见 KV、物理块语义和硬件对齐后，以完整 forward、最终端到端延迟和吞吐选择候选，同时附上上述精度证据。错误 KV 地址、跨请求串读、错误块间可见性、非有限值、偷偷跳过验证或不支持的形状不是可接受的浮点误差。算子延迟不折算为模型 tokens/s，未完成原生整请求对照的候选也不标“质量无损”。

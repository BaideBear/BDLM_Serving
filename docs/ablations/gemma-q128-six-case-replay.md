# Gemma Q128：六道翻转题从哪一步开始不同？

同一冻结 90 题、固定 Q128、`p=1/4`，三个完整端点逐题核对为 **88 → 83 → 82**。两次比较都没有错转对的抵消项。本次仅对六道翻转题做新 GPU 推理，不把六题当成新的总体样本，也不改变评分或发布指标。

| 端点 | 正确数 | 本次验证 |
|---|---:|---|
| S，A800，PyTorch 2.6.0+cu124 | 88/90 | 在 A2 重放最初 A3 的代码，六题的输出 IDs 和逐步事件与 A3 全部吻合 |
| S，H800，PyTorch 2.9.0+cu128 | 83/90 | 同一套 A800 原源码移到 H0，六题的输出 IDs 和逐步事件与历史 H0 S 全部吻合 |
| Fixed Request v1，H800，同一运行栈 | 82/90 | H0 正式入口的输出、逐步物理记录、EOS、评分和计算账单逐题复现；仅打开历史收尾融合的 S 在这六题上与 v1 完全相同 |

## 逐题

首轮 top‑1 比较的是同一 S 源码在 A2 与 H0 上的 **128 个物理 decoder 行**，不等于已接纳或交付的 token 数。首次接纳集合不同的 tick 从 0 起算。六题首轮的物理行、decoder 输入 token、self-conditioning 输入和请求采样器随机状态均一致。

| 冻结编号 | 任务 | 首轮 top‑1 不同 | 首次接纳集合不同 | A800 S / H800 S / H800 v1 | v1 被原评分器判错的原因 |
|---:|---|---:|---:|---|---|
| 16 | MATH `intermediate_algebra/955` | 14/128 | 0 | 对 / 错 / 错 | 末行计算得到 17，参考答案也是 17；整份输出没有 `\boxed{}`，原评分器未提取到答案。 |
| 24 | HumanEval/74 `total_match` | 68/128 | 0 | 对 / 错 / 错 | 两个列表的字符总数不等时选反，未通过 `['hi','admin']` 对 `['hi','hi']` 的断言。 |
| 25 | HumanEval/90 `next_smallest` | 44/128 | 0 | 对 / 错 / 错 | 输出停在 `unique_`，只有开头的代码围栏；评分器收到的代码包含反引号，语法检查失败。 |
| 29 | HumanEval/163 `generate_integers` | 51/128 | 0 | 对 / 对 / 错 | 收尾融合改变了第一块交付的一个 token，后文的自然语言进入被评分代码，产生 `SyntaxError`。 |
| 41 | GSM8K/951 | 40/128 | 2 | 对 / 错 / 错 | 输出 `\boxed{150}`，参考是 300；翻转不是由答案提取失败导致。 |
| 86 | HumanEval/134 `check_if_last_char_is_a_letter` | 38/128 | 0 | 对 / 错 / 错 | 被评分代码的三引号字符串未闭合，解析失败，未进入功能测试。 |

## 同卡隔离收尾：HumanEval/163

1. 在 H0 上反复使用同一题、种子与输入。S 与仅打开收尾融合的 S 在 decoder tick 0–23 的物理记录完全相同。差异从 tick 24 才开始：此时第一块欠 3 行 KV 写回，两边都不再采样该块。
2. S 的最后三次调用是 **写回 3 行 → 验证 `[0,128)` → 验证 `[128,256)`**。融合版是 **写回 3 行并验证 `[0,125)` → 验证 `[125,253)` → 验证 `[253,256)`**。这个块两边各用三次调用；不是少算了一次，也没有漏掉任何待验证行。
3. 第一块交给 encoder 的 256 个 token 只有块内位置 **251** 不同（从 0 起算）：` If`（1637）变成 ` Wait`（29202）。S 的整题生成用了 49 次 forward，融合版用了 67 次；后者的评分输入包含自然语言而报语法错。H0 上的正式 v1 与融合版逐步相同。这证明对这道题，改变验证时机和分组足以翻转得分，不证明融合在其他题或其他预算普遍有害。

## 归因边界与复算

五题在没有改变 S 策略时就因运行栈切换失分。两边均用同一历史 S 源码、冻结输入、模型 checkpoint、BF16、`sdpa`、`grouped_mm` 和 Transformers 5.12.0。首次 forward 的 top‑1 已不同，发生在采样和收尾之前。GPU 型号、PyTorch 和 CUDA 版本共同变化，不能单独归因给某种硬件。

### 首轮算子对照：锁定 attention 和 MoE 后，分歧还在吗？

两边各做六题 × 四种设置。每次从相同 prompt 重新 prefill，只取第一次 decoder forward 的 128 行，按物理位置比较采样前的 top‑1。默认设置在每台机器上均逐行复现上一次完整重放（各 768/768）；其余设置没有做整题评分。分母是六题的 768 个预测位置，不是 768 个独立样本，也不是正确率。

| 两边的算子设置 | A800 与 H800 首轮 top‑1 不同的行数 |
|---|---:|
| 各自默认 | 255/768 |
| 仅强制 SDPA math 后端 | 270/768 |
| 仅强制 MoE 使用 fallback | 220/768 |
| 两项都强制 | 182/768 |

第 24 题的默认 profile 记录到，两边均调用 efficient attention 60 次；专家矩阵乘法 A800 走 fallback 120 次，H800 走原生 grouped MM 120 次（均合计 prefill 与首个 decoder forward）。仅在同一台 H800 上切换 MoE 路径，六题就有 220/768 个首轮预测改变；同一台 A800 原本就在 fallback，重复选择它为 0/768。软件算子选择足以造成差异，但同时限制这两项也不足以消除跨环境差异。

第 24 题的四种设置下，encoder embedding 和第 0 层输入归一化的输出均跨机逐位一致；随后 Q、K、V 三个线性投影的输出哈希均已不同。**这是最早观测到不同的检查点**，在该层 attention 和 MoE 之前；哈希不能说明误差幅度，也不能区分 GPU 架构、底层 GEMM 库及其内核。需把设备与软件栈分开控制才能进一步归因。不能把首轮分歧数换算成会多答错几题。

[首轮 GPU 探针](../../experiments/t2t/serving_slots/ordered_p/gemma_q128_backend_probe.py) · [首轮对照复算脚本](../../tools/gemma_q128_backend_report.py)。n164 下的 `gemma-combined-sparse-h0.firstfwd.yZcQFecd/backend-summary.json` 保留逐题行数及检查点。A2 第一次因样本路径类型错误在模型预测前退出，使用修正路径后的 `a2-retry.ndjson`；H0 输入路径不受影响。

### 同一题、同一矩阵：比较 encoder 第一层 Q 投影

在第 24 题实际执行的 `encoder.language_model.layers.0.self_attn.q_proj` 上比较 `Y=XWᵀ`。两台机器实际收到的 BF16 输入 `[1,231,2816]` 和权重 `[4096,2816]` 的原始字节哈希、形状、步幅均相同，无 bias。两边默认输出哈希分别复现先前记录；在同卡对同一输入重复调用也分别逐位复现。GPU profiler 在单独重放该投影时记录到的 CUDA 内核不同：

| | A800，Torch 2.6/cu124 | H800，Torch 2.9/cu128 |
|---|---|---|
| 默认 BF16 GEMM | `ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn` | `nvjet_tst_128x80_64x8_4x1_v_bz_TNT` |
| 相对 FP64 后转 BF16 的参考值，不同元素数 | 1,324 / 946,176 | 1,148 / 946,176 |
| 仅关闭 `allow_bf16_reduced_precision_reduction` 后改变的元素 | 0 | 0 |

默认 BF16 输出跨机有 **250/946,176** 个元素不同，其中 **230** 个只差一个相邻 BF16 可表示值。FP64 原始输出哈希跨机不同，但将其各自舍入回 BF16 后，两份参考张量的哈希完全相同。可将该投影的分歧定位到实际的矩阵乘法执行路径；没有隔离出内核内部哪一步（如归约顺序）造成每个舍入差，更未隔离出 GPU 型号与库版本的独立作用。

**因果干预**：保持其余网络不动，只用上述相同的参考输出替换这一处 Q 投影。首个 decoder forward 的 128 行 top‑1，默认跨机有 **68** 行不同，替换后仍有 **62** 行不同。同卡比较替换前后，A800 有 **43** 行改变，H800 有 **40** 行改变。这证明该投影的细小扰动足以改变后续预测，但不是全部跨机差异的来源。68→62 是不同数的净变化，不等于“这层解释了特定六行”。本探针不生成整题、不重新打分，不将六题失分归因到单层。

[单层干预复算脚本](../../tools/gemma_q128_projection_report.py)。n164 原始回执及汇总在 `gemma-combined-sparse-h0.qproj.8NdKXHoW`，使用上节首轮对照的第 24 题作为核验锚点。

**一个容易读反的数：**历史 A800 的收尾开关保持 88/90，**82 题的全部输出 IDs 相同，8 题不同**，不是 82 题的 IDs 改变。本次证明融合 S 与 v1 同卡逐步等价的范围为这六题，不是全 90 题。

[六题机器可读摘要](../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q128-flip6.json) · [回执核对脚本](../../tools/gemma_q128_flip_report.py) · [H0 三臂重放](../../experiments/t2t/serving_slots/ordered_p/gemma_q128_flip_replay.py) · [两种 GPU 共用的原 S 入口诊断](../../experiments/t2t/serving_slots/ordered_p/gemma_q128_flip_a2.py)

n164 原始回执位于 `/data1/project_data/gx-erqw-20261123/results/`。复算脚本依次接受其中的 `gemma-combined-sparse-h0.flip6.0MdoUHCD` 和 `gemma-combined-sparse-h0.same-src-r2.LWMBY7OL` 两个目录。较早的 `gemma-combined-sparse-h0.same-src.59miN0yV` 在校验被装饰函数的源码位置时退出，未调用模型，不纳入结果。

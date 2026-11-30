# Fixed Request v1：固定 Q 单请求

**本版本锁定的是推理行为。** EOS 是最后一项验收；不增加 T2T 预测器，不按预算选临时策略，不调整阈值、重搜前缀份额或组合预算。完整性分三层：已锁定实现、已验证的 EOS 行为、统一入口在各档的正式 90 题成绩。后两者分别报告；历史父版、单题探针和部分分片不计入正式成绩。

| 模型 | 物理块 B | 请求全程固定选一档 Q | 暖态前缀份额 p | 实现 |
|---|---:|---|---:|---|
| LLaDA 2.1 mini | 32 | 4、8、16、32、64 | 1/8 | [open_combined_request](llada_combined_request.py)，SHA-256 `a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8` |
| DiffusionGemma 26B | 256 | 32、64、128、256、512 | 1/4 | [open_combined_request](gemma_combined_request.py)，SHA-256 `79ca51f357460219e8d4e368cf8a75aa9299bc5479616b3cd2626e8a26712655` |

可在 Git 版本 `6ed5fcfa0b9965ec3e60db339a7b480ed432eff8` 复现这两份实现及其依赖。不把测试驱动的更新算作推理算法的另一个版本。

直接从完整检出运行：[统一串行入口与两种模型的示例](../../../../docs/single-request.md#fixed-request-v1)。`run_fixed_request` 只调用上表已冻结的实现，返回实际生成账单和输出；旧 `open_strict_*` 不是这张表的入口。

## 统一入口实卡验收（11 月 30 日）

从 Git `def950026dbd26c0d555c3f63e26384aef34612d` 干净导出代码，在 n164 各用原物理卡重放两道已封存的题。输出 token 序列（Gemma 核对 SHA-256）、非特殊交付数 N 和下表账单均匹配。选题是为了覆盖双块和生成期 encoder 晋升；这四次重放**不增加样本量，也不改 90 题成绩**。

| 模型与硬件 | Q | 冻结题号 | N | decoder F / Q | 生成期 encoder F / Q | 总 F | 额外核验 |
|---|---:|---:|---:|---:|---:|---:|---|
| LLaDA 2.1，H4 | 64 | 84 | 250 | 20 / 1,216 | 0 / 0 | 20 | 每轮实算行数一致；16 轮双整块 |
| LLaDA 2.1，H4 | 64 | 76 | 63 | 4 / 170 | 0 / 0 | 4 | 每轮实算行数一致；1 轮双整块 |
| DiffusionGemma，H0 | 128 | 82 | 265 | 17 / 2,007 | 1 / 256 | 18 | 输出 SHA-256 `8ed01e9c…b343e22` |
| DiffusionGemma，H0 | 128 | 87 | 257 | 18 / 2,134 | 1 / 256 | 19 | 输出 SHA-256 `152f7eb0…89d3e52` |

集群归档位于 `n164:/data1/project_data/gx-erqw-20261123/results`。H0 回执 `fixed-request-v1-h0-smoke.def9500/H0/summary.json` 的 SHA-256 为 `1d5d68b75aa3ee916f0c175c942ea58adcac612c654dbcacc74db3770a1df44a`；H4 的 `fixed-v1-smoke-H4-def9500.6Ai5ZiFg/worker.jsonl` 为 `8db39c3e93d419c0817bcb40de77eab5df0305c19939d6c7e2240ca1d05bf02a`。两边 worker 均以 0 退出；H4 外层脚本将占卡参数 `16` 与 `16.0` 按字符串比较，退出码为 70。独立复核确认占卡参数数值不变、心跳推进、各卡仅有官方占卡进程。各自首次验收脚本的输入/归档断言均在模型推理前退出，不计入重放数。

## 一次请求如何执行

1. 固定 Q，维护物理块位置、哪些行已有 KV、上轮改动但尚未用新 token 重算 KV 的位置，以及头块交付进度。Gemma 另维护有序验证游标和 encoder 上下文。首次访问未建 KV 的行按实际投影算，不能免费得到整块的 logits。
2. 稀疏采样轮先把必须写回的行放进预算。没有付清时按预算分轮；有暖态余量 `r` 时，连续已解前缀靠右最多取 `floor(p*r)` 行，MASK 从左到右选。不能为了凑满前缀份额而拿走最后一个可用的 MASK 位。此处的前缀是**当前物理块内**的前缀，不是清除历史上下文。可选份额与强制写回不是同一个量，Q4 的可选前缀为零。
3. `Q=B` 不提前开下一块；常规全块轮只算头块。`Q=2B` 有合格后块时，同一 forward 算两整块，无单独 OPEN。前块看不到后块，后块可读前块；各块内部双向。没有真实后块，不造假行。实算数可以小于固定预算。
4. 模型只在本轮已投影且采样器允许的位置做 MASK 解码或 T2T。LLaDA 使用固定的 `.85/.50`，前块仍在解 MASK 时不另给后块一个低置信保底；单块纯写回不采样。双块中，某个无 MASK 的块第一次纯写回时允许已投影的改动行参与 T2T；变更后仍须再次写回。Gemma 沿用自己的采样与验证，不能把 LLaDA 的 T2T 规则套过去。
5. **结束规则。** LLaDA 只从头块生成起点向右检查，在首个 MASK 前确认 EOS 才冻结交付前缀。此后仅把所有尚欠的 KV 行按绝对位置写回，含输出终点后的已改行；期间不采样、不晋升后块。Gemma 只认头块实际投影、按顺序验证所得的 EOS，不认后块草稿或随机重噪位置；末次写回有余量时可一起验证连续行。首个短验证片段不足一个 Q 时不单独触发早停。验证确认 EOS 后截断，无后续 encoder 晋升；无 EOS 且尚有生成空间时，以真正的 encoder 调用晋升并建立新一代缓存。收尾不是免费操作。

## 如何读成绩

- [本入口的正式 90 题结果，含原生、IBS、FlowBlock 同表对照](fixed_request_v1_results/README.md)。只纳入完整回执。`python -m tools.fixed_request_v1_table` 根据归档回执重新生成三个分组，未完成档保留为空缺。
- 质量是同一固定 90 题的正确数；另报原 30、新 60。宏 TPF 为 `mean_i(N_i/F_i)`；token efficiency 为 `sum_i(N_i)/sum_i(decoder_Q_i)`。`N` 只计交付的非特殊 token，不把 EOS、后块废弃的草稿或反复 T2T 当作新交付。Gemma 的生成期 encoder 计 F，encoder Q 单列，不进 decoder efficiency。
- [全档原生、Optimus IBS、FlowBlock 和历史消融](paired_results/README.md)与[选择依据](freeze-decision.md)是对照来源，不是本入口的全档成绩。原生 B 和 Flow W2 只放在对应的真实预算上。质量优先；不宣称每个档位都快于基线，也不把 TPF 解释成墙钟加速。
- [LLaDA 的实测 EOS 单因素](paid_eos.md)：Q4/8/16 各 90 对同卡，交付 IDs 不变，整体各净省 624、281、120 次生成 forward。该对照说明 EOS 策略本身的效果；不等同于组合入口的新跑结果。

## EOS 验收结论：采用 v1

| 实际请求 | 检查结果 |
|---|---|
| LLaDA Q64，[双块后头块确认 EOS](llada_combined_eos_positive.json) | 第 23 次 forward 确认 EOS。第 24 次为 2 个头块行和 4 个后块行结清 KV；20 层与输出头均实算 6 行。没有再采样、交付后块或晋升。与关闭提前 EOS 的同题对照同为 89 个非特殊 token、24 次 F，decoder Q 为 1,333→1,337。 |
| LLaDA Q32，[到上限仍无 EOS](llada_combined_natural_q32.json) | 冻结题号 16 自然生成至 2,048，最终无欠账，没有虚构 EOS 结算。两臂完整输出和轨迹一致；该题答错，按原样计入。 |
| Gemma Q64，[稀疏验证中的 EOS](fixed_request_v1_results/gemma-q64-eos-gate.json) | 题号 1、10、20 都实际验证到头块 EOS，包括晋升后才结束的请求。题号 20 最后一轮仅投影 18 行；有序验证到块末，交付长度为 241（含特殊 token）。 |
| Gemma Q512，[全 90 逐题见证](fixed_request_v1_results/gemma-q512-eos-witnesses.json) | 90 题都出现头块验证到 EOS 后截断并丢弃后块，终止轮均不再编码；此前必要的 84 次生成期 encoder 仍付费。题号 0 的前一头块无 EOS、有一次真实晋升，下一头块在局部第 141 个位置确认 EOS，后块未交付也未晋升。 |

上述检查支持锁定收尾行为，不表示 EOS 本身给两个模型、每个档位带来质量或 TPF 增益。

## Gemma 大预算在同一请求上是否更好？

H4 上固定 Q256 与固定 Q512 的 90 对请求逐一匹配题号、输入 token 哈希与种子。从 Q256 到 Q512，3 题从错变对，5 题从对变错，其余 82 题对错不变。TPF 有 50 题上升、35 题下降、5 题不变；宏均值提高 0.986。两个预算的有效交付量也不同：31,305→32,144 token，生成 forward 为 1,454→1,400，实选 decoder Q 为 351,744→673,792。因而较大的预算提升了这批请求的平均 TPF，但既不能保证单个请求更快，也不能保证准确率更高。这是两条从头到尾固定预算的轨迹，不是一次请求中途换档的效果。

[逐题得失与原 30 / 新 60 汇总](fixed_request_v1_results/gemma-q256-q512-paired.json) · [在集群归档上复核的脚本](../../../../tools/paired_fixed_endpoints.py)。脚本读取与已发布结果 SHA-256 一致的 `complete.json`，按其 90 个哈希检查每题原件，只导出计数、题目索引与总账。

复现用的是同一个 `gemma_combined_request.py`。H0 的[小档测试驱动](gemma_combined_sparse.py)和[结果校验器](gemma_combined_sparse_receipt.py)分别负责生成与独立校验；H4 的[大档驱动](gemma_combined_h.py)记录两块和真实 encoder 账单。H4 初次正式运行的驱动哈希为 `5dc87479…`，仓库中带额外 EOS 记录的复跑驱动为 `4b7f6a38…`。已在集群对 Q256 和 Q512 的两次运行逐题复核：各 90 题的 seed、输入与输出哈希、质量、N、F、decoder Q 和 encoder Q 全部一致。配对统计取初次运行，不将复跑额外计为 90 题。

## LLaDA 小预算的收益是速度还是质量？

Q4、Q8、Q16 各自独立跑完相同 90 题，正确数均为 75，宏 TPF 为 1.664、2.631、3.809，decoder token efficiency 为 41.82%、33.82%、24.82%。固定一个预算看，这三档的三个指标都高于历史同档硬上限 IBS，但这不是同卡比较两种算法的因果检验。跨预算看，Q4→Q8 的 90 题 TPF 全升，正确答案 4 得 4 失；其中 14 对从一张 A800 换到另一张，不能把这 14 对的变化完全归因于预算。Q8→Q16 全部同卡，86 题 TPF 上升、4 题下降，质量 2 得 2 失。小预算更充足时，观测到的主要收益是每次 forward 的交付量，不是题目总分。

[相邻预算逐题比较（含同卡/换卡分组）](fixed_request_v1_results/llada-q4-q8-q16-paired.json)。在 n164 上使用 `python -m tools.paired_fixed_endpoints llada-small FULL_RECEIPT SHA256` 可从原始验收件复核。

## Gemma Q128 的成绩和证据边界

[独立实测](fixed_request_v1_results/gemma-q128-complete.json)：82/90、宏 TPF 12.872、decoder TE 11.60%；同一冻结面板的硬限 IBS 为 79/90、16.408、14.69%。v1 多答对 3 题，但每次 forward 的交付量和每个 decoder Q 的交付量都更低。原 30 题是 26 对 25，新增 60 题是 56 对 54。v1 的 2,614 次生成 forward 包含 81 次实际 encoder 调用；decoder 共投影 274,850 行，交付 31,887 个非特殊 token。此前父版检查在推理前误断言 `p=1/8`，与冻结的 `p=1/4` 不符。这次保留旧失败记录、独立测量固定候选；90/90 题都在验证到 EOS 后停止，但不据此宣称父子版等价。[运行及复核步骤](gemma_combined_sparse.md#q128-independent-measurement)。

[父版复核](gemma_combined_sparse_q128_parent.md)：只修正测试驱动中的 `p` 断言后，未修改的父版收尾模块仍显式限定 `q in (32,64)`。首题完成 prompt 编码，但 decoder forward 为 0，也就没有发生可比较的 EOS 行为。Q128 的固定候选成绩有效，不能由此给出父版分数或父子差值。

[与真正限额的 IBS 在同一块 H0 上逐题比较](gemma_h0_ibs_q128.md)：相同输入、种子和评分器下，v1 独对 7 题，IBS 独对 4 题，75 题双方都对、4 题双方都错。IBS 在 42 道题的 47 次调用上把 129 个拟选行压到 128；v1 与 IBS 分别实算 274,850 和 209,763 个 decoder Q，生成 forward 分别为 2,614 和 2,055。两同档算法不等于两者消耗相同的总计算量。

[Q128 的 TPF 差额分解](gemma_h0_ibs_q128.md#why-the-fixed-candidate-has-lower-tpf)：固定版比 IBS 低 3.537 TPF。逐题对称分解后，交付长度贡献 +0.593，decoder 次数贡献 −4.105，encoder 次数贡献 −0.025。10 个交付长度相同的请求全部需要更多 forward，其中 3 个请求的输出 token 也完全相同。这个结果将问题缩小到 decoder 调用次数，不足以判定某次写回或验证可以安全删除。

[同卡复现 90/90 条原始轨迹后的阶段分解](gemma_h0_ibs_q128.md#physical-phase-replay)：固定版相对 IBS，采样轮少 14 次，纯写回多 286 次，没有采样且不全是写回的轮次少 100 次，有序验证多 384 次，合计多 556 次 decoder forward。固定版 359 次纯写回全部用满 128 行；168 次验证已经同时支付写回。单独放宽短验证前缀的 EOS 等待，在现有轨迹上最多省 4 次 forward、增加 0.0141 宏 TPF。优先研究写回负债的形成和最终验证为何需要真实重算，不为这条短前缀规则改动冻结版。

## LLaDA 双块为什么没追上 FlowBlock？

[H4 上 6 题同卡、同输入和同种子的诊断](llada_flow_h4_matched6.md)不替代 90 题主表。Q64 对 W2，两者均答对 5/6；固定算法 TPF 13.406，FlowBlock 为 15.930。固定算法仅多交付 14 个 token，却多用 383 次 forward。题号 68 双方均交付 2,048 个 token、均答错，单题就多用 362 次 forward；同时，题号 80、84、88 也各自需要更多 forward，题号 72 则反而少用 2 次。因而这批题的差距不能用“固定版平均输出更长”解释。尚不能只凭这些计数把差距归因于 EOS、T2T 或某一种开块条件。

## 定版结论：10 档各 90 题

LLaDA Q32 为 **76/90、TPF 5.124、TE 13.24%**，比原生和 Flow W1 各多答对 1 题，但其 TPF 分别为 5.677 和 7.111。Q64 为 **75/90、7.638、8.10%**；比 Flow W2 多答对 1 题，TPF 低于 10.006，TE 也低于 11.61%。Q64 平均实算 62.34/64 行，预算基本用满；不能把差距直接归因于空槽。[Q32→Q64 的同卡逐题比较](fixed_request_v1_results/llada-q16-q32-q64-paired.json)中，84 题 TPF 升、6 题降，质量 3 得 4 失。Q16→Q32 则有 67 对更换物理卡，不作纯预算归因。

在 [90 题同卡单因素对照](fixed_request_v1_results/README.md#llada-paired-eos-and-writeback-ablations)中，Q64 保持 EOS 规则不变，允许第一次写回参与 T2T 后，31 题实际发生编辑，共 97 次；其余 59 题的交付、正确性、F、Q 完全不变。全体正确数 72→75（4 得 1 失），宏 TPF 7.535→7.638，少 70 次 F、4,227 个 decoder Q。反过来，保持写回 T2T 不变，仅开启头块 EOS 结算，输出不变，只少 2 次 F、多付 394 个 Q。Q32 的 EOS 结算同样不改交付，仅少 5 次 F、102 个 Q。因此保留 EOS 是为了结束语义正确，不把双块档的质量收益归给 EOS。[按有无编辑、EOS 信号拆分的明细](llada_combined_large_mechanism.json)。

Gemma 的[相邻固定档逐题结果](fixed_request_v1_results/gemma-sparse-adjacent.json)显示：H0 上 Q32→64 的 90 题 TPF 全升，质量 4 得 5 失；Q64→128 有 88 题 TPF 升、2 题降，质量 4 得 3 失（原 30 题 0 得 3 失，新增 60 题 4 得 0 失）。Q128→256 有 89 题 TPF 升、1 题降，但这里从 H0 换到 H4。Q256 质量与原生均为 85/90，TPF 为 23.792 对 25.510；Q512 对 Flow W2 为 83 对 84 题、24.777 对 25.390 TPF、4.77% 对 4.51% TE。

两模型的固定预算宏 TPF 都随预算逐档上升，质量不单调。就本面板而言，LLaDA 优势最清楚的是 Q4/8/16 对同档 IBS；Gemma 小档体现的是质量与 TPF 的取舍。以上是同一请求从头到尾固定预算的成绩，不是中途换档或墙钟加速结果。

**Gemma 大档：不是少数长输出拉低了宏 TPF。** [按原 30、新 60、基线输出长度及相同输出 IDs 分组的实测账单](fixed_request_v1_results/gemma-dense-paired-baselines.json)。Q256 对原生的宏 TPF 差为 −1.718，按逐题比值的对称分解，交付长度项 +0.094，decoder 次数项 −1.854，encoder 次数项 +0.042。Q512 对 Flow W2 的 90 题合计少做了 94 次生成 forward，但逐题 TPF 为 32 胜、8 平、50 负：总 forward 和宏平均回答的是两个问题。按 Flow 的交付长度取最长 23 题，本版平均高 0.504；剩余 67 题低 0.996。在输出 token IDs 也相同的 38 题中，本版有 24 题 TPF 较低。账单显示下一步若要解释大档性能，应关注 decoder 调用何时增加；它没有证明哪次写回或验证可以安全删除。使用冻结原题、种子和历史 prefill 长度匹配，未假定旧基线保留了逐 token 的输入证据。

在 n164 的固定 Gemma 环境中，从仓库根目录运行 `CUDA_VISIBLE_DEVICES="" python -m tools.gemma_dense_fixed_pairs /data1/project_data/gx-erqw-20261123` 可重建该对照。此命令只处理封存回执、题目和 tokenizer，不加载模型权重；原始输出留在集群。

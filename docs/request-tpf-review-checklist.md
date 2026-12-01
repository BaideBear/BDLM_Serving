# 固定 Request 与 Q–TPF 采样：独立审查清单

**交接对象：** 对 LLaDA 2.1 mini 与 DiffusionGemma 26B 做独立审查的 Agent。

**代码坐标：** `BaideBear/BDLM_Serving:T2T_experiments`。本文核对的采样代码基准是 `8bdfd8e87a42134b1accbdd164e9d94edb4e29bb`；固定 Request 冻结实现的重放坐标是 `6ed5fcfa0b9965ec3e60db339a7b480ed432eff8`。

**审查边界：** 单请求执行、反事实单步预算扫描、状态和数据有效性。先查代码和已有回执，不启动新 GPU 任务，不修改冻结规则，不自动修复或重试 `Verify frozen results`。以下复算命令只读取现有数据。

## 0. 先分清四种东西

| 对象 | Q 如何给 | 运行到哪里 | 能证明什么 |
|---|---|---|---|
| **固定 Request v1 正式成绩** | 选一档，全请求不换 | EOS 或正式评测上限 | 该固定算法的质量、整请求 TPF、实际 Q 和 token efficiency |
| **采样母路径** | 原生 B、原始 FlowBlock W2、非 2B 随机，三条各自独立 | EOS 或采样上限 | 状态从哪里来，以及母路径本身的输出和账单 |
| **单步预算探针** | 在同一结算快照上分别给每个合法 Q | 一次外部决策，所需内部调用结清后丢弃 | 这个状态上各档当步 M2T、T2T、交付与真实成本 |
| **曲线查询、换档试验** | 查经验分组或实验性控制器 | 查表无推理；换档实验另跑完整请求 | 查表误差或指定换档方案的效果；不能回填为冻结成绩 |

- [ ] **P0：审查结论必须标明属于哪一层。** 固定 Q=B 不等于模型原生 B，固定 Q=2B 不等于原始 W2；固定版的 2B 入场条件也不等于响应扫描的 2B 门控。采样器复用冻结部件，但包含专门的状态桥接和动作适配，不能统称为“直接运行固定 v1”。

## 1. 固定 Request v1：从行选择到输出

| 项目 | LLaDA 2.1 mini | DiffusionGemma 26B |
|---|---|---|
| 物理块宽 B | 32 | 256 |
| 固定档 | 4、8、16、32、64 | 32、64、128、256、512 |
| 暖态可选前缀份额 `p` | 1/8 | 1/4 |
| 解码／停止配置 | 冻结 MASK/T2T 阈值 `.85/.50`；不是采样原生母路径的 `.50/.50` | 使用原生 sampler、自条件和验证；固定 B 接入完整头块停止器，核验 `stability_threshold=1`、`confidence_threshold=.005`，不是 LLaDA 的阈值 |
| 请求入口 | [LLaDA CombinedRequest](../experiments/t2t/serving_slots/ordered_p/llada_combined_request.py) | [Gemma CombinedRequest](../experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py) |

共同入口：[run_fixed_request](../bdlm_serving/methods/t2t/fixed_request_v1.py)。冻结说明含两个入口的源码哈希、GPU 重放回执与 EOS 见证，见 [Fixed Request v1](../experiments/t2t/serving_slots/ordered_p/fixed-request-v1.md)。权重身份见 [LLaDA](../benchmarks/checkpoints/llada21.json) 和 [Gemma](../benchmarks/checkpoints/diffusiongemma.json)。固定入口默认 `cap=2048`；不能把采样的 512/1024 或其他历史 cap 直接套到固定成绩。

### 1.1 共同逻辑和模型分支

- [ ] **R1 / 状态与位置。** 核对 prompt、生成区间、物理块边界、绝对位置、有效行和 cache 可见性。保留头块写回欠账、已建 KV、头块/后块身份与交付前缀；Gemma 另保留 accepted 状态、sampler、自条件、验证游标和 encoder epoch。首块/尾块有效范围可能不足 B，不把 padding 当真实行。
- [ ] **R2 / `Q<B` 预算分配。** 从已获准的头块选真实行：必刷按绝对位置优先；暖态余量为 `r` 时，当前物理块内最左未解位置之前的连续已解、已驻留且干净前缀，按右缘优先选至多 `floor(p*r)`；未解候选按物理顺序，至少为可选的未解行留一席。`p=0` 仍支付必刷且照常读取合法历史 KV；LLaDA Q4 的可选前缀向下取整为零。检查集合去重及纯还债分支，不凭空用未投影位置的 logits。
- [ ] **R3 / 冷行、实算和采样不是一回事。** 对照 [choose](../bdlm_serving/methods/t2t/budget_family.py) 与 [ordinary_call](../bdlm_serving/methods/t2t/active_coverage.py)。LLaDA 不启 `separate_first_visits`、`resample_paid`，不能把 `U>0` 写成“一律先把 U 刷完”；正常抽取的 MASK 可以同时属于 U。Gemma 启用首次访问与暖态采样分组：有冷候选时先处理该组，稀疏纯还债不采样；暖态混合采样轮可消费已实算的写回 logits。检查实投影集合、采样集合和实际写入集合分别入账。
- [ ] **R4 / 正常 B 与 2B。** 固定 Q≤B 不提前开后块，采样轮 Q=B 覆盖有效头块。固定 Q=2B 在该模型允许且有有效后块时，同一 decoder forward 投影两个有效物理块跨度，不加独立 OPEN；单块、首尾裁剪或写回时应按实算数记账，不凑满。块内双向、前块看不到后块、后块可读前块的合法 KV。建议核对 [LLaDA 双块](../experiments/t2t/serving_slots/ordered_p/llada_v5_2b.py) 与 [Gemma 双块](../experiments/t2t/serving_slots/ordered_p/gemma_combined_request.py) 的实际准入，而非套用母路径的 `.8`。
- [ ] **R5 / Token 更新及交付。** 本轮 MASK 转 token 和 T2T 仅作用于符合模型采样规则的实投影位置；修改后形成下一次 KV 欠账，不把当前 forward 用旧输入写出的 KV 当成已更新。后块可以取得内部进展，但正式账本的 `dN` 只计不可撤销交付；后块草稿不是独立终点。不把 T2T 算成新交付。
- [ ] **R6 / LLaDA 双块例外。** 头块还有 MASK 时，不额外给后块一次低置信硬填保底，后块自然达到阈值的写入仍可发生。单块纯写回不采样；双块内某个无 MASK 的物理块第一次写回时，可让已投影的 dirty 行参加一次 T2T，实际变更仍要再次写回。查 [选择器](../experiments/t2t/serving_slots/ordered_p/llada_fixed_request.py) 与 `CombinedRequest._call` 的一次性账本。
- [ ] **R7 / LLaDA EOS。** 查 [PaidEOSRequest](../experiments/t2t/serving_slots/ordered_p/llada_fixed_eos.py)：头块从有效生成起点到首个 MASK 之间确认 EOS 才冻结交付；再按预算结清所有需要的 KV 写回（包括 EOS 后已改行），不采样、不把后块晋升或交付。无 EOS 到 cap 与不收敛是不同结果。复核一个双块已暖后收到头块 EOS 的见证，以及一个到 cap 不触发 EOS 的见证。
- [ ] **R8 / Gemma 收尾与晋升。** 只把头块实际按顺序验证的前缀用于 EOS；后块草稿和随机画布位置不触发停止。末次写回可与有序验证共用 forward；初次合并的短验证片段本身不触发提前停止。验证确认 EOS 后截断，丢弃后块，无后续生成期 encoder；若非 EOS 且还有空间，真实 encoder 晋升、新 epoch 不能沿用过期 decoder KV。复核 `close_call`、`_close`、`_advance` 的游标、输出和实际 encoder 账单。

### 1.2 定版依据与覆盖边界

- [ ] **R9 / 选参证据。** 在不开后块的稀疏父版上比较 `p=0, 1/8, 1/4, 3/8`，MASK 顺序与前缀右缘不变。每模型跨三个小档共用一个 `p`，按最差档正确数、正确数合计、相对零份额的 TPF 几何均值、较小份额排序。有前缀的干预也改变 MASK 名额和编辑机会，不能只归因于 KV 新鲜度；Q=B/2B 全块投影不参加比例归因。阈值证据、提前 OPEN 的负结果、动态份额、EOS 和 T2T 要分别看同父版配对。入口：[消融索引](ablations/README.md)、[图解](ablations/request-convergence.html)、[定版取舍](../experiments/t2t/serving_slots/ordered_p/freeze-decision.md)。
- [ ] **R10 / 核对十档正式表。** [正式 90 题与基线](../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md) 有 all90、original30、原新增 60 及实际行数。核对每行来源，区分重新执行、父版复用、资格探针；尤其 LLaDA 小档要对照 `llada-small-complete.json` 和 `llada-large-complete.json` 中不同回执，不能把后者的 6 个小档资格探针当成全量，也不能把旧 Q4 的 `1.660` 拼到正式版 `1.664`。同题或同种子不等于同卡；Optimus IBS 的 2B 点是 nominal、仍为单块执行，不等于实投 2B。LLaDA Q32 新版质量 `76/90` 但 TPF `5.124` 低于原生 `5.677`；Gemma 小档 TPF 未全面超过 IBS。不要把定版等同于全面获胜。

## 2. 采样协议：状态从哪里来、每个状态算什么

### 2.1 题集与三条母路径

- [ ] **S1 / 原面板。** 每模型用同一份冻结 90，GSM8K、MATH500、HumanEval 各 30；原 30 是其中固定子集（不是独立测试集）。核对 [冻结清单](../benchmarks/frozen90/manifest.json)、输入模板、种子、题号、模型版本、路径与 cap。采样 cap **LLaDA 512 / Gemma 1024**，均为生成长度，不含 prompt。到 cap 不是 EOS。
- [ ] **S2 / 三条母路径。** 每题独立重置种子，分别运行原生 B、仓库原始 FlowBlock W2、随机单块预算，直至 EOS/cap。随机路径每次外部决策等概率从 `{B/8,B/4,B/2,B}` 选一档，不随机 2B，抽档 RNG 与模型生成 RNG 分离。FlowBlock 的物理投影含 padding 与有效双块要分别识别。核对 [LLaDA 入口](../experiments/t2t/serving_slots/response90/llada_formal.py)、[原始 W2 观测](../experiments/t2t/serving_slots/response90/llada_flow_mother.py)、[Gemma 正式入口](../experiments/t2t/serving_slots/response90/gemma_formal.py)。
- [ ] **S3 / 时间轴。** 决策点是母路径推进后、必要 commit/encoder/退休/晋升结算完成、下次计算前。不是每次底层 kernel 调用都设点，不扫 prefill 后单独的初始状态，不扫终态；结算掉 A 后下一个点属于 B。若某次验证调用还未发生，调用的前态仍属旧头块；不要把验证得到的 EOS/交付泄漏给前态。图册的全 MASK 第 0 帧是独立单块补采，不计入正式三条母路径。

```text
同题同种子独立启动母路径
  → 母路径推进一次，结清内部事务
  → 若 EOS/cap：只写终止记录
  → 否则：快照当前头块及可选后块
  → 分叉扫描全部合法 Q（每个候选执行一步并独立记账）
  → 丢弃候选的可写状态，再推进母路径
```

### 2.2 前态、合法动作、物理执行

- [ ] **S4 / 可观测状态。** 记录每块有效生成行数 `valid` 和 `M=未解/未接受`、`U=当前上下文未建物理 KV`、`D=已建但欠刷新` 的原始计数。U、D 互斥，M 可以与 U 或 D 重叠；`M=0` 不代表完成。Gemma 随机画布不能以 `token==mask_id` 代替 accepted 位图。另记录 `open_legal`、`tail_usable`、后块已驻留但暂停、收尾/重建、EOS 相关前态、验证游标和 epoch。题号、步号、块 ID 和未来生成长度不得当作通用推理阶段特征。
- [ ] **S5 / 合法档位。** 每状态都测四个常规档，只算头块且保留已有后块的状态；只有可新开或已有后块本轮可参与，才额外测 2B。检查停机/空间/后块身份与信号，以及晋升后旧信号已失效。**不合法、合法但无观测、实际 M2T=0 是三种不同情况。**
- [ ] **S6 / LLaDA 开块门控。** 按原 FlowBlock 口径，以更新前头块 MASK 为分母，真实 top-1 置信度达到 `.50` 的份额须 `≥.8`，再核对边界和 EOS。不能把稀疏未观测位置当失败。正式随机路径 `full_pre_head_v1`：只有母轮物理投影覆盖全部有效头块且拿到全部 MASK 置信度才可复用，否则在同一更新前状态隔离计算参考整块；额外 F/Q 单列、不改母路径。不应用 `M/B<1/4` 代替。查看 [门控](../experiments/t2t/serving_slots/response90/llada_uniform_gate.py) 和 [旧新对照](response90-collection-r2.md)。正式原面板稀疏／整块均可观测的 1,289 个点有 151 次判定翻转。
- [ ] **S7 / Gemma 开块门控。** 参考 [原 W2 适配器](../bdlm_serving/runtime/diffusiongemma_wave.py) 的「本轮新接受 / 更新前未接受」`≥.8`，并核对头块标识、EOS、预算与空间；不是基于 LLaDA top-1 置信度，也不是累计完成率。已有后块并不自动等同可算，验证/缓存状态可令其暂停。检查 [Gemma 探针](../experiments/t2t/serving_slots/response90/gemma_response.py) 与 `gemma_formal.py` 的真实快照、门控来源和晋升。
- [ ] **S8 / 重点核对探针与固定版之间的动作差异。** LLaDA 原生 `refresh=True` 时，探针可在实投影头块上继续 post-edit；Q64 此路应真实投影头尾两块，不是冻结单块 `M=0` 的纯还债。Gemma `ResponseRequest` 是换档探针适配器：小于 B 的新 epoch 可以多次按 Q 重建，并可保留本轮未算的后块。核对同一 `q` 在原生/随机/W2 快照上的 `phase/route`；不因 `(M,U,D)` 一致就推断转移一致。参考 [LLaDA 探针](../experiments/t2t/serving_slots/response90/llada_probe_round.py)、[动作差异实测](ablations/first-step-response/llada-switch.md)。
- [ ] **S9 / 分支隔离和真实稀疏。** 历史 KV 从同一 GPU 快照复制或复用；分支不能修改母路径的 KV、画布、欠账、已交付前缀、自条件、采样器和 RNG。模型应对每臂实际行集计算自己的注意力，不允许全块 forward 后截 logits 冒充稀疏。LLaDA `scan_menu` 合并兄弟臂为单个 padded batch，Gemma `Coordinator` 按实际宽度分批；矩形组 `lane数 × padded行宽 ≤512`。确认 `实际Q`、每臂逻辑 F、组物理 F/Q、padding 不混算；encoder、门控参考与数值对拍另记。Gemma 要求整个新 epoch 头块 KV 重建完毕，不能只检查已初始化子集；旧回执有 Q32/64/128 分别 8/4/2 次、均实算 256 Q 的见证。
- [ ] **S10 / 最低实卡对拍。** 每模型找初建、稀疏暖态、写回/验证、晋升后、合法 2B、EOS 前的已有见证；核对同状态串行与打包的选行、实付 F/Q、可见 KV、logit/置信度容差、写入与 M2T/T2T。不要求累积轨迹浮点逐位相同；没有见证的状态标为未验证并列复跑建议。已有资格记录：LLaDA 16/16 单步写入集一致，但无 T2T；Gemma 10 项中 7 项完全一致，1,449 个采样位置中 12 处接受位不同，双方均接受时 ID 一致。不能把有限资格样本当全量保证。见 [资格回执](../experiments/t2t/serving_slots/response90/README.md)。

## 3. 指标、曲线与统计

| 字段 | 定义 | 必查边界 |
|---|---|---|
| 当轮 **M2T** | 从未解/未接受变成已解/已接受的数量，当前图册纵轴是一次**外部决策的总量** | 2B 合计头尾块，同时保留分块值；不等待交付，不加 T2T；纯写回可为真零。一次外部决策可以含多个 F |
| `dN`、`dN/F` | 本决策实际不可撤回交付的非特殊 token 数，以及按实际生成 F 的比率 | 可一次交付多轮累计，也可 M2T>0 但 `dN=0`；旧曲线和旧预测误差是这个目标，不可贴到 M2T 上 |
| 整请求宏 TPF | `mean_i(N_i/F_i)`，`N_i` 为到 EOS/cap 交付的非特殊 token | 另可报告 pooled `sum(N)/sum(F)`，不得互替；Gemma 生成期 encoder 计入 F，prompt prefill 与探针不计 |
| 正式 decoder TE | `sum(N_i)/sum(q^{decoder}_i)`，分母累计实际选中并付费计算的 decoder Q 位置 | 不是预算上限、整块宽、padding、总 KV 读取跨度、FLOPs 或利用率；不用 probe batch 的填充行替代各 arm 实选 Q |
| 质量 | 完整请求的固定题面评分 | 单步分支无质量或后缀标签；同题跑多档/多路径仍是同一道题。同一选择面板不应当作独立外部验证 |

- [ ] **M1 / 版本口径。** [M2T 图册](ablations/first-step-response/state-atlas/index.html) 及 [生成器](../tools/response90_state_atlas.py) 是当轮 M2T 总量。旧 [FirstStepCurve](../bdlm_serving/methods/t2t/first_step_curve.py)、[旧交付曲线](ablations/first-step-response/README.md)、[留一验证](ablations/first-step-response/question-holdout.md) 主要是 `dN/F`。若要标成「M2T/forward」，必须显式除以实际 F 并另外命名，不能把现有 M2T 图直接读成它。
- [ ] **M2 / 建表不是精确匹配 MUD。** 基础接口按头块阶段（无 MASK、有 U 的冷态、暖态 M>B/4、暖态 0<M≤B/4）× 后块状态 × 合法 Q 分组，在支持该格的训练题里先做题内平均，再按题等权。状态样本数与不同题数同时报。`D` 细分和 controller 前态收尾预测是旧交付目标上的可选增量，见 [D 消融](ablations/first-step-response/debt-curve.md)、[收尾预测](ablations/first-step-response/closing-curve.md)。不能把历史上的 D/游标 MAE 改善称为已验证的 M2T 改善。
- [ ] **M3 / 稀疏支持和泛化。** 未命中格应 `null/NA`，不要补 0 或拿非法 2B 插值；小样本格需报告不同题数、分母、回退层级和不确定性。审查建议：保留原 90 训练、新 90 按任务域外验，或至少按整题留出；同题三路径不能分到两侧。按题聚类重采样评价方差。小样本可比较粗分组回退与分层收缩，但仅作待验证方案；同一状态的相邻预算增量用共同合法的配对样本计算，不直接减不同状态池的曲线。
- [ ] **M4 / 勿把当步结果外推。** 原 90 上 Gemma 的 228 对合法 Q256/Q512 探针 `dN/F` 全相同，但 M2T 总计 `766→9,524`。不能据此推断后块接受一定兑现为输出；分块接受与撤销、未来 F 和最终质量需要独立实验。当前正式数据既无每档共同后缀，也不是 serving 负载分布，不能宣称已实现原始目标中的远期收益或调度最优。参见 [原始目标](request-q-response-target.original.md)、[分块进展](ablations/first-step-response/block-progress.md)。

## 4. 原始数据、扩题与复算

### 4.1 账本与排除规则

- [ ] **D1 / 按路径身份封口。** 每路径检查模型、题目/种子、母路径、cap、执行器及题单版本、起止记录；每非终态检查 `4×K+E`（K 为锚点数，E 为合法 2B 数）、每臂选行与计数、组账、开块证据和块内原始 token。可以按记录回放 `accepted/dirty/eligible/initialized` 位图、增量和重复帧；未知位图不等于零，原始 KV 不在数据集内。母路径终止行没有候选扫描，但实际母调用仍计费。
- [ ] **D2 / 排除旧分片。** 只按封存清单纳入。LLaDA 取原始 W2、修订原生和修订随机：旧原生有 Q64 只投头块问题，旧随机门控不够严格。Gemma 取修订原生、修订随机、W2 主 84 + 补 6；排除旧 RNG 未重置、EOS 门反转/漏终止账单、晋升只重建第一段和 header/worker 不匹配的旧分片。排除 `.partial/.error`、`INVALIDATED.json`、资格重复和外来混入文件。详情见 [正式来源与哈希](response90-collection-r2.md)。
- [ ] **D3 / 原 90 封存对账。** LLaDA 270 条母路径，17,869 个状态、77,396 个分支（5,920 个 Q64）；Gemma 270 条、5,499 个状态、22,224 个分支（228 个 Q512）。合计 **540 条、23,368 个状态、99,620 个分支**。原 30 是包含关系：180 条、8,191 个状态、34,819 个分支。按题、路径、预算和版本定位差异，不把候选次数叫作额外题数或逻辑 F。
- [ ] **D4 / MBPP/MMLU 扩题。** 新题号 90–179，两模型共用。同一作者发布的 MMLU `test`，57 学科合并、按文件名/原行顺序建立 14,042 题的池，以 `20261201` 等概率无放回抽 60（实得 29 学科），不分层配额、不重抽。MBPP 从作者 `sanitized` 测试池 257 题用独立种子 `20261202` 抽 30，保留原断言。评分是 MBPP 隔离运行断言、MMLU 单一选项确切匹配；评分不是抽题/保留判据。检查 [扩题清单](../benchmarks/response_extension/manifest.json)、[生成器](../bdlm_serving/evaluation/response_extension.py) 与 [扩题说明](response-extension.md)。验收后按原题+扩题合并索引，每模型 180 题 × 3 路，原始旧轨迹保持原位和哈希，`frozen90/extension90` 分组不能丢。

### 4.2 到归档机核对

| 模型 | 归档根 `ROOT` | 原 90 的 `INDEX`（相对 `ROOT`） | 180 题索引（相对 `ROOT`） |
|---|---|---|---|
| LLaDA | `n32:/data1/gx/BDLM_Serving/results` | `response90-llada-uniform-fullgate-r3/analysis/llada-three-paths-final-270.sha256` | `response-extension-20261201/index-180.json` |
| Gemma | `n164:/data1/project_data/gx-erqw-20261123/results` | `response90-collection-analysis/gemma-three-paths-final-270.sha256` | `response-extension-20261201/index-180.json`，仅通过正式验收后出现 |

**2026-12-01（北京时间，交接快照）：** LLaDA 扩题已生成 180 题、540 路合并索引，SHA-256 `a69be8496244f7fbfe4eb0f2c18cc6380fa67580291051a1471cca1a151fe766`。新增 270 路贡献 2,202 状态、9,548 分支。Gemma 快照时新路径已封口 118/270（资格 6 + 正式 112），尚无最终索引；以归档现场为准，不把实时进度计入已验收数据。`response90_empirical`/图册现有正式入口仍按原 90 读取校验表；180 题索引封存不表示 180 题曲线或拟合已经重建。

### 4.3 建议先复核的见证

| 见证 | 预期 | 对照入口 |
|---|---|---|
| 固定 LLaDA Q64，头块确认 EOS、后块已投影 | 下一轮仍实付 2 个头块行和 4 个后块行，只还债，不再采样或晋升 | [EOS 逐步回执](../experiments/t2t/serving_slots/ordered_p/llada_combined_eos_positive.json) |
| 固定 Gemma Q512，题 0 跨过一次真实边界 | 有一次头块晋升和生成期 encoder；下一块验证确认 EOS 后截断，废弃当时的后块且不再编码 | [逐题 EOS 见证](../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/gemma-q512-eos-witnesses.json) |
| Gemma 原始 W2，题 3，决策序号 7 | Q32/64/128 开始于同一晋升后冷状态；分别 8/4/2 次 decoder F，均付 256 Q；当次交付为 0 | [W2 分片复核](response90-collection-r2.md) |
| LLaDA 原 90 随机母路径，Q64 门控修订前后 | 母轨迹、母账和 9,813 个锚点保持不变；候选资格及观察账可以不同 | [随机门控修订](response90-collection-r2.md) |
| 两模型 `U` 逐步归零的真实块轨迹 | 同一个物理块内从全 MASK、`U=B` 逐步初始化；按转移前状态画各 Q 的当轮 M2T，不用下一轮结果补前态字段 | [图册逐轮轨迹](ablations/first-step-response/state-atlas/index.html#partial-kv) |

### 4.4 复算入口

在相应归档机的代码根执行，`MODEL` 取 `llada21` 或 `gemma`；不要把原始轨迹复制到 Mac：

```bash
(cd "$ROOT" && sha256sum -c "$INDEX")
python3 -c 'from tools.fixed_request_v1_table import render; print(render(), end="")'
python3 -m tools.response90_empirical "$MODEL" "$ROOT" "$ROOT/$INDEX"
python3 -m tools.response90_state_atlas "$MODEL" "$ROOT" "$ROOT/$INDEX"
python3 -m tools.response90_partial_kv_trace "$MODEL" "$ROOT" "$ROOT/$INDEX"
python3 -m tools.response90_question_holdout "$MODEL" "$ROOT" "$ROOT/$INDEX"
```

扩题重建使用 [response_extension_index](../tools/response_extension_index.py)：`--new-root` 指向新合格分片（Gemma 分别传资格目录和正式目录，LLaDA 传 n32 的 `data`），并加 `--history-root "$ROOT" --history-checksums "$ROOT/$INDEX"`。有 `index-180.json` 时还须核对索引实际列出的 540 条路径、逐文件 SHA-256 和终点，不用目录是否存在推断完成。

## 5. 审查回执格式

请先列问题（`P0` 会使结果失效，`P1` 会改变解释或泛化结论，`P2` 是文档/复现缺口），再附未能复现项。每条使用：

```text
检查 ID | 结论（通过 / 有缺陷 / 未验证） | 模型 / 题号 / 母路径 / 决策序号 / Q
预期 → 实测 | 可复算命令 | 源文件行号或原始回执 SHA-256 | 影响范围
```

优先输出五件事：冻结版与探针动作是否被错当等价；EOS/晋升前后有没有读错块；2B 有无假投影或信号泄漏；M2T 与 dN/F 有无混用；原 90 与扩题的清单、指标和拟合是否各自可复算。若只有单点证据，明确限定到该点，不给整版判成已通过。

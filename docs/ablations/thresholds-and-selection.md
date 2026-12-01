# LLaDA 阈值、保底与选位：历史消融证据

资料范围：提交 `3a249c1` 中已跟踪的报告与紧凑回执。指标统一写作 **正确数 / 宏 TPF / decoder TE**；表头的样本量是每臂的题数。宏 TPF 是逐题 `交付非特殊 token / 生成 forward` 的平均，含生成期 encoder、验证与纯写回，不含 prompt prefill；decoder TE 是 `Σ交付 token / Σ实际读历史 KV 的 decoder 行`。正文中用“题数”标样本量，以区别账单里的交付 token `N`。旧报告若用不同效率分母，不能直接拼表。

**如何归因。** “单因素”指同一注册只改变一个规则，逐题输入、种子和配对设备等保持一致；改变规则后的输出、实际 Q 和 forward 可以分叉。跨设备但同题、逐轮回放、同状态反事实、纯账单机会都另标；历史 IBS、原生、Flow 只作参照。固定请求 offer 不自动等于逐轮实算行数或相同总算量；LLaDA 2.1 的物理块宽为 32。原 30 和新增 60 合成冻结 90，资格题在同一 90 内不再计一次。

**结论先读。** M2T 降阈值常抬高 TPF、却不稳定提质；最强的反例是全局 `.90→.50`。T2T 数值阈值与 `max_post_steps` 在已找到的成绩里都是固定配置或随执行器变化，没有独立数值扫描；“开一次编辑机会”不是“把 cap 从 16 调到 1”。Q64 去掉后块第二次低置信保底有同卡 90 对支持；Q8 限制保底竞争池没有收益。MASK 行身份本身能造成远大于部分阈值变动的差异。当前 [Fixed Request v1][v1] 是 `.85/.50`、LLaDA `p=1/8`、Gemma `p=1/4`，不要把历史的逐档最优阈值或紧凑 W2 的 `.80` 开块门槛代入。

## 1. M2T：只改 MASK 接受阈值

### 同卡三臂，冻结 90 题/臂

小档为单块、以最左未解 MASK 锚定宽度 Q 的前沿窗，先付必刷、零可选前缀、不提前开块；Q32 是每个生成 forward 实付 32 行的 **stock Flow W1**，T2T `.50`、post cap `16`。每组只在本行内比。[汇总及验收口径][grids]

| LLaDA 固定 Q / 回执 | 阈值 → 正确 / TPF / TE（正确数括号为原30+新60） |
|---|---|
| [Q4，H0][g4] | `.80` 73 (24+49) / 1.640 / 42.196%；`.85` **77** (25+52) / 1.604 / 41.023%；`.90` 73 (24+49) / 1.560 / 39.334% |
| [Q8，H4][g8] | `.80` 74 (23+51) / 2.774 / 35.218%；`.85` 73 (23+50) / 2.655 / 32.345%；`.90` **75** (25+50) / 2.518 / 31.699% |
| [Q16][g16] | `.80` 72 (24+48) / 4.231 / 28.134%；`.85` **77** (25+52) / 3.960 / 24.771%；`.90` 76 (26+50) / 3.620 / 23.986% |
| [Q32，stock W1][g32] | `.45` **79** (26+53) / 7.176 / 17.700%；`.50` 78 (25+53) / 7.175 / 18.568%；`.55` 73 (25+48) / 7.054 / 18.461% |

粗体是面板内按质量优先的选择，不代表对新题泛化。Q8 `.90` 比 `.80` 净多 1，原30 +2、新60 −1；Q16 `.85` 比 `.90` 救4丢3。Q32 `.45` 比自身同卡 `.50` 救2丢1，新60同为 53，略降 TE，两份 `.50` 同卡探针复用、另 268 份新实测；相比历史 Flow W1 的 `75 / 7.111 / 17.30%`，四题差异不能归给阈值。[各档历史父版与 IBS/原生参照][strong]

### 前沿窗 `.90→.80` 与独立中点复核

前沿策略约束不变，每臂 90 题；Q4–32 是单块，Q64 组有真实后块及因果掩码。前沿主对照可保持 T2T 配置 `.50` 不变而根本没有已解行可编辑。表中 IBS 是历史同题，不是第三条新跑臂。

| 固定 Q / 回执 | `.90` | `.80` | 历史 IBS |
|---|---|---|---|
| [Q4][f4] | 74 / 1.567 / 39.45% | 75 / 1.637 / 41.89% | 69 / 1.395 / 35.66% |
| [Q8][f8] | 75 / 2.518 / 31.70% | 74 / 2.774 / 35.22% | 72 / 2.364 / 29.36% |
| [Q16][f16] | 76 / 3.620 / 23.99% | 72 / 4.231 / 28.13% | 72 / 3.375 / 20.54% |
| [Q32][f32] | 72 / 4.702 / 17.97% | 73 / 5.575 / 21.83% | 71 / 4.495 / 15.23% |
| [Q64][f64] | 57 / 6.479 / 12.26% | 59 / 8.343 / 15.15% | 72 / 4.397 / 14.56% |

三臂表与本表有重合指标/题集，不能合计为独立重复。Q4 有两段各 42 对的原始传输退出码未知，已完整验真内容和实算账单（救3丢2）；不要写成所有退出码均已确认。Q16 救3丢7，少 2,282 F、25,985 行，不是保质优化。Q32 `.80` 仍慢于两个历史 W1（`75 / 7.111 / 17.30%` 和 `72 / 7.152 / 17.78%`）；Q64 `.80` 原30 15→21、新60 42→38，救11丢9，仍远落后 stock W2 `74 / 10.006 / 11.61%`。该档 IBS 是名义 C64、实测单块至多 32 行，#75 失败仍计入 90。参见[五档协议和基线敏感性][frontier]。

| 独立 `.90→.85` 配对 | 题数 | `.90` | `.85` |
|---|---:|---|---|
| [Q8，资格题][m8-6] | 6 | 6 / 2.639 / 35.09% | 6 / 2.862 / 38.41% |
| [Q8，全量][m8] | 90 | 71 / 2.499 / 30.81% | 73 / 2.659 / 34.26% |
| Q8，原30 / 新60 | 30 / 60 | 22 / 2.437 / 30.27%；49 / 2.531 / 31.09% | 23 / 2.562 / 33.71%；50 / 2.707 / 34.53% |
| Q8，资格题外 | 84 | 65 / 2.489 / 30.67% | 67 / 2.644 / 34.13% |
| [Q16，A0 资格题][m16-6] | 6 | 5 / 3.935 / 28.57% | 6 / 4.162 / 31.74% |
| [Q16，A800 全量][m16] | 90 | 74 / 3.665 / 23.76% | 75 / 4.044 / 26.28% |
| Q16，原30 / 新60 | 30 / 60 | 24 / 3.485 / 22.84%；50 / 3.755 / 24.26% | 24 / 3.848 / 24.22%；51 / 4.143 / 27.67% |
| Q16，资格题外 | 84 | 69 / 3.646 / 23.64% | 69 / 4.036 / 26.15% |

Q16 中点救4丢3，净多的 1 题全部来自资格组；不能用 A800 `.85` 减 H800 `.80` 推断效果。Q8 中点自己的 `.90` 是 71，不是 H4 三臂的 75。另有[固定六题角色账单][f6]，按 Q4/8/16/32 的 `.90→.80` 分别为 `6 / 1.572 / 40.26% → 6 / 1.673 / 42.98%`、`6 / 2.623 / 35.14% → 6 / 2.921 / 39.17%`、`5 / 3.651 / 26.53% → 5 / 4.554 / 34.72%`、`6 / 4.702 / 23.12% → 6 / 5.714 / 27.52%`（Q16 救1丢1；四档均无可编辑已解行）。[真双块 Q64 的 H0 六题][f64-6]为 `5 / 6.684 / 15.33% → 5 / 7.751 / 17.37%`，小样本表现未改变全量否决。[stock W1 Q32 六题 `.50→.80`][w1-6]为 `6 / 7.997 / 23.15% → 6 / 6.410 / 17.48%`，F 176→251，未证明提质。

### 原请求全局 `.90→.50`：三档稳定掉分；只放宽暖头也未保质

同卡、同请求规划和每块保底，T2T `.50` 不变。Q16/Q32 是仅头块的稀疏控制器（Q32 不是 stock W1），Q64 是完整头块、头块只剩 ≤1/4 MASK 才开后块。暖头臂仅在头块当轮之前已完成初始投影时对头块放宽；首访和后块仍 `.90`，不是 `quarter_edit_warm` 整套配置。[实验协议][admission]

| 固定 Q / 题群 | 题数 | `.90` | `.50`（或只在暖头 `.50`） | 救 / 丢 |
|---|---:|---|---|---|
| [Q16 全量][c16] | 90 | 55 / 2.723 / 13.45% | 42 / 3.181 / 14.92% | 8 / 21 |
| Q16 原30 | 30 | 18 / 2.494 / 12.78% | 16 / 3.220 / 13.20% | 3 / 5 |
| Q16 新60 | 60 | 37 / 2.837 / 13.83% | 26 / 3.161 / 16.11% | 5 / 16 |
| [Q32 全量][c32] | 90 | 72 / 4.513 / 16.62% | 51 / 5.968 / 19.15% | 2 / 23 |
| Q32 原30 | 30 | 23 / 3.945 / 14.94% | 16 / 5.629 / 17.43% | 0 / 7 |
| Q32 新60 | 60 | 49 / 4.797 / 17.62% | 35 / 6.137 / 20.11% | 2 / 16 |
| [Q64 全局，全量][c64] | 90 | 70 / 6.279 / 9.14% | 59 / 9.317 / 12.36% | 6 / 17 |
| Q64 全局，原30 | 30 | 24 / 5.643 / 8.64% | 19 / 8.510 / 12.00% | 3 / 8 |
| Q64 全局，新60 | 60 | 46 / 6.596 / 9.42% | 40 / 9.721 / 12.54% | 3 / 9 |
| [Q64 暖头，全量][c64warm] | 90 | 70 / 6.279 / 9.14% | 66 / 7.505 / 11.43% | 7 / 11 |
| Q64 暖头，原30 | 30 | 24 / 5.643 / 8.64% | 24 / 6.970 / 11.10% | 4 / 4 |
| Q64 暖头，新60 | 60 | 46 / 6.596 / 9.42% | 42 / 7.772 / 11.61% | 3 / 7 |

全量均无失败。Q16 原30 虽 TPF 上升，F 和 Q 均上升；全90 则两种实耗均下降。Q64 全局的三题资格曾从 `1 / 5.080 / 10.82%` 到 `3 / 9.633 / 11.39%`，与全量质量方向相反；同一资格的暖头臂为 `3 / 7.134 / 10.75%`。Q16、Q32 三题资格分别是 `3 / 2.537 / 14.22% → 2 / 3.594 / 18.38%`、`3 / 4.279 / 18.44% → 1 / 6.541 / 19.44%`。原30 的 Q64 全局臂里，T2T 次数 633→1,001、保底 2,544→1,181 是**轨迹后果**，不是另外改了编辑阈值或保底规则。

**真权重 CPU Q8 的 2×2 小试**（0/10/20，3 题，逐轮 ≤8，T2T `.50`），四臂都 **3/3**：固定 `K=0`，M2T `.90→.50` 为 `2.533 / 33.32% → 2.691 / 28.48%`；固定 `K=2` 为 `2.702 / 34.75% → 2.795 / 30.84%`。K2 只补空位刷新右端，不采样新行；可做固定 K 的阈值比较，不能做对角线归因。K0 的 #10 降阈值反而多 113 F。[逐题账单][cpu8]

**弱于全同卡的回归定位。** 零前缀的历史强前沿 vs 后来的 `.50/.50` 普通入口：Q4 `.85` `77 / 1.604 / 41.02%` 对 `.50` `64 / 1.665 / 41.65%`；Q8 `.90` `75 / 2.518 / 31.70%` 对 `.50` `56 / 2.742 / 31.38%`；Q16 `.85` `77 / 3.960 / 24.77%` 对 `.50` `58 / 4.009 / 24.70%`（各 90 题）。Q16 仅 30/90 对同卡，但 89/90 首次分叉时的实算行、采样行、提案和置信度相同，`.50` 多接纳；总体救1丢20。可定位首次动作，不能将这组三档当全同卡单因素。[强父版和首分叉证据][strong] · [旧比例矩阵][old-shares]

## 2. `.80` 开块门槛不是 M2T

| 注册 / 题数 | `.75` 开块 | `.80` 开块 | `.85` 开块 |
|---|---|---|---|
| [LLaDA Q64 紧凑 Flow W2][g64] / 90 | 77 (26+51) / 9.514 / 15.378% | 77 (27+50) / 9.723 / 16.953% | 74 (26+48) / 9.797 / 17.196% |
| [Gemma Q512 紧凑 W2][g512] / 90 | 84 (27+57) / 26.430 / 9.294% | 85 (28+57) / 26.339 / 9.393% | 85 (28+57) / 26.065 / 9.369% |

LLaDA 固定 `B32、MASK/T2T=.50/.50、post16`，只改用于开后块的比例门槛。相对 `.80`，`.75` 救2丢2，`.85` 救2丢5；206 份已验实测加原卡 64 份补测共 270，不含 CPU 预检。不要把早期 H4 紧凑 `.80` 的 `78 / 9.988 / 16.73%` 或原始 W2 的 `74 / 10.006 / 11.61%` 当同一网格的对照。Gemma 有已接受 EOS 则不新开，不提前结束；`.80` 只有 53 次真实 512 行，`.85` 与它正误逐题一致且 TPF 更低。Gemma 的原生 `stability_threshold=1` 与 `confidence_threshold=.005` 是停机判据，不是 LLaDA 接受概率。

**固定门槛、改统计量**是另一单因素：[普通请求 Q64][last-accept]在相同 `.80` 下，头块累计已解率 `70 / 8.350 / 16.44%` → 紧前一轮新接受率 `61 / 7.407 / 14.60%`（90 题，救2丢11），不能归给阈值数值。早期[立即开 vs 进度80及块间掩码的 CPU 因子实验][expanded]也不是数值扫参：真权重同 90 题、立即开时关/开掩码 `66 / 6.382 / 9.59%`、`71 / 6.449 / 10.02%`；进度80时 `69 / 5.912 / 11.69%`、`79 / 6.533 / 13.67%`。固定 progress80 的 GPU 掩码对照 `72 / 5.932 / 11.76% → 73 / 6.561 / 13.79%`（90 对）也只改可见性。

## 3. T2T 阈值、post-edit cap 与写回

**未找到只改 T2T 数值 cutoff 或只改 `max_post_steps` 的已提交三指标对照。** [采样器端点核对][samplers]中，IBS 通常为 M2T `>= .90`、T2T `> .50`（含合格的无 MASK 轮），Flow 为 M2T `> .50`、T2T `> .50`、逐物理块自然写入为零时才保底，post cap 16；Flow 的开块统计另有 `>= .50` 比较，不能换成 M2T 的严格大于。早期 [LLaDA 2.0 归档][llada20]无 T2T，IBS/OBS `.90` 和[原生缓存 B32 `.95`][llada20-cached]也不是 2.1 的单因素。下表改变的是**哪些已算位置、在哪一轮可参与编辑**，不是数值 `.50`。

| 单因素或混杂对照 | 题数 | 控制 → 处理（正确 / TPF / TE） | 边界 |
|---|---:|---|---|
| [Q4 前沿普通轮，dirty 只刷新→可编辑][dirty4] | 6 | 6 / 1.675 / 42.97% → 5 / 1.656 / 42.60% | H0 先导未过，不扩大；A2 无可验证对 |
| [Q16 前沿普通轮，dirty 只刷新→可编辑][dirty16] | 90 | 72 / 4.231 / 28.13% → 73 / 4.100 / 26.40% | M2T `.80` 固定；143 次编辑，多 1,442 F、17,789 Q；净得分来自先导，其余 84 持平 |
| [硬限 IBS4，无可采 MASK 时保留→禁止 paid-debt 编辑][ibs4-edit] | 6 | 5 / 1.5055 / 38.02% → 5 / 1.4432 / 35.20% | 同 H4；全部多出的 88 F、339 Q 来自一题 |
| [旧 Q32，dirty-only→full write 不采样][close] | 90 | 72 / 4.513 / 16.62% → 73 / 4.812 / 14.90% | 只改首次无 MASK 写回的投影覆盖；不测编辑 |
| 同一旧 Q32，full write 不采样→一次编辑资格 | 90 | 73 / 4.812 / 14.90% → 74 / 4.937 / 16.25% | 两臂首次投影相同，M2T/T2T `.90/.50`；196 次编辑，救4丢3；**dirty-only 直接比 edit_once 同时变覆盖和资格** |
| [有序 Q32，首次 dirty-only 写回不采样→允许一次 T2T][post32] | 90 | 77 / 5.33155 / 14.225% → 76 / 5.33120 / 14.178% | H4、`.85/.50`、`p=1/8`；失分来自原30，多 191 F/5,091 行，不采用 |
| [有序 Q64，固定无第二保底，首次无 MASK 写回允许 dirty T2T][post64] | 90 | 71 / 7.619 / 7.82% → 73 / 7.726 / 8.16% | H4 双整块；救3丢1；新改写仍欠 KV，不能外推到 Q32 |
| [v1 Q64，EOS 结算关闭，首次写回 T2T 关→开][large] | 90 | 72 / 7.53343 / 8.094% → 75 / 7.63682 / 8.107% | 单因素，救4丢1 |
| 同一 v1 Q64，EOS 结算开启，首次写回 T2T 关→开 | 90 | 72 / 7.53490 / 8.087% → 75 / 7.63837 / 8.100% | 单因素，救4丢1；31 题实际发生 97 次编辑 |

旧 Q32 的 3 题资格中 dirty-only / full write / edit_once 分别是 `3 / 4.279 / 18.44%`、`3 / 5.541 / 21.38%`、`3 / 5.237 / 18.16%`；原 30 为 `23 / 3.945 / 14.94%`、`26 / 4.741 / 15.34%`、`26 / 4.811 / 15.31%`，不是另外独立样本。冷 MASK 轮限定的[旧 Q4 三题与 Q8 原30 编辑试验][first-fork]也不能替代纯写回实验。v1 固定写回策略仅开 EOS 结算时输出不变：Q32 `76 / 5.12134 / 13.240% → 76 / 5.12417 / 13.244%`，Q64（T2T 开）只少 2 F、反而多 394 行；[小档有偿 EOS][paid-eos]同样是停止/欠账对照，不是 post cap。

## 4. Fallback：限制竞争池、取消后块保底、暂缓自然写入是三件事

| 对照 | 题数 | 控制 → 处理（正确 / TPF / TE） | 结果与适用范围 |
|---|---:|---|---|
| [Q8 H0：已付费混合调用，保底从全体已测 MASK 改为只在冷行选][fb8] | 90 | 70 / 2.424 / 32.08% → 70 / 2.410 / 29.90% | 只在无人过 `.90` 时改竞争池；救6丢6，80 题发生变化，多 2,134 F、14,505 行，不采用 |
| [Q8 A1：部分后块在首个融合 forward 去掉低置信 top-1][tail8] | 6 | 5 / 2.53598 / 28.70% → 6 / 2.55101 / 31.69% | 保持自然达标写入与 EOS；只救一题，另一题反而多 28 F；严格 stock 是另一个 `6 / 2.53548 / 33.41%`，没有全90 |
| [Q64 H800：双整块 stock 每块保底→不再给后块第二次低置信保底][fb64] | 90 | 62 / 7.099 / 6.58% → 71 / 7.619 / 7.82% | `.85/.50`、因果双块、正常过阈写入不变；救14丢5、83 题出现不同写入。不能用 A800 的 `65 / 7.120 / 6.68%` 作分母，也不能把之后 71→73 的写回编辑收益算给 fallback |
| [Q64：保留无第二保底，暂缓一次**自然**过 `.85` 的后块写入][successor] | 8 | 8 / 4.794 / 6.72% → 8 / 4.974 / 7.27% | 8 个后续 MASK 实测仍选回原 token 且过阈；净省 35 F 由一题主导，不推广双确认 |

Q8 H0 原30 是 `24 / 2.326 / 30.93% → 23 / 2.355 / 28.46%`，新60 `46 / 2.474 / 32.74% → 47 / 2.437 / 30.80%`。这与“给更多已投影 MASK 采样资格”不同，后者也可能改变自然接纳和保底候选。Q64 取消第二保底的原30 是 `18 / 6.425 / 6.39% → 25 / 6.813 / 7.46%`，新60 `44 / 7.435 / 6.69% → 46 / 8.022 / 8.00%`，两个题群方向一致，但新增60净多只有两题。对“同块已有真 T2T 时取消该块 fallback”，[端点归档][samplers]仅有 CPU 轨迹例证、暴露下界（59/90）与提案，无该策略的 GPU 质量结果。

## 5. 前缀和 MASK 选位

**MASK 物理行身份。** 同一前态不动债务、前缀、每块 MASK 名额和采样规则，仅换未解行的排序；全请求账单仍可分叉。

| 规则 / 固定档 | 题数 | 冷（未驻留）优先 → 处理（正确 / TPF / TE） |
|---|---:|---|
| [H0，改成最左未解，不看驻留][mask-h0]，LLaDA Q4 | 3 | 2 / 1.489 / 36.64% → 3 / 1.604 / 40.84% |
| 同上，LLaDA Q8 | 3 | 3 / 2.471 / 28.20% → 3 / 2.855 / 37.91% |
| 同上，Gemma Q32 | 3 | 3 / 4.464 / 14.24% → 3 / 4.775 / 15.35% |
| 同上，Gemma Q64 | 3 | 1 / 6.282 / 10.15% → 2 / 6.813 / 11.58% |
| [局部前沿窗口][frontier]，LLaDA Q4 | 90 | 22 / 1.256 / 27.93% → 74 / 1.567 / 39.45% |
| 同上，LLaDA Q8 | 90 | 44 / 1.964 / 19.13% → 71 / 2.499 / 30.81% |
| 同上，Gemma Q64 | 90 | 82 / 6.468 / 11.11% → 85 / 7.192 / 12.10% |

H0 共 24 份资格回执、12 个冷优先对照重现；[18 题注册][mask-reg]不是已完成结果。前沿窗口不是同一个 `left_first` 规则。窗口资格里 LLaDA Q16 `6 / 3.739 / 27.10% → 5 / 3.935 / 28.57%`（丢 #55），Gemma Q32 `5 / 3.834 / 12.91% → 5 / 4.562 / 14.90%`（救1丢1），未在该轮扩大。LLaDA Q4 窗口对同卡父版救52丢0，Q8 救27丢0，但 Q8 仍比历史 IBS 少对 1 题；不是通用 IBS 替代方案。初始 shared Q4 相对 capped IBS 净少 48 题且可选前缀实选为零；两个执行器的总差并不全是 MASK 顺序。[同题差异与选位注册][shared]

**前缀比例与机制。** 定版前[有序四份额矩阵][ordered]在稀疏普通轮无提前开块，只改暖态还债之后 `floor(p*r)` 的配额，取当前物理块连续已解前缀的右缘，至少为未解候选留一席。LLaDA Q4 的 `p=0` 与 `1/8` 实际均零可选行，成绩同为 `73 / 1.590 / 40.29%`，不能用来宣称刷新有效；Q8 从 `0→1/8` 为 `75 / 2.657 / 33.24% → 76 / 2.578 / 33.38%`，Q16 为 `75 / 3.981 / 26.68% → 77 / 3.705 / 24.81%`（各 90）。同一份额可以改变 MASK 名额、KV 和编辑机会，不能分离这几个机制。大档整块全选时，`p` 不控制实际选位。旧 `.50/.50` Q16 的 `p=0,1/16,1/8,1/4` 依次是 `58 / 4.009 / 24.70%`、`52 / 3.689 / 22.82%`、`52 / 3.743 / 24.02%`、`53 / 3.538 / 24.14%`（各 90）；不是更好阈值下的份额效应。[早期全比例数表][old-shares]

**其他位置策略与负结果索引：**

- [右端、均匀随机、最老端与用空位/等宽换位][prefix-window]；[供位来自普通回填还是 MASK][donors]；[投影照做但禁止前缀自身编辑/撤销][action-lock]。早期的 `K/Q` 用名义 Q 为分母，不等于有序暖态 `p`。同一 Q 下横向比才有意义。
- [已解旧位的局部定向与等席随机安慰剂][placement]、[几何选位对照][geometry]：按原 30 和各自注册解读，候选池并不限定在连续前缀内，名义 Q 也不是硬限。
- [保留 MASK 席、让席但不投影、或实际投影加编辑的三臂机制实验][prefix-mech]。H0 三题，Gemma Q32 的 TPF `3.599→4.257→4.464`，不投影那臂已获得大部分差异；Gemma Q64 最后一臂比空座臂少对 1 题。不是纯 KV 新鲜度实验，不是 18 题完成。
- [只用真空位补只读右端、已付费等待 MASK、饱和行交换][slot]。Q8 strict IBS 补最多两行的 90 对为 `72 / 2.3645 / 29.36% → 73 / 2.3866 / 28.63%`（原30 +2、新60 −1；不升默认）；不同的 H0 窗口母版补只读右端为 `71 / 2.315 / 29.21% → 71 / 2.293 / 27.37%`。H0 Q8 mixed call 从“所有 paid waiting”减到“仅最左未解 waiting”则是**采样资格**：`70 / 2.424 / 32.08% → 75 / 2.265 / 28.88%`（90 题）。H0 饱和 interior→MASK 换位三锚点零暴露，不是 90 题无效结论。
- [前缀刷新覆盖与后块首次构建][coverage]、[prefix clamp 与物理选位][clamp]、[Q16 小窗的采样几何][q16window]、[用上一轮置信度分配份额的历史诊断][grids]、[后块达到阈值前的独立 OPEN 及调度对照][ordered]。这些分别改变投影宽度、位置、采样资格、份额来源或开块时机，不能合称“阈值消融”。

**最容易误读的跨版对照。** 统一普通入口 Q32 与 stock W1 在同为 MASK `.45` 时仍为 `56 / 6.616 / 15.10%` 对 `79 / 7.176 / 17.70%`；统一普通入口 Q64 与历史紧凑 W2 为 `70 / 8.350 / 16.44%` 对 `78 / 9.988 / 16.73%`（历史点取强父版归档）。不同执行器的采样资格、prefill / prompt 尾部、首轮几何、写回、RNG、开块或终止可能变化，不是阈值解释。[大档回执][ordinary-large] · [首轮几何及同卡探针][frontier]。v1 正式五档成绩与逐题效应只读[v1 冻结成绩][v1-results]，不拼接本页各执行器的最好点。

[v1]: ../../experiments/t2t/serving_slots/ordered_p/fixed-request-v1.md
[v1-results]: ../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md
[grids]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/README.md
[g4]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q4.json
[g8]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q8.json
[g16]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q16.json
[g32]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q32.json
[g64]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q64.json
[g512]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/gemma-q512.json
[strong]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/strong-parents/README.md
[old-shares]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/fixed-share-comparison.md
[ordinary-large]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/ordinary-llada-large.json
[last-accept]: ../../experiments/t2t/serving_slots/controls/coverage-profile-search/llada-q64-last-acceptance.json
[frontier]: ../../experiments/t2t/serving_slots/controls/frontier-window/README.md
[f4]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q4-admission-content90.json
[f8]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q8-admission90.json
[f16]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-admission90.json
[f32]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q32-admission90.json
[f64]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q64-admission90.json
[f6]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-admission6-roles.json
[f64-6]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q64-admission6.json
[w1-6]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-w1-mask05-vs08-six.json
[m8-6]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q8-midpoint6.json
[m8]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q8-midpoint90.json
[m16-6]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-midpoint6.json
[m16]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-midpoint90.json
[dirty4]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q4-paid-dirty-edit-six.json
[dirty16]: ../../experiments/t2t/serving_slots/controls/frontier-window/llada-q16-paid-dirty-edit90.json
[admission]: ../../experiments/t2t/serving_slots/controls/llada-admission/README.md
[c16]: ../../experiments/t2t/serving_slots/controls/llada-admission/c16.json
[c32]: ../../experiments/t2t/serving_slots/controls/llada-admission/c32.json
[c64]: ../../experiments/t2t/serving_slots/controls/llada-admission/c64.json
[c64warm]: ../../experiments/t2t/serving_slots/controls/llada-admission/c64-warm.json
[cpu8]: ../../experiments/t2t/serving_slots/controls/llada21-strict-q8-factorial-cpu3.json
[expanded]: ../../experiments/t2t/serving_slots/EXPANDED.md
[samplers]: ../../experiments/t2t/serving_slots/controls/llada-sampler-endpoints/README.md
[llada20]: ../../archive/llada20-frozen30/README.md
[llada20-cached]: ../../archive/llada20-cached-b32/README.md
[close]: ../../experiments/t2t/serving_slots/controls/llada-close/README.md
[ibs4-edit]: ../../experiments/t2t/serving_slots/controls/llada-ibs4-no-mask-write/README.md
[first-fork]: ../../experiments/t2t/serving_slots/controls/llada-q4-first-fork/README.md
[post32]: ../../experiments/t2t/serving_slots/ordered_p/paired_results/llada-q32-post-edit-h4-completion.json
[post64]: ../../experiments/t2t/serving_slots/ordered_p/paired_results/llada_joint_factor_q64_compact.json
[large]: ../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/llada-large-complete.json
[paid-eos]: ../../experiments/t2t/serving_slots/ordered_p/paid_eos.md
[fb8]: ../../experiments/t2t/serving_slots/controls/llada-slot-allocation/c8-fallback-frozen90.json
[fb64]: ../../experiments/t2t/serving_slots/ordered_p/paired_results/llada-joint-fallback-q64.json
[tail8]: ../../experiments/t2t/serving_slots/controls/ibs-tail-fallback/README.md
[successor]: ../../experiments/t2t/serving_slots/ordered_p/llada_successor_fork.md
[mask-h0]: ../../experiments/t2t/serving_slots/controls/shared-request/mask-order-h0.json
[mask-reg]: ../../experiments/t2t/serving_slots/controls/shared-request/mask-order18.json
[shared]: ../../experiments/t2t/serving_slots/controls/shared-request/README.md
[prefix-mech]: ../../experiments/t2t/serving_slots/controls/shared-request/prefix-mechanism.md
[ordered]: ../../experiments/t2t/serving_slots/ordered_p/paired_results/README.md
[prefix-window]: ../../experiments/t2t/prefix_window/README.md
[donors]: ../../experiments/t2t/prefix_window/DONORS.md
[action-lock]: ../../experiments/t2t/prefix_window/ACTION_LOCK.md
[placement]: ../../experiments/t2t/placement/README.md
[geometry]: ../../experiments/t2t/placement/geometry-results.md
[slot]: ../../experiments/t2t/serving_slots/controls/llada-slot-allocation/README.md
[coverage]: ../../experiments/t2t/serving_slots/controls/prefix-coverage/README.md
[clamp]: ../../experiments/t2t/serving_slots/controls/prefix-clamp/README.md
[q16window]: ../../experiments/t2t/serving_slots/controls/llada-window-sample-q16/README.md

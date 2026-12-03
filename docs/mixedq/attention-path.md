# 异形组批的 attention、写回与建表成本

在 H800-4 上固定 Q 行、读写槽、BF16 输入和可见区，交错测量三个计时范围。
模型权重和完整 forward 的结果另见[整模型配对](decoder-grid.md)。

| 计时范围 | 开始到结束 |
| --- | --- |
| 算子 `attn` | 已建好索引及后端 plan，Q、K、V 已就绪，执行 attention 到输出完成 |
| 复用索引 `reuse` | 索引和 plan 已就绪，写入本层 K/V，必要时排列 Q 并回排 attention 输出 |
| 每波建表 `rebuild` | 从已知 CPU 读写槽和排列开始，下发索引并建 plan，执行上述写回与 attention |

两种路径值都是同步墙钟。算子列用 CUDA Event。墙钟和 CUDA Event 包络均有 P50/P95。
每个形状预热 6 次，30 次正式计时，各后端与计时范围随机交错。张量初始化与数值验证
排除在计时外。这里使用投影后的合成张量和私有驻留 slab。LLaDA 多请求样本以倒序输入
覆盖重排和回排，Gemma 从已按组准备的 Q 出发。未计入模型投影、Gemma Q 的
transpose/contiguous、服务准入、CPU 逻辑计划与所有权校验。LLaDA 与 Gemma 的正式
运行时都会在同一波内复用可共享的索引，不能把建表时延乘以层数。

| 层 / 后端 | 请求数 | 实算总 Q | 算子 CUDA P50 µs | 复用索引墙钟 P50 µs | 每波建表墙钟 P50 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLaDA FA2 | 1 | 4 | 44.2 | 67.8 | 452.0 |
| LLaDA FA3 | 1 | 4 | 52.8 | 81.7 | 274.5 |
| LLaDA FA2 | 448 | 9,828 | 320.8 | 416.1 | 17,127.2 |
| LLaDA FA3 | 448 | 9,828 | 320.8 | 433.4 | 30,178.1 |
| LLaDA Optimus | 448 | 9,828 | 1,627.1 | 1,707.7 | 99,718.9 |
| Gemma sliding FA2 | 6 | 1,056 | 120.9 | 148.1 | 786.9 |
| Gemma sliding FA3 | 6 | 1,056 | 100.8 | 127.7 | 934.9 |
| Gemma sliding FA2 | 42 | 7,392 | 450.7 | 564.6 | 3,679.4 |
| Gemma sliding FA3 | 42 | 7,392 | 388.4 | 505.6 | 5,493.8 |
| Gemma full SGLang Triton | 42 | 7,392 | 5,303.2 | 5,349.8 | 8,356.7 |
| Gemma full Optimus | 42 | 7,392 | 2,565.5 | 2,615.2 | 27,688.8 |

两个高混合样本的每请求前缀长为 86–513，含构造的开放后块；头块看不到尾块，
尾块可读两块。可见区在每个请求各自对齐的连续 slab 中，可直接表达为 Optimus 页。
真实请求的非页对齐后缀和页内断点仍需独立对照。Gemma full 的 Optimus 在已建表下
快约 2.1×。这次首轮基准的重建经过 `native_arm` 的源码审核、页校验和后端准备，这些步骤没有
分别计时。表中重建值是当前适配路径的代价，部署比较还需要验证审核移到启动后能省多少。

35 个后端形状都通过检查。每次先清空待写槽，再执行正常写回和 attention，核对写后 KV
逐位一致，并与按组独立的 FP32 算子参考对照，最大逐行相对 L2 为 **0.285%**。
这给出写回与合成注意力的证据。模型质量继续用原生 Transformers 的正常推理结果。

## 按后端构建索引

原适配在选择后端之前先构建通用 CSR（行指针和展开后的槽索引），FA3 随后还会构建自己
的填充页表。现在由后端只构建其实际使用的张量。FA3 直接用页表、每组 KV 长度和 Q 行指针，
FA2 保留 CSR、Q 行指针和 last-page lengths。Triton 和 Optimus 也只创建各自所需的输入。
槽位顺序、KV 写入、注意力掩码及 SGLang/FlashInfer kernel 均沿用原执行路径。

在 H800-4 的同一进程复用上述 15 个固定形状，每个后端新旧实现随机交错。下表为每波建表
路径的同步墙钟 P50，单位为毫秒。整体比值先为每个形状算新旧 P50 比，再对五个形状取中位。

| 层 / 后端 | 高混合的实际总 Q | 原 / 新墙钟 P50 | 五形状新 / 原中位 |
| --- | ---: | ---: | ---: |
| LLaDA FA2 | 9,828 | 17.28 / 17.19 | 0.956× |
| LLaDA FA3 | 9,828 | 30.15 / 19.92 | 0.661× |
| Gemma sliding FA2 | 7,392 | 3.72 / 3.68 | 0.976× |
| Gemma sliding FA3 | 7,392 | 5.49 / 3.88 | 0.710× |

35 个后端形状全部通过同后端新旧输出逐位一致、写回一致和 FP32 单算子检查。
FA3 的高负载路径削减了大部分与 FA2 的建表差距。这个 A/B 的同步计时停在单层
attention，整模型和服务仍需专门计时才能量化同一改动的加速。

带优化后的实际 SGLang HTTP 回归，两模型均选 FA3。LLaDA 的外部预算检查完成两个请求、
26 个物理波，其中 3 个混合波；逐请求输出 ID 哈希、F/Q、预算轨迹和 EOS 与 H800-4
的先前回执一致。请求池 4 行及 2,048 个 KV 槽全部回收。原始
`index-route-llada-http-h4-1796242593/sgl_fa3:budget-external.json` SHA-256
`5ac35026b83598af68e55680b0b5fbb57894abea449eb95e0a9d010e3a45e489`。
Gemma 的 7 个请求在 FA3 sliding / Triton full / SGLang 融合专家路径上通过同项回归。
[Gemma HTTP 与专家调用明细](gemma-moe.md#真实-http-动态组批)。

[245 条聚合 CSV](attention-path.csv)含 P50/P95、验证结果及原始文件 SHA-256。
原始回执保存在 n164 的 `attention-path-h4-1796241209/{llada21,sliding,full}.jsonl`。
新旧 A/B 回执在 `attention-path-lazy-ab-h4-1796241806/{llada21,sliding,full}.jsonl`。
复现用 `MIXEDQ_ENTRY=tools.mixedq_attention_path`、`GRID_PREFIX=512` 调用占卡守护器，
参数为 `llada21 sliding full`。A/B 复现将 `69c3050:bdlm_serving/runtime/mixedq_backends.py`
导出为同包下的旧模块，再将模块名传给 `ATTENTION_PATH_BASELINE`。汇总用
`python -m tools.mixedq_archive_capacity --attention-path RUN/{llada21,sliding,full}.jsonl`。

## 建表改动对完整模型前向的影响

从已经通过计时及账单校验的 HTTP 轨迹抽取真实 Q/K 与开块状态，以真实权重重建
resident KV 和请求输入。每个模型独立抽两组，LLaDA 测 12 个形状、实际 Q16–14,554，
Gemma 测 10 个形状、实际 Q128–7,200。这里包含从真实状态重组出来的压力并发，原服务未必
实际遇到同一批。LLaDA 前缀为 32–512，Gemma 为 33–527。每个形状固定物理布局，
轮前恢复同一 KV，2 次预热、7 次正式计时，随机执行 FA2/FA3 各自的新旧实现。
Gemma full 固定 SGLang Triton，专家固定 SGLang fused tanh，LLaDA 保持原生 MoE。

核对 44 个形状与路由组合的完整词表 logits 字节 SHA-256，均与同后端旧版相同。
额外见证每个前向的实际准备次数，LLaDA 每波一次，Gemma 每波两次。校验和恢复都在计时外。
回放墙钟涵盖重建物理计划、绑定、全部 decoder 层和设备完成。CUDA forward 从绑定完成开始，
包含完整模型与设备流间隙。LLaDA 在绑定阶段建表，Gemma 在 forward 内建表。

| 模型 / 后端 | 请求数 | 实算总 Q | 回放墙钟 P50，旧 → 新（ms） | 完整 CUDA forward P50，旧 → 新（ms） |
| --- | ---: | ---: | ---: | ---: |
| LLaDA FA2 | 640 | 14,554 | 411.06 → 409.27 | 174.35 → 174.30 |
| LLaDA FA3 | 640 | 14,554 | 427.30 → 416.66 | 174.23 → 174.65 |
| Gemma FA2 | 40 | 7,200 | 1,279.88 → 1,284.17 | 1,088.01 → 1,094.72 |
| Gemma FA3 | 40 | 7,200 | 1,281.36 → 1,276.67 | 1,089.31 → 1,086.19 |

LLaDA 的 6 个至少 128 请求形状中，FA3 的每形状配对差值中位再取中位，回放墙钟
少 **6.08 ms**，绑定少 **6.12 ms**，完整 CUDA forward 多 **0.15 ms**。Gemma 的 6 个
至少 12 请求形状中，FA3 的同口径回放墙钟多 **0.07 ms**，两次 40 请求测量方向相反。
这批数据未显示 Gemma 获得稳定的完整路径加速。受控 A/B 未计入实际 HTTP 排队和采样。

[176 条配对汇总](forward-metadata-ab.csv)有逐路由的 P50/P95、每次配对差值的中位数及获益
轮数。原始回执在 n164 `metadata-full-pair-1796243323/{h0/gemma,h4-timed/llada21}.jsonl`。
初次 LLaDA 任务读到缺直接计时标志的旧源，未进入模型前向，失败回执留在同一目录的
`h4/llada21.log`。补测用通过时序验收的源，SHA-256 写入汇总。
复现使用 `MIXEDQ_ENTRY=tools.mixedq_decoder_grid` 和 `ATTENTION_PATH_BASELINE`
及真实轨迹模式。用 `python -m tools.mixedq_backend_stats ROOT --metadata-glob PATTERN` 聚合。

## Uniform 与 mixed 的严格路径对照

在同一模型层型、请求数和预算总量下，对比均匀、宽分布、单组一个大预算的偏斜分布。
均匀以 B/4 或 B/2 为每请求预算。每八个请求共用一个前缀长度，混合分配只在同长度
组内重新分配 Q，因此逐请求可见 KV 地址、去重 KV 字节和有效 QK 对数完全相同。
所有臂共用合成 BF16 Q 和同一份驻留 KV，写回值相同，选中的位置按各自预算变化。
三种形状和各后端在同一进程中随机交错。每臂预热 6 次并测 30 次。
每个形状都用先清空再写回的方式验证写槽，与独立按组计算的 FP32 算子参考核对输出。

LLaDA 在 H800-4 测到 704 请求和 Q11,264。Gemma 在 H800-0 分别测 sliding 与
full，最高 48 请求、Q6,144。对照覆盖两个合成前缀长度范围，配置为 P512/P2048，
每组中的实际 KV 长度不等，Gemma sliding 的前缀可见上限为 1,023 行。
严格同工作量组只含当前块，带开放后块的测量见上文及[完整 decoder 配对](decoder-grid.md)。
Optimus 只测能直接表达成原版页表的地址，所有对照后端共用这些地址。

每个层型、后端和前缀设置有 24 个严格混合形状。对每个形状，先按交错轮次对齐做比，
取 30 对的中位，再跨形状统计。下表的“同后端”分母是该后端自身的均匀组批，“最快”分母
是同形状所有成功均匀臂中同步墙钟 P50 最低的一路。表中数值为**每波建表路径墙钟的
中位 / P95 比**。算子的 CUDA 比、复用索引路径及单形状绝对时延在 CSV。

| 层型 / 后端 | P512 对自身 | P512 对最快 | P2048 对自身 | P2048 对最快 |
| --- | ---: | ---: | ---: | ---: |
| LLaDA FA2 | 0.991 / 1.019 | 1.003 / 1.744 | 0.998 / 1.021 | 1.001 / 1.627 |
| LLaDA FA3 | 0.997 / 1.021 | 1.178 / 1.265 | 1.003 / 1.027 | 1.371 / 1.430 |
| LLaDA Optimus | 0.988 / 1.004 | 6.519 / 63.866 | 0.992 / 1.030 | 3.173 / 44.012 |
| Gemma sliding FA2 | 0.998 / 1.004 | 1.003 / 1.382 | 1.000 / 1.005 | 1.038 / 1.286 |
| Gemma sliding FA3 | 1.005 / 1.017 | 1.054 / 1.281 | 1.004 / 1.012 | 1.005 / 1.015 |
| Gemma full SGLang Triton | 1.323 / 1.787 | 1.323 / 1.787 | 1.432 / 2.010 | 1.432 / 2.010 |
| Gemma full Optimus | 0.993 / 1.018 | 10.550 / 33.861 | 0.996 / 1.009 | 5.837 / 23.265 |

在高并发子集（LLaDA 至少 448 请求，Gemma 至少 32 请求）分别检查 8 和 12 个严格混合
形状。FA2/FA3 的重建路径相对自身均匀的最大比值分别约为 1.006 和 1.015。
Gemma full Triton 在两组前缀的同口径最大值为 1.924 和 2.020。
Gemma full Optimus 的合成样本 CUDA 算子在 P2048 相对最快均匀的 P95 为 1.092。
表中的 Optimus 接入路径使用每波重新检查源码的旧实现。下节分别测量源码和页表准备。
当前保留 Triton 为 runtime 的 full 对照路由。

[1,512 条时延、校验与配对比汇总](matched-attention-path.csv)。
所有分臂的槽位写回均逐位一致，FP32 算子检查最大逐行相对 L2 为 0.296%。
原始数据位于 n164 的 `matched-attention-path-1796243633/h{0,4}-p{512,2048}/*.jsonl`。
复现将 `ATTENTION_PATH_MATCHED=1` 与 `GRID_PREFIX=512` 或 `2048` 一起设置，
用本页的 attention path 入口启动。FWD 账单与真实服务回归保持独立。

## Gemma full 复用已审核 Optimus callable

固定 Optimus 的 native kernel、权重之外的全部算子输入和逐请求物理页地址。旧臂每轮
检查提交、版本、ABI 和固定文件哈希，随后读取 kernel 与 utils 的源码字节并校验。
新臂在进程第一次使用时完成同一套检查并持有已加载 callable，后续每波重新转换物理页、
校验 contract 并构建 device metadata。源在进程生命周期内绑定，换源通过重启生效。
显式的 `native_arm` / `native_callable` 仍支持现场审核。

P512 与 P2048 各 36 个统一、宽分布和偏斜形状。两套实现每形状随机交错 30 对。
另外分别测 5 次准备阶段，插桩与主时延分开。以下阶段值先做每个形状的 P50，再跨形状取中位。

| 前缀 / GPU | 旧版源码审核（ms） | 旧版已热的字节复核与取得 callable（ms） | 准备到设备完成，旧 → 新（ms） | 写回、准备与 attention 路径，旧 → 新（ms） |
| --- | ---: | ---: | ---: | ---: |
| P512 / H800-0 | 18.29 | 0.22 | 20.17 → 1.91 | 21.84 → 3.12 |
| P2048 / H800-4 | 17.25 | 0.22 | 21.27 → 3.74 | 23.70 → 5.29 |

旧臂每次 prepare 都各执行一次审核和加载检查。新臂热态两项计数均为零，72 个形状
全部通过同后端输出逐位一致及实际写回地址验证。加载一次并未移除物理页转换成本。
以 48 请求、实算 Q6,144 的宽分布为例，P512 的 Opt 路径为 **25.35 → 6.76 ms**，
同形状 Triton 为 **7.53 ms**。P2048 为 **31.32 → 12.98 ms**，Triton 为 **17.64 ms**。
在两组各 24 个严格混合形状上，复用后的 Optimus 重建路径相对自身均匀的 P95 均为
**1.004**，相对同形状最快均匀的 P95 分别为 **1.634 和 1.461**。最快均匀的对照门槛
仍未达到，该结果也尚不验证线上页布局能否使用原版内核。

[72 个同形状及准备阶段明细](optimus-source-reuse.csv)。
原始回执在 `optimus-source-ab-1796244590/h{0-p512,4-p2048}/full.jsonl`。
复算用 `python -m tools.mixedq_archive_capacity --optimus-source-ab FILES`。

### 完整 Gemma 模型 A/B

H800-0，前缀 512、32 槽对齐的驻留夹具，固定 sliding 为 SGLang FA3，专家为
SGLang fused tanh。完整模型测 11 个形状，4 至 32 个请求、Q256 至 Q4,096，含
两组各有一个合法后块读组的夹具形状。每形状 2 次预热和 5 对交错计时。新旧均使用同一个
Gemma runner、相同槽位和同一份预分配 slab。针对各路由，核对新旧所有层的写槽 KV
及完整词表 logits 的字节摘要，全部一致。每个形状的底层指针也保持一致。

以每个形状的配对差值中位数为样本，复用 Optimus 源的整批墙钟中位节省 **17.07 ms**，
完整 forward CUDA event 区间中位缩短 **16.18 ms**。源码审查在 Gemma forward 的 CPU
提交路径中，因而 CUDA event 区间也会受 CPU 空档影响。较稳定的 4 请求宽分布，
完整 forward P50 为 **115.11 → 96.80 ms**，墙钟为 **137.76 → 119.43 ms**。
32 请求宽分布的 Opt 路径墙钟为 **1,290.57 → 1,266.82 ms**。对照使用同配置 Triton
和两份功能相同的 Triton 元数据实现，同一 32 请求形状的两臂 P50 差约 384 ms。
本次的整批重放存在大负载时延波动，不能以这些五次样本的 P50 排定路由。

[完整模型 88 条聚合与校验摘要](optimus-source-forward.csv)。原始
`optimus-full-model-ab-h0-1796244758/gemma.jsonl` 的 SHA-256 为
`2876d0f4bef2f14220ec78f5c7c254ce736bf03f3ba4158957cfbc021cb060f9`。
复现使用 `DECODER_MATCH_AT` 与 `ATTENTION_PATH_BASELINE`，固定其他层和专家路径。

### 真实 SGLang 分配器上的可表示性

H800-4 的突发回放用 60 个已登记请求、最多 6 个活跃、8192 个 page-one KV 槽、
FA3 sliding / Triton full 和 SGLang fused tanh。诊断对真实 decoder plan 的 full 层
物理槽顺序执行原版 Optimus 页 ABI 校验，没有改变本轮 attention 或搬移驻留 KV。

观测到 **0/269** 个完整 decoder 波可直接用页表表达，实算 Q139,257 均落在不可表达
的波中，含 74 个有开放后块的波。1,471 个可见组全部不满足 ABI，其首个拒因中，
1,445 个为物理页起点不按 32 槽对齐，26 个为页内槽不构成原版要求的连续前缀。
60 个请求均正常返回，59 个 EOS、1 个达到长度上限，全部请求行和 KV 槽已回收。
此结论适用于这次保留原地址的 page-one 服务路径。页对齐夹具和实际服务需分别比较。

[真实页布局汇总](gemma-optimus-real-layout.json)。原始
`gemma-optimus-real-layout-fixed-h4-1796245051/sgl_fa3.jsonl` 保存在 n164。
首次部署缺少题集清单，未进入正式回放。完整题集预检通过后重跑并封存。
复算使用 `python -m tools.mixedq_backend_stats ROOT --gemma-layout-audit TRACE`。

## Gemma full 使用原版 Triton 内核按 Q tile 分组

固定版本的 SGLang full Triton 在 H800 的 Q tile 为 32，给批内每组按最大 Q 发射
相同数量的 tile。小 Q 组的多余 tile 仍进入 kernel。候选将 tile 数相同的组打包，
逐组调用同一个 SGLang Triton 内核，再恢复原 Q 行顺序和输出。可见 KV 地址、写槽、
块间可见性与算术保持一致。如果全批只需要一个 tile 档，直接复用原单次调用。

H800-0 用相同的 72 个形状与直接 Triton 交错计时，所有形状的同输入 attention 输出
逐位一致。下表为每波建表、Q 重排、KV 写回和计算全部完成的同步墙钟。
前四列代表 48 请求示例。最后两列的数字分别是该形状类别下六个批大小的时延比
中位数和最大值。比值小于 1 表示分组提速。

| 48 请求的分布 | 实算总 Q | P512 直接 → 分组（ms） | P2048 直接 → 分组（ms） | P512 候选/直接（中位 / 最大） | P2048 候选/直接（中位 / 最大） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q64 锚点，宽分布 | 3,072 | 4.74 → 4.48 | 11.49 → 9.75 | 1.159 / 1.451 | 0.954 / 1.332 |
| Q64 锚点，偏斜 | 3,072 | 7.05 → 4.49 | 17.40 → 9.88 | 0.829 / 0.983 | 0.642 / 0.917 |
| Q128 锚点，宽分布 | 6,144 | 7.45 → 6.22 | 17.81 → 13.12 | 1.066 / 1.375 | 0.818 / 1.243 |
| Q128 锚点，偏斜 | 6,144 | 7.43 → 6.29 | 17.78 → 13.64 | 1.070 / 1.180 | 0.825 / 1.049 |

Q64 锚点的偏斜在两组前缀的 12 个批都获益。P512 的宽分布整体耗时有回退。
分组会增加发射次数，且需要打包和恢复行顺序，适用范围须通过整模型与真实服务测试确认。

[432 条分组与直接路径的配对汇总](gemma-triton-buckets.csv)。原始回执保存在
`gemma-triton-q-buckets-h0-1796245422/p{512,2048}/full.jsonl`。
复现设置 `ATTENTION_PATH_MATCHED=1 ATTENTION_PATH_FULL_BUCKETS=1` 并用守护器的 `full` 项运行。

### 完整前向和真实服务

最初的完整模型对照在逐位检查时失败。旧夹具在分布间交错，只复原当前分布自己的写槽，
可能留下其他分布此前写过、当前只读的 canvas KV。修复后恢复计划中全部可见的 canvas，
保留原槽地址，恢复和同步仍在计时外。按原配置重跑，三个锚点共 11 个形状全部通过
完整词表 logits 和实际写入的 KV 字节摘要一致性检查。首次失败回执保存在
`gemma-triton-qualification-1796245773/h0/gemma.jsonl`。

H800-0、前缀 512、sliding 固定 FA3、MoE 固定 SGLang fused tanh。每臂两次预热
和七次交错计时。32 请求的 Q4,096 宽分布从 **1,071.48 降至 1,066.30 ms**
（完整 forward P50），P95 从 1,112.20 升到 1,406.18 ms。
12 请求的 Q1,536 均匀两臂本应调用相同单 kernel，却测得 P50 577.39 和
266.91 ms，完整 forward 存在明显波动。该轮证明全模型执行和正确性，稳定时延优势
尚待复测。[22 条整模型聚合](gemma-triton-buckets-forward.csv)。

H800-4 另跑了七请求实际 HTTP 外部换档。两臂比对启用了同样的 FA3 sliding 和
SGLang fused tanh。输出 ID、结束条件、逐请求 F/Q、预算轨迹及组批摘要全同。
610 个 decoder 波实际走了候选 full 路由，其中 27 个混合波。4 个 request row 和
4,096 个 KV 槽最终全部归还。这组检验未计时服务速度。
[HTTP 的逐项匹配及回执摘要](gemma-triton-buckets-http.json)。

候选可显式配置 `BDLM_MIXEDQ_GEMMA_FULL=sglang_triton_bucketed`，当前默认使用直接 Triton。
复现完整前向使用 `DECODER_GEMMA_FULL_BUCKETS=1`、`DECODER_MATCH_AT` 和
`DECODER_GEMMA_EXPERTS=sglang_fused_tanh`。H800 原始完整前向回执在
`gemma-triton-buckets-restored-h0-1796246070/gemma.jsonl`，原始 HTTP 回执路径记录于聚合 JSON。

## Gemma full 按真实 Q tile 单次发射

复用 pinned SGLang unified extend 的 KV CSR、算术和原 Q 行顺序。异形组批时，为每个可见组
列出实际存在的 `(组号, 组内 tile)`，送进一次 Triton 调用。每个 head 发射的 tile 数由
`组数 × ceil(max(group_Q)/32)` 改为 `Σ ceil(group_Q/32)`。同一 tile 档仍走矩形网格。
请求预算 512 对应各自有合法 KV 读集的头、尾组。写槽、读地址和输出位置沿用原计划。
映射构造开销计入每波建表路径。

H800-4、P512/P2048 各 36 个形状，三路共用 Q 和 KV，组内重新分配 Q 后精确匹配可见对数、
读地址和实际总 Q。每臂 6 次预热、30 次随机交错计时。两档中直接、分桶和单次发射的
72 个形状均通过独立算子参考与写槽验证，两个候选的输出也与直接路径逐位一致。

| 前缀族 | 后端 | Attention GPU（混合／自身均匀） | 建表＋写回＋attention 墙钟（混合／自身均匀） |
| --- | --- | ---: | ---: |
| P512 | 直接 Triton | 1.843 / 3.518 | 1.354 / 1.842 |
| P512 | Q 分桶 | 1.262 / 1.657 | 1.403 / 1.646 |
| P512 | 单次发射 | **1.011 / 1.075** | **1.018 / 1.052** |
| P2048 | 直接 Triton | 1.911 / 3.684 | 1.453 / 2.032 |
| P2048 | Q 分桶 | 1.022 / 1.601 | 1.231 / 1.548 |
| P2048 | 单次发射 | **0.960 / 1.040** | **0.987 / 1.037** |

数值为 24 个严格混合点的跨 case 中位/P95。单次发射与同场三路中最快合法均匀比较，
每波路径中位/P95 为 P512 1.020/1.052、P2048 0.990/1.048。至少 32 请求的 12 个混合点，
相对自身均匀的每波路径最差比为 1.052 和 0.981。48 请求的 Q64 偏斜点，每个查询头的
发射 tile 从 384 减为 96，完整 attention 路径从 6.98 降到 3.49 ms（P512），从 16.94
降到 8.02 ms（P2048）。

![两档前缀下三个 Triton 路由的严格混合／均匀时延比](gemma-triton-q-tiles-attention.png)

原始回执 `gemma-full-compact-attn-h4-1796261635/p{512,2048}/full.jsonl`。
两份 SHA-256 按前缀升序为 `9c20ed1d872bb8741a7fa62eb38e5d08b4982ce7d1e3bfd774b592e415381b22`
与 `9a6fdfd1ddbeb9ba9e06f074b33c3206bd30ef5900885ed9a00b392df940471e`。
绘图用 `python -m tools.mixedq_plot_uniform_cost --attention-path CSV PNG`。
[逐臂三段计时与 tile 数](gemma-triton-q-tiles-attention.csv)。

### 对齐页上的同卡 Optimus 对照

H800-4 用同样的两档 72 个形状再跑四路。原版 Optimus 使用已审核 callable 的热态路径，
物理页首对齐，四路读取同一驻留地址。全部输出通过算子参考与写槽核对。表中比较单次
发射的混合臂和原版 Optimus 的同形状混合臂，按 30 次配对取每形状中位，再报跨形状中位/P95。

| 前缀族 | 纯 attention GPU | 每波建表＋写回＋attention 墙钟 |
| --- | ---: | ---: |
| P512 | 0.831 / 1.120 | **0.649 / 0.727** |
| P2048 | 1.456 / 1.700 | **0.744 / 0.851** |

P2048 的纯算子优势在 Optimus。48 请求的 Q64 偏斜点，单次发射与 Optimus 的纯算子
为 2.98 / 1.75 ms，计入写回和各自建表后为 8.17 / 11.10 ms。单次发射相对 Optimus
均匀臂的每波路径中位/P95 为 P512 0.648/0.725、P2048 0.745/0.850；纯算子比为
0.826/1.109 和 1.449/1.694。将原版 Optimus 纳入时，P2048 纯算子的最快均匀门槛未过。
原版 Optimus 只能覆盖这些页 ABI 可表达的几何。真实服务仍沿用现有的 page-one 驻留地址。

原始 `gemma-full-compact-optimus-h4-1796262123/p{512,2048}/full.jsonl`，SHA-256 按前缀升序为
`6400cfd317d7e6b8e9b725a2815ffa81e1d62a5b54e5d23098abd4f770c343a6` 与
`bee2496d05f811257c01e7fb18d693f103be4a975fc05feaa32eb5e8a3529286`。
复现额外打开 `ATTENTION_PATH_INCLUDE_OPTIMUS=1`。
[四路逐臂明细](gemma-triton-q-tiles-optimus.csv)。

### 完整 decoder 对照

H800-0，trace 前缀长 40–346，固定 FA3 sliding、融合 MoE、标准词表和两项主机优化。
同一进程测三路，各臂两次预热及八次交错计时。21 个输入形状的完整词表 logits 和实际
写槽摘要在三路间一致。严格的 11 个混合形状，单次发射的完整 CUDA 前向相对自身均匀的
中位/最差为 **1.000/1.001**，相对同形状直接 Triton **0.989/0.996**。分桶相对直接路径的
中位为 0.996。四个有后块的附加形状可见工作量增加，单列结果。

32×Q64 的单大请求偏斜，完整前向从 171.71 降到 169.61 ms。48×Q128 的宽分布中位从
447.71 降到 441.13 ms，候选 P95 为 742.27 ms，直接路径 P95 为 448.60 ms。该尾部也出现在
带合法后块的 48 请求形状。因此保留完整时延分布，并将候选作为显式路由。

原始 `gemma-fast-ragged-compact-h0-1796261769/gemma.jsonl` SHA-256
`c7943ed6886b1e87d0afe73c1466d82521c9d0aa803c389ca87699e3ace5e3f3`。
同配置的独立分桶复跑 `gemma-fast-ragged-buckets-h0-1796261366/gemma.jsonl` SHA-256
`a9cdd55c51e71aa4893125f364bff7230e7e03f2becacfb090fd17d1f22911f3`。
[完整 decoder 的时延和比值](gemma-triton-q-tiles-decoder.csv)。

### 混合预算的真实服务验证

H800-4 启用 `sglang_triton_compact` 后重放七条外部换档请求，sliding 固定 SGLang FA3，
专家固定 SGLang fused MoE，且始终启用两项主机优化。两臂各有 610 个 decoder 波、27 个混合波，
七条请求在输出 ID、结束条件、逐请求 F/Q 与 encoder F 上完全相同。比较按物理波顺序对齐，
预算、组和可见范围逐波相同。Q512→Q32→Q512 在同一 epoch 发生，降到 Q32 时暂挂 224 行
dirty KV。最终均归还 4 个请求行与 4,096 个 KV 槽。此对照验收了服务行为。
[同卡逐波对账摘要](gemma-triton-q-tiles-http.json)。

#### 真实混合负载的同卡服务时延

H800-0，固定 FA2 sliding、融合专家、原词表及两项主机优化。两臂使用同一个补丁后的
SGLang checkout。突发组和 700 ms 错峰组分别取预登记的 60 条，两组请求互不重叠。
每组从新服务开始计时，突发先跑直接 Triton，错峰先跑单次发射。各臂均收齐 60 条响应，
并验证请求行、8,192 个 KV 槽和缓存清理。

| 到达 | 整批请求墙钟（直接 → 单次发射） | 物理 decoder 波 | 实算 decoder Q | 完整 forward 波中位值 |
| --- | ---: | ---: | ---: | ---: |
| 突发 | 92.72 → 115.11 s | 283 → 286 | 131,695 → 138,164 | 83.08 → 86.54 ms |
| 错峰 | 126.86 → 122.41 s | 296 → 316 | 139,766 → 139,288 | 85.76 → 85.54 ms |

等量到达仍形成不同的实际组批和输出长度。剔除启动八波及新准入波，按有序请求与各组
实际 Q、可见 K 和状态元数据匹配，只得到 4 个突发几何与 5 个错峰几何的共同样本。
此处报告相同输入负载的服务观测。整模型 CUDA 区间和完整迭代墙钟的总 Q 留出结果见
[两条 full 路由的成本模型](total-q-cost.md#gemma-两条-full-路由的真实服务预测)。

原始回执保留在 `gemma-compact-http-paired-h0-1796262647/{burst-direct,burst-compact,paced-direct,paced-compact}`。
错峰直接臂的外层记录返回 141。该臂拥有完整 `pass` 收据、匹配源码/trace 摘要、全部请求回包和
`/flush_cache` 200。另核实了卡上占卡进程，保留该退出码及其完整测量。
使用 `--gemma-service-full-ab DIRECT_TRACE COMPACT_TRACE` 复算。
[复算入口](../../tools/mixedq_cost_fit.py) · [四臂 A/B 摘要](gemma-triton-q-tiles-service.json)。

#### 可逐波对齐的七请求服务计时

两臂在同一 H800-0 上启用基础 CUDA/墙钟计时，使用 FA3 sliding 及同一冻结外部预算轨迹。
包括合法后块暂停与恢复。两臂各 610 个 decoder 波，按物理波顺序核对请求、预算、组和可见范围，
并对齐七个请求的输出摘要、F/Q、encoder F 和结束状态，全部相同。剔除启动八波与有准入的波，
保留 596 对物理波，其中 26 对含不同预算。

| 对齐范围 | CUDA 完整前向中位/P95（直接 → 单次发射） | 整轮墙钟中位/P95（直接 → 单次发射） |
| --- | ---: | ---: |
| 596 波 | 48.79/73.02 → 48.95/72.77 ms | 62.10/144.35 → 62.22/141.43 ms |
| 26 个混合波 | 74.40/87.78 → 73.56/239.02 ms | 145.00/152.85 → 140.67/274.26 ms |

在 596 个成对波内，整轮墙钟比的中位为 1.003。26 个混合波的成对中位为 0.980，P95 为
1.423。混合波的典型时延略降，尾时延增加。这组真实服务数据支持保留直接 Triton 为默认，
单次发射保留为显式路由。原始 `gemma-compact-http-timed-dynamic-h0-1796264153/{direct,compact}`。
[逐波对齐与时延摘要](gemma-triton-q-tiles-timed-dynamic.json)。

复现单次发射先设 `BDLM_MIXEDQ_GEMMA_FULL=sglang_triton_compact`，用 `prepare-upstream.sh` 将补丁
0006 应用到单独的 pinned checkout。单层用 `ATTENTION_PATH_FULL_COMPACT=1`，整模型用
`DECODER_GEMMA_FULL_COMPACT=1`。真实服务显式选择 full 路由即可使用。

#### 固定 full 和 experts，交换 sliding 后端的真实 HTTP 对照

H800-0 上两臂均使用直接 full Triton、融合 experts、原词表投影和两项主机优化。输入为同一
组七请求及已登记的外部预算轨迹。两个服务均通过合法换档、七条回包和归还 4,096 个 KV 槽检查。

| Sliding 后端 | 物理 decoder 波 | 混合波 | 按请求累计 decoder F | 实际 decoder Q |
| --- | ---: | ---: | ---: | ---: |
| FA2 | 491 | 36 | 528 | 98,954 |
| FA3 | 610 | 27 | 638 | 105,360 |

七条输出只有两条的 token 摘要相同，结束回执有四条相同。按相同请求顺序、实际 Q、可见范围、
换档状态和槽位匹配，剔除前八波及带准入的波后，只剩 10 对几何一致的波，均为单预算形状。
它们的完整 CUDA 前向中位数为 52.98／54.42 ms，整轮墙钟中位数为 71.30／196.43 ms。
两臂的实际轨迹和总工作量分叉，这 10 对只说明共有几何上的观测，当前数据不足以给出混合波的后端时延比。

原始 `gemma-fast-sliding-dynamic-h0-1796268988`。在集群用
`python -m tools.mixedq_cost_fit --gemma-sliding-dynamic FA2_RECEIPT FA3_RECEIPT` 核验和复算。
[服务紧凑摘要](gemma-fast-sliding-dynamic.json)。

## KV 分片与批大小相关的数值差异

在 H800-0 上，从同一批 BF16 张量重放整批 attention，再用同一个 Q 切片和同一组
物理 KV 槽独立计算。LLaDA 取 Q4、8/128/704 个组，Gemma sliding 取 Q32、8/24/48
个组。每个批大小各做齐长和短而不等长的前缀，比较首、中、尾三个组；用显式可见范围的
FP32 attention 检查算子数值。模型质量继续用正常 Transformers 推理作参照。

| 层型 | 后端 | 默认分片与单跑逐位一致 | 无分片与单跑逐位一致 | 高并发齐长默认 / 无分片中位（μs） |
| --- | --- | ---: | ---: | ---: |
| LLaDA | FlashInfer FA2 | 9/18 | 18/18 | 475.41 / 474.40 |
| LLaDA | SGLang FA3 | 8/18 | 18/18 | 488.91 / 479.39 |
| Gemma sliding | FlashInfer FA2 | 0/18 | 18/18 | 202.77 / 203.62 |
| Gemma sliding | SGLang FA3 | 0/18 | 18/18 | 232.50 / 217.57 |

每形状 6 次预热、30 次随机交错计时，表中是仅算子 CUDA Event。FA2 无分片用
`disable_split_kv=True`，FA3 用 `num_splits=1`。两路均消除了这里采到的 batch/solo
差异。FA2 固定每 128 页分片在其可运行的样本上也一致，但五个高负载形状在既有
128 MiB workspace 中溢出。FA3 固定传入两片只在部分样本上一致。工作区失败保留，
继续按原工作区和合法形状计量。

源文件 `split-kv-diagnostics-v2-1796249226/h0-attention/{llada21,sliding}.jsonl`。
逐形状及 SHA-256 见 [分片对照 CSV](kv-partition-invariance.csv)，可用
`python -m tools.mixedq_archive_capacity --kv-partition` 从原始回执复算。

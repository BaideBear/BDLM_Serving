# SGLang Mixed-Q 运行时验收

按 [原计划 §7.3 与 §8](plan-2026-12-01.md#73-gono-go-与实施顺序) 跟踪两模型的证据。
能力、质量、算子耗时、完整 forward 和服务迭代各自使用对应测试。

| Gate | 状态 | 已验证的范围及剩余证据 |
| --- | --- | --- |
| P0 基座与调用链 | 功能已验证 | 两模型使用固定 SGLang pin。真实服务支持固定 Q 和外部预算向量，拒绝无效预算、状态版本及欠款不足的换档。[调用链与 H800 回执](source-map.md) |
| P1 五档真实投影 | 功能已验证 | B32/B256 各五档均有实际 decoder 测量。传输按绝对位置写回真实槽位，显式测试了两块可见性、后块暂停和恢复。Gemma 的新 epoch 全量重建另做真实 GPU 测试。[LLaDA](transport.md) · [Gemma](gemma-adapter.md) |
| P2 容量与形状覆盖 | 部分完成 | LLaDA 短前缀 Q4/Q8 已过 1,280 请求，Q16 到 1,152，Q32 到 768，Q64 到 544。Q64 在总 Q16,384–26,624 复现约 77–78 千行/s，90% 入口约 Q6,144–8,192。真实请求同状态对拍发现 M2T 决策差异。P8192 五档驻留夹具已验证 103 请求的槽位边界。Gemma P512 快路径的 Q32/64/128 两路至少各到 112/104/80 请求，Q512 两路过 40 请求，经验入口为 Q1,536–2,048。同槽位单请求复算仍有 top-1 差异。两模型正式 `S_ref_fwd` 暂空。[均匀容量](h800-capacity.md) · [A1 覆盖](coverage_matrix.csv) · [异形实测](fa2-fa3-saturation.md) |
| P3 后端与 Roofline | 部分完成 | 三层型已有 P512/P2048 严格路径。Gemma full 单次发射在这两档完成算子和每波路径筛查，并通过整模型位级和七请求真实换档验证。原版 Optimus 对齐页四路配对已测，保留实际地址的 HTTP 回放为 0/269 波直接满足页 ABI。n164 的 ncu 计数权限未开放，实测 Tensor Core/HBM 工作负载 Roofline 缺证据。[单次发射和 Optimus](attention-path.md#gemma-full-按真实-q-tile-单次发射) · [设备参考与权限证据](decoder-grid.md#gpu-算子的有用吞吐参考) |
| P4 真实服务与回归 | 回归与明细计时已验证 | 两模型每档各 90 题的阶段性 HTTP 回归已封存，另有错峰、突发、回收和外部换档。Gemma 词表复用与原存储两臂的五档同卡评测已评分；两臂实际组批有差异，默认仍保留 `baseline`。[存储 A/B](h800-capacity.md#五档冻结结果) · [融合 MoE](gemma-moe.md#gemma-融合-experts-的其余固定档位) · [冻结回归](precision-baseline.md) · [逐波计时](#真实-http-逐波分解) |
| P5 验收和选型 | 部分完成 | 近双块入口的短不等长 KV 中，LLaDA 的 FA2/FA3 各 18 个严格混合形状，Gemma 快路径各 26 个，都通过该范围的开销阈值。Gemma 的 56 对真实同起点混合波完整前向中位比 0.996，有 9 对的后处理工作也一致。执行顺序仍明显影响计时。Gemma 15 次 Q512 验证的 EOS 决策一致，仍有采样及草稿差异。独立 cohort 的总 Q 单变量继续未达 5% 中位、10% P95 的完整前向目标。[严格配对](decoder-grid.md#双块吞吐入口附近的严格混合补测) · [Gemma 决策](h800-capacity.md#gemma-实际解码状态的同槽位决策对拍) · [同状态成本](total-q-cost.md#gemma-真实混合波的同状态耗时与留出误差) |

本轮优先把显存下界和固定 Q 的高吞吐区量清楚，再用同一参考范围扩展严格配对。
最大已测成功点、独立失败试验和支持单调性的资源上界分别登记。

LLaDA P512 新增 Q4/Q8 到 1,280 个请求，Q16 到 1,152 个请求。Q16 的 1,280 请求点
两后端均在 decoder 分配 11.99 GiB 时 OOM。[高并发均匀补点](h800-capacity.md#q4q8q16-高并发补点)。
Gemma full 单次发射在 11 个严格混合点的整模型前向，相对直接 Triton 的跨点比值中位为
0.989，48 请求仍见个别长尾。候选七个外部换档请求与直接路径的输出、逐波状态和 F/Q
相同。同形状服务中位近似持平，26 个混合波的墙钟 P95 从 152.85 增至 274.26 ms。
五档冻结评分已完成，Q128 与 Q256 的正确数分别少三题和一题。保留直接 Triton 为默认。
[单层、完整前向与真实服务](attention-path.md#gemma-full-按真实-q-tile-单次发射)。
[单次发射冻结 90 题](gemma-service.md#full-单次发射的五档冻结验证)。

Gemma 短不等长 KV 上的 32×Q64 诊断，在 60 次严格范围调用复现 20 次长尾。
快慢两簇 GPU 活动并集均约 135 ms，主要差额落在第一批 GPU 活动之间的主机区间。
Nsight Systems 的时间线支持此形状的开销定位，Tensor Core 与 HBM 计数仍待开放。
[完整时间线诊断](decoder-grid.md#gemma-长尾发生在何处)。
同形状再次插桩时，慢组的 encoder 需求构造中位从 19.13 增至 312.17 ms，
canonical 重建稳定在约 84 ms。[主机阶段分解](decoder-grid.md#gemma-前向准备阶段拆分)。
共享 encoder 需求表的 14 对输出和写槽逐位一致；32×Q64 均匀 FA3 的
前向 P95 为 598.21 → 258.84 ms。计划复用和需求表共享同时开启的真实服务
在 610 波均触发，两路七请求的输出及预算轨迹和之前同卡一致。
两项组合另有 14 个同卡位级对照和独立完整前向计时。32×Q64 的六个严格形状中，
逐对加速中位为 1.638×，候选 P95 均在 175.26 ms 内。
[组合性能](decoder-grid.md#两项优化组合的完整前向)。
组合路径在 Gemma 五档同卡冻结 90 题上，正确数按预算升序为 81→83、85→85、82→83、
84→84、84→84。Q32 原 30 子集 29→28。实际组批及输出有变化，六组服务墙钟缩短 10.37%–37.06%。
[固定档位冻结对照](gemma-service.md#两项开启后的冻结-90-题)。
优化后的短而不等长 KV 上，完整前向 FA2/FA3 配对比中位为 1.0030。在当前扫描的 Q2,400–4,000
进入约 13 千行/s 的实测吞吐带。[执行时延与吞吐散点](fa2-fa3-saturation.md#gemma-复用计划与共享-encoder-需求表后的完整前向)。
真实 HTTP 优化路径在 60 条突发、60 条独立错峰的回放中，其 CUDA 完整前向总 Q 模型
留出误差为 20.36% / 70.01%；迭代墙钟即使用单段敏感性对照，仍为 30.07% / 90.54%。
[完整迭代成本](total-q-cost.md#gemma-快路径在真实-http-上的总-q-预测)。
n164 驱动仍限制计数器访问（`RmProfilingAdminOnly=1`）。

两模型 B1/C1 已归档 [逐臂结果](decoder-seeds.csv)。Gemma 前缀 2,048 的异常已复查，
同进程先 OOM 再成功的实测见 [容量](h800-capacity.md)。H800-0 的长前缀小批五档到 8 请求，
短前缀 Q512 独立边界是 28 请求通过、32 请求 OOM。H800-4 的 Gemma 融合 experts 其余四档
冻结 90 题位于 `gemma-fused-fixed90-h4-1796237122/q{512,128,64,32}`，均已评分。
0/4 卡完成后均恢复 holder，进程和设备记录已对齐。

新一轮高端扫描位于 `uniform-tail-1796239215/`，共同成功点的完整前向配对位于
`decoder-a3-exploratory-1796239580/`。复查时先核对各守护器的 `.exit`、形状回执和 holder。
配对入口为 `DECODER_MATCH_AT`，仅当前块的 arm 核对同请求数、实际总 Q 和逐请求可见范围。
五档混合 arm 会开合法后块，另报更大的可见 KV 和绝对耗时。
LLaDA 已通过固定 Optimus 的三路复测 `decoder-a3-native-optimus-h4-1796240084/`。
增补的 Q32/Q64 物理边界作业位于 `llada-physical-edge-h4-1796240382/`。

LLaDA 的 SGLang 原生 FusedMoE 配置候选在实际总 Q392–8,963 的形状上缩短完整前向
11%–18%，已检查 logits 相同。60 请求同卡突发回放的整批墙钟反而增加 22.9%，现保留
默认配置。总 Q 曲线继续按实际 expert 路由登记。[MoE 同卡证据](gemma-moe.md#llada-的-60-请求-http-复查)。

KV 分片的两组实验已定位到第一处批大小相关差异。无分片使 LLaDA/Gemma sliding
的 72 个单层样本都逐位一致。LLaDA 完整前向中，第 0 层 attention 的差异消失，
第 0 层 dense MLP 仍有数值差异，部分最终 top‑1 仍改变。分片开关仅用于诊断，容量
参考点仍按独立正确性和任务回归验收。[算子对照](attention-path.md#kv-分片与批大小相关的数值差异) ·
[完整前向](h800-capacity.md#关闭分片后的完整前向)。

Gemma 的词表存储复用候选使 P512、32×Q512 在 FA2/FA3 两路都完成完整 forward。
同 GPU 的原存储路径均申请 16 GiB 时 OOM。双方成功的融合 MoE 两档中，完整词表
和写入 KV 逐位一致。常驻 KV 释放后，32×Q512 的原词表 head 在同一份真实隐状态上
复现新路径的完整输出。SGLang 的 7 个 HTTP 换档请求在两臂的输出及物理 F/Q 相同。
服务可显式选择复用路径，历史默认继续保留。
[显存与数值对照](h800-capacity.md#复用词表投影存储)。

## 真实 HTTP 逐波分解

启用 `BDLM_MIXEDQ_PROFILE_DETAIL=1`，其中包含基础波计时。CUDA Event 在同一流上
覆盖每层 KV 写回和 attention 调用，Gemma 另记录两层型的路由与 forward 内元数据准备。
整个 wave 仍在既有结束位置等待一次。`phase_device_ms` 可能包含主机提交间隙和流上
等待，设备区间与 `phase_wall_ms` 是两套时钟。详细回执从成本拟合中排除。

LLaDA 在 H800-4 使用 FA2、原生 `FusedMoE` 和单计划服务路径，12 条请求全部通过。
107 个实测波均覆盖 20 层的 attention 与 KV 写回。去掉启动八波及准入波后，余 99 波，
其中完整 CUDA forward 的中位为 15.64 ms，迭代墙钟 22.13 ms；设备 attention 区间
求和的中位为 0.493 ms，KV 写回为 0.310 ms。数据是逐轮计时方式的功能验证。

原始 `wave-phase-http-h4-1796235830/llada21/flashinfer_fa2:single.jsonl` SHA-256
`c0d161fdb7c278a91ff0964bf26aa54334bba8af83eb48b824a835d689f3aad3`。

Gemma 在 H800-4 使用 FA2 sliding / Triton full 和 SGLang fused experts，12 条请求
通过对账及清理。51 个波均记录了 25 层 sliding attention、5 层 full attention 和
30 层 KV 写回。以下为去掉启动八波与准入波后留下的 36 个波；各项独立取中位。

| 计时项 | Gemma 中位（ms） |
| --- | ---: |
| 整轮墙钟 | 202.27 |
| 完整 CUDA forward | 108.93 |
| 流上 sliding attention，25 层合计 | 1.624 |
| 流上 full attention，5 层合计 | 1.533 |
| 流上 KV 写回，30 层合计 | 0.534 |
| 流上 forward 内元数据准备 | 1.354 |
| 选行与等待提交，主机墙钟 | 36.53 |
| 组批与构建 ForwardBatch，主机墙钟 | 21.25 |
| 采样与结算，主机墙钟 | 35.46 |

原始 `gemma-wave-phase-http-h4-1796236387/flashinfer_fa2.jsonl` SHA-256
`703a3312960f8002f5d271fb80c91a6f9208b100624ff79980b79deca829accd`。
首次验收 `wave-phase-http-h4-1796235830/gemma` 可生成；当时详细开关未同时打开
基础计时，验证器拒收，后续修正了开关依赖。

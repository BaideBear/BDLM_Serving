# SGLang Mixed-Q 运行时验收

按 [原计划 §7.3 与 §8](plan-2026-12-01.md#73-gono-go-与实施顺序) 跟踪两模型的证据。
能力、质量、算子耗时、完整 forward 和服务迭代各自使用对应测试。

| Gate | 状态 | 已验证的范围及剩余证据 |
| --- | --- | --- |
| P0 基座与调用链 | 功能已验证 | 两模型使用固定 SGLang pin。真实服务支持固定 Q 和外部预算向量，拒绝无效预算、状态版本及欠款不足的换档。[调用链与 H800 回执](source-map.md) |
| P1 五档真实投影 | 功能已验证 | B32/B256 各五档均有实际 decoder 测量。传输按绝对位置写回真实槽位，显式测试了两块可见性、后块暂停和恢复。Gemma 的新 epoch 全量重建另做真实 GPU 测试。[LLaDA](transport.md) · [Gemma](gemma-adapter.md) |
| P2 容量与形状覆盖 | 部分完成 | LLaDA 前缀 512/2,048 五档完成 A1 网格，8,192 各档已过 64 请求；16 组 B1 和 8 个 C1 形状已有原版 Optimus 整模型对照。Gemma 短前缀 Q256/512 独立验证到 48/24 请求，较长前缀另存可行区和失败。各档高端平台仍需测。[均匀容量](h800-capacity.md) · [A1 覆盖](coverage_matrix.csv) · [异形实测](fa2-fa3-saturation.md) |
| P3 后端与 Roofline | 部分完成 | 已实测 SGLang、FlashInfer 及原版 Optimus 可接受的页面布局。原版 Optimus 的 ABI 对非页内前缀的可见范围有限制。n164 的 ncu 计数权限未开放，实测 Tensor Core/HBM 工作负载 Roofline 缺证据。[Optimus ABI](optimus.md#abi-limitations) · [设备参考与权限证据](decoder-grid.md#gpu-算子的有用吞吐参考) |
| P4 真实服务与回归 | 回归已验证，逐项账单补测中 | 两模型每档各 90 题的阶段性 HTTP 回归已封存，另有错峰、突发、回收和外部换档。LLaDA 实际 HTTP 已验证逐波 attention 与 KV 写回分解。[冻结回归](precision-baseline.md) · [服务负载](workload/README.md) · [逐波计时](#真实-http-逐波分解) |
| P5 验收和选型 | 部分完成 | 已测范围内 FA2/FA3 的完整 forward 接近。严格比较须按独立锚附近、KV 档和形状类别报告。真实到达的完整前向模型尚未达到只用总 Q 的 5% 中位、10% P95 目标。[严格配对](decoder-grid.md) · [真实完整前向成本](total-q-cost.md) |

本轮优先把显存下界和固定 Q 的高吞吐区量清楚，再用同一参考范围扩展严格配对。
最大已测成功点、独立失败试验和支持单调性的资源上界分别登记。

续接时先查询守护器退出码、实际作业与 arm 回执。Gemma B1/C1 分片使用
`gemma-decoder-bc-seeds-p512-{small,middle,cross,large}-h0-1796232686`。
前缀 2,048 的异常回放修正用 `gemma-p2048-oom-recovery-h4-1796235183` 复查。
前缀 8,192 的首个驻留夹具失败，仍需减小并发以测完整前向。目录前缀见 [数据位置](h800-capacity.md)。

LLaDA 的 SGLang 原生 FusedMoE 配置候选在实际总 Q392–8,963 的形状上缩短完整前向
11%–18%，已检查 logits 相同。60 请求同卡突发回放的整批墙钟反而增加 22.9%，现保留
默认配置。总 Q 曲线继续按实际 expert 路由登记。[MoE 同卡证据](gemma-moe.md#llada-的-60-请求-http-复查)。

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

Gemma 首次验收 `wave-phase-http-h4-1796235830/gemma` 可生成，但启动只传详细开关，
当时的实现没有同时打开基础计时，验证器拒绝该回执。复跑目录是
`gemma-wave-phase-http-h4-1796236387`，使用 FA2 sliding / Triton full 和 SGLang fused experts。

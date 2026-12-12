# 2026-12-12 FlowBlock 阈值复测与 Mixed-Q 软 Q 上限对照

[主 README 结果与图表](../../README.md#flowblock-mixedq-retest-20261212) · [离线 HTML 报告](../../docs/quality-recovery-20261211.html)

| 实验 | 覆盖 | 数据 |
|---|---|---|
| FlowBlock BS16 质量 | LLaDA 2.1-mini、SDAR-8B-Chat-b32，GSM8K、HumanEval、MBPP full、IFEval，共 8 项、5,048 个首遍答案 | [质量结果、历史同 BS Mixed-Q 与评分指纹](results/bdlm-flowblock-quality-bs16-threshold-rerun.csv) |
| Mixed-Q 软 Q 上限对照 | 两个模型，ShareGPT、WildChat、LongBench，各 BS 1/2/4/8/16/32/64/128/256，54 对、108 次计时、73,728 个请求 | [逐档吞吐、实际 Q、forward 与输入指纹](results/bdlm-mixedq-no-soft-q.csv) · [全局吞吐图](figures/bdlm-mixedq-no-soft-q-global.png) · [Decode CUDA 吞吐图](figures/bdlm-mixedq-no-soft-q-decode-cuda.png) |
| LLaDA LongBench BS256 复核 | 同一物理卡，先执行无软上限，再执行有软上限 | [反序复核 CSV](results/bdlm-mixedq-longbench-bs256-confirmation.csv) |

## FlowBlock 质量复测

统一使用 SGLang 固定双块适配。LLaDA 解码阈值 0.70、T2T 阈值 0.50，最多 16 次后编辑。SDAR 解码阈值 0.90，沿用模型桥接的 temperature 0.6、top-k 20、top-p 0.95，关闭 T2T。两个模型均使用开块阈值 0.60、每次活跃请求 decode forward 物理执行两个 32 行块、输出上限 512 token。

每项固定 BS16、预热 64 请求。使用冻结题序，评分只读每题的第一次正式输出。HumanEval、MBPP full 的 FIFO 按题序补至 512 请求，正式评分分母仍分别为 164、500。GSM8K 与 IFEval 分母分别为 1,319、541。GSM8K 同时记录官方 `is_correct` 与 Numeric Audit v1；HumanEval 与 MBPP full 的原文和提取代码两列均执行原测试；IFEval 记录 prompt-level strict / loose。两种代码评分均在隔离环境中运行。验收核对题目顺序、清单及首遍输出指纹。

## Mixed-Q 配对协议

- 两臂按同一队列顺序在同一物理 H800 PCIe 测量，固定输入、采样、KV 配置和 512 新 token 上限。BS1–8 每臂测前 256 条，BS16–256 每臂测全部 1,024 条。BS≤64 预热 `4×BS`，BS128 预热 256，BS256 预热 LLaDA 512、SDAR 256。完整输入口径见[冻结负载清单](../quality_recovery_20261211/PROVENANCE.md)。
- LLaDA 有软上限臂沿用 2,320 行时间参考和 10% 时间余量。无软上限臂让数字菜单和通用价格路径以物理行数为候选边界。原 TimeDB 时间锚点存在时，新增候选仍按原 10% 时间余量验价。
- SDAR 保留单块模式及 0% 时间余量。有软上限臂按 `BS × 2320 // 256` 设置软行数目标。无软上限臂将目标设为 TimeDB 支持的物理硬边界 8,192，保留各请求合法动作、时间定价与资源约束。
- 全局吞吐使用交付的非特殊 token 除以测量窗口墙钟时间。Decode CUDA 吞吐沿用各模型 forward CUDA 事件的归档口径，分子相同。各测点的变化率按 `无软上限吞吐 / 有软上限吞吐 − 1` 计算。主矩阵每测点保留一对计时，LongBench BS256 的反序复核另列。
- 本轮正式配对在 n164 和 n33 完成 32、22 对。n164 由 holder 启动器完成释放、测试与恢复；n33 使用空闲卡。最终验收核对两臂 GPU、预热、队列指纹和计时。n164 的 0、4 卡占卡进程已恢复，n33 的 2、3 卡已释放。

## 实验配置与归档核验

基线提交为 `a6c118458e36b3e121938ca9e4cda6243913d3bf`。实验覆盖补丁用于单独检出中的测试配置。FlowBlock 运行应用 [阈值覆盖补丁](source-overlays/flowblock-retest-profile.patch)，复用仓库中的固定双块 SGLang 适配。Mixed-Q 配对应用 [软上限实验及计时源码覆盖补丁](source-overlays/mixedq-budget-comparison.patch)，包含两臂共同使用的计时源码差异。分别用已有发布入口执行两臂，实验变量见下表。[发布入口](../quality_recovery_20261211/PROVENANCE.md)

| 模型 | 入口 | 无软上限臂额外环境变量 |
|---|---|---|
| LLaDA | `release.quality_recovery_20261211.llada` | `LLADA_EXPERIMENT_DISABLE_SOFT_Q_CAP=1` |
| SDAR | `release/quality_recovery_20261211/run_sdar.sh` | `SDAR_EXPERIMENT_SOFT_Q_TARGET=8192` |

有软上限臂清除表中的额外环境变量。补丁随实验归档，发布入口仍使用仓库原默认配置。原始答卷与完整节点日志保留在实验工作区，归档交付汇总、运行指纹和图表。

在此目录可运行 `shasum -a 256 -c SHA256SUMS`，检查 CSV、图表和配置补丁。

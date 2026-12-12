# 2026-12-12 FlowBlock 与 Mixed-Q 实验归档

本次归档覆盖 LLaDA 2.1-mini 与 SDAR-8B-Chat-b32。GPU 实验使用单张 H800 PCIe。n164 的 GPU 0、4 由启动器完成占卡交接与归还，n33 只在空闲卡上运行。原生 SGLang、已有 Mixed-Q 与 FOCUS 吞吐对照引用相应归档。

## 正式结果

| 实验 | 覆盖 | 结果 |
|---|---|---|
| FlowBlock 服务吞吐 | ShareGPT、WildChat、LongBench，两个模型，各九档 BS | [54 项 CSV](results/bdlm-flowblock-serving.csv) · [吞吐图](results/bdlm-flowblock-serving.png) · [4 个上游短测和验收回执](evidence/latest.json) |
| FlowBlock 与 FOCUS 质量 | GSM8K、HumanEval、MBPP full、IFEval，各两个模型，BS64 | [28 项指标](results/bdlm-flowblock-quality.csv) · [16 项评分回执](evidence/stage2-accepted.json) |
| 质量负载吞吐 | 两个模型、四个负载、BS1 至 BS256 | [正式 Mixed-Q 72 项](results/bdlm-quality-workload-mixedq.csv) · [测量存档 216 项](results/bdlm-quality-workload-throughput.csv) |
| Mixed-Q 质量补评 | 与 72 项正式吞吐逐项对应的测量期第一次生成 | [质量、吞吐与来源指纹](results/bdlm-quality-workload-mixedq-scores.csv) |
| 历史质量复评 | 12 月 8 日原生 SGLang、历史 Mixed-Q、本轮 Mixed-Q，两个模型、四个负载、五个相同 BS | [40 项历史对照](results/bdlm-mixedq-historical-quality-comparison.csv) |
| Mixed-Q 软预算 | ShareGPT、两个模型、BS1/2/4/8/16/32，同卡配对 | [12 对吞吐与实际 Q64 次数](results/bdlm-mixedq-soft-budget.csv) |

FlowBlock 适配器对每个活跃请求每轮在同一次模型 forward 中执行两个完整的 32-token 块。右块关闭或到达末块时仍付费执行。采样、状态更新和提交受逻辑开块决定约束。正式测试验收 `decoder_query_rows == 64 * decoder_request_participations`。两种模型在所有负载采用解码阈值 `0.50` 和开块阈值 `0.60`。参数、上游版本和实现差异见[质量测试口径](../../docs/flowblock-quality-protocol.md)。

服务吞吐样本对齐前一轮发布的[三种负载与基线清单](../quality_recovery_20261211/PROVENANCE.md)。固定双块 FlowBlock 的服务吞吐使用零预热。原生 LLaDA FlowBlock 质量保留 dInfer 控制器，MBPP 的长上下文微批使用请求维 attention 分片与紧凑 KV 尾部写回。SDAR 的原版质量使用相同的上游 packed 控制器、本地模型桥接和最多八请求的 prefill 微批。FOCUS 质量和速度沿用自己的固定发布配置。

质量负载测速在 BS1 至 BS8 计时整个唯一题集，BS16 及以上至少测量 512 个请求。HumanEval 与 MBPP 的队列按原顺序补量。Mixed-Q 与适配版 FlowBlock 的预热为 BS≤64 时 `4×BS`，BS128 时 256，BS256 时 LLaDA 512、SDAR 256。FOCUS 使用零预热。无填充的首遍正式输出用于所有质量评分。

GSM8K 分别记录官方严格分与历史 Numeric Audit v1。人机可读的跨历史比较使用数值审计、代码提取后 pass@1、IFEval prompt strict。原始续写与 IFEval loose 单列。历史复评核对了题目指纹及先后顺序。历史和本轮队列长度与运行策略各自记录在表中。历史 HumanEval 20 项官方 pass@1 全部复现。

软预算配对继续使用 LLaDA 10%、SDAR 0% 的时间余量。LLaDA 的旧缩放目标在 BS1/2 实际付费 Q64 为零，发布目标 `2320` 分别恢复 546 和 1,449 次。SDAR 采用已发布的单块模式，测试用环境变量仅改变软行数目标。两臂六档均实际付费 Q64 为零。归档表中的吞吐为真实交付 token 速率，并保留两臂计数。

## 验证与复现

```bash
python release/flowblock_20261212/verify.py
```

这个检查读取已提交的机器可读表、回执和文件摘要，不需要模型或集群。GPU 复现所需的资源、上游 pin、运行入口及离线评分说明见[复现目录](reproduce/README.md)。

[诊断目录](diagnostics/)保存固定双块全矩阵完成之前的结果与旧配置参考。变宽窗口与代码特化预设是早期诊断。主报告使用固定双块和统一阈值的 54 个正式点。Git 中保存汇总结果、配置、运行脚本和可验证指纹。私有原始答卷、权重和完整节点日志由集群留存。

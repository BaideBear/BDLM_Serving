# FlowBlock 统一参数与质量测试口径

本页记录原始解码阈值 0.50 的实验口径。后续 BS16 质量复测使用 LLaDA 解码 0.70、T2T 0.50 和 SDAR 解码 0.90，沿用固定双块。[补测协议和评分](../release/flowblock_mixedq_retest_20261212/#flowblock-质量复测)。

ShareGPT、WildChat、LongBench 的吞吐测试，以及 GSM8K、HumanEval、MBPP full、IFEval 的质量测试和负载测速，统一采用下面的 FlowBlock 参数。质量测试使用同一工作点，四个数据集分别推理和评分。

| 参数 | LLaDA 2.1-mini | SDAR-8B-Chat-b32 |
|---|---:|---:|
| 最大并行块 W | 2 | 2 |
| Block length | 32 | 32 |
| MASK 解码置信度阈值 | 0.50 | 0.50 |
| 后继块开启门槛 | 0.60 | 0.60 |
| 开块信号 | acceptance_ratio | acceptance_ratio |
| 生成上限 | 512 个新 token | 512 个新 token |

这组阈值来自锁定上游公开入口的默认设置，由本地 FlowBlock 绑定共享。质量启动脚本在交接 GPU 前核验 W 和两项阈值，测后检查落盘回执。HumanEval 和 MBPP 执行与 GSM8K、IFEval 相同的阈值逻辑。 [上游入口](https://github.com/Red-EAD/FlowBlock/blob/8f730a2173140792a4324736efdcba27a2bdee75/run_eval.sh)

LLaDA 的原版质量臂调用锁定的 dInfer FlowBlock packed 控制器。SDAR 质量臂使用同源的 packed 控制器和现有 SDAR 模型桥接，沿用 SDAR 模型的采样和 EOS 绑定。FOCUS 质量臂使用本项目此前冻结的 FOCUS 配置。 [FOCUS 配置](../release/sharegpt_main_20261210/focus/PROTOCOL.md)

适配版每次 decode 都为每个活跃请求计算 64 个 query 行。右块尚未打开或左块已到最后一个逻辑块时，右块仍参与模型 forward。开块门槛继续决定右块何时可采样、更新和提交。两块保持同一次 forward，左块只读可见的前缀和当前块。短提示按原版先算至少一个预填充块。正式回执核验每个请求参与一次 forward 就正好支付 64 行。

## 原生 SGLang 基线

对照表直接复用已归档的原生 SGLang 基线。ShareGPT、WildChat-1M、LongBench 从质量恢复发布的三份速度表取数。四个质量负载优先使用相同模型、批大小、题序、测量样本数和预热口径的已有回执。历史回执口径存在差异时，在表中标注已测样本数和预热，按匹配的回执计算同口径加速比。 [归档与复现口径](../release/quality_recovery_20261211/PROVENANCE.md)

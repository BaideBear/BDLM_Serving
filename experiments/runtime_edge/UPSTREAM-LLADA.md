# LLaDA 2.1-mini：新版 SGLang 哪些改动适合 Mixed-Q？

2026-12-06。对照 n164 的 `v0.5.6.post2`（`5c8bd8b5`，带项目补丁）、官方发布版 `v1.0.0`（`c7703591`）和检查时的 `main`（`5bd6a3dd`）。测试的是**移植单项机制后的本项目 runtime**，不是 v1.0.0 整框架跑分。

| 部位 | 上游实现 | 在本项目中的处理 |
|---|---|---|
| 输出词表投影 | 发布版及所查 main 的 `llada2.py` / `LogitsProcessor._get_dllm_logits` 对送入的 hidden rows 做全词表 LM head；未见在此按 Mixed-Q 的 sampler 行剪枝。 | 保留已有的采样行选择。若同轮只有一部分 Q 参与采样，这些行可先于 LM head 收紧；不能删去其余 Q 的 KV 计算。 |
| 置信度 | JointThreshold 用 `argmax` 取草稿 ID、`softmax` 后取对应概率；并非避免计算 softmax 的融合算子。 | 原版已按波、分 128 行做 FP32 打分；保留相同数值路径。 |
| 决定哪些位置改写 | 新的 `joint_threshold_update_step_vectorized` 整批比较阈值、做请求内的强制解码；向量化默认仅 NPU 开启。 | **移植为可选 GPU 实现**，只操作本轮实际 sampled 行，以请求为单位做归约。MASK `> 0.85`，T2T `> 0.50`；保留本项目按物理地址顺序取首个 MASK 所在块、弱回退并列选首行、原 token 不变不产生 edit、开块票 `>= 0.50`。一次回传选定的 ID 和逐位不变的 FP32 置信度；冻结控制器仍负责 revision、dirty KV、EOS 和交付。 |
| 收尾和计划复用 | 上游同步模式可在固定画布上复用 attention metadata；JointThreshold 终止步没有改写时直接结束。FDFO 可按请求保存状态并在完成时离队。 | 我们已有动态补位；Mixed-Q 每轮的 Q 行、物理可见性和写槽均可能变化。不能跨轮无条件复用 metadata，也不能把未偿还的 dirty KV 当成已提交。未移植这些语义。 |

一手源码：[发布版 JointThreshold](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/dllm/algorithm/joint_threshold.py)、[发布版 logits processor](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/layers/logits_processor.py)、[同步与 FDFO 循环](https://github.com/sgl-project/sglang/blob/v1.0.0/python/sglang/srt/dllm/algorithm/base.py)。

## 如何复现

在带权重、部署依赖和增益表的隔离快照中运行 `bash experiments/runtime_edge/run_joint.sh GPU ARM UNIQUE_LABEL`。`base` 为原版，`stage` 为主机分波准备 edits（不再逐请求切 logits），`layout` 为复用本轮同一已校验布局的槽边界和恒等排列，`both` 为后二者组合，`joint` 为单独启用上游风格的 GPU 批处理。所有开关默认关闭。物理设备的 KV 所有权校验仍执行。

同一批请求、最大并发 256、512 请求预热、2048 请求计时，比较交付 token/总墙钟。0 卡先原版后 GPU 批处理，4 卡先 GPU 批处理后原版。独立 witness 不参加测速。`compare_joint.py` 对队列、逐轮非时间字段、M2T、实际 Q、EOS、交付数和 witness 摘要做断言；`joint-bs256.json` 只含汇总，逐请求记录留集群。

专项回归 `tests/test_mixedq_upstream_joint.py` 通过；`test_mixedq_llada_v1.py` 在父提交和候选都有相同的 8 项失败及 9 项跳过（旧 `finite_flag` 接口、不可哈希的 TimeDB 测试桩），不是全套通过。

## 端到端实测

| 卡 | 模式 | 秒/队列 | 交付 token/s | 对同卡原版 |
|---|---|---:|---:|---:|
| H800-0 | 原版 | 18.042 | 4329.15 | 基准 |
| H800-0 | GPU joint | 17.997 | 4340.12 | +0.25% |
| H800-4 | GPU joint（先跑） | 18.020 | 4334.41 | −0.53% |
| H800-4 | 原版（后跑） | 17.924 | 4357.71 | 基准 |
| H800-0 | 主机批量准备 edits | 18.177 | 4296.97 | −0.74% |
| H800-0 | 本轮布局校验结果复用 | 17.886 | 4366.90 | +0.87% |
| H800-0 | 主机准备 edits + 布局复用 | 17.944 | 4352.97 | +0.55% |

均为实算 Q=413607，M2T=108157，解码 forward=190，TPF=569.2474，交付=78108（EOS 2026 条，长度上限 22 条）。单独运行的 GPU joint、主机组合版和冻结控制器的 190 个有序轨迹摘要全部相等。每卡每臂一次正式计时，不作显著性推断。**上游 GPU 路径可用，不默认开启；目前没有可重复的吞吐提升。** 本轮不隔离分段耗时，不能从墙钟差值归因上传元数据或回传成本；也不等同于完整状态提交 GPU 化。

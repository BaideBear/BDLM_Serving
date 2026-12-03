# LLaDA 2.1 连续组批 32 轮实验

[实验任务书原文](scheduler-32round-plan-v2-2026-12-03.md)，SHA-256 `23ae5f0c31b22c0be2144ddcf9288ce195f2d18c05f5e299b99cc63614a36d5b`。

- 请求按 `20261203` 打乱冻结 90 题，结束后按 FIFO 补入。必要时循环题单，为每次入队分配独立请求和 KV。生成上限为 512。每组完成初始 prefill、8 个预热 decoder batch，再测量连续 32 个物理 decoder batch。
- Ours-V0 复用冻结 Request 选行，在每轮的真实状态上预览合法预算和实算 Q，保留必须付款的 KV 写回和 EOS 规则。可执行的驻留后块继续开放 2B。新开块要求上一轮在同一物理头块全量投影，且在更新前有至少 80% 的 MASK 达到 0.50 置信度。线上使用已付 forward 的采样结果，稀疏轮覆盖不全时不开新块。收益用现有全样本池曲线的下一决策 M2T，参数沿用图册。训练池为原 90 题，扩充 90 保持独立留出。DP 保留每种可达实算 Q 和阶段的最大预测收益，再除以 TimeDB 估计的整轮毫秒。查询缺少支持时回退到 B 或必须支付的 Q64。
- 首轮把同一张 H800 的固定 P32 受控时延表应用到长短不一的真实请求，用实测误差检查这项假设。表内只做局部插值。实际退休在 forward 后判定，选预算时只使用决策前可见的阶段。墙钟计入预览、DP、必要补入和完整执行，CUDA forward 另计。
- Native 复用项目已封存的 LLaDA 2.1 `SerialKernel`，整块去噪和 T2T 及 commit 规则沿用原生实验，阈值 `.50/.50`，允许最多 16 个全解码后编辑步。用 Transformers BF16 批执行，保留每请求独立 cache，和 Ours 的 SGLang BF16 路由形成系统级对照。加入单请求对拍后才计量。
- Optimus 源码固定为 `7343a37b2a69337caa452f17b59727dc6665f039`。原始弹性调度以实际并发选择公共 chunk，公开版标定针对 SDAR 与 LLaDA 2.0。其 dLLM 采样保留已解码位置已有 token，现有 LLaDA 2.1 逐请求适配及 Optimus attention 算子均缺少同一个实测的连续 T2T 和原始弹性调度入口。该臂当前记 `unsupported`，等待 T2T 适配和 H800 标定。尚无法作三方速度结论。[Optimus 源码](https://github.com/dubcyfor3/Optimus/tree/7343a37b2a69337caa452f17b59727dc6665f039)

入口为 `tools.mixedq_scheduler32` 与 `tools.mixedq_scheduler32_native`。私有结果保存在 n164，各并发有 `environment.json`、`rounds.jsonl` 与 `summary.json`，区分本轮 M2T、不可撤销交付、结束数和窗口结束时仍在途的请求。

2026 年 12 月 4 日，Gemma 的 234 个受影响形状封存后，Native 单请求资格检查因
当前 Transformers 环境不含 `accelerate`，首次加载失败。复跑使用已有的 CPU 暂存
入口，将相同 BF16 权重移到 GPU，再按原口径计量。每轮只计实际 GPU 推理和运行时工作。

## H800 受控窗口实测

源目录 `scheduler32-after-verified-coverage-native-load-1204.{ours,native}`。两种方法在目标并发
下各完成 32 个物理 decoder batch，每一轮均达到目标并发。两组 Native 的单请求对拍各通过
12 步。下表按记录重新求和，墙钟包含窗口内的补入、采样和运行时开销。

| 并发 | 方法 | 总 M2T | 实算 Q | 交付 token | 完整 CUDA 前向（秒） | 窗口墙钟（秒） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | Ours-V0 | 4,851 | 31,251 | 4,740 | 1.374 | 4.358 |
| 32 | Native | 5,220 | 32,768 | 5,207 | 22.947 | 25.283 |
| 64 | Ours-V0 | 9,593 | 59,335 | 9,848 | 1.635 | 8.224 |
| 64 | Native | 11,316 | 65,536 | 11,214 | 32.813 | 37.634 |

Ours-V0 的 TimeDB 缺少支持时，并发 32 回退 16/32 轮，并发 64 回退 26/32 轮。
这组结果覆盖 SGLang 与 Transformers 两条完整执行路径，32 轮窗口中的 M2T、交付 token、
实际调度决策和补入由各自状态推进决定。评估范围限于窗口内的运行时和吞吐。

# LLaDA 2.1-mini 服务速度：冻结实验协议

本协议对应标签 `mixedq-llada-edge-r2-20261206`。目标是在相同最大请求并发下，比较完成固定 FIFO 的服务速度；不固定整批 Q，不测任务正确率。两组 Mixed-Q 各档各有一次正式计时，没有重复运行的置信区间。

## 输入和运行环境

- n164，单卡 H800，TP=1，BF16，eager，FlashInfer FA2，SGLang FusedMoE。两组共用同一模型、运行配置、收益表和时间表。输入文件及配置见 [启动器](../../tools/mixedq_serving_speed_matrix.sh) 和 [SHA-256 清单](cluster-inputs.sha256)。时间表的校准配置为 prompt 长度 32；正式负载使用各题实际输入长度，并不裁成 32。
- `extension90` 的 90 个 prompt 用 Python `Random(20261206).shuffle` 排一次序，使用 checkpoint 的聊天模板和 `add_generation_prompt=True` 编码。循环遍历该顺序，分配唯一请求 ID，至 2,048 条为止；不是 2,048 道不同的题。两组的有序 prompt 指纹均为 `eaf25258dc1b63b9b85de2cfc1f1994c1839631d3b1360d2d8ff8534c677c54e`。
- 贪心解码，遵守 EOS，最多生成 512 个 token，物理块长 32。`N` 是最大活跃请求数，不是 Q 上限。每轮从 FIFO 补位；断言实到请求数等于 `min(N, 尚未完成数)`。队尾不再补充新请求，排空过程照计。

| N | 同档两组所在卡 | 每组预热请求 | 每组计时请求 | 原软目标 Q |
|---:|:---|---:|---:|---:|
| 16 | H800-4 | 256 | 2,048 | 145 |
| 32 | H800-0 | 256 | 2,048 | 290 |
| 64 | H800-4 | 256 | 2,048 | 580 |
| 128 | H800-0 | 256 | 2,048 | 1,160 |
| 256 | H800-0 | 512 | 2,048 | 2,320 |

## 对照和计时

同一档先跑 `control`，再跑 `include_zero`；两组分别加载、预热和计时。两组都使用修复后的同 batch 时间插值和边界外推，原软目标都是 `floor(N × 2320 / 256)`。唯一切换的策略参数是 `MIXEDQ_HEADROOM_ARM`。`include_zero` 在基线分配之上容许升档，预测增加的单轮时间加误差余量不得超过基线预测时间的 10%，允许预测新增 M2T 为零。完全缺少时间切片时不使用这项余量。不是给每个请求增加 10% Q。

每组先用同一策略完整跑完 `max(256, 2N)` 条预热请求，再以新 FIFO 从头运行正式的 2,048 条。正式计时从首批填充和 prefill **之前**开始，到全部请求完成且计时 CUDA stream 同步后结束。墙钟包括调度、prefill、decoder、补位和尾部排空；不含加载、预热或 HTTP 客户端。不要用 decoder kernel 耗时替代整波墙钟。

## 如何复算图中每一个点

使用 [measurements.json](measurements.json) 的原始计数，对一整个配置先求和、最后相除。令 `F=decoder_F`，它是整批真实 decoder forward 数，不计 prefill。

| 图中指标 | 定义 |
|---|---|
| TPF | `M2T / F`。这是逐轮 MASK→token 总数，不是最终交付数，也不把 T2T 再计一次。 |
| 交付吞吐（token/s） | `committed × 1000 / wall_ms`。分子用实际交付 token。 |
| 每轮平均实际 Q | `actual_Q / F`。这是整批实算 decoder Q，不是请求平均额度或名义软目标。 |

例如 `control, N=16`：101,987 / 2,038 = **50.04 TPF**；76,883 × 1,000 / 65,996.541431 = **1,164.95 token/s**；280,169 / 2,038 = **137.5 Q/forward**。

历史三条基线来自[冻结的原始汇总](../../docs/mixedq/serving-speed-matrix.jsonl)，不是本轮重跑。Optimus 为 IBS + T2T；SGLang 为同一 LLaDA 的原生 JointThreshold，仅吞吐有记录，256 并发用 1 GiB 工作区。FlowBlock 为原生 W2 静态批（上游提交 `8f730a2173140792a4324736efdcba27a2bdee75`）；吞吐按 512 上限截断，TPF 来自核对过输出的独立探针，实算 Q 包括静态填充。256 并发预热 OOM，三个指标都留空。

## 复现与验收

1. 在上述标签检出代码。普通机器无需模型即可执行 `python -m unittest experiments.fixed_batch_edge.test_edge experiments.soft_headroom10.test_overlay` 和 `python experiments/fixed_batch_edge/plot.py`。
2. 重跑需要 n164 的模型、运行环境、两个已编译 `.so` 和输入表。在 `tools/mixedq_serving_speed_matrix.sh` 指定的集群根目录执行 `sha256sum -c <本目录>/cluster-inputs.sha256`。建独立的 `新实验名-code` 副本，根下按启动器要求放好 `gain-table.npz`、`price_bracket/` 和 `packed_head_quote/`。原始 lane 不覆盖。SGLang 的基准提交与完整差异见本目录 README。
3. 确认卡可用后，在这个新副本的两个终端分别执行 `bash experiments/fixed_batch_interp/run.sh 0` 与 `bash experiments/fixed_batch_interp/run.sh 4`。各档按上表分配。启动脚本会从副本目录名生成新实验名；不要再次执行历史的 `install.py`。
4. 在集群用 `python experiments/fixed_batch_edge/audit.py "$ROOT" --tag 新实验名` 检查 `completed=10`、同一队列指纹、逐轮 M2T/Q 守恒和升档准入。历史原始回执路径为 `$ROOT/fixed-batch-edge-r2-{control,include-zero}-n<N>-h<GPU>/b<N>/n<N>/1-tuned_decoder_moe/{summary.json,rounds.jsonl}`。权重、原始答卷和大日志不入 Git。

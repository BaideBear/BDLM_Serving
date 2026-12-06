# 服务速度对照：五档请求并发

本轮暂停 runtime 优化。Mixed-Q 从已封存的零显存池预留版本启动，
不使用工作树里未验证的 segmented KV slots 改动。本轮比较完整服务速度，
不是相同 decoder Q 的前向验收，不能用这组结果替代原验收。

| 执行路径 | 测试内容 |
| --- | --- |
| Mixed-Q | 已封存的 LLaDA 2.1-mini / SGLang Mixed-Q 动态预算与补位 |
| Optimus | 冻结的 LLaDA 2.1-mini / Optimus IBS + T2T，不改其策略或后端 |
| FlowBlock | 上游 `Red-EAD/FlowBlock@8f730a2173140792a4324736efdcba27a2bdee75`，LLaDA 2.1-mini；默认 W2，原生静态批处理 |
| AR | SGLang 原生自回归服务，不开启 speculative decoding；checkpoint 单列 |

Mixed-Q、Optimus 和 AR 的最大活跃请求数是 **16、32、64、128、256**；原生
FlowBlock 以相同数值作为每个静态批最初提交的请求数。这不是 Q 上限、
每批的输入行数或 HTTP 客户端线程数。四臂各档均从相同有序 prompt 清单获取
测量请求，统一贪心、遵守 EOS，目标新 token 上限为 512。三个 LLaDA 臂对齐输入
token ID；AR 共用 prompt 文本但使用自身 tokenizer，token/s 受 tokenizer
与模型生成长度影响，不能用它单独做等工作量结论。记录实际输出长度，
将 requests/s 和完成固定请求数的总墙钟作为同时可比较的指标。

## Timing

- 初始方案：每档先在同一已加载模型上用独立请求预热，预热请求数取
  `max(256, 2*batch_size)`，另计预热墙钟，不入主表；不复用同一请求的 KV。
- 计时阶段运行固定 **2,048 个**测量请求，使用相同随机种子的 `extension90`
  文本顺序循环生成唯一请求 ID。禁用跨请求 prefix cache，防止重复提示让
  某臂实际跳过 prefill。使用同一张卡配对；两张卡均可用时按 batch 档拆分。
- 三条动态路径保持待处理队列非空。每有请求结束尽快补位，不等待原来一批全部结束。
  验证实际 decoder 活跃请求数，不把客户端未完成请求数当成 GPU batch。
- 主指标是首个测量请求提交到最后一个终态之间的墙钟（含 prefill、补位和
  最后排空）、requests/s、交付 token/s。另报满载段、排空段、实际
  batch 直方图、停因、总输出 token。尾段待处理的请求不足一满批是有限
  工作量的自然结果；不能剔出主计时，也不能将其混成稳态未满批。
- 记录可审计的 M2T/decoder-forward、实际 decoder Q 时才报 TPF/Q；
  AR 的输出 tokens/forward 单列，不和 MASK→token 口径混列。
  失败、OOM、未达到实际满批或欠缺证据，各自明示，不以缩档补数。

## Native FlowBlock

该 pin 的 `dInfer/evaluations/eval_dinfer_sglang.py` 将输入按 `batch_size`
切片，并等待 `generate` 返回才运行下一片。原生 `flowblock_packed.py`
为一次 `generate` 固定输入行、cache、block 状态和 `done`，单行结束后
只跳过，不会从服务队列补位。`decoding/serving.py` 的队列只接收完整
`generate` 作业，且其 `init_generator` 不选择 Joint FlowBlock。当前
不能仅靠修改 CLI 或套 HTTP 客户端实现同一 forward 中的动态满批。

本轮按用户指定**保留原生静态批处理，不实现补位层**。完整计时仍覆盖所有
测量批次；完成较早的行等待本批结束是此路径的固有成本，不删慢行、不以
实际活跃不足判定其运行失败。表和曲线必须标记 `FlowBlock (static batch)`；
不把它当成四臂都使用连续补位的等调度对照。

测量入口 `tools.mixedq_flowblock_speed` 保留上游的输入 padding 和整批生成。
短 prompt 行若因同批长 prompt 的 padding 在原生循环中多算了生成位置，
保留这部分墙钟；单列上游报告的超长请求数和按 512 截断的输出计数。
混合语料统一 W2、acceptance ratio 开块阈值 `.8`、解码阈值 `.9`，
使用上游 `async_packed` 模式；其批间仍是静态的。
原生 evaluator 的日志 `tpf` 是该批最终输出数除以该批 `nfe`，然后再除以批大小，
不能替代 `MASK→token / decoder forward`。正式速度表不由这个数反推 TPF。
`--m2t-probe` 是独立计数模式：在原生 packed slot 解码调用前后比较 token，
仅计活跃且未完成的行上非 prompt 位置的 MASK→token（不计提交时 EOS 补尾），
分母为原生 packed decoder 的调用数，不含 prefill。探针不改原生返回值；
其额外 GPU 计数可能改变实耗，因此带探针的回执不能进入正式速度表。
AR 不存在 MASK→token 操作，不填同口径 TPF。

探针在 H800-0 的 B16 上完成 256 条预热和 32 条计时检查，退出码 0。
两批分别计得 1,682 / 102 和 1,772 / 156 次 MASK→token / decoder forward，
合计 TPF 为 13.39。32 条反分词文本和生成长度均与 H800-4 未插桩正式 B16
的同序请求相同；这不是内部 token ID 或全部 2,048 条相同的证明。
完整探针矩阵单列在 `speed-matrix-flowblock-m2t-v1-h0`，五个批大小都使用相同的
2,048 条测量请求。待退出和逐条核对后，才在速度墙钟之外列出独立 TPF。

| 静态批大小 | 计时请求 | MASK→token | Decoder forward | 独立 TPF | 与未插桩核对 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 16 | 2,048 | 177,117 | 9,306 | 19.03 | 2,048/2,048 输出文本和长度一致，128/128 批 forward 数一致 |

## 执行状态

Optimus IBS + T2T 已在 n164 H800-4 完成五档，每档 2,048 条测量请求。
数据来自 `speed-matrix-optimus-v1-h4/b*/elastic/summary.json`，五档退出码均为 0。
“实际满批”只统计仍有至少一个目标批大小的请求未完成的 decoder 波，最后排空
仍计入墙钟。TPF 统计 MASK→token，不等同于交付 token 数除以 forward 次数。

| 最大活跃请求 | 墙钟 (s) | Requests/s | 交付 token/s | TPF | 实际满批波数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 129.31 | 15.84 | 623.39 | 31.73 | 2,541 / 2,544 |
| 32 | 62.28 | 32.88 | 1,259.41 | 75.90 | 882 / 885 |
| 64 | 38.91 | 52.63 | 2,040.12 | 133.55 | 431 / 432 |
| 128 | 30.22 | 67.76 | 2,523.05 | 174.44 | 251 / 252 |
| 256 | 21.98 | 93.19 | 3,585.49 | 258.74 | 103 / 104 |

FlowBlock 上游提交已传到 n164 并核对工作树干净，静态批计时入口已上传。
独立环境使用 SGLang `0.5.3.post1`、`sgl-kernel==0.3.15`、Torch `2.8.0`
和 vLLM `0.10.2`，未修改上游工作树或共享环境。启动器用数字选择设备，
同时核对去除 `GPU-` 前缀后的 UUID，避免 PyTorch 与 NVML 的格式差异。
H800-4 的 B16 冒烟已通过：256 条预热、两批各 16 条计时请求，共 21.77
秒，计时段有一条超过 512 的原生输出。此数不进正式表，GPU 4 已在冒烟结束
后恢复占卡。五档正式测试由 `tools/mixedq_baseline_speed_matrix.sh` 执行，
远端目录 `speed-matrix-flowblock-v1-h4`。

FlowBlock B16、B32、B64 和 B128 的正式回执退出码均为 0，每档实测 **2,048 条请求**。
四档的输入 token ID 顺序指纹与另两条 LLaDA 路径一致。未插桩速度回执没有
可比的 M2T/forward 计数。

| 静态批大小 | 计时批数 | 外层墙钟 (s) | Requests/s | 原生输出 token/s | 按 512 截断 token/s | 超 512 请求数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 128 | 994.58 | 2.06 | 87.63 | 84.82 | 23 |
| 32 | 64 | 755.60 | 2.71 | 115.48 | 111.67 | 23 |
| 64 | 32 | 580.00 | 3.53 | 150.52 | 145.49 | 23 |
| 128 | 16 | 573.03 | 3.57 | 152.35 | 147.25 | 23 |
| 256 | — | — | — | — | — | 原配置预热阶段 OOM |

B256 默认分配器在首个预热批中，原生置信度计算的 `torch.logsumexp` 申请
4.80 GiB 失败；当时卡上剩 4.66 GiB，PyTorch 另有 12.95 GiB 已保留但未分配。
这提示分配器保留或碎片可能有影响，尚不能证明只改分配器即可通过。退出码为 1，
无计时结果，未缩减并发。H800-4 在 AR 矩阵后仅以
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 复测 B256，保持原生代码、
静态批 256、模型及请求不变，分开保存至 `speed-matrix-flowblock-b256-expandable-v1-h4`。

固定 pin 的 `async_packed` 每轮把完整静态批的两个 32-token 槽送入模型，
之后才用活跃状态过滤 token 更新。即使某条请求已经结束，或它的后块尚未开启，
仍占用投影张量里的行。下表用原生 trace 的 decoder forward 数乘以实测批大小与
64，复算该张量的物理 Q 行数。不是选中的 token 数，也不含 prefill。

| 静态批大小 | 原生 decoder forward | 物理投影 Q 行数 |
| ---: | ---: | ---: |
| 16 | 9,306 | 9,529,344 |
| 32 | 6,424 | 13,156,352 |
| 64 | 4,213 | 17,256,448 |
| 128 | 2,400 | 19,660,800 |

从 B16 到 B128，物理投影行数增加但 forward 次数和静态批数减少。
B128 的外层墙钟只比 B64 少 1.2%，而上游 `generate` 合计时间从 489.29 增加
到 518.89 秒。静态批外层成本的下降抵消了生成时间增长；行数不能单独预测耗时，
以上也不是同 Q 的速度对照。

同一组 128 个批次，按上游日志逐批对齐后，`generate_with_batch_mode` 的
调用墙钟合计 545.74 秒，约占外层计时的 54.9%；只除以这个时间，原生输出
为 159.71 token/s，不能作为服务吞吐。剩余约 448.84 秒包含输入构造、
逐请求输出拷贝和统计、批末同步和原生 evaluator 每批调用的 `gc.collect()`、
`torch.cuda.empty_cache()`、`torch.cuda.ipc_collect()`。现有日志未单独计量
这些操作，不能把差额全部归因于静态调度、某个清理调用或模型 kernel。
横向速度表采用包含这些工作的外层墙钟；FlowBlock 原生脚本在循环结束后才
批量反分词并写结果文件，这两项不计入墙钟，不把该数冒充为文本 API 的响应耗时。

Mixed-Q 使用从 `small-pool-online-256-v1-code` 派生的封存执行器，保留原
预算策略。五档的规划行目标预先固定为 `145/290/580/1160/2320`，由已验证的
256 请求、2320 行目标线性缩放。行目标是规划输入，不等同于实测 Q，也不是
本轮速度对照的公平匹配条件。完整队列每波检查活跃数和物理 forward 账本，
从首次提交计至最后一个请求结束，预热另计。B16 冒烟完成 256 条预热和 32 条
计时请求，32 条均为 EOS。五档正式测试已在 n164 H800-4 完成，远端目录
`speed-matrix-mixedq-v1-h4`。五档退出码均为 0，且请求清单指纹与 Optimus
一致。冒烟数据不进入对照表。

| Mixed-Q 最大活跃请求 | 墙钟 (s) | Requests/s | 交付 token/s | 对 Optimus 的交付吞吐变化 | TPF | 实测 decoder Q | 预算回退波 / 全部 decoder 波 | 实际满批波数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 79.04 | 25.91 | 979.94 | +57.20% | 33.66 | 219,325 | 2,012 / 2,674 | 2,588 / 2,588 |
| 32 | 58.43 | 35.05 | 1,332.30 | +5.79% | 54.45 | 201,743 | 1,426 / 1,570 | 1,448 / 1,448 |
| 64 | 39.85 | 51.39 | 1,915.17 | −6.12% | 101.07 | 198,354 | 781 / 822 | 707 / 707 |
| 128 | 24.50 | 83.58 | 3,151.30 | +24.90% | 263.35 | 302,511 | 102 / 398 | 216 / 216 |
| 256 | 20.51 | 99.86 | 3,715.43 | +3.62% | 428.88 | 313,584 | 88 / 242 | 92 / 92 |

B16 的 2,048 条请求中，2,025 条以 EOS 结束，23 条达到 512 token 上限。
该档共计算 219,325 decoder Q（Optimus 为 359,082），不能据此证明同 Q
下的前向提速。Mixed-Q 在 2,588 个满批波中有 1,977 个回退到了最小合法
行数，原因记为 `no_supported_runtime_use_minimum_legal_rows`。保留该档的
真实服务结果，但不把它当成预测模型或预算优化已验证的证据。B32、B64
也频繁回退；两档 TPF 均低于 Optimus。五档没有匹配实际 decoder Q 或输出
token 数，不能替代同 Q 的前向耗时验收；本轮也没有用速度结果推断生成质量。

### 实算 Q 与前向次数

| 最大活跃请求 | Mixed-Q 总 decoder Q | Optimus 总 decoder Q | Mixed-Q Q/forward | Optimus Q/forward | Mixed-Q decoder forwards | Optimus decoder forwards |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 219,325 | 359,082 | 82.0 | 132.8 | 2,674 | 2,704 |
| 32 | 201,743 | 432,478 | 128.5 | 393.2 | 1,570 | 1,100 |
| 64 | 198,354 | 435,929 | 241.3 | 692.0 | 822 | 630 |
| 128 | 302,511 | 348,116 | 760.1 | 747.0 | 398 | 466 |
| 256 | 313,584 | 361,356 | 1,295.8 | 1,108.5 | 242 | 326 |

这里的 Q/forward 覆盖全部计时 decoder 波，不只取满载期。B64 的 Mixed-Q
总 decoder Q 少 54.5%，但多做 192 次 decoder forward，完成相同数目的请求还慢
0.93 秒。B256 则是每次 decoder forward 的 Q 更多、前向次数更少。固定请求数的
墙钟包含 prefill 和调度，因此不能用这些比值单独归因某个算子或用来验收同 Q 提速。

AR 预备使用集群已有的 `lmsys/longchat-7b-v1.5-32k` checkpoint，走原生
SGLang AR engine，关闭跨请求前缀复用，不使用投机解码。与三个 diffusion 臂
共用原始 prompt 文本顺序，但使用 AR 自身的 tokenizer。B16 首次因
SentencePiece 与 Protobuf 版本不兼容退出，第二次改用独立目录中的
SentencePiece `0.2.1` 后通过，完成 256 条预热、32 条计时请求（4.95 秒），
退出码 0，并确认恢复 GPU 4 占卡。冒烟数据不进入对照表。正式五档排在
FlowBlock 之后，远端目录 `speed-matrix-ar-v1-h4`。正式计时保留 SGLang
scheduler 的实际活跃请求日志采样；该采样不等于逐波无遗漏的占用率统计，
也不使用在途请求数代替。

## 复算四路对照

在有正式结果目录的机器上运行：

```bash
python -m tools.mixedq_serving_speed_report /path/to/mixedq-srt-1201
```

复算独立的 FlowBlock TPF 时，将 `--flowblock-m2t-lane` 指向集群上的
`speed-matrix-flowblock-m2t-v1-h0` 目录。仅在同档的
全部 2,048 条输出文本及长度一致、且每个静态批的 decoder forward 数
与未插桩的原生 trace 一致时，才在 TPF 栏标注 `(probe)`；时间和吞吐仍来自
未插桩回执。没有匹配的 probe 会在 JSON 中标明状态，避免把探针值当作速度臂实测。

默认读取 `speed-matrix-*-v1-h4`。未写入每档退出回执的配置保持待定；仅退出码
为 0 且计时账本符合 2,048 条请求协议的点进入正式表。`--format json` 另含
两条动态扩散路径的实际 decoder Q、FlowBlock 截断前后的输出计数和 AR 的
decoder 活跃数日志样本。FlowBlock 日志存在时，另外核对计时批次和原生输出
总数，并输出上游 generation 调用的合计时间；有原生 trace 时复算物理投影行数。
没有逐波日志证据时不宣称实际满并发。

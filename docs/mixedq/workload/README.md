# 短而不等长的 KV 怎样进入动态 batch

这份 workload 从两模型各自的 180 题、三条已封存母路径构建。每条轨迹按源
SHA-256 校验，再核对 EOS / cap、决策数、decoder 与 encoder 的 F/Q。
保持请求内顺序，保留原生 B、FlowBlock W2、随机非 2B 三种母路径的身份。
旁路预算探针和用于验证开块信号的额外调用不进入回放。

## 请求和批次的尺度

180 题包括 GSM8K、MATH500、HumanEval、MBPP 各 30 道，以及 MMLU 60 道。
相同题目在两模型上的经过模板分词的输入长度如下。

| 模型 | 输入 P50 | 输入 P95 | 最长 | 随机预算母路径的 EOS / cap |
|---|---:|---:|---:|---:|
| LLaDA 2.1 | 107 | 313 | 458 | 159 / 21 |
| DiffusionGemma | 95 | 291 | 440 | 178 / 2 |

Gemma 随机母路径的 decoder 决策前 encoder 前缀 P50 为 136、P95 为 610、
最大 896。它比最初的输入长，因为生成中的块会提交到 encoder。对 full/sliding
attention 来说，还要加上各组各自可见的 canvas KV。

以下均为同一条随机预算母路径（归档名 `uniform`），每个场景完整重放 180 条请求。
P95 是所有请求都只需一次 decoder forward 且该时点没有生成 encoder 操作的波。

| 到达压力 | 并发上限 | LLaDA 总 Q P95 | Gemma 总 Q P95 | 同时有不同实际 Q 和不同输入长度的波（LLaDA / Gemma） |
|---|---:|---:|---:|---:|
| 低，每 4 tick 进 1 条 | 4 | 88 | 768 | 2,794 / 937 |
| 持续，每 tick 进 2 条 | 16 | 270 | 2,291 | 799 / 218 |
| 突发，每 8 tick 进 32 条 | 32 | 487 | 4,310 | 457 / 103 |

没有生产到达日志。Tick 是逻辑回放时钟，排队数和耗时分位不能换算成真实
QPS、TTFT 或毫秒。执行顺序固定种子（20261202）打乱题号，各场景复用同一顺序。
FIFO 只控制准入，不挑预算。额外的 `mixed_paths` 场景轮流取三条母路径，扩大
形状覆盖，其中 W2 用于双块压力。它保留原生和 W2 的工作特性。

## 如何执行和复算

1. **逐请求工作回放。** 新到请求先产生 prefill 记录，随后在活跃集合中推进。
   同一个逻辑 tick 内 prefill 和 decode 分别记账。请求在终点释放并发名额，
   后续到达可加入仍存活的请求。Gemma 的生成 encoder 与终止账单保持独立字段。
2. **物理形状验收。** 老轨迹的部分决策合并了多个 forward，或者仅保留已结算状态。
   模拟保存原始合计，不把它平均拆成虚构的各次 forward。输入长度与 Gemma encoder
   前缀是已核对的可用字段。老轨迹缺当前实算组的逐组物理 KV 可见长度，
   因此模拟不把这些字段用于 FA2/FA3 精确 shape 染色或时间估计。
3. **真实运行时回放。** 使用同一五条冻结题 `[0,10,20,31,62]`，到达 tick 为
   `[0,1,1,3,8]`。按档提供外部预算，采用冻结 Request 状态机；一次实际 forward
   记录其成员、实际 Q，以及各组的真实可见 KV。此入口复用 SGLang worker/model
   runner，但逻辑准入由测试器供给。服务侧等待队列、HTTP、取消和持续出入批还需独立验证。

两份聚合结果可直接读取：[LLaDA](llada21.json) · [Gemma](gemma.json)。
完整回放文件 `mixedq-serving-workload-20261202-v1.json` 留在两模型各自的扩题归档目录。
在对应归档主机上，将以下脚本指向同目录 `index-180.json` 即可重新生成。归档主机和源
索引路径见 [180 题扩题记录](../../response-extension.md)。

```sh
python3 -m tools.mixedq_workload INDEX --replay FRESH_OUTPUT.json
python3 -m tools.mixedq_workload GPU_RECEIPT.json --observed
```

从 GPU 回执提取的 [LLaDA FA2/FA3](physical-llada.json)、
[Gemma FA2 sliding](physical-gemma-fa2.json) 和 [Gemma FA3 sliding](physical-gemma-fa3.json)
文件保留各轮的请求入场、退出、
按组 Q 与逐层型可见 K。可在两后端上重放同一份长度序列。
要比较真实非连续页表的代价，还需在 replay 中采集物理索引。

后续同卡比较 FA2/FA3 时，重放同一份物理 `(Q_i, K_i)` 和索引，分别计 attention、
建表及写回、整 decoder。独立的在线回放用于对照请求轨迹、EOS、F/Q 和墙钟。
如果换后端造成轨迹分歧，两臂按各自的实际工作量报告。

## LLaDA 在 H800-4 实际回放了什么

五条冻结题的输入分别是 58、76、157、92、77 token。名义预算依次给
4、8、16、32、64，生成 cap 为 512。两臂统一用 Triton 做真实 prefill，只换 decoder
attention。第 8 个 tick 新请求加入，五个请求的实际 Q 均为 `[4,8,2,32,51]`。
前四个请求的头组可见长度分别为 72、104、192、128。最后一个请求实算两个块，
头组读 96 个 KV，尾组读 128 个。在两臂中较早已入场的请求都保留各自的 pool row，
直到请求结算退出。

| Decoder 后端 | 物理 decoder 批次 | 总实际 Q | 同轮 Q 和头组 KV 长度均不同 | 两次整批墙钟 |
|---|---:|---:|---:|---:|
| FA2 | 171 | 9,450 | 154 | 3.607 / 3.612 s |
| FA3 | 179 | 10,756 | 123 | 3.730 / 3.734 s |

两臂各有五题 EOS，逐层 KV 写回审计与请求池回收通过。跨后端 prefill 一致，最终
输出 ID 为 1/5 逐 token 一致。墙钟反映各自轨迹的全部耗时，算子速度还需固定物理
输入比较。原始记录在 n164 的 `llada-dynamic-workload-h4-1796214732/dynamic-fa2-fa3.json`，
SHA-256 `a4aab5b3dd465c29f0d50a0b587014f659fcdd587e1167e73bcf47ec13518157`。
首次启动 `llada-dynamic-workload-h4-1796214484/` 缺冻结题单校验器，在模型加载前退出。

## Gemma 在 H800-0 实际回放了什么

Full 层固定 Triton。FA2 和 FA3 sliding 的五个请求均到 EOS。

| Sliding 后端 | 物理 decoder 批次 | 总实际 Q | 同一轮 Q 和头组 KV 长度均不同 | Full 层可见 K 范围 |
|---|---:|---:|---:|---:|
| FA2 | 77 | 18,314 | 46 | 80–836 |
| FA3 | 76 | 17,425 | 46 | 80–836 |

两后端的五个最终输出 ID 序列均出现差异。此轮保存执行账单与形状，未设置正式墙钟对照。

第 8 个 tick 新请求带 Q512 加入，首次五档同批。写回前四个请求
32、64、128、256 行，分别可见 208、322、401、339 个 KV。最后一个请求的两组
各写 256 行，头组读 324 个 KV，尾组读 580 个 KV。每组都用自己的真实边界。
这批数据记录了逐组长度，未保存可直接移植到另一进程的物理地址。

原始回执为 `gemma-dynamic-workload-h0-1796214623-sgl_fa3/cohort-workload.json`（SHA-256
`d76590c4b0e8da041be649beb7d85f6a1d25212ed5cd3a81c18eb3b819913ef3`）和
`gemma-dynamic-workload-fa2-h0-1796214972/cohort-workload.json`（SHA-256
`3ba0e227ac94ef60a55abe2130d2595fa69de80ddae9be9b72da51972257ab7b`）。
首次 FA2 进程因缺冻结题单校验器退出，原日志保留在
`gemma-dynamic-workload-h0-1796214623-flashinfer_fa2/`。

## 固定真实长度，比较 FA2 和 FA3

LLaDA 取上述 FA2 轨迹的 171 波，Gemma 取 FA3 sliding 轨迹的 76 波。
两后端同卡同进程、逐形状交错测量。每形状预热 12 次，再测 60 对。
重放所观测的组 Q、组 K、请求归属和组顺序。同请求的 Head、Tail 共享一段
KV，使用合成 BF16 数据和对齐的驻留槽。包含输出创建，计时外准备页表。

| 模型与层型 | 活跃请求数 | 观测波数 | FA2 中位耗时更低 | FA3/FA2 配对时间比 P50 / P95 |
|---|---:|---:|---:|---:|
| LLaDA | 全部 | 171 | 138 | 1.162 / 1.346 |
| LLaDA | 1 | 15 | 15 | 1.282 / 1.367 |
| LLaDA | 2–4 | 120 | 109 | 1.211 / 1.346 |
| LLaDA | 5 | 36 | 14 | 1.016 / 1.170 |
| Gemma sliding | 全部 | 76 | 66 | 1.377 / 1.444 |
| Gemma sliding | 1 | 30 | 30 | 1.377 / 1.444 |
| Gemma sliding | 2–4 | 41 | 35 | 1.397 / 1.433 |
| Gemma sliding | 5 | 5 | 1 | 0.975 / 1.022 |

先在单个形状上对齐重复轮次取得比值中位数，再按实际波中的出现次数加权。
少量满批波只作方向参考。单层结果支持 FA2 作为常见短 KV 形状的首个适配候选。
应保留 FA3 对照，并在更大活跃批和非连续页表上复测。页表、KV 写回和完整
模型层耗时需要用真实 runtime 单独测量。

[LLaDA 算子统计](fa23-llada.json) · [Gemma sliding 算子统计](fa23-gemma.json)。
完整 CUDA Event 回执留在 n164。可用
`python3 -m tools.mixedq_workload RAW_LENGTH_RECEIPT.json --summarize-gpu` 复算。

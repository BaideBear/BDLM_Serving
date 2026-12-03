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

随机预算母路径的实际 decoder 工作量有明显长尾。以下按每请求累计 decoder Q
划分成本最高的 10%。

| 模型 | 输出 token P50 / P95 | 请求 decoder forward P50 / P95 | 请求累计 decoder Q P50 / P95 | 成本最高 10% 的 decoder Q 占比 |
|---|---:|---:|---:|---:|
| LLaDA 2.1 | 140 / 512 | 42 / 219 | 517 / 2,684 | 35.8% |
| DiffusionGemma | 141 / 612 | 14 / 64 | 1,632 / 7,174 | 33.4% |

LLaDA 在原生 B、随机和 W2 的三条母路径中分别有 20、21、18 个请求触及 512
上限。Gemma 在相同三条路径分别有 2、2、3 个请求触及 1,024 上限。回放允许短请求
完成后由新请求补位，长请求的 KV 保持驻留。容量和速度比较同时记活跃请求数、
实际总 Q、每组可见 KV 以及双块出现次数。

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

## 把真实题面放进运行时

[到达生成器](../../../tools/mixedq_live_workload.py)复用两份经哈希核验的冻结题单。
统一打乱顺序、统一相对档位，预算和到达由负载文件外生给定。静态预算回放用于
比较运行时。同一请求内逐决策变化的预算则通过上面的历史轨迹回放保留，后者使用
逻辑时钟。两种回放的结果分别记账。

| 负载 | 每次到达 | 名义到达间隔 | 各外部预算档的抽取权重（从 B/8 到 2B） |
|---|---:|---:|---|
| 低压 `quiet` | 1 | 500 ms | 2、2、2、2、1 |
| 持续 `steady` | 1 | 65 ms | 3、4、4、4、1 |
| 突发 `burst` | 12 | 500 ms | 3、4、4、4、1 |
| 小 Q 偏斜 `skew` | 24 | 500 ms | 10、3、1、1、1 |

每次到达间隔用固定种子在名义值的 0.75–1.25 倍内取整抽样。一次突发内共享
提交时刻，任务执行跟不上时允许排队。档位权重是压力测试设置。2B 是外部授权，
实算仍受冻结 Request 的开块和有效行约束。

LLaDA 使用真实 HTTP 和 SGLang 等待队列。留存计划提交时刻、客户端实际发起时间、
首轮 decoder 回执、完成时间、EOS/cap、prefill Q、实际 decoder Q、每组可见 KV
和归还槽位数。首轮 decoder 回执包含队列、prefill 和首个 decoder forward。
服务是最终结果返回模式，单独报告请求总延迟。
Gemma 使用相同到达生成器，通过实际 SGLang ModelRunner 在进程内回放，另计 encoder
提交。原始回执留在 n164，归档只保留规格、形状与聚合数据。
[180 题运行时汇总 JSON](live-summary.json)包含四组数据及源回执哈希。

### LLaDA 原生服务入口验收

在 H800-0 上用同一 SGLang pin 各运行一次。三个活跃请求第一次同批时，实际 Q
为 4、51、4。第二条用 19 行头块读 32 个 KV、32 行后块读 64 个 KV。发取消信号后
一条活跃请求释放自己的槽位，其余请求继续。后续请求成功，非法 Q6 返回 400，
结尾回到 4 个请求行和 2,048 个 KV 槽。整个验收 FA2 使用 280 个 decoder wave，
FA3 使用 278 个。输入包含特意打到 cap 512 的长请求和两条到 EOS 的短请求。

原件在 n164 的 `llada-native-queue-fixed-h0-1796215962/`，两臂回执 SHA-256 为
`f3587514d0dd30ab7e4f7db4120faf368d2ed33078910a1b174c43ef0ef022ed`、
`92dcb0fe36139bdbe04d7740e56926c331627bdef8312eec4c41b0692c81fd26`。
最早的 FA2 回执保留了 SGLang 自带 `__req__` 字段被错误拒绝的入口问题，修正后两臂均通过。
首轮 180 题突发回放的两臂 HTTP 请求均完成，统计校验发现 readiness 额外投递的
一 token 健康探针。正式测量关闭 readiness 生成，并独立保留脱敏 HTTP 完成回执。

### LLaDA 180 题突发负载

同一张 H800-4，15 波、每波 12 条，计划最后一波在约 7.1 秒发出。两臂共用 180
题、到达时刻、五档预算和 16 条活跃请求上限。各档请求数依次为 34、45、44、45、12。

| 指标 | FA2 | FA3 |
|---|---:|---:|
| 成功请求 / EOS / cap | 180 / 157 / 23 | 180 / 159 / 21 |
| 混合 Q+K 波 / 全部 decoder 波 | 797 / 960 | 798 / 938 |
| 每波实际总 Q P50 / P95 | 159 / 290 | 165 / 294 |
| 分组可见 K P50 / P95 | 296 / 596 | 288 / 590 |
| 双块请求轮 | 397 | 378 |
| 总 decoder Q | 143,181 | 141,498 |
| QK 可见位置对（每 Q 头） | 45,171,614 | 43,363,066 |
| 合计生成 token | 32,648 | 32,179 |
| 发出至首轮 decoder P95 | 36.72 s | 36.39 s |
| 请求完成延迟 P50 / P95 | 24.71 / 41.68 s | 24.29 / 41.22 s |
| 首次到达至批末完成的墙钟 | 55.04 s | 53.78 s |

末端完成率约 3.3 请求/秒，明显低于这个突发场景约 24 请求/秒的名义输入率。
两臂 122 条输出长度相同，178 条终止类型相同。这个表反映各自生成工作量和排队成本，
严格的后端速度对照须固定可见 K、实际 Q 和 KV 布局。它也没有按答案评分。

原件位于 n164 的 `llada-registered-burst-fixed-h4-1796216440/`，两臂汇总 SHA-256
依次为 `ef0e24bf77c2d48f2942b9114f30c4b3d7c3bca2baa0a62e6c3c0e1284588bfe`、
`08e5e489f9442189676ffb433a8a852d02e593859a889a07aba65ebaba6d2dd1`。
在该目录中，以任一成功汇总为输入运行
`python3 -m tools.mixedq_workload BACKEND.json --observed`，可校验服务器 trace，
导出每波逐组形状供算子配对。物理地址仍由当次回放的驻留 KV 布局提供。

只看至少有两条活跃请求的物理波，若把每条请求的 Q 补到该波的最大 Q，
补齐行数与实际行数之比为 `n × max(q_i) / sum(q_i)`。LLaDA 的中位数在
FA2 轨迹上为 **3.19×**，在 FA3 轨迹上为 **3.01×**。仅把每个注意力组的 K 补到
该波同层最大 K，按实际 Q 加权后的 QK 位置对膨胀中位数为 **1.70× / 1.78×**。
这些比值描述可避免的填充规模。LLaDA 共有 24,332 个注意力组，其中 21,556 个（88.6%）的实际可见 K 不超过 512。

### LLaDA 180 题平稳到达

同一 H800-4、FA2、并发上限 16，名义间隔改为 320 ms（约 3.1 请求/秒）。180
条均正常完成。活跃数 P50/P95 是 7/12，实际总 Q 是 92/206，组可见 K 是
288/576。1,628 个波中 1,543 个同时有不同 Q 和不同头块可见 K。请求发出至
首轮 decoder P95 为 **0.47 秒**，请求总延迟 P50/P95 为 **1.52/8.79 秒**。
中位请求 Q 补齐规模仍为 2.86 倍。平稳负载和突发使用相同题单及档位权重，
每题分到的预算可以不同，延迟差同时包含到达与轨迹差异。

原件为 `llada-registered-paced-h4-1796216743/flashinfer_fa2.json`，
SHA-256 `e5de2ecb53507f5d022effe71d7f28af7a165aeb87752a3652ffb6724a6926de`。
模型回放和缓存清理通过。守护随后返回占卡恢复失败，核验 4 卡无 GPU 进程后以
PID 270367 恢复。后续守护等待计算进程退出后再启动 holder。

### Gemma 真实题面试跑

H800-0 使用 FA2 sliding、Triton full，最多 4 条活跃请求。30 题覆盖五个数据集和五档，
29 条到 EOS，1 条到 cap。181 个真实 decoder wave 中 172 个同时包含不同实际 Q
和不同头块可见 K。每波实际总 Q 的 P50/P95 为 321/864，各组可见 K 为 358/987，
共 41 次实付双块。生成期间另有 12 次 encoder forward、3,072 行 encoder Q。
实际 GPU 回执在 `gemma-registered-burst-h0-1796216366/cohort-workload.json`，
SHA-256 `9ad217e55b1bebd8550650fd9327698ccf19debcabb6227fdf295d3284d9f962`。

### Gemma 180 题突发负载

同一批请求随后通过真正的 SGLang HTTP 路径重新回放。HTTP 结果、同时五档全额执行的
真实形状、队列峰值和取消回执已封存。[HTTP 服务的 180 题结果](../gemma-service.md#180-题实际队列与过载验证)。

H800-0 使用相同层路由，活跃上限设为 6。每批到达 12 条，共 15 批。两模型使用相同的到达时刻和相对预算档位。

| 指标 | FA2 sliding / Triton full |
|---|---:|
| EOS / cap | 177 / 3 |
| 混合 Q+K 波 / 全部 decoder 波 | 657 / 761 |
| 每波实际总 Q P50 / P95 / 最大 | 484 / 992 / 1,440 |
| 分组可见 K P50 / P95（sliding 和 full） | 372 / 849 |
| 实付双块请求轮 | 138 |
| 合计 decoder Q | 390,452 |
| 生成中 encoder forward / Q | 77 / 19,712 |
| 进程内请求延迟 P50 / P95 | 166.55 / 273.06 s |
| 首次到达至批末完成的墙钟 | 304.15 s |

4,201 个注意力组里 4,104 个（97.7%）的 full 可见 K 不超过 1,024。多人波中
Q 和 K 按各自上限填充的中位成本分别为 2.29 倍行数和 1.50 倍 QK 位置对。
到达场景侧重突发排队，结果来自 SGLang ModelRunner 的进程内入口。
原件为 `gemma-registered-burst180-h0-1796216593/cohort-workload.json`，
SHA-256 `42625e731b94c7c33ab5ba72efcdd5de1200bc9ed3f0f5b6a297609bbcd8e7e0`。

### 在同一批波形上比较 FA2 和 FA3

以 180 题突发回放采集的每组 Q、K 和共享归属为输入，两后端用同一份
合成 BF16 驻留 KV。对每个不同的形状预热 12 次、交错测 60 对，表内
时间为按实际出现频次加权的 CUDA Event 中位耗时。准备页表和整模型层不纳入计时。

| 模型 / 活跃请求 | 物理波 | FA2 单波中位耗时更低 | FA2 / FA3 平均波耗时 | FA3 ÷ FA2 的配对中位比 |
|---|---:|---:|---:|---:|
| LLaDA，全量 | 960 | 666 | 35.43 / 37.41 µs | 1.096 |
| LLaDA，1 | 31 | 31 | 28.54 / 37.88 µs | 1.342 |
| LLaDA，2–4 | 166 | 166 | 29.11 / 38.27 µs | 1.315 |
| LLaDA，5–8 | 52 | 52 | 31.99 / 40.33 µs | 1.260 |
| LLaDA，9–16 | 711 | 417 | 37.46 / 36.98 µs | 1.042 |
| Gemma sliding，全量 | 761 | 532 | 50.69 / 54.80 µs | 1.098 |
| Gemma sliding，1 | 45 | 45 | 30.20 / 44.94 µs | 1.435 |
| Gemma sliding，2–4 | 73 | 73 | 31.41 / 44.70 µs | 1.394 |
| Gemma sliding，5–6 | 643 | 414 | 54.31 / 56.64 µs | 1.064 |

LLaDA 的 1–8 条活跃请求波一致受益于 FA2。9–16 条时两者综合接近，
FA2 更常赢得单波，FA3 按波平均耗时略低。各波耗时之比取中位数与先对时间求均值
会给慢波不同权重。较大批保留两条后端做完整 forward 对照。
Gemma sliding 前四条活跃请求也由 FA2 领先。五至六条时配对优势缩小。
源数据在 n164 的 `llada-registered-burst-paired-recovery-h4-1796217153/paired-lengths.json`，
SHA-256 `f95066a64506b8e761e0e3f20ad38bcb0979e0ce585656038e0daff03f98c78d`。Gemma 原件在
`gemma-registered-burst-paired-h0-1796217261/paired-lengths.json`，
SHA-256 `78f87cd34c215e18152b16d8a79d30afdf1d4db2effb67ab9a7b64e6de335bf4`。
[配对测速汇总 JSON](fa23-burst.json)。

### 复跑入口

在集群现有环境指向固定 SGLang checkout 和权重，设置 `WORKLOAD_CORPUS` 与
`WORKLOAD_EXTENSION` 为原题与扩题的 `samples.json`。以下调用交由现有占卡守护。
`WORKLOAD_LIMIT` 可用于小规模验收，省略时全量 180 题。
`WORKLOAD_INTERVAL_MS` 可按目标模型吞吐缩放到达间隔，同时固定每题的预算与顺序。

```bash
WORKLOAD_PROFILE=burst WORKLOAD_ACTIVE=16 MIXEDQ_ENTRY=tools.mixedq_scheduler_smoke \
  bash tools/mixedq_h800_screen.sh flashinfer_fa2 sgl_fa3
WORKLOAD_PROFILE=burst WORKLOAD_ACTIVE=6 MIXEDQ_ENTRY=integrations.sglang.gemma_runner_probe \
  GEMMA_SLIDING_BACKEND=flashinfer_fa2 GEMMA_FULL_BACKEND=sglang_triton \
  bash tools/mixedq_h800_screen.sh cohort-workload
```

### 高并发 HTTP 的实际形状覆盖

这轮加密突发到达，每波最多发送 12 条，名义间隔 160 ms。各后端使用同一登记的到达时刻、题面、
预算和生成上限。预算是请求开始时固定的外部输入。实际形状从每次物理 decoder forward 中提取。
Gemma 的生成期 encoder F/Q 单独对账。

离线审计核对源 trace 的哈希，并用 HTTP 回执重算登记请求、prefill、每请求实际 Q 与成功退役。
跨运行的共同去重键保留每个请求的 head/tail、实算 Q 和有效 full K，忽略请求排列与身份。
另报带完整 prefix、阶段及 Gemma sliding K 的去重数，以及只按实算 Q 直方图去重的数量。
历史轨迹缺少的字段单列。共用几何用于量化形状交集；严格后端速度比较仍需要相同起点、输入状态及物理布局。

#### LLaDA 64 活跃槽

H800-0，180 个注册请求，65,536 个 KV 槽，SGLang 单计划路径和原生 FusedMoE。两臂各自达到
64 个实际活跃请求，24–64 请求的波分别有 179 和 183 个。

| 实测项 | FA2 | FA3 |
| --- | ---: | ---: |
| HTTP 成功／EOS／cap | 180／156／24 | 180／157／23 |
| 物理 decoder 波／不同已知上下文形状 | 420／418 | 411／406 |
| 每波实际总 Q P95／最大 | 1,011／1,169 | 1,032／1,176 |
| 双块请求轮／其中实付 64 Q | 371／325 | 354／310 |
| 64 Q offer 仅头块请求轮 | 15 | 18 |
| 同波最多双块请求 | 5 | 5 |
| 实算五档同波 | 111 | 107 |
| 首次到达至全部完成 (s) | 51.65 | 49.40 |
| 完整 CUDA forward P50／P95 (ms) | 25.90／44.92 | 25.31／46.09 |
| 整轮墙钟 P50／P95 (ms) | 55.06／325.30 | 45.09／280.67 |

两种单波时间均按前八波之后、无新准入、无细粒度插桩的子集统计。全体计时的分位数及筛选计数在汇总中单列。
输入和启动参数相同，实际输出、批组成和执行工作量各自记录。源为
`llada-http-pressure-h0-1796274299/{flashinfer_fa2,sgl_fa3}:single.json`。
此前的 `llada-http-pressure-h0-1796274195` 在模型启动前因旧 SGLang checkout 的补丁树
校验失败退出，已经用通过校验的同一基座 SHA 重跑。

同卡从 FA2 的已封存 HTTP 波抽样，重建两组含真实 head/tail 几何的形状。每组覆盖 6、16、32、
64、96 个请求，同一形状在 FA2、FA3 各预热两次、交错测五次。十个形状覆盖实际总 Q113–2,198，
每个形状有 1–20 个双块请求。96 请求、总 Q2,198 的形状有 20 个双块请求，其中 18 个实付 64 Q，
FA2／FA3 的完整前向中位为 39.39／39.43 ms。十个形状的同形状 FA2/FA3 比值中位为 1.004。
这里保留逐组的真实可见长度与实际行数，KV 内容由 checkpoint 在夹具中重建。
[物理回放与逐形状双块账单](llada-open-replay-profile.json)。

#### DiffusionGemma 16 活跃槽

H800-4，90 个注册到达请求，32,768 个 KV 槽。两路都启用 SGLang 融合 MoE、计划复用和
encoder 需求表共享，full attention 固定 Triton。24 槽的两次尝试在服务启动校验中被拒绝。
该轮服务将活跃请求限制为 16，对应满档时最多 8,192 个 query 行。
16 槽复测两路均达到 16 个实际活跃请求。

| 实测项 | FA2 sliding | FA3 sliding |
| --- | ---: | ---: |
| HTTP 成功／EOS／cap | 90／89／1 | 90／89／1 |
| 物理 decoder 波／不同已知上下文形状 | 163／159 | 178／167 |
| 每波实际总 Q P95／最大 | 2,328／2,592 | 2,399／2,592 |
| 双块请求轮／其中实付 512 Q | 83／83 | 76／76 |
| 同波最多双块请求 | 2 | 2 |
| 实算五档同波 | 45 | 48 |
| 生成期 encoder F／Q | 42／10,752 | 41／10,496 |
| 首次到达至全部完成 (s) | 185.51 | 206.03 |
| 完整 CUDA forward P50／P95 (ms) | 144.31／415.42 | 127.69／208.66 |
| 整轮墙钟 P50／P95 (ms) | 409.57／849.02 | 351.78／705.96 |

同一登记输入下，开放式到达形成的执行批不同。LLaDA 新的 64 槽运行只有 8 种共同的长度几何，
Gemma 16 槽只有 3 种。因此此处仅报告各臂绝对服务成本、工作量和形状交集。Gemma 单波时间
沿用前述筛选范围。源为 `gemma-http-pressure-h4-1796274572/{flashinfer_fa2,sgl_fa3}.json`。
24 槽早期拒绝保存在 `gemma-http-pressure-h4-1796274195/{flashinfer_fa2,sgl_fa3}.server.log`。
随后启用按实际 decoder 行数上界准入，FA2 和 FA3 均执行 24 请求五档混合波。
首次完整压力回放在自条件化的 FP32 softmax 显存分配处失败。去除重复的 MHA K/V
后，两路各完成同一批 90 个注册请求，各有 60 和 65 个 24 路波。两路峰值均为 3,840 Q。
[24 槽准入、内存路径与验收](../gemma-service.md#24-活跃槽与-decoder-行数准入)。

七份封存 HTTP 回执按模型合并后，LLaDA 的共同长度几何有 2,655 种，其中 775 种含双块。
Gemma 为 955 种，其中 249 种含双块。仅计 prefix、层型可见范围和执行阶段俱全的来源，
对应数为 816 和 326。只看实算 Q 直方图，分别为 1,988 和 634 种。该组覆盖达到 §4.5 的
每模型 300 形状数量要求。后续 24 槽回放另记录 127 和 137 种有完整上下文的实际形状，
未并入下方七份回执的去重表。各正式锚点附近的分层仍有覆盖缺口。

复算工具为 `python -m tools.mixedq_live_workload --witnesses INDEX RECEIPT [RECEIPT...]`。
源回执列表、各大小档覆盖及索引 SHA-256 在 [实体服务覆盖汇总](http-pressure-coverage.json)。
见证索引保存在 n164 的 `http-pressure-shape-witnesses-1796274572.jsonl`。

# DiffusionGemma 的 SGLang HTTP 动态组批

## 一条请求怎样走完整个服务

原生 `/generate` 接收文本或预分词 ID，沿用 SGLang TokenizerManager、`Req`、等待队列、
队列限流和回包。Gemma 的设备准入在同步 scheduler 每轮入口执行。它从原 FIFO 取请求，
同时申请一个 SGLang request row 与 `prompt_len + cap` 个 page-one KV 槽，容量不足时
请求留在原队列。请求生命周期内有一张固定的逻辑位置到实际设备槽位的映射，槽位可以
不连续。单次合法请求必须能独立放入池，也须在原生 scheduler 截断之前满足配置的长度限制。

模型由原生 `TpModelWorker` 的 `ModelRunner` 加载，保留 Transformers 的 Gemma 权重绑定、
encoder 和冻结 Request v1。客户端指定一个合法 Q 和可选 seed，默认 Q256、seed 20261202。
活跃请求各自选出下一轮真实位置，同一个 `ForwardBatch` 调用一次真实 ModelRunner，无需
按档位拆模型调用。分组读取各自 encoder 前缀和可见 canvas KV，双块前后组仍按块间因果关系读取。
小预算、双块、采样、EOS 和 encoder epoch 都沿用冻结 Request v1。

完成或取消时，先使该请求实际租约地址的 packed KV 标签失效，再清请求行映射、归还槽位与请求行，
最后以原生回包执行 detokenization。活跃取消在同步物理轮次的边界生效。运行时接受 TP1、
文本、整块 cap（256 到 2,048）和最终回包。`/generate` 的原始 `text` 直接分词，登记题集
走原 `AutoProcessor` 聊天模板生成的 `input_ids`。

allocator 用的是 SGLang 的物理槽 ID。KV 数据存放在按 Gemma sliding/full 几何分配的 packed
bank；上游初始化的普通 MHA 缓冲仍占显存，未参与 packed attention。H800 启动日志记录普通
缓冲在 4,096 槽约 0.94 GiB、8,192 槽约 1.88 GiB；两者应计入服务容量。服务设备准入用上述
完整租约，原生 causal `PrefillAdder` 的 append 和前缀锁路径不参与这次组批。

## 24 活跃槽与 decoder 行数准入

Gemma 的原生 SGLang 服务按配置的请求槽、KV 租约、prefill 容量和 decoder 行数共同准入。
固定档请求以入口 Q 作为其行数上界。带冻结外部预算向量的动态请求使用该 RID 整条已登记
预算序列的最大 Q，包含序列结束后的档位。队首能放入时才准入，终止或取消后归还行数份额。
外部预算及 Request 选择逻辑沿用冻结规则。

对每个物理 decoder 波核对
`∑ 实算 Q ≤ ∑ 当轮 offer ≤ ∑ 活跃请求上界 ≤ 8192`。
例如 16 个 Q512 请求用尽 8,192 行。8 个 Q512 加 16 个 Q256 也用尽 8,192 行，
因此可以给 24 个异构请求保留相同总容量。遇到暂时放不下的 FIFO 队首时，后续请求一并等待。
表中的上界只计本次 packed decoder，生成期 encoder、普通 MHA 池与真正驻留的 packed KV
分别计入设备资源。

H800-0 的原生 FA3 动态 HTTP 回归完成 7 个请求、610 个 decoder 波。
同一 encoder epoch 上，代表请求的实际 Q 依次为 512、32、512，第二轮暂停后块并在第三轮恢复同一组物理槽。
整场最多预留 768 行，结束归还全部预留行、4 个请求槽和 4,096 个 KV 槽。

H800-4 的首次 24 槽检测沿用 32,768 个 KV 槽与原词表存储。FA2 完成一次 24 路、实算
3,840 Q 的物理波，下一轮在自条件化 FP32 softmax 申请 3.75 GiB 时显存不足。FA3 完成多次
24 路物理波，后续在 encoder RoPE 中创建 cuBLAS handle 时分配失败。另一次采用可扩展段
分配器的启动超过测试器的 220 秒健康检查等待时间。

使用共享词表存储、28,672 个 KV 槽、可扩展段分配器和 480 秒启动等待复测同一批 90 请求。
两路都实际完成了 24 路的异构 decoder 波，随后都在自条件化的 FP32 词表 softmax 申请显存时中止。

| Sliding 路由 | 物理卡 | 已执行 decoder 波 | 其中 24 路 | softmax 申请 / 当时空闲 |
| --- | ---: | ---: | ---: | --- |
| FlashInfer FA2 | H800-0 | 22 | 21 | 2.88 / 2.57 GiB |
| SGLang FA3 | H800-4 | 53 | 52 | 2.55 / 2.22 GiB |

两臂的第二个 decoder 波各有 24 条请求，实算和预留均为 3,840 Q。按 Q32/64/128/256/512
计，请求数为 4/6/6/6/2，头块实际可见 K 为 101–475。两路均使用 SGLang fused experts，
full attention 固定 Triton。这轮证实可组出真实 24 路物理批，90 请求完整回放仍受显存限制。
两个不同 GPU 上的完成波数仅记录故障前的覆盖。原始日志在 n164，来源和 SHA-256 见
[准入和显存回执](workload/gemma-row-admission.json)。

### 复用 SGLang 槽位分配器

Gemma 的 packed decoder 已使用按层型分配的常驻 K/V。原服务还在同一设备分配了一套
SGLang 通用 MHA K/V，每张卡的启动日志为 K、V 各 3.28 GiB。实验路径继续使用
SGLang 的 request pool、page-one allocator 与物理槽 ID，通用 MHA 位置只保留槽位元数据。
所有 K/V 张量读写由原 packed decoder 执行。误入通用池的 K/V 张量读写接口会直接报错。

在 28,672 槽的两次启动中，日志的 SGLang 内存池初始化后可用显存均从 23.64
增至 30.39 GiB。该时间点在 Gemma scheduler 分配 packed K/V 之前。
实验路径用 `BDLM_MIXEDQ_GEMMA_INDEX_POOL=1` 显式启用，准备固定 SGLang checkout 时
使用同一个配置加载配套补丁。

同一批 90 个注册请求端到端通过。两路执行相同的预算注册表，full 层走 Triton，
每波均执行 30 次 SGLang fused experts。两路均以 24 个请求槽、28,672 个 KV 槽完全回收结束，
并通过 `/flush_cache`。实算最多 3,840 Q，24 路最大波的五档直方图和头块可见 K 范围
与此前同一登记输入一致。

| Sliding 路由 | 物理卡 | HTTP 完成 / EOS / 到 cap | Decoder 波 / 24 路波 | 每波实算 Q P50 / P95 / 最大 | 首次到达至全部完成 |
| --- | --- | ---: | ---: | ---: | ---: |
| FlashInfer FA2 | H800-0 | 90 / 89 / 1 | 129 / 60 | 1,612 / 3,351 / 3,840 | 177.45 s |
| SGLang FA3 | H800-4 | 90 / 89 / 1 | 139 / 65 | 1,530 / 3,360 / 3,840 | 176.90 s |

这轮只量了 HTTP 墙钟。设备不同，批次组成随开放式到达变化，后端速度比较沿用
[同卡同形状完整前向](fa2-fa3-saturation.md#gemma-复用计划与共享-encoder-需求表后的完整前向)。
本轮的 90 个服务请求用于验收动态组批、结束和资源回收。质量仍使用
[五档冻结评分](precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。
[槽位池验收汇总与原始回执指纹](workload/gemma-index-slots.json)。

## 两个路由的 H800 验收

| 实际 sliding / full 路由 | GPU | 执行过的预算 | 物理 decoder 波 | EOS 完成 | 活跃取消 | 最后可用请求行 / KV 槽 |
|---|---:|---|---:|---:|---:|---:|
| FlashInfer FA2 / Triton | H800-0 | 32、64、128、512 | 191 | 3 | 1 | 4 / 4,096 |
| SGLang FA3 / Triton | H800-4 | 32、64、128、256、512 | 293 | 5 | 1 | 4 / 4,096 |

两次都观察到晚到请求和已有请求同轮执行。一条实测物理波包含三个请求，实算 Q 分别为
`32、512、64`，各组 full 可见 KV 数为 `87、269/525、92`。Q512 的前后两个组各 256 行；
两个运行各有 49 次双组请求 forward。取消的 RID 没有进入下一轮，非法预算返回 HTTP 400，
排空后原生 `/flush_cache` 通过。

H800-4 还核对了每波的 `ModelRunner.forward_pass_id`，每个经过记录的 decoder 波加 1。
同一短提示分别经原生 HTTP 文本分词和参考 tokenizer 的 `input_ids` 输入时，准入的 prompt
ID 摘要和最终输出 ID 相同。非法 cap 在入队前返回 400，该 RID 随后成功复用。两张卡上的
案例覆盖略有不同，计数用于验收服务链路，速度排名需要另做同卡同形状配对。
[回执与源摘要](gemma-service.json)。

## 180 题实际队列与过载验证

H800-0 上以 FA2 sliding / Triton full，通过 HTTP 回放原来登记的同一份 180 题突发输入，
含 GSM8K、MATH500、HumanEval、MBPP 各 30 题及 MMLU 60 题。每请求沿用注册种子，上限
1,024 token，最多 6 条活跃，初始可用 8,192 个 KV 槽。180 条全部成功返回，177 条到 EOS，
3 条到长度上限，输入 ID 摘要逐条与冻结模板吻合。总墙钟 323.69 秒（约 0.56 请求/s），
含排队和执行，范围从第一条请求发起到最后一条返回。请求墙钟 P50 / P95 分别为
166.69 / 293.63 秒；这是突发工作负载的排队结果，峰值等待 174 条。

| 实算 batch 形状 | 结果 |
|---|---:|
| 物理 decoder 波 | 751 |
| 同时异形 Q 和头组 K 的波 | 660 / 751（87.9%） |
| 五档预算齐全 / 五档同时全额实算 | 48 / 36 波 |
| 每波实际总 Q（P50 / P95 / 最大） | 512 / 1,024 / 1,440 |
| Prompt Q（P50 / P95 / 最大） | 95 / 291 / 440 |
| 每组 full 可见 KV（P50 / P95 / 最大） | 376 / 939 / 1,335 |
| 实算 decoder Q / 生成期 encoder Q | 392,586 / 20,224 |

一条五档均全额实算的波里，六个请求实际 Q 是 `[32,64,128,64,512,256]`，总 Q1,056。
其中六个头组可见 KV 分别为 `[346,401,328,319,289,315]`，Q512 的后组读 545 个 KV。
各轮一条物理 forward 的计数连续，服务排空后归还 6 个请求行和 8,192 个 KV 槽。

H800-4 将启动上限缩至 1 条活跃、1 条等待。活跃请求持有 1,048 个 KV 槽，等待请求
没有租约。下一条请求由原生队列限流返回 HTTP 503。取消等待请求后收到 `abort`，同一
RID 重新提交后成功生成。最终恢复 1 个请求行和 4,096 个 KV 槽，`/flush_cache` 通过。
[突发回放与排队测试的回执和 SHA](gemma-service.json)。

## 复用主机侧校验与需求表

服务用 `BDLM_MIXEDQ_GEMMA_REUSE_CANONICAL=1` 启用已构建计划复用，用
`BDLM_MIXEDQ_GEMMA_SHARE_ENCODER_REQUIREMENTS=1` 启用相同 encoder 读集的需求表共享。
两项均是显式配置。trace 逐波记录实际使用情况，KV 的逐层驻留与 epoch 仍逐次对账。

H800-4 固定 FA3 sliding、Triton full 和 SGLang fused experts，启用计划复用。
使用既定七请求动态预算输入，610 个 decoder 波均走复用路径，包含 27 个异形波。
对照同卡的原路径回执，七个请求均保持最终 token 摘要、decoder F/Q、generation encoder F
及预算／可见性轨迹摘要一致。真实执行重复了同一 epoch 下的 Q512→Q32→Q512；
最终回收全部 4 个 request row 和 4,096 个 KV 槽，HTTP `/flush_cache` 正常。
这是固定预算轨迹的功能复核。[整模型速度与尾延迟](decoder-grid.md#复用已构建的-canonical-计划)。

原始 `gemma-canonical-plan-http-h4-1796258258/sgl_fa3:budget-dynamic.json` SHA-256
`9de2220efb78093e2afad12091be896dff341c1f410ab75fa8deeaf8dc713059`；
原路径 `index-route-gemma-http-fixed-h4-1796242285/sgl_fa3:budget-dynamic.json` SHA-256
`9d38661476a34a51ca5f8a3cc53467266a8f871871b33d1da7acc68115b897c6`。

同卡同时启用两项后，各自报告启用 **610/610 波**。27 个异形波、同 epoch 后块暂停与
恢复、七个请求输出及逐请求预算轨迹摘要全部重现。两个版本的请求级 decoder 账单总和
均为 638 F／105,360 Q，物理为 610 波；两种层级的 F 分别计账。所有 request row 和 KV
槽均归还。
原始 `gemma-host-combined-http-h4-1796258563/sgl_fa3:budget-dynamic.json`，SHA-256
`78f1b109be0c8de2b8492d5f1c7766612292f0a802c794d1cf0bf348fcc9a4cc`。

### 两项开启后的冻结 90 题

H800-4 两次运行均用 SGLang 融合 experts、FA2 sliding、Triton full、原词表存储、
2,048 token 上限、六组各 15 题和最多 6 条活跃请求。模型、原题、种子和评分器摘要相同。
Q256 的两臂各用 16,384 KV 槽，其余档各用 32,768 槽，每档每臂均完成 90 条 EOS，
评分无超时，`/flush_cache` 均返回 200。

| 预算 | 正确数（全 90／原 30） | 宏 TPF | Token efficiency | 实际 decoder 波 | 六组服务墙钟 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | (81, 29) → (83, 28) | 4.790 → 4.805 | 15.13% → 15.42% | 1,679 → 1,431 | 399.34 → 251.33 s |
| 64 | (85, 28) → (85, 29) | 8.355 → 8.305 | 13.85% → 13.68% | 849 → 813 | 234.57 → 168.70 s |
| 128 | (82, 28) → (83, 29) | 12.993 → 12.938 | 11.61% → 11.50% | 539 → 593 | 189.63 → 161.17 s |
| 256 | (84, 30) → (84, 30) | 24.140 → 24.112 | 9.05% → 9.05% | 316 → 313 | 151.43 → 135.72 s |
| 512 | (84, 29) → (84, 29) | 25.390 → 25.378 | 5.11% → 5.10% | 264 → 265 | 191.69 → 137.93 s |

宏 TPF 按逐请求 `N / (decoder_F + encoder_F)` 取平均，token efficiency 为
`sum(N) / sum(decoder_Q)`。五档候选在全部 3,415 个 decoder 波命中两项。按预算升序，
完整输出 ID 一致为 40 / 33 / 48 / 86 / 80 题，改对／改错为 3/1、1/1、3/2、0/0、1/1。
输出发生变化的请求中，同批请求 ID、实际 Q 或可见 K 的序列也发生变化。
该记录无法判定最先发生变化的环节。五档服务墙钟分别缩短 37.06%、28.08%、15.01%、
10.37%、28.04%，计入 HTTP 排队和实际生成波数变化。
每档每臂一条墙钟记录。Q512 候选接在 Q128 之后运行，服务进程已预热，原路径为独立启动。
固定形状的独立 [完整前向 A/B](decoder-grid.md#两项优化组合的完整前向) 给出同状态、同工作量计时。
两项由显式开关启用。此处覆盖 FA2 sliding 的五档冻结输入。
[配对汇总及原始回执摘要](gemma-host-fixed90.json)。

### Full 单次发射的五档冻结验证

H800-4，沿用上表的直接 Triton 对照、相同的冻结 90 题、原 30 子集、种子、cap、评分器
和各档 KV 容量。两臂均为 FA2 sliding、融合 MoE、原词表及两项主机优化，只切换 full
路由。每个档位完整生成及评分 90 条。Q128/Q512 均按同一顺序共用一个服务进程。

| 预算 | 正确数（全 90／原 30） | 宏 TPF | Token efficiency | 实际 decoder 波 | 六组服务墙钟 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 32 | (83, 28) → (85, 29) | 4.805 → 4.801 | 15.42% → 15.32% | 1,431 → 1,777 | 251.33 → 254.63 s |
| 64 | (85, 29) → (86, 30) | 8.305 → 8.333 | 13.68% → 13.76% | 813 → 840 | 168.70 → 178.79 s |
| 128 | (83, 29) → (80, 27) | 12.938 → 12.926 | 11.50% → 11.39% | 593 → 686 | 161.17 → 147.19 s |
| 256 | (84, 30) → (83, 29) | 24.112 → 24.116 | 9.05% → 9.17% | 313 → 296 | 135.72 → 137.27 s |
| 512 | (84, 29) → (84, 29) | 25.378 → 25.431 | 5.10% → 5.11% | 265 → 267 | 137.93 → 162.38 s |

Q32 候选有一条达到原 2,048 token 上限。其他请求均到 EOS，评分无超时。预算升序的
完整输出 ID 一致数为 36、18、35、77、78，改对／改错数为 2/0、3/2、4/7、0/1、1/1。
实际组批也发生变化，因此质量表记录同输入的服务回归结果。完整一致的对照见
[七请求物理波计时](attention-path.md#可逐波对齐的七请求服务计时)。Q128、Q256 的正确数下降，
及服务时延的波动支持保留直接 Triton 为默认。

首次采集 `gemma-compact-fixed90-h4-1796262648/q32` 在首组后退出。冻结采集器当时硬编码了
直接 full 路由，实际运行的单次发射触发了校验失败。修复后以显式配置核对物理路由，
重新运行并保存全部回执与摘要。[完整五档的配对汇总](gemma-triton-q-tiles-fixed90.json)。

## 复现

对同一 SGLang pin `5c8bd8b51b53b9b39eb1edec582ee43b21002106` 应用 `0001` 到 `0004`，
使用已注册的 Gemma checkpoint 和 Transformers 5.12.0。每次只通过项目的交接脚本使用
指定卡。下例以已设置 `MIXEDQ_PY`、`RESULT_DIR`、`GPU`、`CHECKPOINT`、`SGLANG_CHECKOUT`
和运行依赖为前提。

可选的 [SGLang 融合 MoE](gemma-moe.md#真实-http-动态组批) 使用附加补丁 0005 和
`BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh`。每个 decoder 波记录专家路径与调用数，
该路由已通过动态组批有效性检查，冻结质量回归另验。

```bash
BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh \
BDLM_MIXEDQ_GEMMA_REUSE_CANONICAL=1 \
BDLM_MIXEDQ_GEMMA_SHARE_ENCODER_REQUIREMENTS=1 \
SCHEDULER_FAMILY=gemma MIXEDQ_ENTRY=tools.mixedq_scheduler_smoke BACKEND_TIMEOUT=380 \
  bash tools/mixedq_h800_screen.sh flashinfer_fa2
```

换成 `sgl_fa3` 只改变 sliding 层，full 保持 Triton。固定 90 题回归另设置
`WORKLOAD_FIXED90=1`、`WORKLOAD_ACTIVE=6`、`WORKLOAD_KV_SLOTS=16384` 和
`WORKLOAD_CORPUS`。`GEMMA_FIXED_TIERS` 可用空格分隔指定要在本卡运行的固定档位。
保留原种子和 2,048 token 上限，生成后用冻结评分器分析逐题差异。
[HTTP 冻结 90 题与进程内对照](precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。

突发回放另设置 `WORKLOAD_PROFILE=burst`、`WORKLOAD_ACTIVE=6`、`WORKLOAD_KV_SLOTS=8192`、
`WORKLOAD_CORPUS` 和 `WORKLOAD_EXTENSION`，并留出冷启动与完整回放的超时。排队验证用
`SCHEDULER_QUEUE_CHECK=1`。原始 HTTP 元数据和物理波明细仍保留在 n164。

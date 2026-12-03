# 两个模型的 MoE 路径与完整前向时延

Gemma 的原路径在每个 decoder 层按请求和 canvas 分别调用 Transformers experts。
这会让一次已打包的 attention forward 仍触发多次专家计算。对照使用三个实现。

| 实现 | 物理专家调用 |
| --- | --- |
| Transformers 分 canvas | 每层每组一次 |
| Transformers 整批 | 每层一次 |
| SGLang fused experts | 每层一次，由原生融合路径完成专家重排、两次 GEMM、激活和加权归并 |

SGLang 路径复用原有 BF16 experts 权重和 Gemma router 给出的 top-8 ID 与权重。
局部补丁为 pinned SGLang 融合路径接入已有的 CUDA tanh GELU 算子，符合 checkpoint
的 `gelu_pytorch_tanh`。服务可通过 `BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh` 显式选择，
每个 decode 波记录实际 expert backend 和调用数。旧分组路径仍为默认。
H800 的当前运行日志确认 Gemma 走融合 experts 的通用 tile 配置。锁定的 SGLang
配置目录没有 `E=128,N=704` 的专用表，因此目前的吞吐证据对应这条原生通用路径。

## 同形状完整前向

每张卡 14 个配对形状，源于已封存的短且不等长的实际 HTTP 几何。每个方案两轮预热、
五轮随机交错计时，三臂使用相同输入、槽地址和 KV 快照。实算总 Q 从 123 到 3,114，
组可见 full K 从 117 到 963，含合法双块。两张卡各自做三臂配对，不能据此比较 FA2 和 FA3
跨卡的细微差距。

| Sliding 路由（full 固定 Triton） | 完整 forward P50 加速，融合相对分组 / 整批 HF | 回放墙钟 P50 加速，融合相对分组 / 整批 HF | 融合改变 top-1 |
| --- | ---: | ---: | ---: |
| FA2，H800-0 | 1.51× / 1.09× | 1.42× / 1.07× | 1,657 / 20,590（8.05%） |
| FA3，H800-4 | 1.51× / 1.09× | 1.43× / 1.07× | 1,596 / 20,590（7.75%） |

加速按每个同形状 P50 的比值取中位。在 H800-0、六请求、Q1,504 上，
完整 CUDA forward 是 **279.40 → 186.63 → 168.30 ms**，回放墙钟是
**318.81 → 225.59 → 207.35 ms**。30 层的专家调用从 240 次降到 30 次。
收益主要来自合并专家调用，融合在此基础上再加速。两张卡的 12 请求、
Q2,282 和 Q2,547 形状均出现融合回退，关闭了在所有负载下统一提速的结论。

整批 Transformers 相对分组路径，在每张卡的 20,590 个合成回放行上 top-1 都一致。
融合路径有上表的差异。这项比较属于固定状态的 logits 检查。正式模型质量按冻结题面
和 Transformers 原生推理评分。融合路径已通过 [HTTP 完整前向重拟合](total-q-cost.md#gemma-改用-sglang-融合-moe-后的重新拟合)。

另取 H800-4 上三个形状（实际 Q512、1,433、2,521），分别把第 0、15、29 层截取的
真实隐状态、router ID 和权重原样重放给融合 experts。九次单层对照的每行相对 L2
误差 P95 为 **0.414%–0.428%**，同输入完整前向的最终词表 logits 则为
**31.5%–47.9%**。两种 Transformers 路径在该诊断中的完整 logits 逐位一致。
融合一层的小误差在完整模型中明显放大。该实验没有逐层重放两臂各自的 router 轨迹，
因此不能量化哪一个层或哪一步精度舍入贡献最大。
Q1,433 的配对中，融合 CUDA forward 三次为 486.50、466.44、175.74 ms，
分组为 279.64、279.47、279.12 ms，观察到融合尾延迟有波动。
原始文件 `expert-error-h4/gemma.jsonl` SHA-256
`bd473fc8e1dee2d8f76fa16fb9faf4ba04436ed5c6240713a517da042a7faf66`。

逐形状的完整 forward、回放墙钟、logits 误差及原始文件 SHA-256 见
[84 行明细](gemma-moe-load.csv)。每形状的五次计时 P95 采用最近秩，因此等于该组最大值。
原始记录在 n164 的 `mixedq-srt-1201/moe-qualification-1203-v1/h{0,4}/gemma.jsonl`。

## 真实 HTTP 动态组批

原生 HTTP 路径带融合 experts 在两张卡各通过 7 请求的动态预算验收。
开块、同一后块跨档暂停和恢复、逐轮 Q/预算对账及 `/flush_cache` 均通过。
每个 decoder 波都记录了 30 个 SGLang fused-experts 调用，两个运行最后均归还
4 个 request row 和 4,096 个 KV 槽。

| Sliding 路由 | 物理波 / 混合预算波 | 换档请求 decoder F / Q | 相同输出 ID，对历史同卡分组路径 |
| --- | ---: | ---: | ---: |
| FA2，H800-0 | 491 / 36 | 54 / 25,568 | 1/7 |
| FA3，H800-4 | 610 / 27 | 48 / 23,008 | 2/7 |

历史对照使用相同登记输入和预算向量，实际合批和推理状态会随路径改变。
两张卡均有请求从 EOS 结束变为到长度上限，开通功能和冻结质量回归应分别判断。

按后端建表改动后，在同一 H800-4 用 FA3 sliding / Triton full 及融合 experts
重跑这 7 个动态请求。新旧启用融合 experts 的 HTTP 回执有相同的 610 个 decoder 波、
27 个混合波、7 个输出 ID 哈希和逐请求 F/Q。610 波均执行 30 次
`sglang_fused_tanh`，最后回收全部 4 个 request row 和 4,096 个 KV 槽。
这是同配置功能回归。本轮未设计请求墙钟 A/B。
原始 `index-route-gemma-http-fixed-h4-1796242285/sgl_fa3:budget-dynamic.json` SHA-256
`9d38661476a34a51ca5f8a3cc53467266a8f871871b33d1da7acc68115b897c6`。

- H800-0，`http-pinned-h0/flashinfer_fa2:budget-dynamic.json` SHA-256
  `86b625e7081d39c0ef600a055690c1da02a89a0d6c4d6e457962be049ce18d65`。
- H800-4，`http-pinned-h4/sgl_fa3:budget-dynamic.json` SHA-256
  `de514645941883f74c9663cb11a9af8d167b0f161287a48f648e76976696c2c0`。

最初两次部署分别因隔离目录缺 benchmark 清单及旧校验器未登记 0005 在服务启动前失败。
失败回执留在同一 n164 目录下的 `http-h{0,4}` 与 `http-fixed-layout-h{0,4}`。

## 固定 Q256 的同卡冻结 90 题

两臂都在 H800-4 使用 FA2 sliding / Triton full，沿用原题、种子、评分器、2,048 token cap，
每组 15 个请求、最多 6 个活跃。两臂均有 90 条正常 EOS，评分无超时，缓存回收通过。

| 路径 | 正确 / 原 30 | 宏 TPF | Token efficiency | 请求 decoder F / Q | 物理 decoder 波 | 六组墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformers 分 canvas | 85/90 · 29/30 | 23.197 | 8.55% | 1,425 / 364,800 | 358 | 170.96 s |
| SGLang 整批融合 | 84/90 · 30/30 | 24.140 | 9.05% | 1,334 / 341,504 | 316 | 151.43 s |
| 历史 Transformers 原生 Q256 | 85/90 · 28/30 | 25.510 | 9.31% | — | — | — |

融合臂共 1 题改对、2 题改错，完整输出 ID 有 12/90 相同。两臂生成期 encoder
均执行 79 次、20,224 Q。六组墙钟减少 11.4%，其中包含实际 decoder 波数变化、HTTP
排队和服务开销。后续五档冻结评分在本页下方。服务当前默认使用分 canvas 路径。
历史原生分数的单独来源见 [五档质量回归](precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。

原始目录 `q256-hf_grouped-h4` 和 `q256-sglang_fused_tanh-h4` 各有独立的冻结评分。
评分文件 SHA-256 分别为
`7b3d2cbfd3893aaf527b542af7b7e9e66564120ae01ab6e24d0bad6a995fe81a` 与
`77523b5359b4c2036716729a51bfc295f44a77af7d0c0e314603802c4f791666`。

## 复现

在锁定 SGLang checkout 上用 `BDLM_MIXEDQ_GEMMA_EXPERTS=sglang_fused_tanh`
运行 [prepare-upstream.sh](../../integrations/sglang/prepare-upstream.sh)，使其应用
补丁 0005。设置 `DECODER_COMPARE_GEMMA_MOE=1`、已验收的
`DECODER_PROFILE_TRACE`、`DECODER_BATCH_SIZES` 后，用
`MIXEDQ_ENTRY=tools.mixedq_decoder_grid` 调用占卡守护器的 `gemma` 项。
使用 `DECODER_GEMMA_MOE_LAYER_CHECK=1` 可增加三层同输入的专家误差检查，该检查在计时结束后执行。
静态的同形状注意力配对可同时指定 `DECODER_MATCH_AT` 与
`DECODER_GEMMA_EXPERTS=sglang_fused_tanh`。两臂都跑完整模型、都使用 SGLang 的融合
experts，full 层固定使用 SGLang Triton，仅交换 25 个 sliding 层的 FA2/FA3。

## LLaDA 2.1-mini 的原生融合路径

LLaDA 已经在 pinned SGLang 中使用 `FusedMoE`。在 H800-4 用 FA2 回放四组实际 HTTP
几何，再各做一次带 CUDA Event 的完整 forward。对 19 个稀疏 MoE block 的整段计时求和，
包括 router、共享专家、融合路由专家和 block 内等待。各行的占比用同一次带计时前向计算。

| 请求数 | 实际总 Q | 普通完整前向中位 ms | 带计时完整前向 ms | 稀疏 MoE block 合计 ms | 时间占比 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 64 | 12.97 | 13.47 | 10.64 | 79.0% |
| 4 | 116 | 13.11 | 13.61 | 10.94 | 80.4% |
| 16 | 375 | 19.76 | 19.87 | 16.24 | 81.7% |
| 64 | 1,297 | 30.22 | 30.22 | 23.28 | 77.0% |

这四个形状里，稀疏 MoE block 占完整前向的大部分。H800-PCIe 上未匹配
`E=256,N=512` 的该版本 tuning 配置，日志显示使用默认配置。需要单独配对验证
tuning 的可获收益，本表没有 GPU 硬件计数或内核逐项耗时。
原始日志 `moe-qualification-1203-v1/llada-moe-h4/llada21.jsonl` SHA-256
`5fc19022c28b06ff940c6758df00d6e9734fbead44d24282785c1c08011a61df`。
使用 `DECODER_PROFILE_LLADA_MOE=1`、LLaDA 已封存的短 KV trace 与
`MIXEDQ_ENTRY=tools.mixedq_decoder_grid` 的 `llada21` 守护器项可复现。

### 在 H800 上验证原生 MoE 配置候选

固定两臂用 FA2、同一权重、同一短且不等长的 resident KV 和同一批 Q。旧臂用
SGLang 在 H800-PCIe 上的通用配置，试验臂仅换为 SGLang 随库提供的同 `E=256,N=512`
的 H20 配置表，按实际总 Q 用原有的最近锚点规则。专家分派和融合 GEMM 仍运行
在同一个 SGLang `FusedMoE` 中。每形状三次预热、12 对随机交错计时，共两组抽样。

| 请求数 | 实算总 Q 范围 | 完整 CUDA forward P50，通用 / 候选（ms） | 配对中位时延变化 |
| ---: | ---: | ---: | ---: |
| 1 | 16 | 14.92–14.95 / 15.00–15.04 | +0.6%–+0.7% |
| 4 | 92–116 | 13.23–13.34 / 13.31–13.46 | +0.5%–+1.0% |
| 16 | 392–400 | 19.85–19.93 / 17.56–17.60 | −11.7%–−11.6% |
| 64 | 1,308–1,392 | 30.55–31.29 / 25.18–25.81 | −17.6%–−17.5% |
| 128 | 2,615–2,933 | 43.47–46.87 / 36.37–39.52 | −16.4%–−15.7% |
| 384 | 8,086–8,963 | 102.29–111.61 / 88.69–96.66 | −13.4%–−13.2% |

12 个形状的完整词表 logits 最大绝对差均为 0。16–384 请求的回放墙钟中位减少
约 5.6%–10.0%。在 Q1,392，19 个稀疏 MoE block 的单次 Event 区间之和由
23.84 降到 18.34 ms。相同 GPU 和请求形状的测量表明通用配置留有速度空间。
这些结果是单次前向回放，H20 表没有启用到默认服务，保留实际 HTTP 请求级复查。

原始 `llada-moe-native-tiles-h4-1796234844/llada21.jsonl` SHA-256
`2e655dd20abd4c48058e5f278ca52079cb7aae4a86efee0db3900f82b8fc6d74`。
上游表 `E=256,N=512,device_name=NVIDIA_H20.json` 的 SHA-256 为
`6d27be294c22553df233d8d0b979439b17bf2947edec5527e7339bcbc6e94a47`。
将该路径通过 `DECODER_LLADA_MOE_CONFIG` 传给已封存短 KV trace 的回放入口即可复现。

### LLaDA 的 60 请求 HTTP 复查

在 H800-4 依次重启两次服务。两臂使用相同的登记题目、五档预算向量、突发到达顺序、
16 个并发槽和 FA2，以及已验收的每波单计划路径。候选表由 `SGLANG_MOE_CONFIG_DIR`
加载，运行日志确认原生 MoE 使用该表。服务启动到健康检查排除在计时外，请求从新服务
第一次运行这个 workload 时开始计时。两臂均通过 HTTP 对账、请求和 KV 池回收、缓存清理。

| 路径 | 60 请求合计墙钟 | 每请求延迟 P50/P95 | 每波 CUDA forward P50/P95 | decoder 波 / 实算总 Q | EOS / 长度截断 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SGLang 通用配置 | 21.59 s | 7.24 / 18.44 s | 22.56 / 35.34 ms | 385 / 52,176 | 56 / 4 |
| 原生 experts + H20 配置表 | 26.54 s | 9.91 / 22.59 s | 20.26 / 35.77 ms | 376 / 52,736 | 55 / 5 |

候选使这一次整批墙钟增加 22.9%。预热八个 decoder 波后，去掉带准入的波，
两路迭代墙钟中位为 38.52 / 38.75 ms，P95 为 58.14 / 60.85 ms。实算 Q 大于 256
的剩余波，完整 CUDA forward 中位为 31.59 / 20.79 ms。两个服务自然形成不同组批，
这组分桶只能说明观察到的时延变化。37/60 请求的输出 ID 逐位一致，59/60 的结束
状态及对应元数据一致。当前保留 SGLang 原生默认配置。下一轮的服务速度评估需要
同时控制预热和到达，固定形状的优势继续保留为独立证据。

原始目录 `llada-moe-http-h4-1796235548/{default,h20}` 内的 `flashinfer_fa2:single.jsonl`
SHA-256 分别为 `7771cfa0cbda62f7d4a01f61ca008a7aefd12822f2809077fb7adc2f0f988d43` 与
`a6aaf05fb732f2712a6c256c4b0c0114e7216f073088a15acc3f5ca3c9378ad6`。

## Gemma 融合 experts 的其余固定档位

H800-4，FA2 sliding / Triton full，冻结 90 题、相同种子和 2,048 cap，六组各 15 题、
最多六请求活跃。该轮分配 32,768 个 KV 槽。Q32 的 1,679 波、Q64 的 849 波、Q128 的
539 波和 Q512 的 264 波均记录 `sglang_fused_tanh` 与 30 次 experts 调用。各档 90 条
均到 EOS，评分无超时，清理通过。加上前述 Q256，融合路径的五档冻结题均已评分。

| 固定 Q | 路径 | 正确 / 原 30 | 宏 TPF | Token efficiency | 请求 decoder F / Q | 六组墙钟 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32 | SGLang 融合 experts，H800-4 | 81/90 · 29/30 | 4.790 | 15.13% | 6,976 / 218,503 | 399.34 s |
| 32 | 历史分 canvas，H800-4 | 84/90 · 29/30 | 4.808 | 15.36% | 6,592 / 205,900 | 366.46 s |
| 64 | SGLang 融合 experts，H800-4 | 85/90 · 28/30 | 8.355 | 13.85% | 3,826 / 231,240 | 234.57 s |
| 64 | 历史分 canvas，H800-0 | 87/90 · 29/30 | 8.260 | 13.54% | 4,122 / 248,425 | 326.18 s |
| 128 | SGLang 融合 experts，H800-4 | 82/90 · 28/30 | 12.993 | 11.61% | 2,428 / 267,751 | 189.63 s |
| 128 | 历史分 canvas，H800-4 | 82/90 · 26/30 | 13.145 | 11.93% | 2,349 / 258,766 | 220.72 s |
| 512 | SGLang 融合 experts，H800-4 | 84/90 · 29/30 | 25.390 | 5.11% | 1,212 / 620,544 | 191.69 s |
| 512 | 历史分 canvas，H800-0 | 83/90 · 28/30 | 24.682 | 4.80% | 1,283 / 656,896 | 219.73 s |

历史分 canvas 使用 16,384 个 KV 槽。墙钟是各次独立运行的描述性数据，Q64、Q512 两臂还使用
不同的物理卡。[历史五档 HTTP 结果](precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。

Q32 在相同 H800-4 上观察到正确数少 3 题，物理波数从 1,432 增至 1,679，整批墙钟
从 366.46 增至 399.34 秒。当前保留原 experts 默认，融合路径可显式选择。

原始目录 `gemma-fused-fixed90-h4-1796237122/q{32,64,128,512}`。

| Q | `frozen-scores-pinned.jsonl` SHA-256 | `flashinfer_fa2.jsonl` SHA-256 |
| ---: | --- | --- |
| 32 | `731effcff7d95d5dd185f7f874ce345e72060202e8e36e0a26efa78bc5066784` | `ce8b72fc22657dc5085610686d32b06c47f0f31a6ff27a5986deb27ff94e1600` |
| 64 | `5ba085985f3092e307b68b8fac472010a38184dca6422d75f09296106e1ca731` | `e76e81357eecc7bdcdedaa23331effa5349e997f4b9d518d3223bcd40ba42a77` |
| 128 | `94a01e01611b4116cbaa6ae4e1837255bbc17e5347b475c574539191daf5f407` | `f474b8ffed158c3092e0e70347054b417c8c92e36f18b45e4918e8de72b16b91` |
| 512 | `3fcc717bdb51a274dd6c1edb394ba8e81d4638fbc52732923744efa038e4bd58` | `c154c6ed7fdcfce825bf9b874e98014d7e572690ee54216806c12e19e045736c` |

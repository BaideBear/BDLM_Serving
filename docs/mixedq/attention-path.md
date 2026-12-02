# 异形组批的 attention、写回与建表成本

在 H800-4 上固定 Q 行、读写槽、BF16 输入和可见区，交错测量三个计时范围。
模型权重和完整 forward 的结果另见[整模型配对](decoder-grid.md)。

| 计时范围 | 开始到结束 |
| --- | --- |
| 算子 `attn` | 已建好索引及后端 plan，Q、K、V 已就绪，执行 attention 到输出完成 |
| 复用索引 `reuse` | 索引和 plan 已就绪，写入本层 K/V，必要时排列 Q 并回排 attention 输出 |
| 每波建表 `rebuild` | 从已知 CPU 读写槽和排列开始，下发索引并建 plan，执行上述写回与 attention |

两种路径值都是同步墙钟。算子列用 CUDA Event。墙钟和 CUDA Event 包络均有 P50/P95。
每个形状预热 6 次，30 次正式计时，各后端与计时范围随机交错。张量初始化与数值验证
排除在计时外。这里使用投影后的合成张量和私有驻留 slab。LLaDA 多请求样本以倒序输入
覆盖重排和回排，Gemma 从已按组准备的 Q 出发。未计入模型投影、Gemma Q 的
transpose/contiguous、服务准入、CPU 逻辑计划与所有权校验。LLaDA 与 Gemma 的正式
运行时都会在同一波内复用可共享的索引，不能把建表时延乘以层数。

| 层 / 后端 | 请求数 | 实算总 Q | 算子 CUDA P50 µs | 复用索引墙钟 P50 µs | 每波建表墙钟 P50 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| LLaDA FA2 | 1 | 4 | 44.2 | 67.8 | 452.0 |
| LLaDA FA3 | 1 | 4 | 52.8 | 81.7 | 274.5 |
| LLaDA FA2 | 448 | 9,828 | 320.8 | 416.1 | 17,127.2 |
| LLaDA FA3 | 448 | 9,828 | 320.8 | 433.4 | 30,178.1 |
| LLaDA Optimus | 448 | 9,828 | 1,627.1 | 1,707.7 | 99,718.9 |
| Gemma sliding FA2 | 6 | 1,056 | 120.9 | 148.1 | 786.9 |
| Gemma sliding FA3 | 6 | 1,056 | 100.8 | 127.7 | 934.9 |
| Gemma sliding FA2 | 42 | 7,392 | 450.7 | 564.6 | 3,679.4 |
| Gemma sliding FA3 | 42 | 7,392 | 388.4 | 505.6 | 5,493.8 |
| Gemma full SGLang Triton | 42 | 7,392 | 5,303.2 | 5,349.8 | 8,356.7 |
| Gemma full Optimus | 42 | 7,392 | 2,565.5 | 2,615.2 | 27,688.8 |

两个高混合样本的每请求前缀长为 86–513，含构造的开放后块；头块看不到尾块，
尾块可读两块。可见区在每个请求各自对齐的连续 slab 中，可直接表达为 Optimus 页。
真实请求的非页对齐后缀和页内断点仍需独立对照。Gemma full 的 Optimus 在已建表下
快约 2.1×。每次重建会经过 `native_arm` 的源码审核、页校验和后端准备，这些步骤没有
分别计时。表中重建值是当前适配路径的代价，部署比较还需要验证审核移到启动后能省多少。

35 个后端形状都通过检查。每次先清空待写槽，再执行正常写回和 attention，核对写后 KV
逐位一致，并与按组独立的 FP32 算子参考对照，最大逐行相对 L2 为 **0.285%**。
这给出写回与合成注意力的证据。模型质量继续用原生 Transformers 的正常推理结果。

## 按后端构建索引

原适配在选择后端之前先构建通用 CSR（行指针和展开后的槽索引），FA3 随后还会构建自己
的填充页表。现在由后端只构建其实际使用的张量。FA3 直接用页表、每组 KV 长度和 Q 行指针，
FA2 保留 CSR、Q 行指针和 last-page lengths。Triton 和 Optimus 也只创建各自所需的输入。
槽位顺序、KV 写入、注意力掩码及 SGLang/FlashInfer kernel 均沿用原执行路径。

在 H800-4 的同一进程复用上述 15 个固定形状，每个后端新旧实现随机交错。下表为每波建表
路径的同步墙钟 P50，单位为毫秒。整体比值先为每个形状算新旧 P50 比，再对五个形状取中位。

| 层 / 后端 | 高混合的实际总 Q | 原 / 新墙钟 P50 | 五形状新 / 原中位 |
| --- | ---: | ---: | ---: |
| LLaDA FA2 | 9,828 | 17.28 / 17.19 | 0.956× |
| LLaDA FA3 | 9,828 | 30.15 / 19.92 | 0.661× |
| Gemma sliding FA2 | 7,392 | 3.72 / 3.68 | 0.976× |
| Gemma sliding FA3 | 7,392 | 5.49 / 3.88 | 0.710× |

35 个后端形状全部通过同后端新旧输出逐位一致、写回一致和 FP32 单算子检查。
FA3 的高负载路径削减了大部分与 FA2 的建表差距。这个 A/B 的同步计时停在单层
attention，整模型和服务仍需专门计时才能量化同一改动的加速。

带优化后的实际 SGLang HTTP 回归，两模型均选 FA3。LLaDA 的外部预算检查完成两个请求、
26 个物理波，其中 3 个混合波；逐请求输出 ID 哈希、F/Q、预算轨迹和 EOS 与 H800-4
的先前回执一致。请求池 4 行及 2,048 个 KV 槽全部回收。原始
`index-route-llada-http-h4-1796242593/sgl_fa3:budget-external.json` SHA-256
`5ac35026b83598af68e55680b0b5fbb57894abea449eb95e0a9d010e3a45e489`。
Gemma 的 7 个请求在 FA3 sliding / Triton full / SGLang 融合专家路径上通过同项回归。
[Gemma HTTP 与专家调用明细](gemma-moe.md#真实-http-动态组批)。

[245 条聚合 CSV](attention-path.csv)含 P50/P95、验证结果及原始文件 SHA-256。
原始回执保存在 n164 的 `attention-path-h4-1796241209/{llada21,sliding,full}.jsonl`。
新旧 A/B 回执在 `attention-path-lazy-ab-h4-1796241806/{llada21,sliding,full}.jsonl`。
复现用 `MIXEDQ_ENTRY=tools.mixedq_attention_path`、`GRID_PREFIX=512` 调用占卡守护器，
参数为 `llada21 sliding full`。A/B 复现将 `69c3050:bdlm_serving/runtime/mixedq_backends.py`
导出为同包下的旧模块，再将模块名传给 `ATTENTION_PATH_BASELINE`。汇总用
`python -m tools.mixedq_archive_capacity --attention-path RUN/{llada21,sliding,full}.jsonl`。

# 哪个现成的 attention 后端能支撑 SGLang 混合 Q 推理？

本目录测量给定真实 Q 行和合法 KV 后的执行成本。单层延迟以微秒记录，完整前向和服务墙钟按各表标注毫秒或秒。逐请求预算由外部输入。

[P0–P5 验收与证据索引](validation-status.md)。

[Mixed-Q 整轮时延数据库](timedb.md)记录固定输入和长度的整模型 profiling、二维查询和受控留出。

[连续组批 32 轮调度实验](scheduler-32round.md) · [任务书原文](scheduler-32round-plan-v2-2026-12-03.md)。

**动态 batch workload。** 已从两模型各 180 题的封存轨迹构建低压、持续、突发三类准入回放。
输入、预算、实际 F/Q 和终止都源自逐请求记录，到达时钟为显式假设。
LLaDA 在 pinned SGLang 的真实等待队列上通过 FA2/FA3 混批、活跃取消与槽位回收验收。
冻结题面另支持开放式到达回放，量化真实运行时的活跃形状和墙钟。
LLaDA 两后端与 Gemma FA2 sliding / Triton full 均完成 180 题突发回放。
[负载统计、回放格式和后端测试口径](workload/README.md)。

**Gemma 的真实 HTTP 服务。** 两个 sliding 路由均通过 pinned SGLang 的 tokenizer、等待
队列、实际 KV 槽租约、异形组批、活跃取消和回收试验，full 层保持 Triton。
启用仅保留 SGLang 槽位元数据的配置后，最多 24 活跃请求的压力回放两路各完成 90 请求。
[实现与 H800 回执](gemma-service.md)。

**完整 decoder 配对。** LLaDA 在 H800-4 用修正的同初态 KV 夹具重测 11 个高负载锚点。
严格块内混合对各自均匀的 P95 倍数为 FA2 1.014、FA3 1.025、Optimus 1.012。
大批对单请求的首个数值差异定位在第 0 层 attention 输出。
[完整 decoder 配对与有用吞吐图](decoder-grid.md) · [独立逐层复算](h800-capacity.md#llada-的逐层定位)。
Gemma 整页驻留的原版 Optimus full 路由进入真实 decoder，对照覆盖 4–44 个请求。
两模型在 SGLang HTTP 上五档各完成 90 题，正式 cap 2,048。Gemma 另有同题 ModelRunner 对照。
[LLaDA 质量回归](precision-baseline.md#llada-sglang-五档冻结-90-题回归) ·
[Gemma HTTP 质量回归](precision-baseline.md#diffusiongemma-sglang-http-五档冻结-90-题回归)。
[总 Q 曲线留出验证](total-q-cost.md)分别检验受控 forward 和实际服务迭代；LLaDA 仅用总 Q
时的持出中位误差在受控 forward 约 2%–3%，跨到达模式的迭代中为 42.09%。

**Gemma 同状态完整前向。** 固定 SGLang fused MoE 和 Triton full，FA2/FA3 sliding 使用同一组真实
请求、同一 KV 槽位。56 个波的完整前向耗时比中位接近 1；在 14 个状态上交换两种顺序后仍接近 1。
[时延、对照范围和逐次长尾](total-q-cost.md#gemma-同状态同地址的执行顺序复查) ·
[相同短前缀下的并发边界](h800-capacity.md#短前缀独立进程的边界复查)。

**短不等长 KV 高负载。** 严格同工作量的完整前向配对已扩到 LLaDA 总 Q18,432、
Gemma 总 Q6,144。各路由的绝对计时、P95 和打开后块后增加的可见工作量见
[高负载图和明细](decoder-grid.md#短而不等长-kv-的高负载配对)。
两模型在各自单独锚点还完成了 48 个保持物理可见工作量不变的不同预算直方图。
[密集形状扫描](decoder-grid.md#固定总-q-的密集直方图测试)。

**真实高并发回放。** LLaDA 实际活跃上限 64，Gemma 实际活跃上限 16。两模型按完整上下文和
执行阶段去重已分别收集 816、326 个真实形状。完整计时、2B offer 对实际双块及各并发分层见
[真实 HTTP 见证](workload/README.md#高并发-http-的实际形状覆盖)。

**真实短 KV 下的同形状 FA2/FA3 压力测试。** LLaDA 54 点，实际总 Q8–14,554；Gemma
45 点，实际总 Q128–7,200。LLaDA 高端的完整回放墙钟偏向 FA2，完整 CUDA forward 基本
持平。Gemma 目前各负载段的配对中位数接近 1，同形状重复仍有明显波动。直接测得的
LLaDA HTTP 迭代在独立 60 请求上，总 Q 模型的中位误差为 32.15% / 38.18%。
[同形状对照、拟合曲线与数据](total-q-cost.md#混合预算的分段-profiling)。

**驻留容量。** LLaDA 的 8,192-token 压力测试在 H800-4 精确到 103 请求的装载边界，
含 Q64 后块；Gemma 的 P512/Q512 压力测试使用 SGLang 融合 experts 和共享词表存储，
同时保留两路成功时间、OOM 和必要驻留字节数。[完整前向与容量证据](h800-capacity.md#sglang-长前缀驻留边界)。

**轻载到高负载的实际曲线。** [FA2/FA3 逐次时延和 Q 行吞吐](fa2-fa3-saturation.md)
包含两个模型的低 Q 放大、候选转折区间及补采。LLaDA 在 Q6,000–8,000 左右开始
增幅放缓。Gemma 在 Q500–4,700 附近有吞吐平台，之后中位吞吐下降。
硬件计数受限，compute-bound 仍待确认。

**完整前向与 MoE。** [运行时模型](total-q-cost.md) 的主标签是完整 `ModelRunner.forward`，
包含 attention、KV 写回、MLP/MoE 和 LM head。Gemma 可在 HTTP 启用 SGLang 融合专家，
真实几何回放的完整前向加速中位约 1.51×，也有高负载回退和 logits 差异。
LLaDA 已用原生 SGLang `FusedMoE`，四个实形状中的稀疏 MoE block 占完整前向
77.0%–81.7%。[两模型的实测](gemma-moe.md)。

**建表、KV 写回和 attention。** 按后端构建索引后，FA3 的单层建表路径在 LLaDA 和
Gemma sliding 上分别缩短约 34% 和 29%（跨五个形状中位）。完整模型回放中，LLaDA
高负载的绑定阶段降低约 6 ms，Gemma 未显示稳定的整模型时延收益。
[同形状单层、完整前向及整词表 logits A/B](attention-path.md)。

**后端选型汇报（12 月 2 日）。** HTML 可离线筛选逐形状记录，含 LLaDA 五后端对照、
真实 Q64 跨块排列、Gemma 三个 sliding 候选、full 层失败回执和五档均匀算子边界。
数据按实验分卷保存，回执行含 GPU、原始文件名及 SHA-256。运行
`python -m tools.mixedq_backend_report` 可重新生成报告。
[HTML](backend-load.html) · [初版 354 条](backend-load.csv) · [Gemma 候选 246 条](gemma-candidate-load.csv) ·
[Gemma 均匀算子 214 条](gemma-uniform-attention.csv) · [Gemma 配对算子 1,242 条](gemma-matched-attention.csv)。

**后端选型。** LLaDA 与 Gemma sliding 以 FA2/FA3 为主，按实际请求的短前缀与不等长
物理范围比较。Gemma 的 512 维 full 层沿用 SGLang Triton 作为对照路由。Optimus full
在合成对齐页上有可复用的速度收益。真实 SGLang 的 60 请求回放中，原版页表可直接表示的
decoder 波为 0/269。[完整路径与真实租约校验](attention-path.md#gemma-full-复用已审核-optimus-callable) ·
[完整 decoder 配对](decoder-grid.md) ·
[分层均匀扫描和严格配对](h800-capacity.md#gemma-五档均匀算子扫描)。

**Gemma full Q tile 分组。** 同地址的 72 个单层形状、修正快照的 11 个完整模型形状和
7 个真实 HTTP 换档请求均通过对应的字节或输出 ID 一致性核验。分组降低了部分高偏斜
单层时延，尚无稳定整模型速度证据。[分组结果与复现](attention-path.md#gemma-full-使用原版-triton-内核按-q-tile-分组)。

**当前选型以速度为先，模型精度以 Transformers 正常原生推理为对照。** [精度口径与两模型已有证据](precision-baseline.md)区分原生生成、同状态单步和 FP32 算子诊断；[H800 实测速度](h800-capacity.md)区分单层与完整 forward。以下历史门槛不作新口径的模型质量结论。

**冻结 Request 接入：** [Gemma 分预算的实际 forward、Q 与逐 token 对照](gemma-reference.md#冻结-request-的五档串行对照)。
短题五档均到 EOS 且输出相同；长题的小预算会出现明显轨迹分歧。另见
[LLaDA 含合法 Q64 后块时的 FA2 与 Optimus](shape-grid.md#five-tiers-including-an-open-successor)：同总 Q 不等于同工作量。
在[五个活跃 Gemma 请求共同生成](gemma-reference.md#五个活跃请求共同生成)中，
19 次打包 decoder 调用完成了五个请求；与同一后端逐请求运行时的最终 ID 全同，部分请求的轮数不同。
预热后混合两次墙钟为 5.85 / 9.57 秒，串行为 3.39 / 3.39 秒；这版尚无端到端速度优势。

**12 月 2 日更新：** [Gemma runner 与原生精度对照](gemma-reference.md)新增 SGLang
五档 992 Q 单 forward、双请求跨轮 KV 复用，以及同原生 Transformers 对拍的
Q256 生成（两条到 EOS，一条顺序换块到长度 512）。另有[两模型均匀总 Q 成本图](uniform-q-cost.png)
和 [LLaDA 2,048-token 前缀上的五组 FA2 / Optimus 对照](shape-grid.md#five-distributions-at-a-2048-token-prefix)。

**整请求已测到哪里：** LLaDA Q8/Q16 用真实 SGLang 批处理跑到 EOS，Triton 与 Unified 两题均与 Transformers 逐 token 相同；[两请求一起完成的实测时间](transport.md#does-a-faster-attention-backend-also-finish-these-requests-faster)为 166.78 / 163.89 ms。Gemma Q256 在 Transformers 内只替换 decoder attention：三臂两题最终 token 相同，但第一题原生 SDPA、Optimus、SGLang Triton 分别用了 2、6、2 次 decoder forward。[逐题对照与原始回执](precision-baseline.md)。这还不是完整的 Gemma SGLang 服务。

**先用 SGLang Triton 做对照，不宣布最终选型。** 新的[四后端完整 forward 测速](h800-capacity.md#相同总-q-的完整-forward)保留数值偏差，也报告真实可行后端的同工作量速度。历史严格模式下，四请求、总 Q64、每请求可见 32 个 KV，Triton 的均匀/异构结果为 **12.303 / 12.291 ms**；另外三个候选当时未计时。[历史结果与原门槛](model-smoke.md)。

- [原始计划](plan-2026-12-01.md)：原文件 SHA-256 为 `dc2cc0746106f6791ffa212ea9d4cfc142f4cd3437005e3f1762023043dbc6c7`。
- [SGLang 源码与补丁入口](source-map.md)；[原生 Optimus 接口及限制](optimus.md)。
- [Optimus 与四个后端：同输入单层、真实 LLaDA logits、MoE 路由和确定性对照](optimus-model-error.md)。新增输入后，Triton 也并非总能与默认全块输出相同。
- [DiffusionGemma 的选行、常驻 KV 和 encoder/decoder 接口](gemma-adapter.md)：主机端契约与 SGLang 阻塞项；真实 GPU 精度/计时见下一条参照。
- [DiffusionGemma B=256 首个实 GPU 参照](gemma-reference.md)：真实 frozen HF
  encoder+decoder、`CanvasProjector`/`WaveKV` 选行、精度/重复性与单请求
  decoder 计时；full 256 与 dense bitwise 相等，q<B 只过 top1/top5 精度门。
  [compact 数据](gemma-reference-2026-12-02.json) 与 [SGLang 单层 probe](gemma-sglang-probe-2026-12-02.json)。
- [去掉重复计时序列的逐项实测表](h800-screen.csv)。每条保留所属原始 JSON 的 SHA-256；原始逐次事件时间、失败日志和机器清单保留在集群，不上传权重或模型输出。

## 执行路径

1. worker 给出每个请求本轮**已选的真实位置**、绝对块界、分配到的 KV 地址和可读性。不替换冻结的 Request 选行策略；当前 receipt 是消费接口，不能作为该策略从请求到 EOS 已接通的证据。仅支持 LLaDA B32、急切执行、BF16、page size 1。
2. `build_plan` 验证预算、所有权和本轮写入，打包非空组。普通组只读合法前缀与当前块；已开启的 `2B` 分成前、后两组，前组看不到后块，后组能看到前块。不让未知开块状态自行获得 `2B`。跨块可见性由 KV 索引表达，生产路径不构造稠密掩码。
3. `bind` 在最终的 SGLang `ForwardBatch` 上核对本轮长度、绝对位置和写入地址，并与 `ReqToTokenPool` 的真实地址逐项匹配，构建页表并在本轮各层间复用。若原生追加式索引、预写 KV 或图重放会绕过该语义，带标识的 batch 不走那些路径；未标识的 batch 保持原样。当前绑定包含主机校验和设备同步，不能把开销视为零。
4. 每层 `RadixAttention` 先把本轮 K/V 按原请求顺序写进 SGLang `MHATokenToKVPool`，随后实际 kernel 只计算打包的 Q。仅在分组次序不等于输入次序时做行重排，输出恢复到原请求顺序。没有按预算拆开跑多次模型。

## 测了什么

**算子初筛**：在同一张 n164 H800 PCIe 上，模拟 LLaDA 2.1-mini 的 `16 Q heads / 4 KV heads / head_dim 128`。同 `n=4, S=64`，比较均匀 `[16,16,16,16]` 与异构 `[32,16,8,8]`；每组读 544 个 KV。另测含 `Q64` 的前后块。单个后端内穿插执行，50 次预热、每配置 200 次 CUDA Event 计时。此层不含 KV 写回与计划构建。

**SGLang attention 层**：在补丁后的真实 `ForwardBatch → RadixAttention → TritonAttnBackend.forward_extend → 候选算子` 上，再测 `n=4/16/32, S=64/256/512` × 前缀 `128/512/2048`。地址由 SRT allocator 发放后打散，包含本层 KV 写回、读取和输出；四个后端使用同一套输入生成和校验。每项预热 30 次、计时 100 次。矩阵中均匀和异构端点只改变 Q 的分布；两端不含尾块。单独的跨块正确性夹具包含 `Q4/16/64`、倒序输入行、缺失 KV、过期 KV、本轮覆盖与 FP32 参考，不混入严格配对时间。这里传入的是合成投影后的 Q/K/V，不含 QKV/O 投影、RoPE、MLP/MoE、取 logits 或请求调度。

`cold_bind_ms` 为单次主机建计划、创建 batch 和 kernel metadata 至 GPU 同步的墙钟耗时，可能包含首次初始化，不是稳定态每层成本。`p95_us` 是单个形状内的延迟尾部；方案 §7 用的是**跨形状的配对中位数比值**的 P95，两者不能互换。

## H800 首轮结果（2026-12-01）

以下均为同一张 H800、同一组九个形状的 **SGLang 单 attention 层**。每组的比值由各自 100 次延迟的中位数计算。后两列的分母是这一形状上四个正确候选中最快的均匀时间，不是把不同形状的最小值混在一起。九组不足以给稳定的尾分位，仅列中位数及最差项。

| 实际调用的算子 | 混合/自身均匀：中位 | 最差 | 混合/最快均匀：中位 | 最差 |
|---|---:|---:|---:|---:|
| FlashInfer Unified | 1.004 | 1.015 | 1.010 | 1.369 |
| FlashInfer BatchPrefill FA2 | 1.000 | 1.079 | 1.083 | 1.156 |
| FlashAttention-3 paged KV | 1.006 | 1.019 | 1.232 | 1.360 |
| SGLang Triton unified extend | 0.996 | 1.004 | 1.895 | 5.210 |

例如，`n=16、S=256、prefix=512` 的异构单层时间为 Unified **55.90 µs**、FA2 **63.31 µs**、FA3 **75.31 µs**、Triton **104.90 µs**。但到了 `n=32、S=512、prefix=2048`，最快均匀端为 FA2；异构 FA2 是该参照的 **0.99×**，Unified 则为 **1.34×**。两者值得保留进入整模型比较。本轮后端分进程依次运行，个别接近阈值的条目需要跨进程重复、改变运行次序后再判断，不能据此制定运行时切换规则。

| 计划候选 | 本轮验到哪里 |
|---|---|
| K0 Triton、K1 FA2、K2 FA3、K4 Unified | 均通过 FP32 对拍、真实 KV 写回和前后块可见性用例；九组同工作量的层计时见上表。FA3 普通 varlen binding 在本版本丢弃 page table，改用 `flash_attn_with_kvcache`、不传入新 K/V；第一次失败也留在 CSV。 |
| K3 Optimus | 已核对独立算子和页表接口；原版依赖多 token 的物理页，未获得该轮 page-size-one 稀疏地址上的可比计时。不能用历史 IBS 的 TPF 填这格。 |
| K5 FlexAttention、K6 SDPA | FP32 SDPA 数学实现作为层级正确性参考。Flex 的可用表示、BF16 dense/padded SDPA 对照尚未计时。 |
| K7 FlowBlock、K8 FA4 | FlowBlock 是独立原生执行对照，严格配对待测。当前安装的 FA4 binding 报不可用，无计时。这不是 H800 硬件不支持的结论。 |

**不能据此宣告工程门槛通过。** 当前缺口包括：接通生产请求选行和提交状态、在同一模型上把完整投影和 decoder forward 分别计时、Gemma 的 encoder epoch / decoder 层型、两模型各自的真实饱和区和最慢形状。方案里的完整 attention path 还包含本表没有的工作；不能把本表代作该项，也不能从它推导 tokens/s。整模型的单步校验另见 [ModelRunner 测试](model-smoke.md)。

源码和 receipt/普通选行的 39 项主机测试及 5 项上游补丁测试通过。另在 H800-0 独立验证：错配一项原生请求页表地址会在 GPU 写入前被拒绝，修正后通过原测试。四后端主表来自 H800-4，在增加上述绑定期检查之前采集；新检查不进入每层计时，`cold_bind_ms` 不可混为同一版本。H800-0 的复验保存在 `ownership-1796138154/`，不混入主表。Mac 的旧 Gemma 消融测试因环境缺少 `transformers.models.diffusion_gemma` 在收集时中止，不计为通过。

## 复现

在独立环境应用 `integrations/sglang/prepare-upstream.sh` 输出的补丁（pin `v0.5.6.post2`），使补丁后的 `python/` 位于 `PYTHONPATH` 中，基础依赖保持相同。实测 torch 2.9.1+cu128、sgl-kernel 0.3.19、FlashInfer 0.5.3、Triton 3.5.1；H800 驱动 565.57.01。单卡运行示例：

```bash
python -m tools.mixedq_attention_smoke sgl_fa3 --out /tmp/fresh-operator.json
python -m tools.mixedq_srt_layer sgl_fa3 --out /tmp/fresh-layer.json
```

其它候选：`sglang_triton`、`flashinfer_fa2`、`flashinfer_unified`、`sgl_fa4`。涉及时序的比较应使用同一台卡和同一环境；`tools/mixedq_h800_screen.sh` 提供特定集群的 holder 交接和恢复检查。结果目录位于 n164 的 `/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/`，子目录名见 CSV `run` 列。

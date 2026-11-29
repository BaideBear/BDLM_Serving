# 固定 Request：同一控制原则，逐模型搜参

在同一冻结 90 题上，每题的所有参数取值在同一张卡、相同输入和 seed 下执行。**每个模型、每个 Q 独立排名**；先正确数，再逐题平均 TPF，再 pooled token efficiency，完全并列优先保留注册的默认值。原 30、新 60 都属于开发集，不是独立留出集。不按数据集或单题改参数。

候选的控制原则是按物理块和可用 Q 选行：有能力覆盖所有已开块时，整块投影并保留该阶段原生的采样资格；不足时先付改写 KV 的欠账，再把余量分给未解行和本物理块可刷的前缀。纯写回、真正的 verify、encoder 和 EOS 条件沿用各自模型；不访问未算行的 logits。**不是下面所有历史基线都实现了这个规则**，也未将多个旧实现的逐档最好成绩拼成一条统一方法曲线。当前只在有完整对照的模型、槽位和控制器上确定参数。

## 已核实的选择

| 模型、固定 Q | 唯一变化 | 正确/90（原30+新60） | macro TPF | TE |
|---|---|---:|---:|---:|
| Gemma 512 | 紧凑 W2 开块 .75 | 84（27+57） | 26.430 | 9.294% |
| Gemma 512 | **开块 .80** | **85（28+57）** | **26.339** | **9.393%** |
| Gemma 512 | 开块 .85 | 85（28+57） | 26.065 | 9.369% |
| Gemma 64 | 暖态前缀 1/8，收尾开 | 83（29+54） | 8.314 | 13.965% |
| Gemma 64 | 暖态前缀 3/16，收尾开 | 80（28+52） | 8.219 | 13.601% |
| Gemma 64 | **暖态前缀 1/4，收尾开** | **85（29+56）** | **8.210** | **13.524%** |

* **Q512**：只对实际已开启的一或两个 B256 画布做投影，头块已接受 EOS 时不新开后块，不提前结束。`.75` 比 `.80` 多一次失分（#15），`.85` 与 `.80` 正误逐题相同，TPF 更低。`.80` 真实 512 行的双块 forward 是 53 次，不能把整条运行当成每轮都用了 512 行。[三臂及分表](gemma-q512.json)。
* **Q64**：比例分母是还完必刷 KV 后的暖态可分配余量，不是 64，也不是整个 B256。按预算选择当前块已解前缀的右端。相对 1/4，1/8 救回 2 题、丢 4 题；3/16 救回 2 题、丢 7 题。三臂都是新跑，1/4 和同硬件旧锚点逐题无漂移。[完整配对统计](gemma-q64.json)。
* **收尾**：最后一次 drain 的未用槽位可验证块首连续位置，仍计算所有欠账，其余验证后续继续。在 Q32（前缀 1/8）启用时 `85→83`，`4.879→4.928`，`15.630%→15.590%`，两道新增题变错，无救回，保留关闭。在 Q64（前缀 1/4）是 `85→85`，`8.068→8.210`，`13.482%→13.524%`，正误逐题相同，所以固定开启再搜索比例。[独立收尾对照](gemma-close.json)。

**历史同题基线**（不同注册，不算作这轮搜索的新臂）：Gemma 原生 Q256 `85/90，25.510，9.306%`；Q64 限额 IBS `81，11.050，17.651%`；名义 Q512 IBS `79，23.656，11.096%`（单块饱和）；原 FlowBlock W2 `84，25.390，4.509%`。因此 Q64 本版比 IBS 多对 4 题但慢；Q512 比原 W2 多对 1 题且 TPF 较高。跨预算原生只是参考线。[十档基线、来源和图](../quality-first-shortlist/README.md)。

## 复现与边界

归档根为 n164 的 `/data1/project_data/gx-erqw-20261123/results`。各小 JSON 中有源结果目录、正式回执 SHA 和题群。保留结构资格记录：`gemma-fit-active-h0h4-six-v2/compact-verified.json`（Q256、512，各六题，验证接口等价，不参与排名）及 `llada-flow-w1-cover-a1a3-six-v1/summary.json`（Q8、16 各六题，不是正式结果）。`bdlm_serving/methods/t2t/active_coverage.py` 是公共选行逻辑，`experiments/t2t/serving_slots/gemma_fit_active_adapter.py` 是 Gemma 整块时实际的调用点，不含稀疏 fallback。

在可读上述结果的主机，从仓库根执行：

```bash
R=/data1/project_data/gx-erqw-20261123/results
python tools/export_coverage_grid.py gemma512 "$R/gemma-q512-fit-open-grid-h0h4-frozen90-v1" --manifest benchmarks/frozen90/manifest.json
python tools/export_coverage_grid.py close "$R/gemma-live-q32q64-close-prefix-confirm84-v1"
python tools/export_coverage_grid.py dose "$R/gemma-live-q64-close-prefix-dose-grid90-v1"
```

TPF 为 `mean_i(N_i / F_i)`，`F` 包括生成期 decoder（含 verify、纯写回）与 encoder，不含提示 prefill。TE 为 `sum_i(N_i) / sum_i(decoder_Q_i)`，仅计实际选中读取历史 KV 的 decoder 行；`N` 是最终交付的非特殊 token 数，T2T 不重复交付。不以墙钟时间或 GPU 型号替代以上指标。

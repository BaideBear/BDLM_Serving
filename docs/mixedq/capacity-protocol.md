# Mixed-Q 容量与配对计时协议

对应 [计划 §4.2–4.4、§5.1、§5.3](plan-2026-12-01.md)。分析器是离线 Python 标准库工具，不执行模型、不改请求状态、不生成补齐行或 KV，也不选预算。合成示例不代表实测。

## Sweep 输入

每个可比条件一份 `manifest.json` 和一份 `uniform_sweep.jsonl`。`run_id` 在原始采集和导出之间保持一致；不同后端实现、GPU/时钟工况、层型、KV 工作集、graph/cache、计时范围或工作定义不得汇总成一条曲线。`workload_id` 指向冻结的实验定义，包括 checkpoint/代码与依赖版本、合法状态构造、可见范围、页布局、同一层型或完整 Forward 的范围。KV 档基于实际可见范围，不能只写 prompt 长度。

```json
{
  "run_id": "llada-h800-example",
  "stratum": {
    "model": "llada21", "layer_type": "decoder", "kv_tier": "visible-512",
    "backend": "native_triton", "device": "H800-GPU-identity",
    "precision": "bf16", "graph_mode": "eager", "cache_regime": "resident-private-warm",
    "workload_id": "block-causal-snapshot-v1", "timing_scope": "fwd", "timing_source": "cuda_event"
  },
  "work_metric": "rows",
  "tiers": [{"nominal_q": 32, "extra_n": [192, 256]}]
}
```

- 模型值为 `llada21`（4/8/16/32/64）或 `diffusiongemma26b`（32/64/128/256/512）。Gemma 算子测试按实际 full/local 层型拆分。`attn`、`path`、`fwd` 分用相应范围内的 `cuda_event`；`iter` 用 `wall`，不能替代 Forward。
- `work_metric` 明确选 `rows`、`visible_pairs` 或 `useful_flops`。完整 Forward 首选实际行数吞吐，不能称为 GPU FLOP/s。Attention 首选按实际可见 key 数和 query heads 计的 `visible_pairs`，或计划定义的有用 QK/PV `useful_flops`；后二者都不能当执行 FLOPs。速率为 `1000 * work / median(samples_ms)`；不混用计数器 replay 时延与正式计时。
- 五档**各自**默认审计 A1 的 14 个 `n`；`tiers` 可给某档追加相邻整数、尾探和边界点 `extra_n`。冻结计划网格，不按成功日志倒推；开展补测时记录追加点及原因。不同 KV 档或层型分别跑工具；单个报告不声称整个 P2 矩阵已经齐备。

一行对应一个 `(n, nominal_q)`，不要把预热或单个重复写成重复形状行：

```jsonl
{"run_id":"llada-h800-example","n":1,"nominal_q":4,"status":"ok","actual_q":[4],"s_phys":4,"visible_pairs":65536,"unique_kv_bytes":262144,"legality_evidence":"states/n1-q4.json","correctness_evidence":"oracles/n1-q4.json","samples_ms":[0.312,0.308,0.310]}
{"run_id":"llada-h800-example","n":192,"nominal_q":32,"status":"oom","reason":"prepare: see attempt-n192-q32.json"}
```

`ok` 要求真实合法且通过对应的正确性检查。`actual_q` 从执行回执取，长度等于 `n`，满档曲线要求每个值等于 `nominal_q`；裁剪、还债和重建产生的非满档保留在原始记录，不能参与满档标定。2B 另给 `dual_block_evidence`，证明每个请求真实开双块、实付两块行、按合法 Head/Tail 范围访问；仅写 `actual_q=[2B,...]` 不够。`s_phys` 是物理 Forward 行，`visible_pairs` 是按 query head 计的 P，`unique_kv_bytes` 是去重后的实际可见缓存工作集，不是整个 pool 或 DRAM 流量。三者推荐均保留；选为吞吐分母的工作量必填，严格配对时三者必填。

`samples_ms` 保存同步读回的逐轮原始时间，至少 3 个正有限值才能计算；这是工具下限，不是正式实验所需样本数。保留预热次数、重复数、seed、实际轮次顺序、GPU/软件版本、快照/恢复策略和原始日志。汇总报告另给中位数、nearest-rank P95、均值、样本标准差和变异系数。预热、编译、Profiler、为控制实验而做的快照恢复不要偷偷计入；模型语义要求的写回、范围构造等也不要从其所属计时范围拿掉。

失败或未测点保留 `n`、`nominal_q`、`status` 和 `reason`（含阶段、限制或日志引用）。支持 `oom`、`resource_limit`、`invalid`、`backend_unsupported`、`error`、`not_run`。整批预分配失败不是每个 `n` 的 OOM；没独立尝试的点记 `not_run`。单点 OOM 或某个状态没有合法 2B，只能说明该点，不能传播给其余点。

### 当前 runner 的字段映射

LLaDA 均匀 Forward 采集记录可映射 `q → nominal_q`、`actual_q_vec → actual_q`、`S_phys → s_phys`、`scope=T_fwd → timing_scope=fwd`、`cache_mode → cache_regime`；模型名 `llada21-mini` 归一化为 `llada21`。原 `visible_qk_pairs` 只有行 × key 数；先从 checkpoint/层参数和真实 range 核实 query-head 口径，才填 `visible_pairs`。不要把定长几何公式套到 2B、局部层、KV hole 或不同可见范围。也不要把 `status=measured` 和 finite logits 直接转成 `ok`：保留原生语义/slot 合法性及独立正确性验收引用；未补齐就只留作 smoke。Gemma 同样从 runner 的真实组、行与 KV 回执导出，不按 LLaDA 结果倍乘。

## 口径与覆盖

| 字段 | 读法 |
|---|---|
| `s_peak` | 当前合法已测样本中，吞吐最高点的实际 S；并列取最小 S。即使恰为最后一个点，也只是测到的峰。 |
| `s_90` / `s_sat_uniform` | 固定 Q 档，以观测峰值的 90% 为门槛，找一直延续到高端的连续已测区间的起点。区间至少 3 点，终点 S 至少是起点的 1.5 倍，最后 3 点最大速率不超过最小速率的 1.05 倍。 |
| `plateau_rate_per_s` | 平台成立后，末 3 点吞吐的中位数。平台不等于 compute-bound。 |
| `s_max_feasible_observed` | 最大已验证满档可行点（下界），不等同吞吐峰。 |
| `s_max_feasible_upper` / `s_max_feasible` | 有适用于同一档、同一层级的独立上界证据才报前者；已测下界与上界重合才报后者，否则报区间或仅下界。 |

`s_90` 只分辨到实际抽样的 `n`，不外推。90%/3 点来自计划建议；1.5 倍和 5% 是本协议的保守尾证据，不是物理定义或置信区间。保留原始时延分布；对噪声较大、台阶或疑似二次上升的曲线补测并报告敏感性。任一未闭合的计划网格点或未登记的尝试都会挡住平台标签。显式单点阻塞在覆盖中单列，也会断开支持区间；较早的阻塞不推翻之后独立完整的尾段。不能把短网格、仅最后几个晚起平点或无探测的高端失败称为饱和：`saturation=not_reached`，仍可报观察峰和下界。

上界声明在该档写 `bound: {"first_excluded_n": 100, "status": "resource_limit", "evidence": "capacity-proof.json"}`，且 JSONL 中有 `n=100` 同状态的独立尝试。证据需要支持 **所有** `n>=100` 均不可行（例如固定 admission cap 或同配置下单调的常驻 KV 预算）；不能只给一条 OOM 栈。此例上界是 `99*nominal_q`，尚未在 99 实测合格就不是精确上限。成功点与上界冲突会拒绝出报告。上界不跨模型/后端/层级/状态，仅覆盖声明时的资源和语义条件。

`compute_bound_confirmed` 只有在平台成立、且 `s_90` 对应 n 与下一个支持点都有同结论的已审查计数器证据时才会输出。为该档添加 `profiles: [{"n": 32, "classification": "compute_bound_confirmed", "evidence": "review-n32.json"}, ...]`。引用应给出相同范围的实际 Tensor Core 吞吐、`AI_exec`、HBM 带宽、经验屋顶和 stall/并行度归因；单个 kernel 的计数不能确认整个 Decoder。也可标 `memory_bound` 或 `other_bound`；证据缺失、不一致则 `unresolved`。工具不从行吞吐推导 roofline ridge，也不替代人工审查引用的证据。

```bash
python3 -m bdlm_serving.runtime.mixedq_capacity manifest.json uniform_sweep.jsonl
python3 -m bdlm_serving.runtime.mixedq_capacity manifest.json uniform_sweep.jsonl --ref-s 1024
```

从同范围、同 S、可比工作量的合法候选选 `S_ref`：优先计数器支持的平台起点，其次明确标名的经验平台，最后只能用观测高效点或最大已测合法点作探索锚；不自动把某后端的锚当作最强共同基线。`--ref-s` 必须是当前 stratum 已测合格 S。A3 审计保留所有计划比例（含可选 3.0）、实际比例和 signed rounding gap；同 S 的锚去重并保留候选 `(n,q)`。范围内只找最近的**已测**锚（并列选较小 S），不是证明所有中间 shape 已试过。范围外标 `above_observed_range`、`below_observed_range` 或 `beyond_proven_upper`，不偷偷钳到末点。不要用 rounded target 代替混合对照中所要求的实际工作匹配。

### 两模型的第一组平台入口补点

现有结果按同一配置复核。LLaDA 的 P512 Q64 高位约 79–81 千行/s，但高端记录使用过不同
快照策略。Gemma 的 P512 Q512 约 7.2–7.5 千行/s 的局部平台来自融合 experts、共享词表的
FA3 路径。另一路 FA2 在 n=36 出现回落。两模型均已有容量失败回执，优先定位经验平台入口。

| 模型及固定 Q | 优先配对 `n` | 需要随同采集的证据 |
| --- | --- | --- |
| LLaDA P512 Q64 | 64、96、128、160、256、416 | 同一合法双块和物理槽位，FA2/FA3 共用配置；入口附近和一个平台点对拍首、中、尾请求，并记录阈值附近和状态推进的差异。 |
| Gemma P512 Q512 | 8、12、16、20、24、28、36、40 | 固定融合 experts、词表策略和 full 路由，再比较 sliding FA2/FA3；入口附近和最高可重复点恢复相同 encoder epoch、KV 和写槽对拍。 |

已有完全同设置的点可以复用，跨配置结果单列。逐层或同状态的数值对拍用于定位误差，
任务质量另核对同题、同参数的 Transformers 原生结果与冻结评分。绝对顶部预算的同 `n`、
同总 Q 批中所有请求都必须满 2B，因此用这些点定位均匀平台，再用允许重分预算的较低
档位和合法 `n` 构造其附近的严格混合对照。显存失败、经验区间和 compute-bound 分开登记。

### 实际解码状态对拍

`tools.mixedq_llada_decision_audit` 使用冻结题提示词触发正式 Request V1，先用 SGLang
Triton 建同一份前缀 KV，再从每批首、中、尾抽请求。FA2 和 FA3 分别执行单请求及组批，
共用请求状态、slot 和可见范围。FA2 组批推进下一轮。Transformers BF16 按相同付费位置、
输入 token 和块间掩码独立重新建立 KV。若还原的状态或投影签名不同，拒绝输出比较。
按轮检查 M2T、T2T、EOS、退块以及状态差异，同时保存草稿 top-1 差异数。
原始 prompt/token 只留集群，紧凑结果包含每个位置样本的计数。

容量对拍的 `n=416` 使用显式的诊断行数上限 26,624，HTTP 路由继续使用默认 8,192。
重复的是五个固定题的 prompt 形状。此实验不估计任务正确率或全轨迹逐 token 一致性。

## Mixed 参照

每个统一/混合 arm 分别保存 `stratum`、`pair_id`、`n`、`nominal_q` 和 `actual_q` **向量**，以及 `s_phys`、`visible_pairs`、`unique_kv_bytes`、合法/正确性引用、逐次 `samples_ms`、对应 `round_ids` 和 `timing_evidence`。证据应能复核预热、两臂随机交错的实际顺序和等价快照恢复。还要记录每行/组可见 key 数分布、Head/Tail/slot 写回语义；完整 Decoder 附 MoE route/负载等实际工作差异。等量计数不证明真实语义等价，另给 `work_match_evidence` 指向匹配检查。

```python
from bdlm_serving.runtime.mixedq_capacity import analyse_mixed_pair

result = analyse_mixed_pair(uniform, mixed, work_match_evidence="matched-ranges.json")
```

按重复轮次 ID 对齐，报告 `median(T_mixed / T_uniform)`；只有同 n、同实际 S、物理行/P/KV bytes 全部严格相等，且有工作量/语义核验引用时才返回 `strict_ratio`。同 n/S 但证据不足或工作不同归 `semantic_partial_match`，仅描述；同 S 跨 n 归 `cross_n_match`；不同 S 归 `legal_unmatched`，不报比值。该辅助函数只处理合法满档对，真实非满档回放保留独立记录。比较最强合法均匀后端时显式用 `cross_backend=True`，其他 stratum 字段仍必须一致，不能混入同后端开销汇总。A3 对齐不等于 B/C/D 的 histogram、排列和真实状态覆盖验收。

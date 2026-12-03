# Mixed-Q 整轮时延数据库

[原始任务书](timedb-plan-2026-12-03.md)按原文归档。当前实验范围以本页的受控 profiling 为准。
任务书的 SHA-256 为
`a45ae69d55a3aebfe448798fd14340b787420cbc6b2f111e653552b4db04f0bd`。

## 一次实际测量包含什么

用一个 H800、BF16、TP=1 和固定的 SGLang checkout。LLaDA 用 FA2 decoder 和 SGLang
FusedMoE。DiffusionGemma 用 FA2 sliding、Triton full 和 SGLang fused tanh experts。
两套数据库按 GPU 和配置分别生成。主网格固定输入长度 32 token、最大生成长度 512。
输入内容也在运行前固定。每个请求的 token ID 序列、顺序与采样种子都登记在
`input_manifest.jsonl`。主网格使用种子 `20261203` 从对应 tokenizer 的普通词表
一次性生成输入，随后按清单复用。每个请求独立分配 KV。建库与受控留出各用一组
预先登记的输入。

| 模型 | 建库 / 受控留出输入数 | 输入清单 SHA-256 |
| --- | ---: | --- |
| LLaDA 2.1 | 256 / 256 | `11dbe662233cea025ff24403486044c6b622cf67c83c8380def84145c8384ef9` |
| DiffusionGemma | 32 / 32 | `8b329a237d2df8e89bea19dc4c5e9f1ab9a4fb63b414ee61d79c5b6ef26c70e4` |

一次计时从合法 prefill 后的冻结 Request 状态分叉。每次恢复对应 KV、token、采样状态后，
给各请求各自的预算。选择器仍可裁剪实算行，Q2B 仍由原有开块和 EOS 条件约束。
整个 batch 只有一次 decoder forward。没有为了补齐预算而填入虚构的 Q。

| 计时 | 计入的工作 |
| --- | --- |
| `T_fwd_ms` | 同一 CUDA stream 上完整的 `ModelRunner.forward`。覆盖模型各层、KV 写回、MoE 和词表投影 |
| `T_iter_ms` | 从该波选择预算和打包开始，经过完整 forward、采样和状态结算，到 CUDA stream 完成为止 |

加载模型、建初始状态和回放前恢复快照都在这两个计时区间外。另记录每层类型
的可见 K、实际 Q、预算组成、改动后的状态哈希和失败原因。LLaDA 资格检查逐请求核对了
缓存的 token 版本与冻结 Request 的 dirty 集合。DiffusionGemma 核对全部 30 层的融合专家
调用和实际打包行数，并核对重复执行的状态转移。

## 运行时怎样查询

每个配置、上下文和执行阶段维护二维表。坐标是参与本次 forward 的请求数
`n` 和这些请求实算 Q 的总和 `S = sum(actual_q)`。普通当前块和实际双块分别保存。
Gemma 同一波包含后块与头块写回时，用 `joint_writeback` 保存，保留实际的联合计时。
单独写回、验证、结束、encoder 或新请求准入的波保留原始回执，当前普通查表没有这些成本。

```python
import json
from pathlib import Path

from bdlm_serving.runtime.mixedq_timedb import TimeDB

table = TimeDB(json.loads(Path("docs/mixedq/timedb/llada21/timedb.json").read_text()))
cost = table.lookup(8, 256, config_hash=table.config_hash,
                    context="prompt32", phase="head")
forward_ms = cost["fwd"]["p50_ms"]
iteration_ms = cost["iter"]["p50_ms"]
```

有实测坐标时直接返回。缺格时在最近相邻的两个 `n` 行上分别对 `S` 插值，再沿 `n` 插值。
只要任一行缺少包夹，或路径经过已登记的失败边界，就返回 `unsupported`。
返回值带上使用的坐标、composition 数和重复数。尾部时间返回锚点 P95 上包络，保留为
观测参考。10 次有效重复的经验 P95 是这一组样本的最大值，尾部稳定性需要单独验收。

对同初态、同预算组合的重复先求中位数，再在同键对不同 case 等权聚合。报告保留单 case
时间波动和跨 case 中位数范围，以便识别只用 `n,S` 时遗漏的组成效应。

## 实测与验证

![LLaDA 2.1 和 DiffusionGemma 的 TimeDB 坐标与均匀网格覆盖](timedb/coverage.svg)

左列按实算 Q 和请求数显示实际建库的点，颜色是整轮 P50。右列按登记的总 Q 显示均匀网格，
能区分按预算和预期阶段执行、执行时裁剪或改走其他阶段、预检或失败。

### LLaDA 2.1

LLaDA 主网格登记 45 个均匀形状，36 个按名义预算与预期阶段执行，8 个执行时出现
Q 裁剪，1 个触发 8,192 行的预检边界。均匀与混合训练合计 73 个可查询坐标，
其中普通当前块 60 个、实际双块 13 个。8,192 是本轮登记的运行时上界，预检拒绝单列。

| LLaDA 请求数 | 实算总 Q | 完整前向 P50（ms） | 整轮 P50（ms） |
| ---: | ---: | ---: | ---: |
| 1 | 4 | 15.22 | 17.07 |
| 8 | 256 | 14.15 | 22.49 |
| 32 | 1,024 | 23.49 | 53.26 |
| 64 | 2,048 | 34.74 | 93.77 |
| 256 | 8,192 | 106.34 | 340.24 |

LLaDA 的 9 个固定长度独立留出中，3 个精确查表、6 个插值。完整前向绝对相对误差
中位数 0.45%、P95 8.29%，整轮为 0.57%、6.87%。P95 在这 9 个形状上等于最大值。

LLaDA 的时间选择检查在独立内容上重放了 n=4、8、16 的三个初态，每个初态 5 个合法
预算向量。按实测整轮时延评估，TimeDB 在这三个初态均选中了最快的向量。
按完整前向评估，1/3 选中最快，另外两组选择多花 0.12%、0.52%。这组结果控制收益相等，
只验证时间排序，联合 TPF 的收益和动作排序仍待验收。

### DiffusionGemma

Gemma 最初从第一个 Q256 前向后立即取快照。许多请求刚做完 M2T，后续小预算用在
待写回的 KV 上，普通解码覆盖很少。正式网格先用冻结 Request 的 Q32 写回路径支付已有
KV 欠账至低于 32，再取快照。已经达到条件的请求保持原状。后块预算同样由冻结规则判定，
同一轮中的头块写回和后块采样一起计费。

16 请求、全部 Q512 的双块形状第一次预热实算 Q8,192，完整前向 4.86 秒、整轮 90.74 秒。
随后一次分配 8.00 GiB 时 OOM。详细记录见 [高负载回执](timedb/gemma/gemma-high-shape.json)。
后续正式网格的预检上限取 Q6,144。这个取值是本轮可控采样范围。总 Q 至少 4,096 的
用例遇到单轮超过 8 秒会保留回执并停止该用例的重复。超时、预检和已观察 OOM 分开记录。
正式 Gemma 网格按请求数复用初态，组内按登记总 Q 递增；每个重复仍恢复合法驻留行及
采样状态。组间比较只用于读覆盖和成本区间，运行顺序是时延比较的一个限制。

主网格登记 35 个均匀形状。24 个按满预算和预期阶段完成，5 个裁剪或实际进入头块写回
与后块采样的联合阶段，剩余 6 个触发预检、OOM 或高负载止损。均匀与混合训练合计
49 个可查坐标，包含 42 个普通当前块和 7 个带头块写回的实际双块。主网格内有两个训练
用例出现 OOM、三个训练用例因过慢停止。两个留出用例也因过慢停止，保留在覆盖表中。

| Gemma 请求数 | 实算总 Q | 执行阶段 | 完整前向 P50（ms） | 整轮 P50（ms） |
| ---: | ---: | --- | ---: | ---: |
| 1 | 32 | 普通 | 47.94 | 58.98 |
| 8 | 1,024 | 普通 | 98.75 | 226.12 |
| 24 | 3,072 | 普通 | 235.14 | 601.66 |
| 32 | 4,096 | 普通，混合组成 | 313.08 | 829.36 |
| 4 | 2,048 | 双块含头块写回 | 160.78 | 297.26 |
| 8 | 4,096 | 双块含头块写回 | 306.28 | 572.92 |

Gemma 有 7 个注册留出形状，5 个完成重复并可查表。其中 1 个精确命中、4 个插值。
完整前向绝对相对误差中位数 3.61%、最大 12.94%，整轮为 4.35%、最大 8.32%。
在这 5 个样本上，经验 P95 等于最大值。

Gemma 的独立动作对照使用三个并发档，每档登记 5 个同初态的预算向量。n=4 和 n=8
两个完整组中，完整前向和整轮均选中了实测最快的动作。n=16 的一个候选实算 Q4,096，
预热整轮耗时 20.79 秒并触发止损，整组缺少完整候选计时。

另在 H800-0 把 n=32 的初态准备拆成 8 个请求一波，独立复核 6 个可查坐标。
32 请求、实算 Q4,096 的混合波整轮 P50 为 832.01 ms，H800-4 主网格对应值是
829.36 ms。独立留出初态的准备仍花了 145 秒，拆分准备是否改善冷启动尚无证据。
这批数据保留为 [n=32 补验](timedb/gemma/n32-validation.json)。

## 复跑

两个 profiler 进程通过 n164 的 H800 holder guard 启动。按已授权的 GPU 设置
`GPU`、`CHECKPOINT`、`SGLANG_CHECKOUT`、`MIXEDQ_PY`、`PYTHONPATH`、
`RESULT_DIR` 和 `BACKEND_TIMEOUT`。Gemma 另加载历史归档的 Transformers 依赖和
`SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang`。

```bash
MIXEDQ_ENTRY=tools.mixedq_timedb_profile TIMEDB_SUITE=grid TIMEDB_INPUT_MANIFEST="$LLADA_INPUTS" \
  bash tools/mixedq_h800_screen.sh llada21

MIXEDQ_ENTRY=tools.mixedq_timedb_profile TIMEDB_SUITE=grid TIMEDB_INPUT_MANIFEST="$GEMMA_INPUTS" \
  TIMEDB_SETTLE_GEMMA_HEAD=1 TIMEDB_REUSE_COHORT=1 \
  TIMEDB_PROFILE_ROW_LIMIT=6144 TIMEDB_HIGH_LOAD_ABORT_MS=8000 \
  bash tools/mixedq_h800_screen.sh gemma

python -m tools.mixedq_timedb build "$RESULT_DIR/profile" --out "$RESULT_DIR/stats"
```

`LLADA_INPUTS` 和 `GEMMA_INPUTS` 分别指向下表主表回执目录中的
`profile/input_manifest.jsonl`。复跑直接读取原 token ID 序列和采样种子。
默认每形状预热 3 次、有效重复 10 次。GPU 上形成 `input_manifest.jsonl`、
`shape_manifest.jsonl`、`raw_iterations.jsonl`、`environment.json` 和
`terminal.json`。只对带完整结束回执的 profile 建库。原始文件保存在
n164 的 `/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201`，仓库保留
数据库、覆盖、失败和留出汇总。

| 数据 | 集群回执目录 |
| --- | --- |
| LLaDA 主表 | `timedb-grid-llada21-h0-1796300861` |
| LLaDA 独立动作计时 | `timedb-v1-actions-llada21-h0-1796301487` |
| Gemma 首轮未消债状态诊断 | `timedb-grid-gemma-h4-1796300903` |
| Gemma Q8,192 异常 | `timedb-v1-grid-gemma-h4-1796301538` |
| Gemma 主表 | `timedb-v2-grid-gemma-h4-1796302067` |
| Gemma n=32 独立准备方式复核 | `timedb-n32-grid-gemma-h0-1796302951` |
| Gemma 独立动作计时 | `timedb-gemma-followup-h4-1796302215/actions` |

## 固定 Batch 加密采样

### 先导采样

`spread` 实验将 LLaDA 和 Gemma 各限制为最多 100 个预算向量，合计上限 200。
单个 Batch 最多 30 个。先给小 Batch 分配足以覆盖其标准组合的名额，再平分剩余名额。
LLaDA 使用既有 32-token 清单，Gemma 使用预先冻结的 256-token 清单。两者的生成上限仍为 512。

每个 Batch 只准备一次初态。逐请求复用冻结选行流程，在 decoder 投影前记录真实计划行数
和后块状态。动态规划枚举可达的实算总 Q 与阶段，保留各阶段可达上下界和全批同档锚点，再按
对数横轴补空档。实测逐请求核对投影行数与双块状态，单轮实际阶段随回执保存。每批的
候选数量、初态准备耗时和失败原因写入 `selection_manifest.jsonl`。

LLaDA 100 个向量均完成有效重复，形成 100 个坐标，其中当前块 67 个、双块 33 个。
实算总 Q 上限为 8,192。Batch=2 有 14 个实算坐标，低于名义 15 个的一个名额给了后续 Batch。
[LLaDA 数据库](timedb/spread-200/llada21/timedb.json) · [各 Batch 选择记录](timedb/spread-200/llada21/selection_manifest.jsonl)

Gemma 的先导在 Batch 24 出现反复超时和 OOM 后由正式续采接管。交接保留
83 个已尝试的配置，其中 75 个形成可查坐标，5 个慢轮停止、3 个 OOM。
[Gemma 先导数据库](timedb/spread-200/gemma/timedb.json) · [失败回执](timedb/spread-200/gemma/capacity.csv)

```bash
python -m tools.mixedq_timedb_profile gemma --checkpoint "$CHECKPOINT" \
  --prompt-length 256 --write-input-manifest "$GEMMA_INPUTS_256"

MIXEDQ_ENTRY=tools.mixedq_timedb_profile TIMEDB_SUITE=spread TIMEDB_CASE_LIMIT=100 \
  TIMEDB_INPUT_MANIFEST="$LLADA_INPUTS" bash tools/mixedq_h800_screen.sh llada21

MIXEDQ_ENTRY=tools.mixedq_timedb_profile TIMEDB_SUITE=spread TIMEDB_CASE_LIMIT=100 \
  TIMEDB_PROMPT_LENGTH=256 TIMEDB_INPUT_MANIFEST="$GEMMA_INPUTS_256" \
  TIMEDB_SETTLE_GEMMA_HEAD=1 TIMEDB_REUSE_COHORT=1 TIMEDB_PREPARE_BATCH=8 \
  TIMEDB_PROFILE_ROW_LIMIT=6144 TIMEDB_HIGH_LOAD_ABORT_MS=8000 \
  bash tools/mixedq_h800_screen.sh gemma
```

### 每个 Batch 最多 200 个配置

[Gemma 首次执行长尾的定位与复测](gemma-timedb-tail.md)。

正式续采按模型和固定 Batch 分别设定 200 个配置上限。LLaDA 的 Batch 档位是
`1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256`。
Gemma 使用 `1, 2, 4, 8, 16, 24, 32`，继续复用 256-token 输入清单。
每个 Batch 的合法可达坐标少于上限时，测完可达坐标即结束。

续采比较固定输入清单、GPU、模型和运行配置的指纹。恢复每个 Batch 的初态后重新核对
先导样本的逐请求实算 Q，并将已有预算向量计入 200 的上限。Gemma 修复后的高负载
止损规则要求两次连续正式轮超过时限。首轮预热耗时仍保存用于定位分配停顿。
同一 Batch 和执行阶段触发该慢轮边界或 OOM 后，更高的实算总 Q 登记为边界跳过，
其他执行阶段仍按原队列采样。

本轮运行回执保存在 n164 的原始数据目录。

| 模型 | 续采目录 |
| --- | --- |
| LLaDA | `timedb-per-batch200-llada21-p32-h0-1796307973`（已封存） |
| Gemma 原始续采 | `timedb-per-batch200-gemma-p256-recovery-h4-1796308490`（在 Batch 32 中止并封存） |
| Gemma 受影响形状复测，设备 KV 快照 | `gemma-timedb-retest-h4-1204-run` |
| Gemma 未测完形状复测，主机 KV 快照 | `gemma-timedb-host-retest-h4-1204-run` |
| Gemma 高 Q 补测，分片 softmax 和整批 GEMM | `gemma-timedb-host-exact-retest-h4-1204-run` |

Gemma 的 234 个受影响形状已补齐，三阶段分别通过 90、101、43 个形状，各有 10 次正式
测量。最终覆盖回执为 `gemma-timedb-tail-verified-coverage-1204.json`。查表时保留各自的
配置指纹。图册可用重复的 `--measured-source 标签 TimeDB路径` 展示各配置的最新有效测量，
点的配置在数值表中可查。

LLaDA 在 H800-0 合并先导和续采后，共有 **2,187 个实测配置**。各配置均得到至少 10 次
有效重复，包含 1,342 个单块配置和 845 个双块配置。固定 Batch `1 / 2 / 4 / 8` 分别
测到 `4 / 14 / 48 / 121` 个可达配置，`12–256` 范围内登记的十个 Batch 各完成 200 个。
Batch 256 的实际总 Q 为 1,024–8,192，Batch 32 和 64 分别为 128–1,760 与 256–3,456。
整张表用于 32-token 固定输入的受控查询。文件包含先导与续采各自的原始记录指纹。
[LLaDA TimeDB](timedb/per-batch-200/llada21/timedb.json) ·
[逐配置覆盖](timedb/per-batch-200/llada21/coverage.csv) ·
[采样选择](timedb/per-batch-200/llada21/selection_manifest.jsonl) ·
[封存回执](timedb/per-batch-200/llada21/terminal.json)。

固定 Batch 切片由 `python -m tools.mixedq_timedb_slices docs/mixedq/timedb/per-batch-200 报告.html` 生成。
单模型可加 `--model llada21` 或 `--model gemma`。绘图需要 Matplotlib；缺少中文字体时可通过
`--font` 指定字体文件。

续跑通过 `TIMEDB_PER_BATCH_CASE_LIMIT=200` 启用。将 `TIMEDB_PRIOR_PROFILE` 指向先导运行的
`profile` 目录，`TIMEDB_INPUT_MANIFEST` 指向其中的 `input_manifest.jsonl`。
LLaDA 使用 `TIMEDB_REQUEST_COUNTS="1 2 4 8 12 16 24 32 48 64 96 128 192 256"`。
聚合表保存两次运行各自的原始文件指纹。Gemma 的先导交接保留已尝试的配置和失败回执，
排队后尚未执行的配置由续采重新分配。中止的先导回执需要原 guard 确认已恢复占卡。

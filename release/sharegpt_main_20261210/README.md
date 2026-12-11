# ShareGPT 主结果与主配置（2026-12-10）

2026-12-11 的新版三方矩阵包含已补齐的 LLaDA FOCUS BS1。该档全局为 52.60 tok/s，decode CUDA 为 60.60 tok/s。 [新矩阵与复现](../../README.md#三套吞吐测试) · [补测回执](../quality_recovery_20261211/sharegpt-focus-llada-bs1-receipt.json)

自本日起，**ShareGPT 吞吐的主结果**以本目录为准，其执行配置即**主配置**。
此前报告（`formal-80-report` 主表、2026-12-09 增量）中的 Mixed-Q 数字均为旧版，只保留作历史记录。

## 1. 结论摘要（BS256）

| 模型 | 指标 | Mixed-Q | FOCUS | 比 |
|---|---|---|---|---|
| SDAR-8B-Chat-b32 | 端到端（tok/s） | **1,923.1** | 1,871.5 | 1.03× |
| SDAR-8B-Chat-b32 | 纯 decode CUDA（tok/s） | 2,794 | **3,496** | 0.80× |
| LLaDA 2.1-mini | 端到端（tok/s） | **2,810.2** | 2,130.4 | 1.32× |
| LLaDA 2.1-mini | 纯 decode CUDA（tok/s） | **6,961** | 4,355 | 1.60× |

端到端口径上两个模型在 BS256 均超过 FOCUS；纯 decode CUDA 口径 LLaDA 全档领先 1.6–3.1×，
SDAR 仅在 BS256 落后（BS128 打平，BS64 及以下领先 1.2–2.7×），原因见 §5。

## 2. 工作负载

| 项 | 值 |
|---|---|
| 语料 | ShareGPT（冻结 manifest） |
| manifest sha256 | `1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29` |
| 请求数 | 1,024（BS≥16）；BS≤8 取 256（与 FOCUS 的 `focus-256-*` 一致） |
| 生成上限 | 512 |
| 预热 | 每轮先跑固定预热批次，再进入测量窗口 |
| 并发档位 | 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 |

两个模型使用**同一份** manifest；此前 LLaDA 使用的是 `response-extension-20261201`
（extension90，每请求约 37 token），与 ShareGPT 不可比，本目录的 LLaDA 结果已改用 ShareGPT。

## 3. 主配置（Mixed-Q）

完整启动脚本见 [`lane/run.sh`](lane/run.sh)（SDAR/LLaDA 入口）与
[`lane/llada_sg_queue.sh`](lane/llada_sg_queue.sh)（LLaDA 9 档队列，按卡门控）。

| 项 | SDAR | LLaDA |
|---|---|---|
| 时间余量 | **0%** (`--headroom-percent 0`) | **10%**（`SCHEDULER_PRICE_TIME_HEADROOM` 默认 1.10，未覆盖） |
| Python GC | `SDAR_GC_OFF=1`：测量窗口内 `gc.disable()` | 同左（`SCHEDULER_GC_OFF=1`） |
| 逐元素校验 | `SDAR_FAST_VALIDATE=1` | 同左 |
| 后端超时 | — | `BACKEND_TIMEOUT=7200`（默认 2700 s 会杀掉 BS≤2） |
| 调度 | `SCHEDULER_SDAR_FAST=1 SDAR_LAZY_QUOTE=1 SDAR_PLAN_DP=0` | Lane 自带 `tuned_decoder_moe` 等配置 |
| 分配器 | `PYTORCH_ALLOC_CONF=expandable_segments:True` | 同左 |

关键代码开关（`perf/forward-host-20261210` 分支）：

- `SDAR_GC_OFF=1` → 进入测量窗口前 `gc.collect(2)` + `gc.disable()`，出窗口恢复；
- `SDAR_FAST_VALIDATE=1` → 跳过每波约 2.8 万次逐元素类型走查（结构校验保留）；
- `TimeSlice` 键值缓存、`span/span_set` 缓存、每请求 offer 集合复用。

## 4. 结果（交付 token ÷ 时间）

### SDAR-8B-Chat-b32

| BS | 条数 | 交付 token | 墙钟 (s) | 端到端 (tok/s) | decode CUDA (s) | decode CUDA (tok/s) |
|---|---|---|---|---|---|---|
| 256 | 1024 | 239,489 | 124.5 | **1,923.1** | 85.7 | 2,794 |
| 128 | 1024 | 240,750 | 129.0 | 1,866.0 | 85.1 | 2,829 |
| 64 | 1024 | 240,437 | 133.2 | 1,805.0 | 90.2 | 2,666 |
| 32 | 1024 | 243,229 | 149.6 | 1,629.6 | 103.1 | 2,358 |
| 16 | 1024 | 241,833 | 199.2 | 1,214.3 | 164.8 | 1,467 |
| 8 | 256 | 56,550 | 83.6 | 676.2 | 68.8 | 822 |
| 4 | 256 | 55,695 | 146.0 | 381.4 | 126.5 | 440 |
| 2 | 256 | 55,031 | 277.2 | 198.5 | 248.8 | 221 |
| 1 | 256 | 54,780 | 525.7 | 104.2 | 481.4 | 114 |

### LLaDA 2.1-mini

| BS | 条数 | 交付 token | 墙钟 (s) | 端到端 (tok/s) | decode CUDA (s) | decode CUDA (tok/s) |
|---|---|---|---|---|---|---|
| 256 | 1024 | 399,082 | 142.0 | **2,810.2** | 57.3 | 6,961 |
| 128 | 1024 | 400,951 | 164.0 | 2,445.3 | 76.0 | 5,278 |
| 64 | 1024 | 396,333 | 200.8 | 1,974.3 | 111.5 | 3,555 |
| 32 | 1024 | 396,612 | 281.5 | 1,408.8 | 185.8 | 2,135 |
| 16 | 1024 | 395,073 | 427.4 | 924.3 | 315.7 | 1,252 |
| 8 | 256 | 97,203 | 166.1 | 585.4 | 132.7 | 733 |
| 4 | 256 | 97,305 | 270.1 | 360.3 | 227.9 | 427 |
| 2 | 256 | 96,230 | 529.6 | 181.7 | 470.3 | 205 |
| 1 | 256 | 97,405 | 1,178.4 | 82.7 | 1,088.0 | 90 |

机器可读版本：[`results.json`](results.json)（含 FOCUS 与原生 SGLang 的同口径数值）。

### FOCUS 对照（同语料、同 cap，取自其 `summary.json`）

| BS | SDAR FOCUS 端到端 / decode CUDA | LLaDA FOCUS 端到端 / decode CUDA |
|---|---|---|
| 256 | 1,871.5 / 3,496 | 2,130.4 / 4,355 |
| 128 | 1,599.5 / 2,885 | 1,599.0 / 2,778 |
| 64 | 1,281.8 / 2,147 | 1,172.8 / 1,824 |
| 32 | 762.3 / 1,141 | 710.3 / 992 |
| 16 | 435.8 / 591 | 407.7 / 525 |
| 8 | 245.3 / 309 | 215.0 / 262 |
| 4 | 141.5 / 173 | 116.8 / 138 |
| 2 | 80.5 / 96.6 | 70.5 / 82.5 |
| 1 | 62.0 / 74.1 | N/A（其 DLLM partial-block KV 断言） |

## 5. 已知偏差与口径说明

1. **SDAR 的 BS256 纯 decode CUDA 落后 20%**：FOCUS 该档 0.286 ms/token，而按其自报 Q 行数
   反推需要 846 TFLOPS，超过本机实测 cuBLAS 上限（同形状 507–523 TFLOPS）1.67 倍；两个实现
   的 “decode CUDA 时间” 覆盖范围并不完全一致，该档只作参考。
2. **LLaDA 与 SDAR 的时间余量不同**（10% vs 0%），跨模型不可直接比，模型内对比同口径。
3. **BS≤8 用 256 条**：与 FOCUS 的 256 条档对齐；已交叉验证 1024 条 vs 256 条吞吐差 <1%
   （LLaDA BS8 586.9 vs 585.4、BS4 357.5 vs 360.3）。
4. **指标定义**：端到端 = 交付 token ÷ 总墙钟；decode CUDA = 交付 token ÷ 解码 forward 的
   CUDA 事件累计（不含 prefill，不计 forward 之外的调度与提交）。

## 6. 复现

```bash
# SDAR（n164，单卡）
bash lane/run.sh sdar 0 256 /path/to/out

# LLaDA（n164，两卡并行：GPU0 跑 2/1，GPU4 跑 8/4）
./lane/llada_sg_queue.sh 0 2 1 &
./lane/llada_sg_queue.sh 4 8 4 &
```

两脚本均要求 n164 的 GPU 0/4 由 `gpu-hold` 持有，跑批时由脚本完成交接与归还；
LLaDA 的 FOCUS 对照协议见 [`focus/PROTOCOL.md`](focus/PROTOCOL.md)。

## 7. 原始产物

集群路径（n164）：`.../runtime/sharegpt-retest-1209/runs/retest/sdar-bs*/sdar-gsm/receipt.json`、
`.../retest/llada-sg-bs*/b*/n*/*tuned*/summary.json`。
FOCUS（n33）：`/home/gs/.local/share/focus-sharegpt-20261208/runs/{sdar/bs*,bs*}/summary.json`。

## 8. 可视化附件

[`report-20261210.html`](report-20261210.html) 是 2026-12-10 报告页的存档快照（含
`#sharegpt-final-1210` 章节与四张线图）。它是从原始报告目录整文件复制的，文中少量相对链接
（`results.csv`、`sharegpt/RESULTS.md` 等）指向仓库外的数据目录；若链接失效，以本目录的
[`results.json`](results.json) 与上文表格为准。

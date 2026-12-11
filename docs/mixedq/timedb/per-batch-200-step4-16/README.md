# TimeDB · per-batch-200 · step-4/16 补采样（2026-12-11）

本目录归档 2026-12-11 在 n164 上完成的一轮 TimeDB 补采样，**只新增目录，不修改旧表**：

- 旧表保持原样：`../per-batch-200/llada21/timedb.json`（r10，14 档）；
- 新表：本目录 `llada21/` 与 `sdar/`，为并入旧 cell 后的完整 31 档表（旧 cell 优先）。

## 采样网格

| 区间 | 档位 |
|---|---|
| n ≤ 64 | `1, 2, 3` + `4, 8, 12, …, 64`（步长 4） |
| n > 64 | `80, 96, 112, …, 256`（步长 16） |

共 31 档；其中 14 档复用旧表（`1,2,4,8,12,16,24,32,48,64,96,128,192,256`），本轮增量 17 档：

```
3, 20, 28, 36, 40, 44, 52, 56, 60, 80, 112, 144, 160, 176, 208, 224, 240
```

## 协议

- suite=`spread`，seed=`20261203`，`per-batch-case-limit=200`，warmup=1，repeats=3（`min_repeats=3`）
- 环境：torch 2.9.1+cu128 / flashinfer 0.5.3 / transformers 4.57.1
  `PYTORCH_ALLOC_CONF=expandable_segments:True`，`HF_HUB_OFFLINE=1`
- SGLang checkout：`sglang-llada-prefill-kv-1204-v1`（upstream `5c8bd8b5`）
- 运行：n164 GPU 0（llada21）与 GPU 4（sdar）并行，2026-12-11 08:52–09:32；
  采样期间 holder 关闭，结束后重新占卡

## 合并口径

以旧表（canonical）的 `config` / `config_hash` 为文档头，新 cell 按
`(context, phase, n, S)` 并入，**已存在则旧 cell 优先**；合并表 `min_repeats=3`
（旧 cell 实际为 r10，新 cell 为 r3）。两表 `config_hash` 与旧表逐位一致。

SDAR 旧表来源：`sdar-timedb-146feea-full-spread-gpu0-20261207-115623`（此前未入库）。

## 覆盖

| | LLaDA 2.1 | SDAR-8B |
|---|---|---|
| cells | 5,418 | 4,987 |
| 批档 | 31 | 31 |
| failures | 0 | 0 |
| phase | head 133 / joint 67（每个新档） | head only（spread 对 SDAR 本就只有 head） |
| 小 batch 形状上限 | n=3: 31 cells | n=3: 17，n=20: 136，n=28: 192 |

每档 cells（旧+新合并）：

```
LLaDA  1:4 2:14 3:31 4:48 8:121 12:200 16:200 20:200 24:200 28:200 32:200 36:200 40:200 44:200
       48:200 52:200 56:200 60:200 64:200 80:200 96:200 112:200 128:200 144:200 160:200
       176:200 192:200 208:200 224:200 240:200 256:200
SDAR   1:4 2:10 3:17 4:24 8:52 12:80 16:108 20:136 24:164 28:192 32:200 36:200 40:200 44:200
       48:200 52:200 56:200 60:200 64:200 80:200 96:200 112:200 128:200 144:200 160:200
       176:200 192:200 208:200 224:200 240:200 256:200
```

全部 cell `status=valid`，3 次重复的 `minimax_relative_error=0`。
`coverage.csv` 为各自 build 输出；`selection_manifest.jsonl` 记录本轮增量 case 抽样清单。

## 文件

```
llada21/timedb.json              合并后 31 档表（5,418 cells）
llada21/coverage.csv             build 覆盖率
llada21/selection_manifest.jsonl 本轮增量抽样清单
sdar/timedb.json                 合并后 31 档表（4,987 cells）
sdar/coverage.csv
sdar/selection_manifest.jsonl
```

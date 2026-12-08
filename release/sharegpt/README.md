# ShareGPT 服务吞吐对照

对 LLaDA 2.1-mini 和 SDAR-8B-Chat-b32 各测最大引擎并发
16 / 32 / 64 / 128 / 256。每个档位用同一张 n164 H800 做原生 SGLang 与
Mixed-Q 配对，共 20 组。本轮只测速度，不做质量评分，不与此前四数据集的结果合并。
经核验的测点见[结果表](RESULTS.md)和[机器可读汇总](results.json)，未完成的配对不填数。
逐请求覆盖率与结束原因见[输出验收](output-audit.json)。

## 输入与执行

- `ShareGPT_V3_unfiltered_cleaned_split.json` 有 94,145 条源会话。固定种子
  `20261208` 打乱源行，选取 1,024 个合格且不重复的首轮用户 prompt；不使用
  随附的助手回复。两个模板的输入都必须在 2–736 token 内且不含 MASK。
  [选样元数据](selection.json)记录源文件摘要、0 基行号和顺序、题单摘要与长度分布。
  仓库不保存原始对话或生成结果。
- 每组先预热 256 条，LLaDA BS256 沿用 512 条预热；所有组正式计时 1,024 条，
  停在 EOS 或 512 个新 token。BS 是引擎并发上限，沿用有等待请求的有限 FIFO
  供给方式；不保证长尾排空时始终满批。质量评分、输出导出均在测速窗外。
- Mixed-Q 保留正式配置：LLaDA 10% 时间余量、edge-r2 运行时；
  SDAR greedy、严格阈值 `p > 0.9`、T2T 关闭、0% 时间余量。
  不使用固定 Q 或已取消的 HumanEval KV 可见性消融。SDAR 两臂用相同的 KV 池容量。
- n164 只使用物理 GPU 0（LLaDA）和 4（SDAR）。每个配置由原有 launcher
  接管已注册 holder，退出后恢复并核验；配对验收检查两臂 GPU UUID 一致。

## 计时口径

端到端吞吐 = 测量窗实际交付的非特殊 token / FIFO 墙钟秒数，包含 prompt
处理、规划、模型执行和状态提交；不包含预热、CUDA Graph 初始化、答卷导出。
另外统计单个物理模型 forward 的 CUDA event 时间，不逐次同步，分别累加
**纯 prefill**（只含 prompt Q）、**纯 decode**（只含生成位置 Q，含写回）、
**混合**（同一 forward 同时含两类 Q）。混合 forward 的时间只入账一次，
不按 Q 行比例硬拆；因此纯 decode CUDA 时间不是包含混合 forward 在内的
完整 decode 延迟，也不是用户侧 TPOT。Q 计数是实际执行行，可包括重复计算。

TPF = MASK→token 数 / 解码 forward 数；token efficiency = MASK→token 数 /
实际解码 Q。解码工作量来自原生账本或 Mixed-Q 执行记录，只在有观测时发布，
不拿最终交付 token 推算缺失的 M2T/T2T。LLaDA 原生本轮不采 M2T/T2T。

## 复现入口

在隔离目录准备 `llada/`（发布树）、`llada-runtime/`（封存的 LLaDA edge-r2
运行时）、`sdar/`（正式 SDAR 源码）和 `control/`。将本次 `release/` 下的
题单支持和 `sharegpt_phase.py` 部署到各发行入口；`llada-runtime` 的
`release.sharegpt_phase` 由启动器的发布树路径提供。

在可访问冻结 tokenizer 和源数据的环境下重建测量输入：

```bash
python -m release.sharegpt_workload SOURCE LLADA_CHECKPOINT SDAR_CHECKPOINT ROOT/input/manifest.json
python release/stage_sharegpt_phases.py ROOT
```

核对选样摘要和 [分阶段插桩源码指纹](phase-sources.json)。把
`verify_sharegpt_pair.py` 放到 `ROOT/control/`，用正式 n164 配置分别执行：

```bash
bash release/run_sharegpt_lane.sh ROOT llada 0 paired-v1 16 32 64 128 256
bash release/run_sharegpt_lane.sh ROOT sdar 4 paired-v1 16 32 64 128 256
```

每个配对通过验证后才产生 `pair.json`，包含两臂的 CUDA 计时、Q 行数和端到端指标。
首批正在跑时，支持设置 `BDLM_SHAREGPT_FOLLOW_SESSION=sharegpt-<model>-bs16`
后从 BS32 接续；发现失败时保留原日志，不覆盖已有结果。

用 `python release/sharegpt/report.py ROOT/runs/paired-v1 --format md` 生成结果表，
`--format json` 生成数值汇总。最终汇总必须包含全部十个配对；进行中用
`--allow-incomplete` 生成阶段性汇总，未验收档位在 JSON 的 `unverified` 单列。

最终验收另运行 `python release/sharegpt/audit_outputs.py ROOT/runs/paired-v1
ROOT/input/manifest.json release/sharegpt/selection.json`：按选样文件核对每臂的
1,024 条正式输出、顺序、首次执行标记和结束条件。验收只导出聚合计数，不导出
原始对话、答卷或 token ID。`mean_output_ids` 按输出 ID 数统计，不是端到端
吞吐计算使用的非特殊 token 数。

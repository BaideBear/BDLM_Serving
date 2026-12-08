# 五档固定 Q：质量实验

2026-12-08 启动。LLaDA 2.1-mini、SDAR-8B-Chat-b32 各跑 GSM8K（1,319）、
HumanEval（164）、MBPP full（500）和 IFEval（541）。每个数据集比较
`B/8`、`B/4`、`B/2`、`B`、`B（允许 2B）`，共 40 组。`B=32`，固定
最大在途请求数 64、最大生成 512 token，沿用正式题单、模板、few-shot、
种子和补位方式。只报告质量。补位重复请求照常运行，但只给第一遍输出打分。

| 数据集 | 冻结题单来源 | Few-shot | 每格首遍评分题数 |
|---|---|---:|---:|
| GSM8K | `main/test` | 5 | 1,319 |
| HumanEval | `test` | 0 | 164 |
| MBPP | `full/test`，题号 11–510 | 3 | 500 |
| IFEval | Google 官方 `input_data.jsonl` 全部题目（HF 镜像标为 `train`） | 0 | 541 |

题单不含 MMLU。各组使用的题单指纹随质量矩阵归档；IFEval 评分额外核对官方
输入文件中的整份 prompt 集合，镜像的 split 名称不表示抽取训练子集。
MBPP 原始数据共 974 题；500 是完整测试 split，不是截取的子样本。
提示示例、验证和训练题不计入测试分母。

## 固定预算行为

两模型都只覆盖预算选择，不修改既有选行逻辑、采样行为和 KV 布局。
固定预算不经过动态预算求解或时间余量。前三档只在当前块内选行；
两档 B 在未进入联合执行时都刷新当前块的所有有效行。仅 `q32-2b`：
前向前若既有 FlowBlock 信号允许开块，或者后块已经打开，选 Q64
并计算两块全部有效行（允许首块与 prompt 部分重叠）；块内双向、块间自回归。
EOS 后的无采样写回独立记账，不算联合前向。单块组核对后块不被选中。

SDAR 沿用实验原生基线的 greedy（显式设 `p > 0.9`，无达标位置时 top-1，
T2T 关闭；封存的 SGLang `LowConfidence` 未指定阈值时默认 `0.95`）和
正式 last-logits prefill；LLaDA 延用 edge-r2 冻结运行时、原采样和 T2T、KV-only
prefill。本轮 SDAR 基础代码从 `1d8236c6` 派生，LLaDA 冻结调度器指纹
见各组 `b64/code.sha256`。未使用曾被否决的缩小 prefill 微批补测配方。

小预算限制的是本轮投影和写回的 Q 行数，不是读取的 KV 行数。块内每个 Q
双向读取该块中已初始化且不脏的缓存，加上本轮写入的行；未初始化或尚未补写的
脏行不进入读表。因此冷块不保证从第一轮就能看到 32 行。使用两份封存代码在
CPU 回放 Q=4 的选行与物理槽位计划：冷块、完整有效缓存、一个脏行已补写、
六个脏行仅补写四个、末行未初始化五种状态，块内可见行数分别为
4、32、32、30、31，前缀均可见、后块均不可见。该核对未重跑 GPU 推理。

## 执行与验收

- n164 只用物理 0 与 4。`run_lane.sh` 使用正式入口和原有 holder 交接。
  入口为 `bash release/fixed_quality/run_lane.sh ROOT MODEL GPU [--datasets DATASET ...]`；
  不指定数据集则全跑，同一模型的数据集可整组划给另一张卡。
  该脚本是 n164 本轮部署入口，`ROOT/{llada,sdar,control}` 是对应的隔离代码副本；
  题单和运行时依赖见脚本。包含 HumanEval 时先跑它的两个 B 档，再跑其余组。
  本轮从 0 卡跑 LLaDA、4 卡跑 SDAR 起步；0 卡完成 LLaDA 后接手 SDAR IFEval
  的全部五档，4 卡保留 SDAR HumanEval 和 MBPP。IFEval 先写入同目录层级的
  `ROOT-sdar-ifeval-gpu0`；正式目录的空 `sdar/ifeval/q4` 仅用于拦住尚在跑的旧队列，
  不是回执。两条 SDAR 队列结束且五档均验收后，将整套答卷移入正式目录，
  在新路径重建验收回执后再离线评分，避免档位在两卡各跑一部分。
  用 `promote_dataset.sh ROOT STAGE MODEL DATASET LANE ...` 执行这一步；
  脚本拒绝仍有写入队列、档位不全或目标已有答卷的情形。
  SDAR 固定预算入口以 2.5 秒观察 holder 进度（心跳每 2 秒发布），不跳过
  身份、占卡独占性及迭代增长核验。
- `verify_cell.py` 核对退出、holder 恢复、题单摘要、实际双块见证、首遍题号、
  BS、输出上限和答卷 SHA-256。必须有 `*.verified.json` 才能登记完成。
  若只验收失败，修验收后重用原答卷；确需重跑才归档失败目录，不覆盖它。
- `sync_scores.sh N164_ROOT N32_ROOT --once` 在可信中转机搬运已验收答卷并
  触发 n32 离线评分。`--watch` 每分钟同步，40 组评分齐全后退出。n32 的
  `repo` 放本包及 `release/other_scoring`，`score-sources` 放原题与固定评分器，
  `gsm8k` 放冻结题单及 `dataset.py`；其他题单放 `manifests`，同权重版本的
  tokenizer 文件放 `tokenizers/{llada,sdar}`。`venv` 的包版本与源码摘要单独记录。
  原始答卷只保留在受控运行目录，不上 Git。

## 汇总

[当前质量表](QUALITY.md)随经核验的进度更新。`report.py` 对照 n164 的
验收回执、n32 的评分回执及题单，生成同版 Markdown 与 JSON，不包含答卷：

```bash
bash release/fixed_quality/snapshot_report.sh N164_ROOT N32_ROOT /path/to/report
```

最终发布加 `--require-complete`，不足 40 组即报错。校验固定档位、题单与
答卷指纹、评分器、tokenizer、完整题号和逐题布尔裁决；跨块另列执行计数。
两个 B 档都有评分时，按相同题号比较主口径，分列由错转对和由对转错的题数。

## 评分

采用正式 80 组 v2 的双列口径。GSM8K 报原样官方裁决和数值规范化后用同一
官方函数裁决；规范化依次识别 `####`、`\boxed{}`、`answer is`、最后数字，
最后数字是启发式，独立记录命中。HumanEval 和 MBPP 报原样与单候选抽取；
代码候选只看语法和题面入口，不按测试结果挑选。HumanEval 仍执行官方原题测试；
MBPP 使用锁定的 HF 执行器与原题三条断言，抽取列不冒称默认 harness 分。
IFEval 跑 Google 官方 strict / loose，主结果为 prompt-level strict；
同时保留 instruction-level 回执。空答卷保留在分母。HumanEval/MBPP 的模型
代码仅在 n32 禁网沙箱执行，单题 3 秒；评分不使用 GPU。

本轮在 n164 的实验目录是
`/data1/project_data/gx-erqw-20261123/runtime/fixed-quality-v1-7z9dk4rx`。
40 组推理及 n32 离线评分均已验收，共 25,240 份首遍答卷。8 组允许 2B 的
实验均有实际联合执行，其余 32 组均无跨块选行。n164 的 0、4 卡 holder 均已恢复。

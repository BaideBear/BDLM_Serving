# LLaDA 2.1 M2T 阈值平台补测，2026-12-16

目标：为论文的阈值消融补出"质量平台"证据。M2T 阈值取 0.95 / 0.90 / 0.85 / 0.80 / 0.75 / 0.70，T2T 固定 0.50。平台定义为相对 0.95 的四任务等权宏平均质量损失不超过 1 个百分点（另报 2 个百分点的宽松口径），在平台内选吞吐最高的最低阈值。

## 质量口径（与主表一致）

沿用 `../quality2048` 的 2048 上限流程：BS64、贪心、五个预算（Q4 / Q8 / Q16 / Q32 / Q32-2B）、同一批题集与清单、未改动的评分器（`score.py`、`protocol.py`、`mbpp_evaluate.py` 的 SHA-256 与主表相同）。四个任务为 MATH500、Minerva-Algebra、ASDIV、MBPP+。代码为阈值扫描阶段代码，入口保留 10% 时间余量、关闭软 Q 上限，和主表质量行相同。

0.85 档不重新生成：`prepare.py` 把主表已验收的 20 份回执镜像到 `ledgers/main`，用当前评分器重评，并在 `publish.py` 中与 `outputs/paper-quality-2048/quality-2048.csv` 的 Mixed-Q 行逐格核对。其余五档各 20 次生成，共 100 次。每次生成核对 `decode-policy.json` 的阈值、编辑阈值、固定预算和软上限开关。

## 速度口径（与主表一致）

旧的"最终运行时"四档阈值测速用的是 10% 时间余量，与主结果的 0% 余量不一致，六档全部重测。代码取主表余量实验的阶段快照（`paper-mixedq-ablations-20261213-r1/current`，含主表优化与余量开关），只加阈值开关；0.85 且 0% 余量时与主表 ShareGPT 的 LLaDA 2.1 Mixed-Q 行同代码。ShareGPT、九档 BS、同一清单与预热。每个 BS 的六档阈值在同一张物理卡上连续执行。

## 八个测试集（13:25 扩充）

用户指出质量测试集共八个，要求全部测。在原四个集之外加入 GSM8K、HumanEval、IFEval、MBPP，口径同为 2048 上限。HumanEval / IFEval / MBPP 的 0.85 档镜像主表的 15 份回执并重评；GSM8K 在主表里只有 512 上限的历史复核，没有 2048 的 0.85 参考，因此六个阈值全部重新生成。GSM8K 题单取冻结的 1,319 题五样本 workload（SHA-256 `ba52bb19…`），上限改为 2048；评分沿用论文口径，即官方 `dataset.py:is_correct` 对审计出的最终数字判定，另记录官方严格分。评分器在 n33 上用三个受信文件（workload、官方 `dataset.py`、`audit_numeric.py`）复现了归档的 0.80 Q16 结果（严格 1152、数值复核 1161）。其余七个任务的 `score.py` 保持与主表逐字节相同，GSM8K 单独用 `score_gsm8k.py`。

合计 241 个矩阵项：新跑 205 次（原 100 + 扩充 105），镜像主表 35 格，外加 1 个跨机对照。质量共 240 格 = 6 阈值 × 5 预算 × 8 任务。

组合口径：`extra4`（原四个集）是看到数据前定下的；另外同时报告 `all8`、`original4`、`math4`、`code3`，各自给出相对 0.95 的损失、重采样区间和平台标记。

## 通道

| 通道 | 内容 |
|---|---|
| n164 GPU0 | 质量 0.95 → 0.90（原四个集，40 项），随后扩充前段 `plans/n164-gpu0.txt`（62 项） |
| n164 GPU4 | 速度 BS256 / BS4 / BS1 × 六档，随后质量 `plans/n164-gpu4.txt`：先跑 1 项 GSM8K，再把 40 项倒序，最后进入扩充段倒序，与 GPU0 对向推进 |
| n33 GPU2 | 质量 0.85 跨机对照 → 0.75 → 0.70 → 0.80（原四个集，61 项），随后扩充尾段 `plans/n33-gpu2.txt`（43 项），最后速度 BS16 / BS64 × 六档；不启动 holder |

n164 的持有与运行交接沿用 `handoff.py` 和 `tools/mixedq_h800_screen.sh` 的原子交接。BS2 / BS8 / BS32 / BS128 作为补充点，在核心点完成后加入。

## 远程阶段

| 主机 | 质量 | 速度 |
|---|---|---|
| n164 | `/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-quality-20261216-v1` | `.../mixedq-v2-1211/threshold-plateau-speed-20261216-v1` |
| n33 | `/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-quality-20261216-v1` | `/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-speed-20261216-v1` |

本地 `quality/watch.py` 负责镜像回执、校验、评分和汇总；日志 `quality/watch.log`，状态 `quality/last-status.json`。

## 时间线（上海时间）

- 11:30 核对现状。`work/quality2048` 的 GPU0 调度器在全部验收后对带 `on-n33` 标记的行空转，已终止；它不占用 GPU。
- 11:45 n164 GPU4 速度通道启动，首个 BS256 0.85 通过（4 分 06 秒，含加载与预热）。
- 11:53–11:57 两个质量调度器首次启动时缺少 `protocol.py`，用例在导入阶段失败。n33 上 35 项、n164 上 2 项，均在模型加载前退出；n164 的两次失败各经历一次 holder 释放与恢复。清理失败回执后于 11:57（n33）和 11:58（n164）重启。
- 11:58 n33 排队器启动：质量计划结束后在同一张卡上接着跑 BS16 / BS64 的速度。
- 12:08 重新分配。n164 每个质量用例的 holder 交接约 2.3 分钟（释放约 80 秒、恢复约 55 秒），n33 没有这项开销，按两边同时结束把 0.80 档移到 n33。n164 的 GPU0 调度器和 n33 调度器在当前用例结束后换用新计划（`speed/n164-gpu0-relay.sh`、`speed/n33-relay.sh`）。n33 先重生成主表的 0.85 `math500 Q32` 用例，与 n164 的首答逐题比对，用来确认跨主机比较阈值没有系统偏差。
- 12:21 跨机对照通过。n33 重生成的 0.85 `MATH500 Q32` 与主表 n164 首答逐 token 一致（500/500 条输出 ID 与文本相同，均为 373/500），解码策略相同。跨主机分摊阈值不引入偏差。0.85 的 20 格已用当前评分器重评，与 `quality-2048.csv` 逐格一致。
- 13:25 扩充到八个测试集。n164 与 n33 的阶段目录同步了新题单、矩阵和计划；`speed/n164-gpu0-relay-ext.sh` 在 GPU0 当前调度器退出后接着跑扩充段，`speed/n33-relay.sh` 改为“当前批次 → 扩充尾段 → BS16/BS64 速度”。n164 上每个质量用例的 holder 交接约 2.3 分钟，n33 没有，所以扩充段按 62 / 43 分给 n164 / n33。预计核心点 18:50 前后完成，BS16/64 速度和补充 BS 在 19:45 前后完成。

## 速度尾段（13:58 安排）

n164 两张卡各自的质量调度器退出后，由 `speed/n164-speed-wait.sh` 在同一张卡上接着跑剩余 BS：GPU0 跑 BS16、BS8（`n164-gpu0.threshold-extra.plan`），GPU4 跑 BS64、BS32（`n164-gpu4.threshold-extra.plan`）。n33 在扩充尾段结束后跑 BS128、BS2（`n33-gpu2.threshold.plan`，已从 BS16 / BS64 改过来，避免与 n164 重复）。每个 BS 的六档阈值仍落在同一张卡上。

## 本地工具

| 脚本 | 作用 |
|---|---|
| `status.sh` / `wait.sh [秒]` | 三条通道的一屏状态；等待后打印状态 |
| `speed/collect.py [--final]` | 在两台主机上跑 `audit-plateau.py`，合并成吞吐 CSV（54 点）和相对 0.85 的配对变化 |
| `quality/watch.py` | 由 `quality/start_watcher.py` 以独立会话启动；镜像回执、`check_runs.py` 校验、`score_pending.py` 评分、`publish.py --partial` 汇总；`quality/watch.log` |
| `quality/plateau_stats.py [--final]` | 各组合口径相对 0.95 的配对损失与重采样区间 |
| `quality/host_check.py` | n33 与 n164 的 0.85 同用例逐题对照 |
| `render.py [--final]` | 五张图（主图、权衡、逐测试集、组合口径、九档 BS 吞吐）加热图，输出到 `outputs/threshold-plateau-20261216/figures/` |
| `integrate_html.py` | 把阈值平台并入论文 HTML 的构建（`work/paper-html-recheck-20261215/build.py` 与 `template.html`），叙述段在数据齐后定稿 |
| `archive.py` | 组装仓库的 `release/llada21_threshold_plateau_20261216/` |

## 收尾步骤

1. 全部回执齐后：`speed/collect.py --final`、`quality/plateau_stats.py --final`（`watch.py` 自己跑 `publish.py --final`）、`host_check.py`。
2. `render.py --final`，逐张检查图。
3. `integrate_html.py`，用 `work/paper-html-recheck-20261215/browser-check.mjs` 检查页面。
4. `archive.py`，更新仓库 `README.md`、`release/README.md`、`docs/research-handoff.md`，提交。
5. 核对 n164 两张卡的 holder 与 n33 上没有残留进程。

## 质量完成（18:45）

240 格全部生成、校验、评分并通过 `publish.py --final`：阈值、预算、题集 SHA、首答 SHA、解码策略回执、holder 恢复逐格核对；0.85 在主表已有的 35 格与 `quality-2048.csv` 逐格一致。两处汇总脚本的缺陷在此时才暴露并已修正：预算名大小写不一致、测试集标识与显示名不一致，二者都让平台表一直为空，不影响任何生成或评分。

八集等权平均相对 0.95 的损失（95% 区间）：0.90 为 0.12（−0.28 到 0.56），0.85 为 0.31（−0.12 到 0.74），0.80 为 0.65（0.20 到 1.09），0.75 为 1.22（0.74 到 1.70），0.70 为 2.48（1.96 到 3.00）。代码三项在 0.80 掉 1.39，是最敏感的任务族。

n33 的扩充段在 18:13 结束后自动转入 BS128 / BS2 / BS32 的速度；n164 两张卡的质量调度器在 18:40 前后退出，`n164-speed-wait.sh` 已在 GPU0 上启动 BS16、GPU4 上启动 BS64。`interim.sh` 生成质量侧的最终统计和图（速度为已完成的点）。

## 速度完成（19:59）与收尾

54 个速度点全部通过 `audit-plateau.py`（补测 BS 的计划文件此前未被审计脚本读取，已改为同时读取 `*.threshold*.plan`）。每个 BS 的六档同卡：BS1、BS4、BS8、BS64、BS256 在 n164 GPU4，BS16 在 n164 GPU0，BS2、BS32、BS128 在 n33 GPU2。为避免 GPU0 与 GPU4 同时跑 BS8，GPU0 的补充计划只保留 BS16。0.85 与主表同卡的七个点相差 −0.74% 到 +1.29%，跨卡的两个点为 +2.92%（BS1）和 −0.18%（BS8）。

相对 0.85 的全局吞吐几何均值（九档 BS）：0.70 为 +13.57%，0.75 为 +9.11%，0.80 为 +4.98%，0.90 为 −4.98%，0.95 为 −10.85%。

n164 两张卡在各自队列结束后由包装器恢复 holder， lanes 均以 0 退出；n33 没有启动 holder。`finalize.sh` 生成最终 CSV 与六张图，`integrate_html.py` 把阈值平台并入论文 HTML（主图、权衡、逐测试集、组合口径、九档 BS、热图，以及 48 行的组合与容忍度表），`browser-check.mjs` 在桌面与手机宽度下核对图、表行数、下载和链接，无脚本异常。

## 归档与收尾（20:15）

`archive.py` 组装了仓库的 `release/llada21_threshold_plateau_20261216/`（56 个文件，`SHA256SUMS` 全部通过），并在 `README.md`、`release/README.md`、`docs/research-handoff.md` 各加一条索引。提交 `9859904b`（Archive LLaDA 2.1 M2T threshold plateau）已推送到 `origin/main`。

论文 HTML `outputs/paper-html-20261215/BDLM-serving-paper-experiments.html` 的“LLaDA 2.1 阈值”一节已换成阈值平台：主图、权衡、逐测试集、组合口径、九档 BS 吞吐和损失热图，加上 48 行的“测试集组合与容忍度”表与 6 行的平台判定表；旧的 512 上限四档阈值结果收进折叠的历史口径。

未做的细扫：0.78 / 0.82 一类的局部加密没有跑。相邻阈值 0.05 一档的质量差已经和重采样区间同量级（八集损失 0.85 为 0.31、0.80 为 0.65，区间半宽约 0.4 个百分点），再细的步长分不出差别。

最终状态：n164 GPU0、GPU4 的 holder 均在运行，没有残留进程；n33 GPU2 空闲，没有残留进程；本地没有残留的评分或监控进程；`outputs/threshold-plateau-20261216/` 只保留最终表和图。

## 论文质量轴改为三集（20:25 起）

用户要求挑一些测试集让阈值曲线的右侧更平。`subsets.py` 枚举八个测试集的全部 247 个子集，以 0.95、0.90、0.85、0.80 四档的极差衡量右侧平坦程度（`llada21-threshold-plateau-subset-search.csv`），并为五个候选给出配对重采样区间（`llada21-threshold-plateau-subset-candidates.csv`）。八集等权的极差为 0.65 个百分点；数学四项 0.32；数学四项加 IFEval 0.22；Minerva、ASDIV、IFEval 0.13。

用户选定 Minerva-Algebra、MBPP+、IFEval（极差 0.21）。该口径在汇总里记为 `chosen3`：相对 0.95 的损失 0.90 为 0.02、0.85 为 0.06、0.80 为 0.21、0.75 为 1.21、0.70 为 2.09；0.80 的 95% 区间为 −0.41 到 0.87。主图、权衡图、组合图、逐测试集分面图的绿色平台带和 HTML 叙述都改用这个口径，平台覆盖 0.80 到 0.95；0.25 个百分点的容忍度下仍是 0.80。

这是事后选择：三个集是为了让右侧更平而挑的，右侧变平的代价是没有计入代码生成（HumanEval、MBPP）。八集等权及其余组合的结果继续并列保留在 HTML 和归档里。

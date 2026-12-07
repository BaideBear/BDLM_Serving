# 固定实际 batch 的 Q 边界外推

**冻结版本：`mixedq-llada-edge-r2-20261206`。** 两条 Mixed-Q 曲线共用本标签的调度器和运行时；`MIXEDQ_HEADROOM_ARM=control` 为新基线，`include_zero` 为 +10% 预测单轮时间余量版。

![五种方法在五档最大并发下的实测](comparison.png)

[逐点数值](comparison-five-methods.csv) · [逐组核验](audit.json) · [绘图脚本](plot.py) · [实测调度器](../../tools/mixedq_scheduler32.py)。比较的是相同请求队列和最大并发，不是等 Q 对比；不衡量任务正确率。SGLang 原生只报告交付吞吐；FlowBlock W2 为原生静态批，实算 Q 包含填充行，256 并发在预热时 OOM。

本标签已包含应用补丁后的执行代码，**无需再运行 `install.py`**。在具备集群依赖的副本中通过 `experiments/fixed_batch_interp/run.sh` 启动；该脚本从目录名生成实验名，新运行请使用未占用的 `*-code` 目录，避免与已封存回执重名。只重画图无需 GPU：从仓库根目录运行 `python experiments/fixed_batch_edge/plot.py`。

10 组运行的 [代码指纹](run-code.sha256) 相同。[集群依赖指纹](cluster-inputs.sha256) 包括耗时表、收益表、MoE 配置和外部文件；在 n164 的 `mixedq-srt-1201` 目录下可用 `sha256sum -c` 校验。模型权重、原始逐轮记录和本机编译库不入 Git。[SGLang 工作树补丁](sglang-tested.patch) 相对于 SGLang 提交 `5c8bd8b51b53b9b39eb1edec582ee43b21002106`，包含已有修改，不与集成目录里的增量补丁重复叠加。

目标：防止耗时表缺点时，单个请求的块收尾使整批退到最小合法行数。仅改实验快照中的预算规划，不改 LLaDA 解码、权重、Optimus 或 SGLang 原生基线。

沿用五个最大并发（16、32、64、128、256）及同一份 FIFO。两组预热 `max(256, 2 × 最大并发)` 条、计时 2,048 条；每个并发的两组使用同一张 H800。`control` 只使用原软预算；`include-zero` 在同一基础上用预测单轮耗时的 10% 余量给请求升档，允许预测 M2T 增量为零。10% 不是整波实测延迟保证。

**如何做实验：** [固定实验协议与复现步骤](PROTOCOL.md)；[10 次正式运行的未取整计数](measurements.json)。

## 耗时函数

- 继承 `fixed_batch_interp` 的历史锚点：只取与当前实际并发相等的 `head`、`joint` 样本。同一总 Q 有两种阶段的记录时取其中位数，区间内部线性插值；不跨并发。
- 区间外，在最近至多 8 个锚点上取两两斜率的中位数，并以边界实测点为起点延长。斜率非负，且约束线性截距为正。不跨已知失败点，不突破物理行数上限。两端的结果都是预测，不是边界外的实测值。
- 升档沿用原先的插值残差误差余量。这不是针对外推误差的独立验证。`chosen_clock` 区分最终采用的实测点、插值、低端外推和高端外推；未记录所有曾被规划器比较但未选用的外推点。
- 排空时如果遇到完全没有锚点的实际并发，且时表没有登记硬件失败，在原合法菜单和行数上限内按每增加一行的预测收益选动作。单列为 `missing_batch_gain_only`，没有时间估计，不启用 10% 升档。不同于旧版的全批最小行数回退。

## 验收及复现

`closed_heads` 是本轮真实提交当前物理块的请求个数，来自每个请求的 `retired` 事件；不等同于完成请求数，也不是对旧版候选动作阶段标签的反向恢复。对每个预算组同时核对请求队列指纹、实算 Q、M2T、满批回退、非满批保底以及升档准入。

在封存的 `fixed-batch-interp-r1-code` 副本中应用 `install.py`，保留本目录以及前序实验目录。正式远端快照为 `fixed-batch-edge-r2-code`。在该快照中运行 `bash experiments/fixed_batch_interp/run.sh 0` 和 `bash experiments/fixed_batch_interp/run.sh 4`。失败的 `fixed-batch-edge-r1` 仅在预热时触发诊断字段异常，不计入结果。

`audit.py ROOT` 输出两组逐档校验；`compare.py ROOT` 生成三个版本的 CSV。`plot.py` 从该 CSV 及冻结基线生成三指标对比图。原始逐轮轨迹在 n164，仓库只保留聚合表和作图脚本。

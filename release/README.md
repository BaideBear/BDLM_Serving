# Serving 实验发布索引

| 查什么 | 入口 |
|---|---|
| 主实现 | [Mixed-Q runtime](../bdlm_serving/runtime/) · [SGLang 适配](../integrations/sglang/) |
| LLaDA 正式实现 | [冻结还原补丁](llada-snapshot/) · [启动脚本](../experiments/fixed_batch_interp/run.sh) · [原始运行协议](../experiments/fixed_batch_edge/PROTOCOL.md) |
| SDAR / Gemma | [SDAR 的调度、模型插件和 FIFO 启动器](../experiments/sdar-serving/) · [Gemma 的三套执行入口及验收边界](../experiments/gemma-serving/) |
| Baseline | [上游源码和锁定版本](../third_party/README.md) · [Optimus 原生测速](../tools/mixedq_optimus_speed_matrix.sh) · [FlowBlock 静态批](../tools/mixedq_flowblock_speed.py) · [SDAR 原生 SGLang](../experiments/sdar-serving/native_sdar_sglang.py) · [Gemma 原生](../experiments/gemma-serving/native_cli.py) |
| FlowBlock 与 Mixed-Q 2026-12-12 | [固定双块实现、正式吞吐、质量、Q64 配对与历史复评](flowblock_20261212/) |
| FlowBlock 与 Mixed-Q 补测 | [最新阈值下的 BS16 质量、三套负载软 Q 上限对照与反序复核](flowblock_mixedq_retest_20261212/) |
| LLaDA 2.0-mini 运行时提速 | [可选优化、27 项三负载测速、FOCUS 对照和复现](llada20_runtime_speed_20261213/) |
| LLaDA 2.1-mini 阈值平台 | [六档 M2T 阈值的八测试集质量、ShareGPT 吞吐、平台判定和复现](llada21_threshold_plateau_20261216/) |
| TP2 Mixed-Q 测速 | [SDAR-30B-A3B、LLaDA 2.1-mini 的 108 点 TP2 矩阵、A/B 确认与审计](tp2_20261217/) |
| 实际采样输入 | [文件、来源、字节数和 SHA-256](inputs/manifest.json)。包含三模型的 M2T 响应样本与耗时表、LLaDA/SDAR 预计算收益表；相同的 LLaDA TimeDB 引用已有文件，不重复存储。不是权重或作图占位数据。 |
| 历史脚本和结果 | [历史实验目录](../archive/) · [单请求消融](../experiments/t2t/) · [30题 baselines](../experiments/baselines/) · [LLaDA 五方法图与原始计数](../experiments/fixed_batch_edge/) · [Gemma FIFO](../archive/gemma-serving-fifo/) |
| 本轮时间余量 | [运行](../experiments/sdar-serving/run_margin_sweep.sh) · [EOS 修复单项](../experiments/sdar-serving/run_resident_drain_check.sh) · [汇总](../experiments/sdar-serving/collect_margin_sweep.py) · [画图](../experiments/sdar-serving/plot_margin_sweep.py) · [40 项正式结果](../archive/mixedq-margin-sweep/) · [SDAR 补位后的基线](../archive/sdar-serving-fifo/buffered/) |
| 新测试内容 | [GSM8K、HumanEval、MBPP、IFEval：默认 k-shot、测速和评分协议](benchmark-protocol.md)。旧结果不是新题单的结果。 |

从发布分支执行 `git submodule update --init` 取得上游源码。只查看表、重画图不需要模型：

```bash
python release/verify.py
python -m experiments.sdar-serving.plot_margin_sweep archive/mixedq-margin-sweep
python experiments/fixed_batch_edge/plot.py
```

SDAR 与 Gemma 使用发布树本身。LLaDA 历史运行使用另一版实际代码；**不要在 SDAR/Gemma 的工作树内回退共享模块**。在一个单独的干净检出运行下列命令，还原 n164 的 `fixed-batch-edge-r2-code` 执行源码，检查后再使用历史启动器：

```bash
git apply release/llada-snapshot/edge-r2.patch
python release/verify.py --llada-source
```

不用执行历史 `install.py` 两次。正式 GPU 启动还需对应的权重、Python/CUDA 环境、集群的请求队列和本机编译的扩展；原版启动器保留当时的参数与路径。`experiments/fixed_batch_edge/cluster-inputs.sha256` 用于核对历史依赖。`release/inputs/manifest.json` 的 `cluster_source` 相对历史运行根目录，可将对应 `file` 放到该位置。Gemma 可把 `GEMMA_SERVING_INPUTS` 指向 `release/inputs/gemma`。权重、私有答卷和原始大日志不入 Git。

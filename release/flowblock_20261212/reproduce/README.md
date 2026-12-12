# 运行与复评入口

`deployed-n164/` 和 `deployed-n33/` 保存正式实验对应的集群脚本。上层的文件保存运行调度、早期诊断、产物汇总、离线评分和画图代码。脚本中的集群目录来自本轮运行。复跑时先按自己的环境准备新目录、同版依赖和冻结输入，再调整启动器中的路径。

[源码差量与校验值](source-overlays/source-sha256.json)保存了六个 n164 运行目录中与本轮相关的源码版本。要复现某阶段的部署代码，在单独的干净检出中只应用该阶段的补丁，例如 `git apply release/flowblock_20261212/reproduce/source-overlays/fixed-width-serving.patch`。`initial-preset` 和 `variable-window` 对应早期诊断，`fixed-width-serving` 对应固定双块正式服务测试。其余差量对应原版质量、质量负载测速和软预算配对。

| 工作 | 入口 |
|---|---|
| 固定双块 FlowBlock | [`tools.mixedq_flowblock_srt`](../../../tools/mixedq_flowblock_srt.py) · [n164 两模型服务启动器](deployed-n164/run-n164-default.sh) · [n33 空闲卡启动器](deployed-n33/run-n33-default.sh) |
| 上游与 FOCUS 质量 | [n164 上游包装](deployed-n164/run-n164-default-quality.sh) · [n33 FOCUS](deployed-n33/run-n33-focus-quality.sh) · [评分提交](collect-and-score-quality.sh) |
| 四类负载吞吐 | [n164 FlowBlock 与 Mixed-Q](deployed-n164/run-n164-quality-speed.sh) · [n33 FOCUS](deployed-n33/run-n33-quality-speed.sh) · [CSV 汇总](collect-quality-speed.py) |
| Q64 软预算 | [同卡配对启动器](deployed-n164/soft-budget/run-n164-soft-budget.sh) · [配对校验](collect-soft-budget.py) |
| Mixed-Q 质量和历史对照 | [导出首遍答案](export-mixedq-first-pass.py) · [历史首遍导出](export-historical-quality.py) · [离线评分调度](score-mixedq-matrix.py) · [质量汇总](collect-mixedq-quality.py) · [历史对照](compare-historical-quality.py) |

固定双块适配器使用锁定的 FlowBlock 上游控制，源文件由[上游锁清单](../../../third_party/controls.json)核验。LLaDA Mixed-Q 使用上一轮发布的 Atlas、TimeDB、MoE 配置、原生价库和报价扩展。SDAR 使用相同发布树的模型插件、收益表、TimeDB 和 GPU holder 包装。准备编译件时按[三方运行口径](../../quality_recovery_20261211/PROVENANCE.md)及[原生价库说明](../../../docs/mixedq/scheduler-32round.md#原生价格求解与预算校验)核对身份。

本轮固定输入的提示指纹见[提示哈希](../evidence/flowblock-input-token-audit.json)和[质量任务指纹](../evidence/quality-sample-hashes.json)。至多两张 n33 空闲 GPU 的约束由这些运行脚本及调度入口检查。旧调度器以已有集群退出码为门槛并会发起任务。只重算已有结果时，直接使用对应收集器。`collect-quality-speed.py` 需要将 `evidence/archived-native-quality.json` 和 `evidence/quality-sample-hashes.json` 放到脚本旁的运行副本中。已完成的 `*.accepted.json` 是归档证据，新的运行门槛应由新回执生成。

离线评分以冻结评估源和 Bubblewrap 为依赖，入口在 `score_quality.py`。首遍答卷可以从保留的测量产物导出并按 `task_id` 核对工作负载。GSM8K 的历史数值审计复用 [`release.sdar_gsm.audit_numeric`](../../sdar_gsm/audit_numeric.py)。归档的公开聚合校验无需 GPU，评测机应从保留的测量产物和既有评分环境读入原始输出。

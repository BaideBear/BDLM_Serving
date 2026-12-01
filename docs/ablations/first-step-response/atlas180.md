# 180 题预算响应图册

[下载并离线打开 HTML](tpf-response-180.html)。两模型各 180 题，每题走原生 `B`、FlowBlock W2 和随机非 `2B` 三条母路径。图册展示 `MU/UD/MD` 状态分布、`2B` 合法性与实际开块、沿母路径逐步扫描的曲线，以及按题留出的拟合误差。题单、随机种子和采样验收见[扩题协议](../../response-extension.md)。

- **单步结果**：`Y` 是这一决策实际完成的 MASK→token 数；`F` 是生成 forward 数，含生成期 decoder 与 encoder。每决策的进展是 `Y`，每 forward 的进展是 `Y/F`。历史交付曲线的分子 `dN` 另有含义，不与 `Y` 混用。
- **双块预算**：`k=1` 表示可以新开后块，或后块已经开且本轮可算。`2B` 的拟合只使用同一状态下实测 `B` 和 `2B` 的配对。按头块 `M/U/D` 在同模型全池检索，不按母路径或阶段硬切；近邻不足时向该档池均值回退。完整公式和新题留出误差见图册。
- **适用范围**：这是单步观测和离线预测，不是新的整请求质量成绩、运行时选档验证或 GPU 吞吐测试。[固定算法的 90 题成绩](../../../experiments/t2t/serving_slots/ordered_p/fixed_request_v1_results/README.md)单独保留。

## 从归档复算

在仓库根目录运行以下脚本。原始轨迹留在归档机；导出器逐文件校验哈希，只输出状态计数、各预算的 `M2T/F/Q/dN`、归档来源标签等数值资料，不导出 token ID、答卷或 KV。

```bash
# 分别在对应归档机运行，INDEX 指向该机的 index-180.json。
python3 -m tools.response_atlas180.export "$LLADA_INDEX" \
  a69be8496244f7fbfe4eb0f2c18cc6380fa67580291051a1471cca1a151fe766 > llada21.json
python3 -m tools.response_atlas180.export "$GEMMA_INDEX" \
  a90ddb595f59dd41273b7bf6e970a576257b587fba385596f29d150c4b5dcb65 > gemma.json

# 在分析环境运行（需要 NumPy）。EXPORT_DIR 包含上述两份数值导出。
python3 -m tools.response_atlas180.analyze "$EXPORT_DIR" > report-data.json
python3 -m tools.response_atlas180.build report-data.json \
  docs/ablations/first-step-response/tpf-response-180.html --check
```

去掉 `--check` 可重新生成单文件图册，无需 GPU 或模型权重。用于复算的完整逐状态导出不提交到 Git；发布的 HTML 内嵌汇总和所选轨迹的数值。

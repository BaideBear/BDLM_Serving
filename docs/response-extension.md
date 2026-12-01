# Q 预算响应采样：MBPP / MMLU 扩题

扩题用于增加响应状态覆盖，不重新挑选已有题，也不改固定 Request 算法。新队列的题目编号为 90–179；原 90 题保留原身份和题号，原 30 题仍是原队列的子集。

合并后的[180 题状态分布、合法 2B 探针、真实轨迹与留出回测](ablations/first-step-response/atlas180.md)单独发布，不并入固定 Request 的质量成绩。

## 题池与随机抽样

| 新队列 | 总体 | 抽取数 | 随机种子 |
|---|---:|---:|---:|
| MMLU 作者发布的全部 `test` 学科文件 | 14,042 | 60 | `20261201` |
| MBPP 作者发布的 `sanitized` 测试题（原始题号 11–510） | 257 | 30 | `20261202` |

MMLU 将 57 个学科按文件名排序，每个文件按 CSV 原行序，合并后逐题等概率、均匀无放回抽取。不做学科配额，不依据长度、正确率或抽样结果重抽。固定题单中的 60 题实际覆盖 29 个学科。MBPP 按来源题号排序后同样做无放回抽样。两模型共用同一冻结题单。题单随机与每题推理种子分开，后者仍采用 `17000 + index` 和原随机母路径的抽档逻辑。

[冻结清单](../benchmarks/response_extension/manifest.json)记录来源、文件 SHA-256、题号、抽样顺序和题面哈希。原题面及评分材料不提交。使用 `python -m bdlm_serving.evaluation.response_extension --mmlu <作者原始tar> --mbpp <固定修订json> --out <samples.json>` 可重新生成并逐字节校验。

## 运行和验收

每题仍沿原生 B、原始 FlowBlock W2、随机非 2B 三条母路径，直至 EOS 或 cap（LLaDA 512；Gemma 1024）。在同一个已结算缓存状态下评估 `B/8, B/4, B/2, B`；2B 仅在原执行器合法时加入。候选扫描维持原共享 KV 和打包规则。M2T 表示本次决策实际从未解码变为已解码的 token 数；提交量 `dN` 单列，不用来替代 M2T。MBPP 跑隔离断言程序；MMLU 按单一选项比对。

LLaDA 在 A800 2/3 上真跑、不占卡，数据只在 tmpfs 短暂驻留，逐题转 n32。Gemma 在 n164 H800 0/4 上跑，沿用 holder 交接，正式产物留在 n164。两模型各以同一 MBPP 和 MMLU 试题完成三路试跑，通过验收才放行剩余题；合格轨迹计入正式数据，不重复采。

`tools.response_extension_index` 复用原始协议验收器，确认每个状态关联原始 token/位图、合法动作及 F/Q 账单。合并时逐个核对旧归档 SHA-256，要求每模型 180 个题目 × 三条路径恰好各一次，并保留 `frozen90` / `extension90` 标签。合并以索引链接旧、新轨迹，不修改或复制旧轨迹。

| 模型 | 本批结果根（最终索引 `index-180.json`） |
|---|---|
| LLaDA 2.1 | `n32:/data1/gx/BDLM_Serving/results/response-extension-20261201/` |
| DiffusionGemma | `n164:/data1/project_data/gx-erqw-20261123/results/response-extension-20261201/` |

初次 LLaDA 试跑检测到部署目录的旧 `llada_probe_round.py` 曾把一个只算头块的分支标成 Q64。换回正式归档对应的修订后重跑，试跑六条轨迹均通过；未把初次试跑计入任何统计。Gemma 的原生和 W2 试跑同时通过未观测的原始执行器逐 token、F/Q 对照。

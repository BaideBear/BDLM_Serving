# Q 预算–TPF 曲线采样总览

[状态分布与单块逐轮实测图册](state-atlas/index.html) · [PDF 图册](state-atlas/tpf-state-atlas.pdf)

2026-12-01 完成验收。每个模型使用同一套冻结 90 题，每题跑原生 B、原始 FlowBlock W2、随机四档三条母路径。共 **540 条完整母路径、23,368 个决策点、99,620 个单步预算分支**。其中原 30 题贡献 **180 条母路径、8,191 个决策点、34,819 个预算分支**，已包含在全 90 题统计中。

## 每道题怎么采

1. **原生 B**按模型原生方式推进。**FlowBlock W2**按原始两槽执行器的开块与收尾规则推进。**随机路径**在每次外部决策独立等概率选择 B/8、B/4、B/2、B，分开管理路径抽档和模型采样的随机源。三条路径均运行到 EOS 或生成上限。
2. 母路径每完成一次决策，先结清必要的写回、验证、提交与晋升。只要还能继续生成，就以当前物理头块为起点扫描预算。换块后的起点记录新头块。prefill 后的初始状态和请求终态均未额外设点。
3. 同一结算状态在 GPU 上复用母路径的历史 KV，各候选隔离可写状态和 RNG，分别执行一次外部决策。每个点测四个常规档，仅当原始开块门控允许新开后块或已有可算后块时额外测 2B。按物理 Q 形状打包，区分每个候选的逻辑调用、批次实际调用与 padding 行。候选执行完成后丢弃状态，母路径继续推进。

完整的动作定义与计费约定见[采样协议](../../request-q-response-sampling.md)。

## 采到多少

每行均为 90 条母路径。TPF 为该母路径跑到 EOS 或 cap 的逐请求均值。决策点、预算分支和 2B 列均为候选采样的账单。

| 模型 | 母路径 | EOS / cap | 正确数 | 母路径 TPF | 决策点 | 预算分支 | 合法 2B |
|---|---|---:|---:|---:|---:|---:|---:|
| LLaDA 2.1，cap 512 | 原生 Q32 | 70 / 20 | 65/90 | 5.685 | 4,465 | 18,893 | 1,033 |
| | FlowBlock W2 | 72 / 18 | 67/90 | 9.651 | 3,591 | 15,617 | 1,253 |
| | 随机 Q4/8/16/32 | 70 / 20 | 62/90 | 3.342 | 9,813 | 42,886 | 3,634 |
| DiffusionGemma，cap 1024 | 原生 Q256 | 88 / 2 | 83/90 | 25.510 | 1,216 | 4,916 | 52 |
| | FlowBlock W2 | 87 / 3 | 83/90 | 25.441 | 1,217 | 4,928 | 60 |
| | 随机 Q32/64/128/256 | 88 / 2 | 83/90 | 10.400 | 3,066 | 12,380 | 116 |

| 模型 | 常规档 | 每个常规档的观测数（全 90 / 原 30） | 2B 观测数（全 90 / 原 30） | 三路径分支合计（全 90 / 原 30） |
|---|---|---:|---:|---:|
| LLaDA 2.1 | Q4、8、16、32 | 17,869 / 6,373 | Q64：5,920 / 1,996 | 77,396 / 27,488 |
| DiffusionGemma | Q32、64、128、256 | 5,499 / 1,818 | Q512：228 / 59 | 22,224 / 7,331 |

原 30 题的逐路径质量、TPF、采样量及运行耗时见[完整运行记录](../../response90-collection-r2.md)。

## 状态覆盖

| 全 90 题 | 仅头块可算、无后块 | 可新开后块 | 后块已驻留且可算 | 后块已驻留但暂停 | 命中合法 2B 的不同题数 |
|---|---:|---:|---:|---:|---:|
| LLaDA 2.1 | 11,949 | 4,667 | 1,253 | 0 | 90/90 |
| DiffusionGemma | 5,172 | 168 | 60 | 99 | 62/90 |

按头块与可选后块的 M/U/D、有效长度和开块状态做粗分组。M 是未解位置数，U 是 KV 未建立行数，D 是 KV 已建立但需刷新的行数。状态计数来自结算后快照，与全局步号无关。

| 范围 | LLaDA：原生 + W2 → 加入随机 | Gemma：原生 + W2 → 加入随机 |
|---|---:|---:|
| 全部状态格 | 97 → 162（26 格只有一道题） | 22 → 60（6 格只有一道题） |
| 仅 2B 合法的状态格 | 66 → 108（23 格只有一道题） | 9 → 13（3 格只有一道题） |

Gemma 的 Q512 只覆盖 **4.15%** 的决策点，28 道题的三条路径均未出现合法时刻。LLaDA 的 Q64 覆盖 **33.13%**。图表提供观测点数和不同题数，未命中格在查询中保留为空。预测误差按整题留出，同一题的所有路径一起留出。

## 记录与复算

- **每个状态。** 保存头块和驻留后块的原始 token ID、位置与有效长度、合法档位、状态指纹，以及执行器可观测的 accepted、dirty、eligible、initialized 位图。位图字段保留未知标记。块记录用变更位置增量、位图差分和重复帧标记压缩，可逐步无损还原。两模型的块记录分别占 579,407 和 2,517,093 字节，统计范围仅含编码后的块记录。[块记录编码](../../../experiments/t2t/serving_slots/response90/block_tape.py)
- **每个候选与终点。** 每档保存本步实际交付的非特殊 token 数 dN、M2T/T2T、实算 decoder Q 和生成 forward 数。Gemma 另计生成期 encoder F/Q。母路径另存完整输出与评分。曲线用本步 `dN / 生成 F`，因此仍需按完整请求实测切档后的总 TPF 与质量。Gemma 的 228 个 Q512 比较中当步 dN 和 F 均与 Q256 相同，后块 M2T 的差异可另行分析。[当步曲线](README.md) · [头块与后块进展](block-progress.md) · [整请求切档对照](gemma-switch.md)
- **归档。** LLaDA 在 A800 2、3 上采样，每 30 秒按题封口增量转 n32，目标与源哈希相符后清理 A800 副本。Gemma 在 n164 H800 0、4 上采样，原始结果留在 n164。两地 270+270 份正式文件均逐文件校验，Gemma 的四份正式分片清单也通过校验。[正式版本、分片路径与 SHA-256](../../response90-collection-r2.md)

| 模型 | 归档机与结果根 `ROOT` | 校验清单 `INDEX`，相对 `ROOT` |
|---|---|---|
| LLaDA 2.1 | `n32:/data1/gx/BDLM_Serving/results` | `response90-llada-uniform-fullgate-r3/analysis/llada-three-paths-final-270.sha256` |
| DiffusionGemma | `n164:/data1/project_data/gx-erqw-20261123/results` | `response90-collection-analysis/gemma-three-paths-final-270.sha256` |

在对应归档机的仓库根运行 `python3 -m tools.response90_empirical MODEL "$ROOT" "$ROOT/$INDEX"`，`MODEL` 取 `llada21` 或 `gemma`。程序会核验输入哈希并把汇总与正式回执逐档对账。线上仓库已提供重绘入口和汇总 CSV。[全 90 图](full90.png) · [原 30 图](original30.png) · [重绘命令](README.md#复核与再绘图) · [按题留出](question-holdout.md)

## 图册复算

在对应归档机运行 `python3 -m tools.response90_state_atlas MODEL "$ROOT" "$ROOT/$INDEX"` 可导出绘图所需的计数和题 0 轨迹数值。从冻结题 0 的第一个完整生成块取全 MASK 第 0 帧，随后在每个前态先扫描合法预算、再以固定 B 推进一步。收尾后停止追踪。单块补采的启动器均退出 0，n164 的 H0 与 H4 均恢复占卡。两份数值回执分别来自 n164 结果根的 `response90-gemma-block-atlas-1201-H0/raw/manifest.json` 和 `response90-llada-switch-block-atlas-r2-1201-H4/raw/manifest.json`，独立于 90 题母路径总数。

图册的预算曲线使用本轮 M2T 总量，2B 将两个参与计算的块合计。候选的 M2T 按动作前头块和后块状态分组。收尾验证或纯写回的前态仍属于旧头块，完成旧块提交后的下一个决策读取新头块状态。已有 `FirstStepCurve` 的主输出和早期曲线采用本步交付 `dN/F`。

在仓库根运行 `python3 -m tools.plot_response90_state_atlas docs/ablations/first-step-response/state-atlas` 可重绘 PNG 与 PDF。脚本读取图册目录内的数值 JSON。[全量汇总器](../../../tools/response90_state_atlas.py) · [单块运行器](../../../tools/response90_block_trace.py) · [绘图脚本](../../../tools/plot_response90_state_atlas.py)

第 12 图来自两模型已封存的随机预算母路径。限定同一个物理块从全 MASK、`U=B` 开始，取 U 单调降至 0 且下降轮数最多的片段。平局依次取最短片段、题号和块起始位置。每次转移按下一份状态回执确定实际使用的 Q，图内各档 M2T 来自转移前的实测探针。示例独立展示逐轮初始化阶段，样本计数已包含在全 90 题里。用 `python3 -m tools.response90_partial_kv_trace MODEL "$ROOT" "$ROOT/$INDEX"` 生成每个模型的 `*-partial-kv.json`。[逐轮图](state-atlas/index.html#partial-kv) · [提取脚本](../../../tools/response90_partial_kv_trace.py)

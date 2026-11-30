# 冻结 90 题单步采样：运行身份与验收

每个模型 90 题、每题 3 条独立母路径，共 540 条。只有母路径跑到 EOS 或上限；每个非终态上的候选只算一次**外部决策**，该决策必需的多次调用全部计费。`dN` 是该决策实际提交的非特殊 token 数，不是 M2T、T2T 或已接受行的数量，也不是完整后缀的 TPF。

| 模型与位置 | 原生 B | 随机非 2B | 原始 FlowBlock W2 |
|---|---|---|---|
| LLaDA 2.1，A800 2/3，cap 512 | A2 | A3 | A2 原生释放后先验证与无观测源逐 token 和实际 F/Q 的一致性，通过才启动 |
| DiffusionGemma，n164 H800 0/4，cap 1024 | H4 | H0 | H4 原生 90 题正常收尾后启动；未开始的任务不计为完成 |

**归档边界。** LLaDA 正式分片在 `n32:/data1/gx/BDLM_Serving/results/response90-formal-20261130`；只读 `native/`、`uniform/` 和 `flow2/`，不读 `receipts/`。Gemma 的下列分片位于 `n164:/data1/project_data/gx-erqw-20261123/results/`。`*.partial`、`*.error` 以及带 `INVALIDATED.json` 的目录不计数。记录位置不代表任务已结束。

A800 转存每 30 秒扫描一次；正式分片按题、按路径写出 `end` 后才搬。n32 先验 SHA-256、再无覆盖发布；源端再次验 SHA-256 后才清理。同名不同内容放入隔离目录，不进入正式统计。2026-12-01 单独清理了 29 份已停用的试跑文件：23 份已收尾，6 份没有终止记录。n32 上的 `transfer-manifests/retired-a800-20261130T172431Z.sha256` 可逐文件复核；未收尾的旧文件留在 `receipts/interrupted-a800/`，不是仍在写入的正式文件。Mac 仅作 SSH 流式中转。

| Gemma 路径 | 本轮结果目录 |
|---|---|
| 原生 | `response90-gemma-prod-native-r2-H4-20261130T170945Z/raw` |
| 随机 | `response90-gemma-prod-uniform-v2-H0-20261130T170903Z/raw` |
| W2 接续目标 | `response90-gemma-prod-w2-r2-H4-20261130T171338Z/raw` |

**为什么隔离旧批次。** 旧 Gemma 随机入口反转了“没有已接受 EOS”条件，且漏计无后续决策的终止调用。旧原生入口没有在每个请求调用 `generate` 前重置登记的随机种子。保留原文件用于诊断；不能用它们填补正式矩阵。在新路径中，`U` 是本上下文没有物理 KV 的行，`D` 是有物理 KV 但需刷新的行，`H` 是有物理 KV 且无需刷新的行；三者不重叠。没有物理 KV 但有写回义务的位置另存位图，不能重复计入 `D`。

**实卡验收示例，不是 90 题成绩。** H4 原生第 0 题（种子 17000）与独立、无观测的原生生成逐 token 一致，输出摘要 `b32af44334c94527eb6955b55542e1935e85272a7e2b6223e6cbc38bc70b788b`。两者生成期 decoder 为 16 F / 4096 Q，encoder 为 1 F / 256 Q；校验运行单列，不计入母路径。正式请求的 15 个决策点含 61 个预算分支，均有 `dN`。H0 随机第 0 题的 33 个非终态决策含 133 个分支；第 18 个（索引从 0 开始）是唯一可开后块的状态：本轮新接受 57、此前未接受 57，无已接受 EOS，有后块空间。该请求到 EOS 共 34 decoder F / 4463 Q，非终态锚点合计 4207 Q，剩余 256 Q 是终止步骤。

**复核。** 先按注册题号、种子、cap 和路径核对终点，再按每个状态核对合法档位、块内 token 位图、候选账单和共享物理调用。`tools.response90_summary --require-complete` 仅对显式提供的模型验收；两台归档主机均须覆盖各自 270 条。上述单题对照只证明该题与对应源一致，不证明所有状态数值等价，也不代表质量或速度优势。

**LLaDA 原生母路径上的 Q64 修订（12 月 1 日）。** 首批原生 90 题共有 4,465 个锚点和 1,185 个标为 Q64 的候选。按有效生成行检查，927 个刷新分支只投影头块，258 个确实投影双块。另查到 202 个锚点在前一状态已无 MASK 的同头单次推理后仍保留开块信号；这个计数不限于给出 Q64 的锚点，不能与 927 相加。涉及全部 90 题，因此旧 `native/` 整组不用于正式五档汇总。文件与既有 checksum 保留，`native/INVALIDATED.json` 是读取端标记，不表示原生母轨迹作废。补采目标为 `n32:/data1/gx/BDLM_Serving/results/response90-llada-native-joint-r3/native/`。对照时要把原归档根和本修订根一同传给汇总器，按题去重；目录已建立或数据已传输均不等于验收。用 `python3 -m tools.response90_joint_census <目录>` 可在归档机上复查分支统计。

**LLaDA W2 首题同源验收。** A2 使用原始 `FlowBlockControl(W=2)` 与加观测的同一执行器，冻结题 0、seed 17000。相同 prompt 和 EOS 裁剪下，输出逐 token 一致；两侧都是 41 次母路径 forward、2,624 个物理 Q，prefill 单列。观测端另用了 40 次候选批 forward、8,342 个含 padding 的物理 Q，不计入母路径。完整回执在 n32 原归档根的 `receipts/w2-stock-parity-v3/task00.json`，SHA-256 为 `cda99329d46fd3fb06b2bfd540baaa3da0b0c9404a31b504263276ab96c16a31`。先前另一执行器的比对不作为此处的验收依据。

**随机路径的开块信号如何校验。** 正式目标是同一更新前状态上的整块参考信号。旧版本只在未获得全部 MASK 的置信度时复算参考；即使观察到所有 MASK，只要其它行没有重新投影，就不能证明注意力上下文相同。旧随机路径仍保留，不作经过完整门控校验的五档数据。用 `python3 -m tools.response90_gate_census <uniform目录>` 统计需要复查的状态。`uncertified_sparse` 表示上下文不足以认证，**不代表**开块判定翻转。

修订 `full_pre_head_v1` 在头块未晋升、后块可新开且更新前 MASK 非空时，只有本轮投影覆盖全部有效头块行、且观察到全部 MASK 才直接复用置信度；否则在未改写的前态上独立计算整块参考，显式登记观察所用 F/Q 和耗时，不计入母路径。前态 MASK 为空时比值为零，不额外调用模型。稀疏判定本身完整时，同时保留它与参考的判定；新批次可直接统计 `paired_sparse` 与 `measured_flips`。输出到独立归档根 `n32:/data1/gx/BDLM_Serving/results/response90-llada-uniform-fullgate-r3/`。最终 LLaDA 汇总同时提供旧根、原生修订根和随机修订根，排除旧根中已标记的两条路径。原生修订另用 `python3 -m tools.response90_native_pair <旧native目录> <新native目录> --require-complete` 检查同题种子、每次决策的块内 token 与位图、状态、母路径账单、终点及输出哈希；不把预计应该改变的门控或探针计入母路径差异。

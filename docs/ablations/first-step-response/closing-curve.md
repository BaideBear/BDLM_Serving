# 已知下一步要写回还是验证，能否预测增加 Q 的即时收益？

![相同冻结决策点上的四对相邻预算：已用欠账量的曲线，与再使用实际收尾动作的曲线](closing-curve.png)

**比较什么。** 对同一个请求前态，分别给两个合法档位，各执行一次外部决策。标签是高档减低档的 `r = 本步不可逆交付的非特殊 token 数 / (decoder F + 生成期 encoder F)`。旧方法使用后块状态、头块阶段和待更新行数 `D`；新方法只在能从已有状态推导出下一步动作时改变估计。每次留出整道题的三条路径，训练和评估均先题内平均、再按题等权。所有合格决策点都进入新旧方法的比较，不只在收尾子集算分。这 90 题此前用于开发，不是独立确认集。

| 模型 | 升档 | 配对前态 | 旧 MAE | 新 MAE | 逐题误差降低 / 持平 / 增加 |
|---|---:|---:|---:|---:|---:|
| LLaDA 2.1 | 4→8 | 17,869 | 1.136 | 0.584 | 88 / 2 / 0 |
| | 8→16 | 17,869 | 1.041 | 0.563 | 85 / 5 / 0 |
| | 16→32 | 17,869 | 1.810 | 1.548 | 83 / 7 / 0 |
| | 32→64 | 5,920 | 0.543 | 0.543 | 0 / 90 / 0 |
| DiffusionGemma | 32→64 | 5,499 | 2.305 | 1.602 | 81 / 0 / 9 |
| | 64→128 | 5,499 | 4.580 | 2.868 | 81 / 0 / 9 |
| | 128→256 | 5,499 | 8.635 | 5.913 | 79 / 0 / 11 |
| | 256→512 | 228 | 0 | 0 | 0 / 62 / 0 |

对 LLaDA Q16→32，原 30 题与新增 60 题分别为 `1.657→1.455` 和 `1.886→1.595`；Gemma Q128→256 分别为 `8.241→5.249` 和 `8.832→6.245`。单档绝对值和相邻档增益是不同目标；例如 Gemma 单档 Q512 的 MAE `1.730→1.726`，但按题仅 9 题改善、38 题变差，不能称为稳健改进。全五档、分母路径和分题集的表：[LLaDA](llada21-closing-scores.csv)、[Gemma](gemma-closing-scores.csv)。

## LLaDA：写回最后一行是否会交付整块？

只对冻结控制器的**普通、单头块、无 MASK、KV 全部已初始化、存在欠账、没有待结算 EOS 或生成区 EOS** 的 `q≤B` 推断。令 `N` 为该块有效生成区里非特殊 ID 的数量，排除 prompt 行。一次纯写回的 `decoder F=1`、实算 `Q=min(q,D)`、`dN=N` 当且仅当 `q≥D`，否则 `dN=0`。例如欠 7 行时，Q8 和 Q16 都只投影 7 行，交付相同，并非小档省了 8 行计算。

在 1,155 个前态，四档共 4,620 个 GPU 分支的 Q、F、无采样、M2T/T2T 和交付均逐项相符。该范围只出现在随机母路径。原生和 W2 桥接在无 MASK 的前态重新采样，不能按同一公式推断。接口接收的是决策前的动作意图，不是路径名称或本轮回执。2B、驻留后块、EOS 结算和不能确定的动作退回原估计。

## Gemma：预算能验证到哪一行？

头块全部 accepted 后，令 `c` 为本块已验证的前缀长度，`S` 为头块待写的全部行（暖债与冷债的并集）。对 `q≤B`，若 `|S|>q`，本步只还债；否则取最大的 `e≤B` 使 `|S ∪ [c,e)| ≤ q`。区间与债务重叠的行只算一次。`e=c` 是纯写回；`c<e<B` 是部分验证，只有 `e≥q` 才检查已验证前缀中的 EOS；`e=B` 是整块验证。合法的 2B 投影两整块，但只验证头块 `[c,B)`。仅预测未完成、非 rebuild 的已结算前态。完整验证仍可能因 EOS、特殊 token 或 encoder 提交而有不同的 `dN/F`。

真实请求直接读 `cursor`。旧归档未单列它：原生/W2 导入时明确置零；随机母路径按**已经执行完的母动作**推进游标，换块或采样刚使头块全接受时归零。不读取本步候选的 `verify_range` 来算游标；它只用来事后验收。509 个前态的四个常规档，加上其中 102 个合法的 2B 分支，共 2,138 个分支，所推断的验证范围、decoder Q/F 和无编辑均与回执相符。Q32 其中有 258 个状态能证明交付为零；不把其他未完成的验证一概当零。

确定的交付量直接使用公式。其余已知验证类型的分支按训练题的相同动作估计平均即时交付率；配对估计使用两个动作的组合作为键，不把不同条件分组的均值强行相减。至少需要 8 道其他题，否则退回旧曲线；不把无证据当零。没有将题号、母路径名、全程步号、候选 logits 或交付结果作为统计预测量。

## 在线查询与复算

```python
from pathlib import Path
from bdlm_serving.methods.t2t.first_step_curve import FirstStepCurve

d = Path("docs/ablations/first-step-response")
curve = FirstStepCurve("gemma", d/"gemma.csv", debt_csv=d/"gemma-debt-cells.csv",
                       close_csv=d/"gemma-closing-cells.csv")
x = curve.query_closing(
    head=dict(valid=256, M=0, U=0, D=0), tail=None, open_legal=False,
    tail_usable=False, terminal=False, settled=True,
    work_state=dict(warm_dirty=0, cold_dirty=0, cursor=224, rebuild=False))
# Q32 projects 32 rows and covers [224,256); delivery is an estimate, not exactly 256.
```

`rate` 和 `paired_delta` 各自标出 `exact`、`close_cell`、`debt_fallback` 或 `unsupported`；`plans` 的 `decoder_q` 是实际 decoder 行估计，不含 encoder 操作。LLaDA 不需要训练新表，`work_state` 的字段和行位图见[代码](../../../bdlm_serving/methods/t2t/closing_curve.py)和[用例](../../../tests/test_response90_closing_curve.py)。接口不选档，也不改变采样器。

[审计脚本](../../../tools/response90_closing_curve.py)在原始轨迹所在主机运行。`ROOT`、`INDEX` 见[封存清单](../../response90-collection-r2.md)。脚本核验输入哈希和 90 题覆盖，并要求每个分组复现旧曲线的留题误差后才输出新表。

```sh
python3 -m tools.response90_closing_curve llada21 "$ROOT" "$INDEX" \
  docs/ablations/first-step-response/llada21-debt-scores.csv "$NEW_DIR" \
  --eos 156892 --special 156891 156892 156893 156895
python3 -m tools.response90_closing_curve gemma "$ROOT" "$INDEX" \
  docs/ablations/first-step-response/gemma-debt-scores.csv "$NEW_DIR"
python3 -m tools.plot_response90_debt_curve docs/ablations/first-step-response \
  docs/ablations/first-step-response/closing-curve.png --closing
```

**边界。** 本实验复用实测 GPU 分支，不新增生成或质量分。估计器可用于比较当前一步，但它看不到尚未兑现的块内进展。在 228 个 Gemma 合法 2B 状态中，升档即时交付增益均为零，不等于投影后块没有后续用途。检验预算路径必须另做整请求、同题、匹配实算 Q 的质量与 TPF 对照。

"""Render the diagnostic appendix from the archived (non-inference) summaries."""
import json
from html import escape


def appendix(folder, evidence_url):
    def read(name):
        return json.loads((folder / f"gemma-q128-{name}.json").read_text())

    flips, back, proj = (read(k) for k in ("flip6", "backend-summary", "projection-summary"))
    a, h, v = flips["all90"]
    total = back["matched_default_rows_per_lane"]
    arms = back["disagreement_total"]
    titles = {"default": "各自默认", "math": "仅统一 attention：SDPA math",
              "fallback": "仅统一 MoE：逐专家计算", "both": "两项同时统一"}
    bars = "".join(f'<li><span>{titles[k]}</span><span class="qtrack" aria-hidden="true">'
                   f'<i style="width:{n/total:.8%}"></i></span><b>{n}/{total}</b></li>'
                   for k in titles for n in [arms[k]])
    checkpoints = "".join(
        f'<div><span>{label}</span><strong>{n}<small>/90</small></strong><p>{note}</p></div>'
        for label,n,note in (("A800 · 原算法 S",a,"PyTorch 2.6.0 · CUDA 构建 12.4"),
                             ("H800 · 原算法 S",h,f"同一 S 源码，换运行环境：少答对 {a-h} 题"),
                             ("H800 · Fixed Request v1",v,f"保持 H800 及软件栈：再少答对 {h-v} 题")))
    rows = "".join(f'<tr><th scope="row">#{r["index"]} · {escape(r["task_id"])}</th>'
                   + "".join(f'<td>{"对" if r[k] else "错"}</td>' for k in ("A800_S","H800_S","H800_v1"))
                   + f'<td>{r["first_forward_top1_mismatches"]}/128</td></tr>' for r in flips["rows"])
    sameq = proj["pair_top1_diff"]
    within = [proj["lanes"][gpu]["within_lane_changed_top1"] for gpu in ("A800","H800")]
    case29 = next(r for r in flips["rows"] if r["index"] == 29)
    block = case29["first_block"]
    return f'''<section class="chapter qdiag" id="gemma-q128-attribution" aria-labelledby="qdiag-title">
<div class="sectitle"><b>附录</b><h2 id="qdiag-title">Gemma Q128：区分运行环境与收尾策略对得分的影响</h2></div>
<p class="intro">在同一批冻结的 90 题上固定预算 Q=128、前缀刷新份额 p=1/4。先保持原算法 S 不变，只换运行环境；再保持 H800 环境不变，比较 S 与正式版。两次比较均无错转对的题目。</p>
<div class="qstages" aria-label="三个完整评测端点的正确题数">{checkpoints}</div>
<p class="decision"><strong>如何解读</strong>评估算法改动，应比较同环境的 {h}/90 与 {v}/90。前五题是跨环境翻转；GPU、PyTorch 和 CUDA 同时改变，不能把这五题单独归因给 H800。</p>
<h3>1. 保持算法不变，分别统一 attention 和 MoE 的实现</h3>
<p>用相同输入、种子和物理 Q 行重放六道翻转题。比较首次 decoder forward 在<strong>采样前</strong>选出的首选 token（top‑1）。每题 128 个位置，共 {total} 个；下图是两台机器预测不同的位置数，不是正确率。</p>
<figure class="qplot"><figcaption>跨环境首轮 top‑1 不同的位置数（每行满刻度 = {total}）</figcaption><ul>{bars}</ul></figure>
<p>同一张 H800 只切换 MoE 矩阵乘法实现，就有 {back["same_lane_difference_from_default"]["H0"]["fallback"]}/{total} 个预测改变；同一张 A800 本来就走逐专家路径，切换后为 0/{total}。软件路径足以影响预测，但两项都统一也不能消除跨机差异。</p>
<h3>2. 第 24 题：只替换 encoder 第一层的 Q 投影</h3>
<p>两台机器实际传给 <code>Y = XWᵀ</code> 的输入和权重逐位一致，无偏置；GPU profiler 记录到不同的 BF16 矩阵乘法内核。同卡重复调用可逐位复现。跨机的 {proj["n"]:,} 个输出元素中有 <strong>{proj["unequal_native"]} 个不同</strong>，其中 {proj["one_bf16_step"]} 个只差一个相邻 BF16 可表示值。</p>
<div class="scrolltable"><table><caption>保持其余网络不变，比较跨机首轮预测</caption><thead><tr><th scope="col">第一层 Q 投影交给后续网络的值</th><th scope="col">top‑1 不同的位置</th></tr></thead><tbody>
<tr><th scope="row">两边各自的默认 BF16 输出</th><td>{sameq["default"]}/128</td></tr>
<tr><th scope="row">各自用 FP64 计算，再舍入至 BF16；替换张量逐位相同</th><td>{sameq["fixed_q"]}/128</td></tr></tbody></table></div>
<p>与各自未替换时相比，A800 有 {within[0]}/128 个首选 token 改变，H800 有 {within[1]}/128 个改变。这证明该层的细小扰动能传到预测，但只对齐这一层仍不足以解释全部差异。{sameq["default"]} 到 {sameq["fixed_q"]} 是净变化，不是识别出了六个特定位置，更不是六道错题。</p>
<h3>3. 第 29 题：同一张 H800，只改变末次写回与验证的分组</h3>
<p>在 HumanEval/163 上，前 24 轮的计算记录相同。从第 25 轮（tick 24）开始，一组先写回 3 行再分两次验证；另一组将这 3 行与首批验证合并，再做两次验证。两组都覆盖全部待验证位置，第一块的这一段也都是三次调用。</p>
<p>第一块交付的 256 个 token 只有位置 251（从 0 计数）不同：<code>␠If</code> 变为 <code>␠Wait</code>（␠ 表示空格）。整题 forward 从 {block["S_f"]} 次变为 {block["fused_f"]} 次；后续自然语言进入被评分代码，触发 <code>SyntaxError</code>。这道题的失分可在不换 GPU 时由收尾融合单独复现。</p>
<details><summary>查看六题逐题对照及证据边界</summary><div class="scrolltable"><table><caption>正确性按原评分器；最右列只比较同一 S 在 A800 与 H800 上的首轮预测</caption><thead><tr><th scope="col">冻结编号 · 任务</th><th scope="col">A800 S</th><th scope="col">H800 S</th><th scope="col">H800 v1</th><th scope="col">top‑1 不同</th></tr></thead><tbody>{rows}</tbody></table></div>
<p>这六题因得分翻转而选取，不代表其余 84 题。90 题得分来自完整评测；锁定后端和替换投影只测首轮，没有产生新的整题质量分，也未证明五题都由第一层投影导致。</p></details>
<div class="refs"><a href="{evidence_url}">逐题报告、算子名称与复算脚本 ↗</a></div></section>'''

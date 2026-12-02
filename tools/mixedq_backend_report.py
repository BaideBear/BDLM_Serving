"""Build the offline decision report from compact receipts; no external assets."""
import csv
import json
from collections import defaultdict
from pathlib import Path

DOC = Path(__file__).resolve().parents[1]/"docs"/"mixedq"
NAMES = dict(flashinfer_fa2="FA2", sgl_fa3="FA3", flashinfer_unified="Unified",
             optimus_original="Optimus", optimus_native_ragged_paged="Optimus", sglang_triton="Triton")


def table(headers, body):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{h}</th>' for h in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{c}</td>' for c in r)+'</tr>' for r in body)
            +'</tbody></table></div>')


def pivot(rows, suite, mode):
    grid = defaultdict(dict)
    for r in rows:
        if r["suite"] == suite and r["shape"] == mode:
            grid[(int(r["prefix"]), int(r["n"]), int(r["S"]))][NAMES[r["backend"]]] = r
    names = [b for b in ("FA2", "FA3", "Unified", "Optimus", "Triton") if any(b in v for v in grid.values())]
    output = []
    for key, vals in sorted(grid.items()):
        win = min(vals, key=lambda b: float(vals[b]["median_us"]))
        cells = []
        for b in names:
            s = f'{float(vals[b]["median_us"]):.2f} <small>/ {float(vals[b]["p95_us"]):.2f}</small>'
            cells.append(f'<b>{s}</b>' if b == win else s)
        output.append([*key, *cells])
    return table(["前缀", "请求数", "总 Q", *names], output)


def gemma_candidate_table(rows):
    chosen = [r for r in rows if r["prefix"] == "512" and r["candidate"] == "flashinfer_fa2"
              and r["status"] == "measured"]
    if not chosen:
        return ""
    grid = defaultdict(dict)
    for r in chosen:
        grid[r["shape"]][r["backend"]] = r
    order = ("flashinfer_fa2", "sglang_triton", "optimus_native_ragged_paged")
    return table(["形状", "总 Q", *(NAMES[b] for b in order)],
                 [[shape, refs[order[0]]["S"],
                   *(f'{float(refs[b]["median_us"]):.2f} / {float(refs[b]["p95_us"]):.2f}' for b in order)]
                  for shape, refs in grid.items()])


def build(rows, candidates, uniform, pairs):
    p = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H800 混合 Q 推理：attention 后端怎么选</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#242b30;margin:0;background:white}
main{max-width:1180px;margin:auto;padding:32px 24px 72px}header{border-bottom:2px solid #283038;padding-bottom:12px}
h1{font-size:30px;line-height:1.2}h2{font-size:21px;border-top:1px solid #cad1d4;padding-top:20px;margin-top:32px}h3{font-size:16px}
nav,a,b{color:#006c5d}nav a{display:inline-block;margin-right:18px}small,.note{color:#57646b}small{font-size:12px}
.scroll{overflow-x:auto}table{border-collapse:collapse;min-width:540px;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #e4e7e9;padding:6px 9px}th{background:#f0f3f2}td:first-child,th:first-child{text-align:left}
p{max-width:93ch}summary{cursor:pointer;color:#006c5d}input,select{padding:6px;font:inherit}label{display:inline-block;margin:3px 8px 6px 0}
.key{font-weight:650;color:#804523}.chart{display:grid;grid-template-columns:145px 1fr 1fr;gap:6px 12px;align-items:center;max-width:850px}
.bar{background:#eef1f2;position:relative;height:25px}.bar i{display:block;height:100%;background:#abd6ca}.bar.alt i{background:#e6c8a4}
.bar span{position:absolute;left:5px;top:0;font-variant-numeric:tabular-nums;color:#19252b}
@media(max-width:600px){main{padding:18px 12px}.chart{grid-template-columns:90px 1fr 1fr;gap:4px}.bar{font-size:12px}}
</style><main><header><div class="note">系统实测 · n164 / H800 PCIe · BF16 · 2026-12-02</div>
<h1>混合 Q 推理该选哪个 attention 后端？</h1>
<nav><a href="#llada">LLaDA</a><a href="#gemma">DiffusionGemma</a><a href="#wall">整请求</a><a href="#detail">逐形状数据</a></nav></header>
<p><strong>LLaDA 优先验证 FA2 的大批整模型表现。</strong> 短请求上 FA2 与 Unified 相差约 1 ms，长题在不同后端上的实际 forward 数差异更大。</p>
<p><strong>Gemma 按层验证现有后端。</strong> Sliding 保留 FA2 和 FA3。Full 先验证整页可表示的 Optimus，并用 Triton 覆盖合法但页形状不兼容的输入。五请求压力测试中，混合组批减少了 forward 次数，墙钟仍长于串行。</p>
<p class="note">n 是这一轮请求数；S 是同一批实际计算的 Q 行数。延迟越小越好。同 S 不等于同工作量：
改变前缀、可见 KV 或是否开启后块，都会改变工作量。单位在每张表单独给出。以下数据均为本项目 GPU 实测，不是理论估算。</p>
<h2 id="llada">LLaDA 2.1-mini：长前缀和大 batch 优先 FA2</h2>
<h3>只计 attention：5 个后端用相同输入，能快多少？</h3>
<p>每四个请求的实际 Q 是 [32,16,8,8]；均匀对照是 [16,16,16,16]。每个请求看前缀加当前 32 行。
固定页布局、总 Q、可见 QK 对数；后端和均匀/混合臂随机交错，各预热 50 次、采 200 次。含输出创建，不含 KV 写回或建表。
表中为混合臂的<strong>中位数 / P95（µs）</strong>，粗体为当行最低中位数。</p>""",pivot(rows,"five-backend","mixed"),
    """<h3>连同本层 KV 写回：较轻负载时结论会变吗？</h3>
<p>这是另一套测试，经 SGLang RadixAttention，含本层 KV 写回、读和输出；不含投影、建表、MoE 或采样。
同样的混合形状，30 次预热、100 次计时。四个后端分进程测试，不能用上表减本表来估算写回成本。
Optimus 没参加这一矩阵。单位仍是中位数 / P95（µs）。</p>""",pivot(rows,"srt-layer","mixed"),
    """<p>Unified 在 9 个混合形状中有 6 个的中位数最低；FA2 拿到了另外 3 个，其中包括前缀 2048 的 n16 和 n32。
尾延迟也值得看：前缀 128、n16 下 Unified 的中位数为 53.78 µs，P95 却为 115.33 µs。不要只用中位数拟合一个自动切换阈值。</p>
<h3>同样多的 Q，分布越偏是否越慢？</h3>
<p>n384、前缀 512、S6144：均匀臂为 384×Q16；混合臂按 Q4/8/16/32 分别给 218/1/1/164 个请求。
四种次序下，FA2 的配对中位惩罚是 +12.2%～+15.1%，Optimus 是 +3.4%～+5.7%。
但 FA2 的混合绝对耗时仍为 330.11～338.59 µs，明显短于 Optimus 的 674.61～687.28 µs。
n192、前缀 2048、S3072 的五种直方图，FA2 的混合中位数为 483.31～516.99 µs，Optimus 为 759.55～855.14 µs。</p>
<p>合法 Q64 读后块时，前缀 512、n384、S6144 的两种直方图、共七种有序形状中，FA2 为 320.37～369.41 µs，
Optimus 为 661.18～724.62 µs。含 Q64 的混合臂与均匀 Q16 臂读取的 KV 字节、QK 对数不同，故不报“混合惩罚”。
逐排列均匀端、混合端和严格比较标识见下方明细。</p>
<h2 id="gemma">DiffusionGemma：同样是 Q512，拆成什么 batch 才是关键</h2>
<p>新增两组单层测试：sliding 层（H800-0，16 Q 头 / 8 KV 头，维度 256）与 full 层（H800-4，16 / 2，维度 512）。
每层测 3 个前缀 × 9 个 batch 形状。每个格子的两个后端在同卡同进程、同一输入上随机交错；20 次预热、各 100 次计时。
输入是合成 BF16 Q/K/V，当前 256 行 canvas 的 KV 均已驻留；两后端均与同可见集合的 FP32 算子核对。这不是首轮真实生成或任务质量测试。</p>
<p>Full 层读取前缀和当前 256 行；sliding 层读取最近 min(前缀,1023) 个 encoder KV 加 256 行。
Optimus 读对齐、预先建好的 32 行物理页。计入输出，不计页重排、建表、投影或写回。
这里不包含逐请求 Q512 的双块情形；表中 S512 指的是<strong>整批</strong> Q512。</p>
<h3>图：full 层把相同的 S512 拆给不同请求（前缀 512）</h3>
<div class="chart"><strong>形状</strong><strong>Triton · µs</strong><strong>Optimus · µs</strong>"""]
    resident = {(r["layer"],r["prefix"],r["shape"],NAMES[r["backend"]]):r for r in rows if r["suite"]=="gemma-resident"}
    shape_names = [("n2_q256","2 × Q256"), ("n4_q128","4 × Q128"), ("n8_q64","8 × Q64"),
                   ("n8_mixed","8 个，偏斜"), ("n16_q32","16 × Q32")]
    for code, label in shape_names:
        p.append(f"<span>{label}</span>")
        for b in ("Triton","Optimus"):
            t = float(resident["full","512",code,b]["median_us"])
            p.append(f'<div class="bar {"alt" if b=="Optimus" else ""}"><i style="width:{t/9:.2f}%"></i><span>{t:.2f}</span></div>')
    p.append("""</div><p>两列使用同一线性刻度，越短越快。「8 个，偏斜」指 1×Q256 + 1×Q64 + 6×Q32。
对比两个 n8 行，连请求数、总 Q、可见 KV 和 QK 对数都没变，Triton 仍从 311.04 增至 840.56 µs，Optimus 则从 208.03 变为 211.10 µs。</p>
<h3>同一组偏斜 8 请求，在两种层上拉长前缀</h3>""")
    gt = []
    for l in ("sliding","full"):
        for pre in ("64","512","2048"):
            a,b = (resident[l,pre,"n8_mixed",k] for k in ("Triton","Optimus"))
            gt.append([l, pre, a["visible_K"], *[f'{float(v["median_us"]):.2f} / {float(v["p95_us"]):.2f}' for v in (a,b)],
                       f'{float(a["median_us"])/float(b["median_us"]):.2f}×'])
    p.append(table(["层型","前缀","每行可见 KV","Triton P50 / P95 (µs)","Optimus P50 / P95 (µs)","中位数之比 T/O"],gt))
    p.append("""<p>在 27 个 full 形状中，Optimus 有 22 个的中位数更低；在 27 个 sliding 形状中为 16 个。这不是线上流量加权胜率。
例如 sliding、前缀 512、2×Q256 时 Triton 84.90 µs，比 Optimus 112.53 µs 快。短提示冷启动时已有另一组证据：
单请求、19 个前缀 token、首轮 Q32/64/128/256，从真实模型抽出 Q/K/V，Triton 在八个层与 Q 组合上均快于 Optimus；
其 KV 只包括前缀与本轮已建行。</p>
<h3>Sliding 层候选对照（前缀 512，P50 / P95 µs）</h3>
<p>FA2 在同进程对照的 27 个格子全部是最低中位数。FA3 在另一轮对照中有 26/27 个格子最低，Unified 在第三轮有 1/27。
各轮的共同对照是 Triton 与 Optimus。下表只用 FA2 的同进程回执，FA2 与 FA3 的直接配对仍待验证。</p>""",)
    p.append(gemma_candidate_table(candidates))
    p.append("""<p>Full 层维度 512 的首次执行点（前缀 64、1×Q32）中，FA3 的 binding 拒绝 head dimension 512，FlashInfer FA2 报 MMA 配置错误，Unified 报 persistent paged attention 参数错误。其余 full 形状在这三轮均未执行。</p>
<h3>五档均匀 batch 的算子边界</h3>
<p>Sliding FA2 在前缀 512 和 2048 两个扫描均完成每档 14 个请求数，最大实测为 128×Q512，P50 分别是 5.17 / 8.10 ms。Full Optimus 在前缀 512 的上边界是 127×Q512，P50 为 26.55 ms。
128×Q512 两次均报 CUDA launch 错误。相同 H800 上 Triton 的 128×Q512 成功，P50 38.81 ms。
每请求 Q512 分两组，各 256 行，后块额外可见本块 KV。</p>
<p>这些数字对应已驻留 KV 的单层算子。完整 decoder 的可行批量还受权重、KV pool、logits 和临时张量影响。<a href="h800-capacity.md">五档拐点与边界证据</a></p>
<h3>高负载下固定总 Q 与 KV 工作量</h3>
<p>128 请求、总 Q16,384。均匀为 128×Q128。混合臂使用同一个升序直方图。
每个层型的两个后端同卡同进程，50 对交错。下表是单层 P50（ms）。</p>""")
    selected_pairs = [r for r in pairs if r["shape"] == "n128_q128_head_only_0_ascending"]
    p.append(table(["前缀", "层", "后端", "混合 Q 直方图", "均匀 P50", "混合 P50", "配对混/均"],
                   [[r["prefix"], r["layer"], NAMES[r["backend"]], r["mixed_hist"],
                     f'{float(r["uniform_p50_us"])/1000:.3f}', f'{float(r["mixed_p50_us"])/1000:.3f}',
                     f'{float(r["strict_mix_over_uniform"]):.3f}'] for r in selected_pairs]))
    p.append("""<p>前缀 512 的 102 个严格配对形状中，full 层自身混/均的中位数 / P95 为 Optimus 1.005 / 1.021、Triton 1.958 / 3.847。
Sliding 层 FA2 为 1.000 / 1.007、FA3 为 1.084 / 1.334。FA3 的均匀底座在一些大批形状更快，所以上表中它的混合绝对延迟仍低于 FA2。
Full 层前缀延长到 2048 后，Optimus 为 1.001 / 1.005，Triton 为 1.984 / 3.920。
每份扫描另有 105 个带 Q512 的形状会增加后块 KV，CSV 提供每臂绝对延迟和实际工作量。</p>
<h2 id="wall">整模型和整请求：kernel 优势还剩多少？</h2>""")
    f = [r for r in rows if r["suite"]=="full-forward" and r["shape"]=="mixed"]
    p.append(table(["LLaDA 完整 forward，4 请求 / S64 / 可见 KV32","中位数 (ms)","P95 (ms)"],
                   [[NAMES[r["backend"]],f'{float(r["median_us"])/1000:.3f}',f'{float(r["p95_us"])/1000:.3f}'] for r in sorted(f,key=lambda r:float(r["median_us"]))]))
    p.append("""<p>这个小 forward 上，最快的 Unified 比 Triton 省 0.605 ms（4.75%）。两条 Q8/Q16 真实短题、相同输出和计算轨迹：
10 对交错重复中 Unified 每次都先结束，中位 163.89 ms 对 Triton 166.78 ms，仅省 1.73%。
另一次 FA2 对 Unified 的 10 对交错重复中，两题轨迹和输出也一致，墙钟中位数 165.74 对 164.75 ms，Unified 快 6/10 对。
用冻结策略再跑同一个枚举长题，Q64 的 Triton、Unified、FA2 分别用 6、58、66 次 forward。</p>
<p>Gemma 的五条请求从入场到完成，混合和串行都用 Triton，输出 token ID 全同。混合用 19 次 decoder 调用 / 6,705 行，
两次墙钟 5.852、9.570 s；串行 49 次 / 7,035 行，两次为 3.386、3.395 s。</p>
<p>另一张 H800 的分层路由把 sliding 换为 FA3，full 沿用 Triton。混合 19 次 / 7,739 行，两次为 3.792、6.255 s。串行 51 次 / 7,220 行，两次为 3.436、3.430 s。
五题中三题逐 token 一致，另外两题只差最后一个 token（ID 106 对 ID 1）。两次运行分别用不同 GPU，不能从中计算换后端的净加速。</p>
<p>H800-0 的同卡复跑，full 固定 Triton。Sliding 改为 FA2，混合两次 4.419、5.277 s，串行 3.274、3.282 s。
Triton 对照的混合为 5.507、7.635 s，串行为 3.427、3.429 s。两路由的实际 forward 与 Q 不同。
<a href="gemma-reference.md#按层切换-attention-后端">完整账单和逐 token 比较</a></p>
<p>独立的一次 Nsight Systems 带标记采集：混合 / 串行的 runner 主机区间为 2.193 / 4.009 s，采样函数主机区间为 5.353 / 0.167 s；
GPU kernel 执行区间并集为 1.524 / 1.993 s。这是<strong>包含等待的区间</strong>，不是纯 CPU 时间或 attention 时间；
按主机线程关联 CUDA API 后，混合采样区间内的 13 次 cudaMalloc 占 5.155 s。下一步需要确认触发分配的张量和驱动等待来源。</p>
<h2>下一步怎么选</h2>
<ol><li><strong>LLaDA：</strong>将 FA2 与 Unified 的整请求 A/B 扩至长前缀和较大 batch，保留 Q64 后块。
对同一轨迹先比整步，再让请求自由生成到 EOS，同时记录 F、实算 Q、质量和墙钟。FA3 在五后端矩阵的两个 n16 点最快，保留为参考。</li>
<li><strong>Gemma：</strong>先打通 full 层、页布局可直接表示的 Optimus，一次只换这一层型。测建表、实际 KV 写回、碎页/空洞回退的比例与耗时；
对不兼容地址保留 Triton，不能靠计时外的 gather 掩盖成本。同步单独拆解 sampler 的等待，在同一 cohort 分别只改 attention、只改 sampler。</li>
<li><strong>验收缺口。</strong> 补齐 Gemma 同卡的真实请求速度、完整 decoder 高负载、冻结题集质量，以及两模型的 Roofline 计数器。FlashAttention-4 和 Flex 暂无可比速度。</li></ol>
<h2 id="detail">逐形状明细</h2><p><a href="backend-load.csv" download>初版 354 行 CSV</a> · <a href="gemma-candidate-load.csv">Gemma 候选和失败 CSV</a> ·
<a href="gemma-uniform-attention.csv">Gemma 五档均匀容量 CSV</a> · <a href="gemma-matched-attention.csv">Gemma 配对 CSV</a> ·
<a href="h800-capacity.csv">原生均匀容量 CSV</a> ·
<a href="uniform-q-cost.png">均匀总 Q 与整步耗时图</a>。CSV 含采样次数、可见 QK 对数（如有）、配对比、回执和 SHA-256。
下表时间统一为 µs；Q 行/秒不是生成 token/s。P95 为形状内第 ⌈0.95N⌉ 个样本，只有中位数的旧回执留空。</p>
<label>实验 <select id="suite"></select></label><label>后端 <select id="backend"></select></label><label>形状 / 前缀 <input id="query" type="search" placeholder="例如 n8_mixed"></label><span id="count"></span>
<div class="scroll"><table><thead><tr><th>模型 / 层</th><th>后端</th><th>前缀</th><th>n</th><th>S</th><th>每请求 Q×个数</th><th>形状 / 排列</th><th>可见 KV</th><th>P50 µs</th><th>P95 µs</th><th>混/均配对比</th></tr></thead><tbody id="body"></tbody></table></div>
<p class="note">原始 CUDA event、trace 和大张量不落本机。回执根目录为 n164:/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/。比较计时不改变冻结的 Request 算法。</p></main>""")
    compact = [[r["suite"],NAMES[r["backend"]],r["model"]+" / "+r["layer"],r["prefix"],r["n"],r["S"],r["Q_hist"],
                r["shape"]+(" / "+r["order"] if r["order"] else ""),r["visible_K"],
                *(f'{float(r[k]):.2f}' if r[k] else "—" for k in ("median_us","p95_us")),
                f'{float(r["strict_mix_over_uniform"]):.4f}' if r["strict_mix_over_uniform"] else "—"] for r in rows]
    for r in candidates + uniform:
        suite = f'gemma-candidate-{r["candidate"]}' if "candidate" in r else "gemma-uniform"
        shape = r["shape"] if r["status"] == "measured" else r["shape"] + " / " + r["status"]
        compact.append([suite, NAMES[r["backend"]], "DiffusionGemma / " + r["layer"], r["prefix"],
                        r["n"], r["S"], r.get("Q_hist") or (f'{r["q"]}x{r["n"]}' if r.get("q") else "—"),
                        shape, r["visible_K"],
                        *(f'{float(r[k]):.2f}' if r[k] else "—" for k in ("median_us", "p95_us")), "—"])
    for r in pairs:
        for arm in ("uniform", "mixed"):
            compact.append(["gemma-paired", NAMES[r["backend"]], "DiffusionGemma / " + r["layer"],
                            r["prefix"], r["n"], r["S"], r[f"{arm}_hist"],
                            f'{r["shape"]} / {arm} / {r["match"]}', r[f"{arm}_rows_by_visible_k"],
                            *(f'{float(r[f"{arm}_{p}_us"]):.2f}' for p in ("p50", "p95")),
                            r["strict_mix_over_uniform"] if arm == "mixed" else "—"])
    p.append('<script type="application/json" id="data">'+json.dumps(compact,ensure_ascii=False).replace("<","\\u003c")+'</script>')
    p.append("""<script>
const rows=JSON.parse(document.querySelector('#data').textContent);
const titles={'five-backend':'LLaDA · 五后端纯 attention','srt-layer':'LLaDA · 含 KV 写回','skew-grid':'LLaDA · 大 batch 与排列','full-forward':'LLaDA · 完整 forward','short-requests':'LLaDA · 真实短请求','gemma-resident':'Gemma · 驻留 KV','gemma-cold-input':'Gemma · 真实首轮输入','live-cohort':'Gemma · 五请求墙钟'};
Object.assign(titles, {'gemma-candidate-flashinfer_fa2':'Gemma · FA2 候选对照',
  'gemma-candidate-sgl_fa3':'Gemma · FA3 候选对照','gemma-candidate-flashinfer_unified':'Gemma · Unified 候选对照',
  'gemma-uniform':'Gemma · 五档均匀算子','gemma-paired':'Gemma · 严格配对与真实双块'});
const el=id=>document.getElementById(id);
for(const [v,t] of Object.entries(titles))el('suite').add(new Option(t,v));
el('backend').add(new Option('全部',''));for(const b of [...new Set(rows.map(r=>r[1]))].sort())el('backend').add(new Option(b,b));
function draw(){const f=rows.filter(r=>r[0]===el('suite').value&&(!el('backend').value||r[1]===el('backend').value)&&r.slice(2,9).join(' ').toLowerCase().includes(el('query').value.trim().toLowerCase()));
el('count').textContent=f.length+' 条';const frag=document.createDocumentFragment();for(const r of f){const tr=document.createElement('tr');for(const k of [2,1,3,4,5,6,7,8,9,10,11]){const td=document.createElement('td');td.textContent=r[k]||'—';tr.append(td)}frag.append(tr)}el('body').replaceChildren(frag)}
for(const name of ['suite','backend','query'])el(name).addEventListener('input',draw);draw();</script></html>""")
    return "\n".join(p)


if __name__ == "__main__":
    def read(name):
        with (DOC/name).open() as fp:
            return list(csv.DictReader(fp))

    (DOC/"backend-load.html").write_text(build(read("backend-load.csv"), read("gemma-candidate-load.csv"),
                                              read("gemma-uniform-attention.csv"),
                                              read("gemma-matched-attention.csv")), encoding="utf-8")

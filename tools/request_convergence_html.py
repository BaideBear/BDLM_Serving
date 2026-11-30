"""Build one offline, reproducible decision report from the published evidence."""
import argparse
import csv
import io
import json
import math
import subprocess
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/ablations/request-convergence.html"
REV = "3860f6c348501e56000ee38dc33389d46b2c91db"
REPO = "https://github.com/BaideBear/BDLM_Serving/blob/" + REV + "/"
BASE = "experiments/t2t/serving_slots/"
ORDER = BASE + "ordered_p/"
INDEX = "docs/ablations/core-metrics.csv"
FLOW = "experiments/flowblock-prefix/summary.csv"
HIST = BASE + "controls/block-history90-matrix.csv"
MASK = BASE + "controls/offer_mask_inventory_pairs.csv"
USE = ORDER + "selected-prefix-use.json"
RELEASE = ORDER + "fixed_request_v1_results/README.md"
PLAN = ORDER + "fixed-request-v1.md"
CORES = ORDER + "paired_results/README.md"
TYPES = ("正确题数", "宏 TPF", "Token efficiency")
COLS = ("#006c66", "#a94b2b", "#4765a2", "#845297", "#596257")
P = "ordered_parent_matrix"
L, G = "llada21", "gemma"
QS = {L:(4,8,16,32,64), G:(32,64,128,256,512)}
MODELS = {L:"LLaDA 2.1", G:"DiffusionGemma"}


def source(path):
    return subprocess.check_output(["git","show",f"{REV}:{path}"], cwd=ROOT).decode()


def records(path):
    return list(csv.DictReader(io.StringIO(source(path))))


def metrics(row, keys=("correct", "macro_TPF", "decoder_TE_fraction")):
    return (int(row[keys[0]]), float(row[keys[1]]), 100*float(row[keys[2]]))


def num(v, mi, custom=False):
    if v is None:
        return "—"
    if custom == "前缀 T2T 次数":
        return f"{v:.0f}"
    if custom:
        return f"{v:.2f}%"
    return f"{v:.0f}" if mi == 0 else f"{v:.3f}" if mi == 1 else f"{v:.2f}%"


def axis(v, precision):
    return f"{v:.{precision}f}".rstrip("0").rstrip(".") if precision else f"{v:.0f}"


def intervals(values, integral):
    low, high = min(values), max(values)
    d = high-low or (2 if integral else max(abs(high)*.1, .1))
    rough = d/3.4
    mag = 10**math.floor(math.log10(rough))
    step = next(a*mag for a in (1,2,2.5,5,10) if a*mag >= rough)
    if integral:
        step = max(1, math.ceil(step))
    lo = max(0,math.floor((low-.035*d)/step)*step)
    hi = math.ceil((high+.035*d)/step)*step
    if hi <= lo:
        hi = lo+step
    return lo, hi, [lo+i*step for i in range(round((hi-lo)/step)+1)]


def series(label, values, dashed=False):
    return (label, list(values), dashed)


def link(path, text):
    return f'<a href="{REPO}{path}">{escape(text)} ↗</a>'


def symbol(i, x, y, color, tip):
    x, y = round(x,2), round(y,2)
    common = f'stroke="{color}" stroke-width="2.3" fill="white"'
    if i % 4 == 0:
        item = f'<circle cx="{x}" cy="{y}" r="4.5" {common}/>'
    elif i % 4 == 1:
        item = f'<rect x="{x-3.9}" y="{y-3.9}" width="7.8" height="7.8" {common}/>'
    elif i % 4 == 2:
        item = f'<path d="M{x} {y-5}l5 5-5 5-5-5Z" {common}/>'
    else:
        item = f'<path d="M{x} {y-5.1}l5 8.8h-10Z" {common}/>'
    return f'<g><title>{escape(tip)}</title>{item}</g>'


def svg(xs, arms, mi, unit, custom, cohort_size):
    width, height = 470, 178
    left, right, top, bottom = 47, width-26, 15, height-30
    vals = [v[mi] for _,rs,_ in arms for v in rs if v is not None]
    counts = mi==0 and not custom
    integer = counts or custom == "前缀 T2T 次数"
    lo,hi,ticks = intervals(vals, integer)
    if counts and hi > cohort_size:
        hi = cohort_size
        ticks = [t for t in ticks if t < hi]+[hi]
    prec = 0 if integer else 3
    yy = lambda v: bottom-(bottom-top)*(v-lo)/(hi-lo)
    xx = lambda i: (left+right)/2 if len(xs)==1 else left+(right-left)*i/(len(xs)-1)
    elems = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(unit)}；具体值见紧邻数据表" xmlns="http://www.w3.org/2000/svg">']
    for tick in ticks:
        y = yy(tick)
        elems.append(f'<path class="grid" d="M{left} {y:.2f}H{right}"/><text x="{left-7}" y="{y+4:.2f}" text-anchor="end">{axis(tick,prec)}</text>')
    for i,label in enumerate(xs):
        elems.append(f'<text x="{xx(i):.2f}" y="{height-8}" text-anchor="middle">{escape(str(label))}</text>')
    points = []
    for i,(name, rows, dash) in enumerate(arms):
        color=COLS[i]
        prev=False
        parts=[]
        for j,r in enumerate(rows):
            if r is None:
                prev=False
                continue
            x,y = xx(j),yy(r[mi])
            parts.append(f'{"L" if prev else "M"}{x:.2f} {y:.2f}')
            prev=True
            points.append(symbol(i,x,y,color,f"{name} · {xs[j]}：{num(r[mi],mi,custom)}"))
        style = 'stroke-dasharray="6 4"' if dash else ""
        elems.append(f'<path d="{" ".join(parts)}" fill="none" stroke="{color}" stroke-width="2.4" {style}/>')
    return "".join(elems+points+["</svg>"])


class Report:
    def __init__(self):
        self.db={(r["series"],r["model"],int(r["q"]),r["arm"],r["cohort"]):metrics(r)
                 for r in records(INDEX)}
        self.figures=0
        self.parts=[]
        self.nav=[]

    def point(self, model, q, arm, family=P, cohort="all90"):
        return self.db[family,model,q,arm,cohort]

    def over(self, model, qs, arm, family=P):
        return [self.point(model,q,arm,family) for q in qs]

    def fig(self, title, note, xs, arms, default=0, n=90, custom=None, xname="预算 Q"):
        assert arms and all(len(a[1])==len(xs) for a in arms)
        self.figures+=1
        fid=f"f{self.figures}"
        names = (custom,) if custom else TYPES
        out=[f'<figure id="{fid}"><div class="fhead"><small>FIG. {self.figures:02}</small><h3>{escape(title)}</h3></div>']
        buttons=[]; panes=[]
        for mi,name in enumerate(names):
            tag=f"{fid}m{mi}"
            out.append(f'<input class="m m{mi}" id="{tag}" type="radio" name="{fid}" aria-label="{escape(title)}：{name}" {"checked" if mi==default else ""}>')
            buttons.append(f'<label class="l{mi}" for="{tag}">{name}</label>')
            unit=custom or (f"正确题数 / {n}", "TPF · token / forward", "Token efficiency · %")[mi]
            part=[f'<div class="pane p{mi}"><div class="unit">{escape(unit)}</div>',svg(xs,arms,mi,unit,custom,n)]
            part.append(f'<div class="scrolltable"><table><caption class="sr">{escape(title)} · {name}</caption><thead><tr><th scope="col">{escape(xname)}</th>')
            part.extend(f'<th scope="col">{escape(str(x))}</th>' for x in xs)
            part.append('</tr></thead><tbody>')
            for i,(lab, values,dash) in enumerate(arms):
                klass=" dash" if dash else ""
                part.append(f'<tr><th scope="row"><i class="sw{klass}" style="--sw:{COLS[i]}"></i>{escape(lab)}</th>')
                part.extend(f'<td>{num(v[mi],mi,custom) if v is not None else "—"}</td>' for v in values)
                part.append('</tr>')
            part.append('</tbody></table></div></div>')
            panes.append("".join(part))
        return "".join(out+['<div class="switch">',"".join(buttons),'</div>',*panes,
                          f'<figcaption>{escape(note)}</figcaption></figure>'])

    def chapter(self, slug, menu, title, intro, figs, decision, sources):
        n=len(self.nav)+1
        self.nav.append((slug,menu))
        self.parts.append(f'<section class="chapter" id="{slug}"><div class="sectitle"><b>{n:02}</b><h2>{escape(title)}</h2></div>'
                          f'<p class="intro">{escape(intro)}</p><div class="plots">{"".join(figs)}</div>'
                          f'<p class="decision"><strong>决策</strong>{escape(decision)}</p><div class="refs">证据　{"　·　".join(sources)}</div></section>')

    def build(self):
        def go(*a,**kw):
            return self.fig(*a,**kw)
        core=lambda title:link(INDEX,title)
        def panel(m, qs, arms):
            return [series(label,self.over(m,qs,arm),dash) for label,arm,dash in arms]
        # Curves are compared only within their source protocol and cohort.
        flow={r["policy"]:metrics(r,("correct","tpf","efficiency")) for r in records(FLOW)
              if r["model"]==L and r["dataset"]=="all"}
        hist={(r["method"],int(r["setting"])):metrics(r,("correct","macro_tpf","token_efficiency"))
              for r in records(HIST) if r["model"]==G and r["cohort"]=="all90"
              and r["method"] in ("ibs","block_history")}
        a=go("LLaDA 2.1：块内连续前缀不再算 Q","冻结 30 题；W 是 FlowBlock 同时活动的块窗口，不是 Q 预算。此历史实验 TE 按实际请求 Q 行计算。", [2,3,4],
             [series("原版 FlowBlock",[flow[f"flow_w{w}"] for w in (2,3,4)],True),
              series("停算前缀 Q",[flow[f"prefix_w{w}"] for w in (2,3,4)])],n=30,xname="窗口 W")
        b=go("Gemma：只限制哪些行读取历史 KV","冻结 90 题；C 限制读历史的行，不限制 B×B 的物理投影。IBS 是同批原版名义窗口，不是后文的硬限额 IBS。",QS[G],
             [series("块内全算",[hist["block_history",q] for q in QS[G]]),
              series("Optimus IBS",[hist["ibs",q] for q in QS[G]],True)],xname="历史行上限 C")
        self.chapter("problem","预算用在哪里","少算前缀，与算对位置，不是一件事",
                     "最初试了两种相反的简化。LLaDA 在 FlowBlock 中保留前缀 KV、停算对应 Q，W2/3/4 分别少答对 4、2、3 题。Gemma 保留整块计算、只稀疏读取历史，又在 C32 得到 30/90，远低于同批 IBS 的 78/90。两张图的预算和样本都不同，不可横向相减。",
                     [a,b],"不把“去掉已解位置”或“全算当前块”当作所有档位的默认答案。下一步改问：哪些行必须更新，余下位置如何分给 MASK 和已解前缀？",
                     [link(FLOW,"30 题原始数表"),link(BASE+"BLOCK_HISTORY_FIGURES.md","块内全算研究及计数口径")])

        live="earlier_live_profile"
        a=go("LLaDA：分档策略有效，但不是一条规则","Live Profile：Q4/8 移动头块窗口，Q16 在已付费 MASK 上采样，Q32 接受前沿，Q64 接受重复提议。此图是完整方法比较，不是只改选位。",QS[L],
             [series("早期 Request",self.over(L,QS[L],"Request",live),True),series("Live Profile",self.over(L,QS[L],"Live profile",live))])
        order_src=BASE+"controls/shared-request/mask-order-h0.json"
        pts=json.loads(source(order_src))["points"]
        b=go("固定名额，只换 MASK 的顺序","每个点是同卡 3 题小探针，不是 90 题结果。相同前态只改候选排序，全请求路径可以随之分叉。",["未驻留优先","最左未解优先"],
             [series(f'{"LLaDA" if x["model"]==L else "Gemma"} Q{x["offer"]}',[metrics(x["arms"][k],("correct","macro_TPF","pooled_TE")) for k in ("cold_first","left_first")]) for x in pts],default=1,n=3,xname="MASK 排序")
        self.chapter("frontier","从分档到统一规则","保留按位置推进，不保留每档一种策略",
                     "Live Profile 提示预算花在哪些位置，比只看 Q 大小更重要。但它在不同预算使用不同采样规则。单独的顺序探针显示，保持名额不变、先算最左未解 MASK，四个配置的 TPF 都升；样本太少，不能当作质量定论。",
                     [a,b],"固定按物理顺序选 MASK、从本块连续前缀的右缘选刷新行。它们是共同算法的约束；不声称右缘对随机或最旧位置全面最优。之后只在这个执行框架内比较阈值、比例和开块。",
                     [link(BASE+"controls/fixed-request-comparison/ablations.md","Live Profile 及各档路径"),link(order_src,"同卡选位探针"),link("experiments/t2t/prefix_window/README.md","右缘、随机、最旧位置")])

        ths=["0.8","0.85","0.9"]
        a=go("LLaDA：同一阈值能否覆盖三个预算？","单块前沿窗、可选前缀 p=0、编辑阈值固定。每条线是一档固定预算，每点 90 题。",[".80",".85",".90"],
             [series(f"Q{q}",[self.point(L,q,t,"frontier_mask_threshold") for t in ths]) for q in QS[L][:3]],xname="MASK 阈值")
        b=go("LLaDA：把 MASK 阈值直接放宽到 .50","另一历史执行器；同一条线的两端才是单因素对照。不能从此图接线到左图的 .80/.85。",[".90",".50"],
             [series(f"Q{q}",[self.point(L,q,t,"early_global_mask_threshold") for t in ("0.9","0.5")]) for q in (16,32,64)],xname="MASK 阈值")
        self.chapter("threshold","固定解码阈值","阈值以质量为先，不逐预算挑点",
                     "在可比的三档前沿窗试验里，统一用 .80、.85、.90，分别得到 219、227、224 个正确判定；是同 90 题重复跑三个预算，不是 270 道独立题。另一对照中全局放宽到 .50，三个档的 TPF 都升，却分别丢 13、21、11 题。",
                     [a,b],"LLaDA 固定 MASK→token 阈值 .85；Q8 单档的质量最高点虽是 .90，也不例外切换。token→token 的 .50 是沿用的编辑阈值，未独立扫参。Gemma 仍用自己的采样与验证，不套用 .85/.50。",
                     [link("docs/ablations/thresholds-and-selection.md","阈值、选位与实验边界")])

        ps=("0","1/8","1/4","3/8")
        figs=[go(f"{MODELS[m]}：每个预算扫相同四份额","S 执行器，不提前开块。预算在横轴；每条线固定同一 p。四档曲线仅画到 Q<B。",QS[m][:3],
                 panel(m,QS[m][:3],[(f"p={p}","S p="+p,p=="0") for p in ps])) for m in (L,G)]
        self.chapter("share","选择刷新份额","在还清必刷之后，才给前缀分预算",
                     "普通暖态轮先放入上一轮解码或编辑后必须重算 KV 的位置。剩余 r 行中，当前物理块连续已解前缀的右缘最多占 ⌊p·r⌋；优先按顺序推进 MASK，有未解候选时至少留一席。这里测试的是份额，不是证明右缘在所有选位方式中最优。",
                     figs,"按最差预算的正确数、三档总正确数、相对零份额的 TPF 几何均值、较小 p 依次取舍。LLaDA 选 1/8：Q4 两个配置选位相同，Q8/Q16 各多 1/2 题但 TPF 略低。Gemma 选 1/4：相对零份额三档多 5/3/7 题，TPF 都升；Q32 单档最好是 1/8。逐题留一时，原选项分别保留 83/90 和 87/90 次，不是独立测试集验证。",
                     [core("四份额全表"),link(ORDER+"share-stability.json","选参及留一题复核")])

        use=json.loads(source(USE))
        a=go("实际前缀占比远低于名义 p","横轴用预算占物理块的比例对齐：LLaDA Q4/8/16 对 Gemma Q32/64/128。分母是整条请求实选的所有 decoder Q，含非暖态轮。",["B/8","B/4","B/2"],
             [series(f"{MODELS[m]} · {p}",[(100*use[m][str(q)]["actual_prefix_share"],) for q in QS[m][:3]]) for m,p in ((L,"1/8"),(G,"1/4"))],custom="可选前缀实占比",xname="预算 / B")
        edits=go("被刷新的可选前缀，实际改写了几次 token？","90 题上的编辑次数总和，不是答对题数或编辑概率。Gemma Q64 未记录，两个已知点不连线；LLaDA Q8 的 0 是实测。",["B/8","B/4","B/2"],
             [series(MODELS[m],[None if v is None else (v,) for v in [use[m][str(q)]["prefix_T2T"] for q in QS[m][:3]]]) for m in (L,G)],custom="前缀 T2T 次数",xname="预算 / B")
        b=go("Gemma：固定份额 vs. 用上一轮信号调整","固定对照 Q32 用 1/8，Q64/128 用 1/4；三点是各自同档配对，不是一套统一参数的发布曲线。",QS[G][:3],
             [series("固定对照",[self.point(G,q,p,"confidence_feedback") for q,p in zip(QS[G],("eighth","quarter","quarter"))],True),
              series("动态份额",self.over(G,QS[G][:3],"carry","confidence_feedback"))])
        self.chapter("exposure","实际刷新与反馈","刷了多少，要看实际行；是否编辑，是另一件事",
                     "LLaDA Q8 选了 688 个可选前缀行，没有一次前缀 T2T；Q16 实选 9,010 行，发生 22 次。Gemma Q32/Q128 分别有 264/24 次前缀 T2T，Q64 同版未记录。允许刷新不等于预测到了编辑，也不能把质量变化唯一归因于 KV。",
                     [a,edits,b],"保留每模型一个固定 p，不用上一轮置信信号动态调比例。动态方案在 Gemma Q64 多 1 题，Q32 少 2 题，Q128 少 5 题；不足以替代固定规则。",
                     [link(USE,"实选 Q 与 T2T 计数"),link(BASE+"controls/coverage-profile-search/README.md","动态反馈对照")])

        figs=[go(f"{MODELS[m]}：尾部开下一块划算吗？","S 为不开；L 为尾部另付一次 OPEN32；D 为块边界方案。"+("Gemma Q32 的 D 与 S 同路径，按 S 复用，并非重新运行。" if m==G else ""),QS[m][:3],
                 [series("S 不提前开",self.over(m,QS[m][:3],"S p="+p),True),
                  series("L 尾部开",self.over(m,QS[m][:3],"L (tail OPEN)")),
                  series("D 边界开",[self.point(m,q,"S p="+p if m==G and q==32 else "D (boundary OPEN)") for q in QS[m][:3]])]) for m,p in ((L,"1/8"),(G,"1/4"))]
        figs.append(go("预算恰好一个物理块：完整头块对提前开块","每条线独立比较自身 Q=B 的同卡母版。LLaDA 正确数 79→72、TPF 7.176→6.202；Gemma 同为 84 题，TPF 25.829→23.582。它不是 2B 一次算两整块。",["不开","尾部 OPEN32"],
                       [series(f"{MODELS[m]} Q{q}",[self.point(m,q,arm) for arm in ("S at B","L at B")]) for m,q in ((L,32),(G,256))],xname="后块"))
        self.chapter("open","是否提前开块","尾部有空位，不代表提前建立后块值得",
                     "L 的开块与必要重建都是真实 forward，不能因常规预算相同而免账。对比相同稀疏父版的 S 与 L：LLaDA 的正确数 73/76/77 降到 38/42/50；Gemma 从 83/85/88 变为 83/84/86，TPF 三档都降。D 单列，不把边界操作等同于提前建块。",
                     figs,"Q<B 不提前开；Q=B 的常规轮专注当前块。Q=2B 有合法后块时直接算两个完整块，不再为后块另发 OPEN32。这个结论否决的是此次独立开块的方式，不是否决跨块本身。",
                     [link(CORES,"S/L/D 对照与额外成本"),link("docs/ablations/block-and-mask.md","Q=B、直接 2B 及早期 00/10/11")])

        mask={r["pair"]:r for r in records(MASK) if r["cohort"]=="full90"}
        a=go("跨块可见性：关掩码 → 开掩码","旧 2B 执行器；历史 TE 使用该研究的实际 Q。两条线的绝对 TPF 不可当成跨模型速度对比。",["关","开"],
             [series(name,[metrics(mask[k],(d+"_correct",d+"_macro_tpf",d+"_micro_eff")) for d in ("off","on")])
              for k,name in (("llada-q64-progress80","LLaDA Q64"),("gemma-q512","Gemma Q512"))],xname="块因果掩码")
        b=go("LLaDA Q64：后块是否另做一次低置信保底？","同卡固定双整块。只移除后块的第二次低置信保底；正常过阈值的后块位置仍可写入。",["保留","取消"],
             [series("Q64",[self.point(L,64,a) for a in ("Stock fallback (H)","No second fallback")])],xname="后块二次保底")
        self.chapter("dual","双块如何协作","保留块间因果，不强推后块的低置信答案",
                     "在有真实跨块读取的历史对照中，开掩码后二者 TPF 和 TE 均升，但质量在 LLaDA 多 1 题、Gemma 少 1 题。更强的质量证据来自另一个独立开关：双块 LLaDA 不再给后块第二次低置信保底，62→71 题，7.099→7.619 TPF。",
                     [a,b],"完整 2B 轮保留块内双向、前块不能读后块 KV、后块能读合法前文。不把后块的低置信候选当作必须推进的输出。紧凑 W2 的开块门槛不是 v1 的 MASK 置信阈值。",
                     [link(MASK,"掩码配对账单"),link(CORES,"同卡后块保底实验")])

        a=go("LLaDA：首次纯写回时，再给一次 T2T 机会？","两条线是两个独立配对：Q32 用 H4 单块写回父版；Q64 用最终组合、固定 EOS 开。不要跨线相减。",["不采样","允许编辑"],
             [series("Q32 单块",[self.point(L,32,a) for a in ("Single writeback (H4)","Single post-edit (H4)")]),
              series("Q64 双块",[self.point(L,64,a,"llada_final_eos_writeback") for a in ("paid","combined")])],xname="首个纯写回轮")
        b=go("LLaDA：确认头块 EOS 后停止采样、补齐写回","同题同卡，各小档 90 对。开启后交付 token IDs 不变；这里是收尾专门对照，不用比例扫描的 S 作分母。",QS[L][:3],
             panel(L,QS[L][:3],[("原收尾","S (EOS control)",True),("确认 EOS 再结清","Paid EOS",False)]),default=1)
        c=go("Gemma：末次写回有余量时合并有序验证","p=1/4；各档比较自身同卡对照。Q64/Q128 的融合处理是历史配对结果，不代表正式入口取得相同分数。",QS[G][:3],
             panel(G,QS[G][:3],[("普通收尾","S (EOS control)",True),("合并验证","Fused verify",False)]),default=1)
        self.chapter("close","编辑和收尾","只在实算行上做有证据的编辑和终止",
                     "“已算出 logits，要不要编辑？”与“何时停止？”用不同对照回答。LLaDA 单块写回编辑没有收益；Q64 固定 EOS 后，仅允许首次写回编辑就从 72 到 75 题（4 得 1 失）。LLaDA 小档付费处理 EOS 不改交付，三档 TPF 都升。",
                     [a,b,c],"LLaDA 单块纯写回不采样；双块某块首次合格的纯写回允许 T2T，再次编辑就再次欠账。仅确认头块有序前缀 EOS 才结束。Gemma 仅认实算且按序验证的头块 EOS，允许验证和写回共用一次调用；不是遇到后块草稿 EOS 就停。",
                     [link("docs/ablations/closing-and-sampler.md","EOS、编辑和 Gemma 采样"),link(RELEASE,"最终写回×EOS 配对")])

        figs=[]
        for m in (L,G):
            qs=QS[m]
            ref=lambda q,a:self.point(m,q,a,"reference")
            figs.append(go(f"{MODELS[m]}：固定入口 vs. 同题基线","原生只在 B 有实测，不外推成五档；Flow 只连 W1、W2。名义 2B 的 IBS 仍只更新单块。重合点的独立数值见表。",qs,[
                series("Fixed v1",self.over(m,qs,"Fixed Request v1","release_not_ablation")),
                series("Optimus IBS",[ref(q,"IBS capped" if q!=qs[-1] else "IBS nominal") for q in qs],True),
                series("FlowBlock",[None,None,None,ref(qs[-2],"Flow W1/W2"),ref(qs[-1],"Flow W1/W2")],True),
                series("原生",[None,None,None,ref(qs[-2],"Native"),None],True)]))
        figs.append(go("Gemma：选参成绩不能代替正式成绩","描述性对照；横线连接同一版本的预算点。Q128 没有可证明两份执行器等价的同卡父版对照，不把差值归给某一个开关。",QS[G][:3],[
            series("选参 S · p=1/4",self.over(G,QS[G][:3],"S p=1/4"),True),
            series("正式 Fixed v1",self.over(G,QS[G][:3],"Fixed Request v1","release_not_ablation"))]))
        self.chapter("release","最终十档实测","最后一次比较，只看真正的固定入口",
                     "冻结的是统一的执行逻辑，不是每档分别选出来的最好点。正式结果中，LLaDA Q4/8/16 相对 IBS 质量、TPF、TE 都更高；Gemma 小档相对 IBS 的质量为 +3/0/+3 题，但三个档的 TPF 都低。更大预算不保证更高质量。",
                     figs,"将这版固定为质量优先、开销如实计费的 Request，而不声称十档全面胜出。Gemma Q128 的 88/90 是选参父版，正式版是 82/90、TPF 12.872；现有证据不足以把这 6 题差距归因给某一个开关。原生 Gemma Q256 仍是 85/90、TPF 25.510，高于同分 v1 的 23.792。",
                     [link(RELEASE,"正式 90 题、原 30 / 新 60、实际 Q 与基线"),link(PLAN,"冻结实现与逐请求逻辑")])
        return self.render()

    def render(self):
        nav="".join(f'<a href="#{slug}"><span>{i:02}</span>{name}</a>' for i,(slug,name) in enumerate(self.nav,1))
        body="".join(self.parts)
        verdicts=[
            ("01","确定预算","同一请求全程只取一档 Q，不混档。LLaDA：4/8/16/32/64；Gemma：32/64/128/256/512。"),
            ("02","决定投影范围","Q<B 在当前物理块内稀疏选行；Q=B 常规轮算头块；Q=2B 有合法后块就一次算两整块。不制造无效行，保留块间因果。"),
            ("03","分配暖态余量","先结清解码和编辑产生的必刷 KV，必要时分轮。若还剩 r 行，在当前物理块已解前缀的右缘选至多 ⌊p·r⌋ 行；LLaDA 的 p=1/8，Gemma 的 p=1/4。其余按顺序推进 MASK，有可用 MASK 至少留一行。"),
            ("04","采样、结清、停止","仅实算且合格的行可采样；编辑后重新标为必刷。LLaDA 采用 .85/.50、双块首次合格写回可编辑；Gemma 用有序验证和必要的 encoder 晋升。两者都只认头块已确认的 EOS。")]
        algorithm="".join(f'<li><small>{i}</small><div><strong>{escape(t)}</strong><p>{escape(s)}</p></div></li>' for i,t,s in verdicts)
        template=Path(__file__).with_name("request_convergence.template.html").read_text()
        return template.replace("@@NAV@@",nav).replace("@@CHAPTERS@@",body).replace("@@ALGO@@",algorithm).replace("@@COUNT@@",str(self.figures)).replace("@@INDEX@@",REPO+INDEX).replace("@@PLAN@@",REPO+PLAN)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result=Report().build()
    if parser.parse_args().check:
        if OUT.read_text()!=result:
            raise SystemExit("HTML does not match the frozen sources")
    else:
        OUT.write_text(result)

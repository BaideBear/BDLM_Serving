"""Build one offline, reproducible decision report from the published evidence."""
import argparse
import csv
import io
import json
import math
import subprocess
from html import escape
from pathlib import Path
from tools.request_experiment_designs import DESIGNS
from tools.request_q128_evidence import appendix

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
    def label_margin(v):
        return 5+sum(7 if c.isascii() else 12 for c in str(v))/2
    left, right, top, bottom = max(47,label_margin(xs[0])), width-max(26,label_margin(xs[-1])), 15, height-30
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

    def fig(self, design, xs, arms, default=0, n=90, custom=None, xname="预算 Q"):
        assert arms and all(len(a[1])==len(xs) for a in arms)
        kind,title,aim,scope,diagram,key=DESIGNS[design]
        self.figures+=1
        fid=f"f{self.figures}"
        names = (custom,) if custom else TYPES
        out=[f'<figure id="{fid}" data-design="{design}"><div class="fhead"><small>{self.figures:02} · {kind}</small><h3>{escape(title)}</h3></div>',
             f'<p class="aim">{escape(aim)}</p><div class="operation"><div class="diagram">{diagram}</div><p>{escape(key)}</p></div>',
             f'<p class="scope"><b>比较条件</b>{escape(scope)}</p><div class="readings">实测数据 · {n} 题</div>']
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
        return "".join(out+['<div class="switch">',"".join(buttons),'</div>',*panes,'</figure>'])

    def chapter(self, slug, menu, title, intro, figs, decision, sources):
        n=len(self.nav)+1
        self.nav.append((slug,menu))
        self.parts.append(f'<section class="chapter" id="{slug}"><div class="sectitle"><b>{n:02}</b><h2>{escape(title)}</h2></div>'
                          f'<p class="intro">{escape(intro)}</p><div class="plots">{"".join(figs)}</div>'
                          f'<p class="decision"><strong>定版规则</strong>{escape(decision)}</p><div class="refs">实验记录　{"　·　".join(sources)}</div></section>')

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
        a=go("flow", [2,3,4],
             [series("原版 FlowBlock",[flow[f"flow_w{w}"] for w in (2,3,4)],True),
              series("停算前缀 Q",[flow[f"prefix_w{w}"] for w in (2,3,4)])],n=30,xname="窗口 W")
        b=go("history",QS[G],
             [series("块内全算",[hist["block_history",q] for q in QS[G]]),
              series("Optimus IBS",[hist["ibs",q] for q in QS[G]],True)],xname="历史行上限 C")
        self.chapter("problem","前缀 Q 与历史 KV","块内前缀的 Q 重算与历史 KV 读取",
                     "LLaDA 实验改变本轮投影的位置；Gemma 实验保留整块投影，改变读历史的位置。两项实验的对照组、横轴和题集不同，分别解释。",
                     [a,b],"将上轮 token 已改变、必须更新 KV 的位置与可选刷新位置区分。后续实验在固定 Q 内分配可选刷新和 MASK 名额。",
                     [link(FLOW,"30 题原始数表"),link(BASE+"BLOCK_HISTORY_FIGURES.md","块内全算研究及计数口径")])

        live="earlier_live_profile"
        a=go("profile",QS[L],
             [series("早期 Request",self.over(L,QS[L],"Request",live),True),series("Live Profile",self.over(L,QS[L],"Live profile",live))])
        order_src=BASE+"controls/shared-request/mask-order-h0.json"
        pts=json.loads(source(order_src))["points"]
        b=go("sort",["未驻留优先","最左未解优先"],
             [series(f'{"LLaDA" if x["model"]==L else "Gemma"} Q{x["offer"]}',[metrics(x["arms"][k],("correct","macro_TPF","pooled_TE")) for k in ("cold_first","left_first")]) for x in pts],default=1,n=3,xname="MASK 排序")
        self.chapter("frontier","MASK 选位","如何选择本轮计算的 MASK 位置？",
                     "先比较两套完整请求策略，再固定分配给 MASK 的名额，仅替换位置排序。只有后一项能区分排序本身的影响。",
                     [a,b],"按物理位置从左至右选择 MASK，从当前块连续已解前缀的右缘选择刷新行。右缘是后续消融的固定条件，不是这项排序试验证明的最优位置。",
                     [link(BASE+"controls/fixed-request-comparison/ablations.md","Live Profile 及各档路径"),link(order_src,"同卡选位探针"),link("experiments/t2t/prefix_window/README.md","右缘、随机、最旧位置")])

        ths=["0.8","0.85","0.9"]
        a=go("narrow",[".80",".85",".90"],
             [series(f"Q{q}",[self.point(L,q,t,"frontier_mask_threshold") for t in ths]) for q in QS[L][:3]],xname="MASK 阈值")
        b=go("wide",[".90",".50"],
             [series(f"Q{q}",[self.point(L,q,t,"early_global_mask_threshold") for t in ("0.9","0.5")]) for q in (16,32,64)],xname="MASK 阈值")
        self.chapter("threshold","MASK 接受阈值","LLaDA 用什么阈值接受 MASK 的候选 token？",
                     "两项扫描都改变 MASK→token 的接受阈值。一项用于选择跨预算共用的数值；另一项检验大幅放宽条件的代价。二者使用不同版本的执行器。",
                     [a,b],"LLaDA 各档共用 MASK→token 阈值 0.85。token→token 编辑阈值 0.50 沿用原配置，未独立扫描。Gemma 保留自身采样与验证规则。",
                     [link("docs/ablations/thresholds-and-selection.md","阈值、选位与实验边界")])

        ps=("0","1/8","1/4","3/8")
        figs=[go("share"+s,QS[m][:3],
                 panel(m,QS[m][:3],[(f"p={p}","S p="+p,p=="0") for p in ps])) for m,s in ((L,"L"),(G,"G"))]
        self.chapter("share","前缀刷新份额","必刷 KV 之后，如何把剩余行分给前缀与 MASK？",
                     "令 r 为本轮完成必刷后的剩余名额。可选前缀最多占 ⌊p·r⌋ 行；若仍有可用 MASK，则至少给 MASK 留一行。p=0 只关闭可选刷新，不关闭必刷。",
                     figs,"每个模型选一个 p，不逐档选最优点。依次比较最差档正确数、三档总正确数、相对 p=0 的 TPF 比值几何均值；仍相同则取较小 p。固定值为 LLaDA 1/8、Gemma 1/4。",
                     [core("四份额全表"),link(ORDER+"share-stability.json","选参及留一题复核")])

        use=json.loads(source(USE))
        a=go("usage",["B/8","B/4","B/2"],
             [series(f"{MODELS[m]} · {p}",[(100*use[m][str(q)]["actual_prefix_share"],) for q in QS[m][:3]]) for m,p in ((L,"1/8"),(G,"1/4"))],custom="可选前缀实占比",xname="预算 / B")
        edits=go("edits",["B/8","B/4","B/2"],
             [series(MODELS[m],[None if v is None else (v,) for v in [use[m][str(q)]["prefix_T2T"] for q in QS[m][:3]]]) for m in (L,G)],custom="前缀 T2T 次数",xname="预算 / B")
        b=go("feedback",QS[G][:3],
             [series("固定对照",[self.point(G,q,p,"confidence_feedback") for q,p in zip(QS[G],("eighth","quarter","quarter"))],True),
              series("动态份额",self.over(G,QS[G][:3],"carry","confidence_feedback"))])
        self.chapter("exposure","刷新与编辑计数","如何核对实际刷新量，并检验动态份额？",
                     "先从选参版本的运行记录独立统计前缀的计算行数和编辑次数；再用另一组成对运行，检验以上一步信号调整份额的规则。",
                     [a,edits,b],"使用固定 p。可选刷新行数和实际编辑次数分别统计，不把刷新当作 T2T 预测。",
                     [link(USE,"实选 Q 与 T2T 计数"),link(BASE+"controls/coverage-profile-search/README.md","动态反馈对照")])

        figs=[go("open"+s,QS[m][:3],
                 [series("S 不提前开",self.over(m,QS[m][:3],"S p="+p),True),
                  series("L 尾部开",self.over(m,QS[m][:3],"L (tail OPEN)")),
                  series("D 边界开",[self.point(m,q,"S p="+p if m==G and q==32 else "D (boundary OPEN)") for q in QS[m][:3]])]) for m,p,s in ((L,"1/8","L"),(G,"1/4","G"))]
        figs.append(go("block",["不开","尾部 OPEN32"],
                       [series(f"{MODELS[m]} Q{q}",[self.point(m,q,arm) for arm in ("S at B","L at B")]) for m,q in ((L,32),(G,256))],xname="后块"))
        self.chapter("open","后块开启时机","什么时候开始计算下一个物理块？",
                     "先在 Q<B 下改变开块时机，再在 Q=B 下单独比较是否提前开块。常规预算相同，但 OPEN32 和必要的重建会改变整次请求的总计算量。",
                     figs,"Q≤B 不单独提前开后块。Q=2B 且存在可计算的后块时，在同一 forward 中计算两个整块，不额外发出 OPEN32。",
                     [link(CORES,"S/L/D 对照与额外成本"),link("docs/ablations/block-and-mask.md","Q=B、直接 2B 及早期 00/10/11")])

        mask={r["pair"]:r for r in records(MASK) if r["cohort"]=="full90"}
        a=go("causal",["关","开"],
             [series(name,[metrics(mask[k],(d+"_correct",d+"_macro_tpf",d+"_micro_eff")) for d in ("off","on")])
              for k,name in (("llada-q64-progress80","LLaDA Q64"),("gemma-q512","Gemma Q512"))],xname="块因果掩码")
        b=go("fallback",["保留","取消"],
             [series("Q64",[self.point(L,64,a) for a in ("Stock fallback (H)","No second fallback")])],xname="后块二次保底")
        self.chapter("dual","双块注意力与采样","双块同时计算时，哪些 KV 可见，哪些候选可写入？",
                     "在独立的两组对照中，分别改变注意力可见性和后块低置信候选的接受资格。两种开关作用于不同阶段。",
                     [a,b],"块内双向，前块不能读后块 KV，后块可读前块 KV。LLaDA 头块仍在解 MASK 时，后块不额外触发低置信保底。",
                     [link(MASK,"掩码配对账单"),link(CORES,"同卡后块保底实验")])

        a=go("writeedit",["不采样","允许编辑"],
             [series("Q32 单块",[self.point(L,32,a) for a in ("Single writeback (H4)","Single post-edit (H4)")]),
              series("Q64 双块",[self.point(L,64,a,"llada_final_eos_writeback") for a in ("paid","combined")])],xname="首个纯写回轮")
        b=go("eos",QS[L][:3],
             panel(L,QS[L][:3],[("原收尾","S (EOS control)",True),("确认 EOS 再结清","Paid EOS",False)]),default=1)
        c=go("verify",QS[G][:3],
             panel(G,QS[G][:3],[("普通收尾","S (EOS control)",True),("合并验证","Fused verify",False)]),default=1)
        self.chapter("close","写回、验证与 EOS","写回时是否允许编辑，何时可以结束请求？",
                     "把编辑资格、EOS 后的写回，以及是否合并末次验证分开测量。编辑改变 token 内容，写回更新缓存，验证确认可交付的前缀。",
                     [a,b,c],"LLaDA 单块纯写回不采样；双块允许无 MASK 块在首次合格写回时编辑，若 token 改变则再写回。Gemma 可合并末次写回与有序验证。两者都只按头块已确认的 EOS 结束。",
                     [link("docs/ablations/closing-and-sampler.md","EOS、编辑和 Gemma 采样"),link(RELEASE,"最终写回×EOS 配对")])

        figs=[]
        for m in (L,G):
            qs=QS[m]
            ref=lambda q,a:self.point(m,q,a,"reference")
            figs.append(go("release"+("L" if m==L else "G"),qs,[
                series("Fixed v1",self.over(m,qs,"Fixed Request v1","release_not_ablation")),
                series("Optimus IBS",[ref(q,"IBS capped" if q!=qs[-1] else "IBS nominal") for q in qs],True),
                series("FlowBlock",[None,None,None,ref(qs[-2],"Flow W1/W2"),ref(qs[-1],"Flow W1/W2")],True),
                series("原生",[None,None,None,ref(qs[-2],"Native"),None],True)]))
        figs.append(go("versions",QS[G][:3],[
            series("选参 S · p=1/4",self.over(G,QS[G][:3],"S p=1/4"),True),
            series("正式 Fixed v1",self.over(G,QS[G][:3],"Fixed Request v1","release_not_ablation"))]))
        self.chapter("release","固定算法与基线","怎样在十个固定预算上评估最终算法？",
                     "在同一套 90 题上，每个模型评估五档固定预算。比较最终入口与各方法的实测档位，并单列选参版本，以区分消融成绩与发布成绩。",
                     figs,"正式成绩只引用 Fixed Request v1 入口。原生只报告 B 档；不把 IBS 的名义 2B 当成双整块计算，也不把预算曲线当作请求内的换档轨迹。",
                     [link(RELEASE,"正式 90 题、原 30 / 新 60、实际 Q 与基线"),link(PLAN,"冻结实现与逐请求逻辑"),
                      '<a href="#gemma-q128-attribution">Gemma Q128：六题复现与算子归因 ↓</a>'])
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
        replay_url = "https://github.com/BaideBear/BDLM_Serving/blob/00295e7af82df2ca03592df08f8659b14a73a363/docs/ablations/gemma-q128-six-case-replay.md"
        template=template.replace("@@ATTRIBUTION@@",appendix(ROOT / ORDER / "fixed_request_v1_results", replay_url))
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

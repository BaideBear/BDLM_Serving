"""Experiment cards: protocol, schematic and scope, independent of measured outcomes."""
from html import escape


def lanes(*rows):
    """A labelled relation from left to right; cells are conceptual, not measured steps."""
    return '<div class="lanes">' + ''.join(
        '<div class="lane"><b>' + escape(label) + '</b><span>' +
        '<i aria-hidden="true">→</i>'.join('<em>' + escape(step) + '</em>' for step in steps)
        + '</span></div>' for label, *steps in rows) + '</div>'


def cells(rows, columns, description):
    # The numbers and symbols carry the same information as the fill.
    fills = {"1": ("#006c66", "white"), "0": ("white", "#536664"),
             "P": ("#e5eeec", "#214a43"), "M": ("#eff1f7", "#364466"),
             "R": ("#e7edf8", "#334f80"), "K": ("#f7ebd7", "#684d23")}
    w, dx, dy = 400, min(43, 258 / len(columns)), 26
    left = (w + 109 - len(columns)*dx)/2
    s = [f'<svg class="mechanism" viewBox="0 0 {w} {34+dy*len(rows)}" role="img" aria-label="{escape(description)}" xmlns="http://www.w3.org/2000/svg">']
    for j, col in enumerate(columns):
        s.append(f'<text x="{left+(j+.5)*dx:.1f}" y="15" text-anchor="middle">{escape(col)}</text>')
    for i,(label, row) in enumerate(rows):
        y = 23+i*dy
        s.append(f'<text x="{left-9:.1f}" y="{y+15}" text-anchor="end">{escape(label)}</text>')
        for j,v in enumerate(row):
            fill,ink=fills[v]
            x=left+j*dx
            s.append(f'<rect x="{x:.1f}" y="{y}" width="{dx-3:.1f}" height="20" rx="2" fill="{fill}" stroke="#a9b9b5"/>'
                     f'<text x="{x+(dx-3)/2:.1f}" y="{y+15}" text-anchor="middle" fill="{ink}">{v}</text>')
    return ''.join(s)+'</svg>'


positions=list("123456")
prefix = cells([("块内位置","PPPMMM"),("原版：投影 Q","111111"),("缓存：投影 Q","000111")],
               positions,"同一块内位置 1 至 3 为未修改的已解前缀。原版投影全部六行；前缀缓存版只投影 4 至 6 行。")
history = cells([("块内投影 Q","111111"),("读取块内 KV","111111"),("重新读取历史 KV","010010")],
                positions,"示意六行均计算块内注意力，只有第 2、5 行本轮重新计算历史 KV 注意力。")
causality = cells([("关：前块 Q","11"),("关：后块 Q","11"),("开：前块 Q","10"),("开：后块 Q","11")],
                  ["前块 KV","后块 KV"],"块为矩阵单元。打开因果掩码只禁止前块 Q 读取后块 KV。")
quota = cells([("p = 0","RRMMMM"),("p = 1/4","RRKMMM")],
              positions,"预算 6，必刷 2 行，余量 4。候选充足时，份额从零变为四分之一，改将一个 MASK 名额给前缀。")
opening = lanes(("S 不提前开","处理头块","到达边界","处理下一块"),
                ("L 尾部开","头块进入尾部","后块 OPEN32","继续解码"),
                ("D 边界开","处理头块","到达边界","边界调用 32 行"))


# kind, figure title, research question, held conditions / population, schematic, reading key.
def study(kind, title, aim, scope, diagram, key):
    return (kind, title, aim, scope, diagram, key)


DESIGNS = {
    "flow": study("单因素消融","LLaDA：是否重算块内已解前缀的 Q",
        "把已解且未再修改的连续前缀排除出本轮 Q，检验复用其 KV 对解码的影响。",
        "同 30 题；W=2、3、4 是 FlowBlock 活动块窗口的大小。在每个 W 内配对，两组保持块间掩码和窗口推进规则不变。",
        prefix,"操作示意（缩为 6 行）：P 为可复用前缀，M 为 MASK；1 为本轮投影，0 为跳过。跳过 Q 不删除该行的 KV。"),
    "history": study("方法对照","Gemma：限制读取历史 KV 的查询行",
        "保留当前块全部 B×B 注意力，只让选中的 Q 行重新读取块前历史；与固定窗口的 Optimus IBS 比较。",
        "同 90 题；分别设 C=32、64、128、256、512。C 限制常规轮的历史读取行数，IBS 的 C 是名义窗口，两者并不保证等算量。",
        history,"操作示意（缩为 6 行）：1 为执行，0 为不重新读取。C 不限制块内的 Q 投影，也不在一行内部挑选 KV。"),
    "profile": study("方法对照","LLaDA：逐档策略与统一请求策略",
        "比较按预算选择不同候选或采样规则的 Live Profile，与早期统一 Request 的完整推理。",
        "同 90 题；每次请求固定一档 Q。规则组合随档位改变，不能从两条曲线分离某个开关的作用。",
        lanes(("早期 Request","给定 Q","用同一套策略"),("Live Profile","给定 Q","按档选择窗口或采样规则")),
        "Live Profile：Q16 采样已投影 MASK；Q32 接受连续高置信候选；Q64 接受重复提议。这不是一次请求内切换预算。"),
    "sort": study("小样本消融","MASK 位置：优先尚未建 KV，还是优先最左未解位置",
        "给定相同的 MASK 名额，替换候选位置的排序，隔离“选几个”与“选哪几个”。",
        "每个模型与预算组合的每种排序各测 3 题，同卡；同一输入状态的 MASK 名额不变，之后的解码状态可分叉。",
        lanes(("排序 A","合法 MASK","尚未建 KV 者优先","取前 k 个"),("排序 B","合法 MASK","物理位置从左到右","取前 k 个")),
        "k 表示该步分配给 MASK 的行数。这项实验没有比较前缀选右缘或随机位置。"),
    "narrow": study("单因素消融","LLaDA：在三个小预算上扫描 MASK 接受阈值",
        "检验同一 MASK 接受阈值能否用于 Q4、Q8、Q16，而不为每个预算单独选值。",
        "每个点 90 题；同一单块前沿窗口，不提前开块，p=0，编辑阈值不变。",
        lanes(("候选","已投影的 MASK","计算候选置信度"),("改变","MASK 接受阈值 τ","0.80 / 0.85 / 0.90")),
        "τ 控制常规 MASK→token 接受条件，不是控制 token→token 编辑的阈值。"),
    "wide": study("单因素消融","LLaDA：将全局 MASK 接受阈值从 0.90 调至 0.50",
        "在较宽的阈值区间内，检验放宽常规解码条件对每次 forward 产出和质量的影响。",
        "同一早期执行器，各档 90 题；Q16、Q32、Q64 分别成对比较。与窄范围扫描不是同一实现。",
        lanes(("对照","相同 MASK 判定逻辑","τ = 0.90"),("改动","相同 MASK 判定逻辑","τ = 0.50")),
        "两点只在各自预算内连线；不能把本组和前一组当成连续的阈值扫描。"),
    "usage": study("运行记录统计","可选前缀行占实际 decoder Q 的比例",
        "检查配置的前缀份额，在完整请求中对应多少实际计算行。",
        "使用不提前开块的选参版本，两个模型各三个稀疏档、每档 90 题；包括非暖态轮，不改动推理。",
        lanes(("配置份额","单个暖态步骤","以必刷后的余量 r 为分母"),("实际占比","累加所有生成轮","Σ可选前缀行 / Σ实选 decoder 行")),
        "横轴使用 Q/B 对齐两个模型。必刷行在实际占比的分母中，但不在分子中。"),
    "edits": study("运行记录统计","可选前缀行上的 token 改写次数",
        "区分两种事件：重新计算已解位置的 KV，以及采样器实际把该位置改写成另一个 token。",
        "与前缀占比采用相同运行记录；按档汇总 90 题。Gemma Q64 未记录此事件，保持缺失。",
        lanes(("事件 1","位置被选作可选前缀","计算该行"),("事件 2","该位置新 token ≠ 原 token","计一次 T2T")),
        "纵轴是编辑事件数，不是编辑率、唯一 token 数或新交付的 token 数。"),
    "feedback": study("规则消融","Gemma：固定刷新份额与上一步反馈规则",
        "检验是否需要根据上一轮已计算位置的反馈，改变本轮可选前缀份额。",
        "同档比较自身对照。固定组 Q32 用 1/8，Q64、Q128 用 1/4；不同档不一定使用相同的收尾实现。",
        lanes(("固定","预设份额 p","本轮前缀名额"),("反馈","上一轮可见信号","调整份额","本轮前缀名额")),
        "反馈不依赖上一轮全部位置的 logits。本图不是正式版跨预算运行的轨迹。"),
    "block": study("开块时机消融","Q=B：头块完成前是否单独计算后块",
        "当常规预算恰好可计算整个头块时，比较只处理头块和在尾部另发一次后块计算。",
        "同题同卡、各 90 题；LLaDA Q32 使用单块 Flow 对照，Gemma Q256 使用原生 argmax 对照。每个模型只比较自己的两端。",
        lanes(("对照","头块常规轮","头块完成后处理后块"),("改动","头块进入尾部","后块 OPEN32","继续解码")),
        "OPEN32 是 32 行 decoder 调用，计入 Q 和 forward；不是一次调用中同时计算两整块。"),
    "causal": study("掩码消融","双块注意力：是否禁止前块查询后块 KV",
        "在一次解码涉及两个物理块时，仅改变跨块可见性。",
        "历史双块执行器；分别在 LLaDA Q64 和 Gemma Q512 内比较。两组都保留块内双向注意力。",
        causality,"每格代表一对物理块，不是单个 token。行是 Q 所在块，列是 KV 所在块；1 可见，0 屏蔽。"),
    "fallback": study("采样规则消融","LLaDA Q64：是否给后块单独触发低置信保底",
        "头块仍在解 MASK 时，比较后块可单独触发保底与只能按常规阈值接受候选。",
        "同卡 90 题；两组都计算前后两个整块，头块规则、后块正常过阈值的候选资格不变。",
        lanes(("原规则","后块候选未过阈值","可另触发后块保底"),("改动","后块候选未过阈值","禁用这次额外保底")),
        "开关只作用于后块的额外低置信选择，不等于禁止后块解码。"),
    "writeedit": study("采样规则消融","LLaDA：首次纯 KV 写回时是否允许 T2T",
        "同一行已为更新缓存而重新投影，检验是否应同时允许采样器改写它的 token。",
        "每条线是 90 题同卡配对。Q32 比较单块版本；Q64 比较双块最终组合，固定 EOS 规则。不能跨线估计编辑效果。",
        lanes(("对照","首次合格的纯写回","只更新 KV"),("改动","同一次写回","允许 T2T","若改写则再写回")),
        "写回产生 logits 并不等于发生编辑；只有再次改写的行才新增写回义务。"),
    "eos": study("终止规则消融","LLaDA：头块确认 EOS 后如何处理剩余写回",
        "比较原收尾流程与确认 EOS 后停止采样、仅刷新尚未同步的 KV。",
        "Q4、Q8、Q16 各 90 对同卡请求。使用收尾实验自身的对照，不与比例扫描的版本相减。",
        lanes(("触发","从头块生成起点向右检查","首个 MASK 前出现 EOS"),("改动","冻结交付前缀","只写回待同步行","结束")),
        "核对交付 token 序列，同时计入 EOS 之后实际发生的写回调用。"),
    "verify": study("调用合并消融","Gemma：末次写回与有序验证分开或合并",
        "最后一次 KV 写回仍有空位时，检验能否在同一 forward 中验证连续位置。",
        "每档各 90 题，同卡对照；p=1/4，均要求按顺序验证。Q64/Q128 使用各自的历史收尾版本。",
        lanes(("分开","末次写回","单独有序验证"),("合并","末次写回尚有空位","同时验证可容纳的连续行")),
        "合并的是调用，不是删除验证。草稿中的 EOS 不能替代头块已验证的 EOS。"),
    "versions": study("版本对照","Gemma：核对选参版本与正式推理入口",
        "分别报告用于决定 p 的运行和通过最终入口运行的成绩，检查版本是否可互相替代。",
        "同一组 90 题、Q32/64/128、p=1/4。Q128 另取六道翻转题，用同一份 S 源码比较 A800 与 H800，再在同一张 H800 上比较 S、融合收尾的 S 和正式入口。",
        lanes(("选参","不提前开块的 S 版本","选参成绩"),("验收","Fixed Request v1 入口","正式成绩")),
        "两条线分别连接同一版本的预算点。Q128 的 90 题：A800 上 S 为 88，H800 上 S 为 83，H800 上正式版为 82。最后一题是 HumanEval/163；其同卡翻转可由收尾融合单独复现。"),
}
for m,model,qs,p in (("L","LLaDA","4、8、16","1/8"),("G","Gemma","32、64、128","1/4")):
    DESIGNS["share"+m] = study("参数消融",f"{model}：将多少剩余 Q 分给已解前缀",
        "只改变暖态前缀份额 p，比较把同一份余量用于继续解 MASK 或重新计算已解前缀。",
        f"Q={qs}，每个配置 90 题；不提前开块，必刷优先，MASK 从左向右，前缀选右缘。各档均测试 0、1/8、1/4、3/8。",
        quota,"名额示例（非实测档位）：Q=6，必刷 R=2，余量 r=4。K 为可选前缀，M 为 MASK；候选充足时，p=1/4 分出一个 K。")
    DESIGNS["open"+m] = study("开块时机消融",f"{model}：在头块尾部、块边界或不单独开块",
        "给定相同常规 Q，比较三种安排：不提前开块、尾部单独计算后块、到块边界再做 32 行计算。",
        f"Q={qs}，p={p}；同一组 90 题，常规选行规则固定。开启后的额外 forward 和 Q 按实计入。",
        opening, "OPEN32 指 32 行，不是一个 Gemma 整块。Q32 的 D 与 S 执行相同，复用同一成绩，不是独立重复实验。" if m=="G" else
                 "OPEN32 在 LLaDA 为完整的 32 行后块。D 等到块边界才计算；L 在头块尚未结束时计算。")
    DESIGNS["release"+m] = study("同题基线对照",f"{model}：固定算法与原生、Optimus IBS、FlowBlock",
        "把冻结后的同一入口用于各个固定预算，比较整套算法，而非挑选各档最高点。",
        "同一组 90 题。原生只在 B 有测量；FlowBlock W1/W2 对应 B/2B；IBS 在 2B 是名义窗口，并非实际同时计算两个块。",
        lanes(("固定版","一个请求选一档 Q","整段使用 Fixed v1"),("参照","各方法自身的实测配置","同题统计三指标")),
        "空白表示该预算没有对应实测基线。预算相同不保证实际 Q 相同，宏 TPF 不等于墙钟吞吐率。")

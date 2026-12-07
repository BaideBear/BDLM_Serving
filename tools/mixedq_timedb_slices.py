"""Render a standalone HTML of measured Q/latency slices for each fixed Batch."""
from argparse import ArgumentParser
from base64 import b64encode
from collections import defaultdict
from html import escape
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FuncFormatter, MaxNLocator


MODELS = (("llada21", "LLaDA 2.1"), ("gemma", "DiffusionGemma"))
SUPPORTED_MODELS = MODELS + (("sdar", "SDAR-8B-Chat B32"),)
METRICS = (("iter", "整轮 P50", "#2354bd"), ("fwd", "完整前向 P50", "#08766c"))
PHASES = (("head", "当前块", "o"), ("joint", "双块", "D"),
          ("joint_writeback", "双块含头块写回", "D"), ("closing", "关闭块", "s"),
          ("special", "特殊执行", "x"), ("encoder", "额外 encoder", "P"))
DEFAULT_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#abb7c8",
    "axes.labelcolor": "#26364c",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "xtick.color": "#52637a",
    "ytick.color": "#52637a",
    "svg.hashsalt": "mixedq-runtime-batch-slices",
    "font.size": 10,
})


def render_image(rows, model, n, font):
    def label(size):
        return FontProperties(fname=font, size=size)

    figure, ax = plt.subplots(figsize=(6.2, 3.7), layout="constrained")
    for key, title, color in METRICS:
        first = True
        for phase, _, marker in PHASES:
            measured = [r for r in rows if r["phase"] == phase]
            if not measured:
                continue
            ax.plot([r["S"] for r in measured], [r[key]["p50_ms"] for r in measured],
                    color=color, marker=marker, markersize=2.4 if len(rows)>40 else 5.5, linewidth=1.4,
                    linestyle="none" if "measurement_source" in rows[0] else "-" if marker == "o" else "--",
                    label=title if first else "_nolegend_")
            first = False
    lower, upper = rows[0]["S"], rows[-1]["S"]
    margin = max(1, (upper - lower) * .065)
    ax.set(xlim=(max(0, lower-margin), upper+margin),
           ylim=(0, max(r[key]["p50_ms"] for r in rows for key, *_ in METRICS)*1.12))
    if len(rows) <= 5:
        ax.set_xticks(sorted({r["S"] for r in rows}))
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda q, _: f"{q:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f1", linewidth=.75)
    ax.set_xlabel("整批实算总 Q", fontproperties=label(11))
    ax.set_ylabel("P50 耗时（ms）", fontproperties=label(11))
    ax.set_title(f"{model}  /  Batch = {n}", loc="left", color="#17243b", pad=11,
                 fontproperties=label(14))
    figure.legend(loc="outside lower center", ncols=2, frameon=False, prop=label(10))
    image = BytesIO()
    figure.savefig(image, format="svg", metadata={"Date": None, "Title": f"{model} Batch {n}"})
    plt.close(figure)
    return b64encode(image.getvalue()).decode("ascii")


def table_rows(rows):
    phases = {key: caption for key, caption, _ in PHASES}
    return "".join(
        f'<tr data-q="{r["S"]}"><td>{r["S"]:,}</td><td>{phases[r["phase"]]}</td>'
        f'<td>{r["iter"]["p50_ms"]:,.2f}</td><td>{r["fwd"]["p50_ms"]:,.2f}</td>'
        + (f'<td>{escape(r["measurement_source"])}</td>' if "measurement_source" in r else "")
        + '</tr>'
        for r in rows
    )


def render_slice(rows, identifier, model, n, font):
    alt = f"{model} 的 Batch {n} 切片，横轴是实算总 Q，纵轴是两种时延的 P50"
    provenance = "<th>测量配置</th>" if "measurement_source" in rows[0] else ""
    return f'''
<article class="slice" id="{identifier}-b{n}" data-model="{identifier}" data-batch="{n}">
  <img width="620" height="370" alt="{escape(alt)}" src="data:image/svg+xml;base64,{render_image(rows, model, n, font)}" loading="lazy">
  <details>
    <summary>实测数值 · {len(rows)} 个点</summary>
    <table aria-label="{escape(model)} Batch {n} 实测时延">
      <thead><tr><th>实算总 Q</th><th>执行阶段</th><th>整轮（ms）</th><th>前向（ms）</th>{provenance}</tr></thead>
      <tbody>{table_rows(rows)}</tbody>
    </table>
  </details>
</article>'''


def annotated_cells(sources, identifier):
    """Use the latest available observation per coordinate, keeping its configuration."""
    cells, prompts = {}, set()
    for label, path in sources:
        dataset = json.loads(path.read_text())
        config = dataset["config"]
        if dataset["source_status"] not in {"complete", "interrupted"} or config["model"] != identifier:
            raise ValueError(f"wrong model or missing seal in {path}")
        prompts.add(config["prompt_length"])
        for row in dataset["cells"]:
            cells[row["n"], row["S"], row["phase"]] = dict(row, measurement_source=label)
    if len(prompts) != 1:
        raise ValueError("a slice report must use the same input length across the sources")
    return prompts.pop(), cells.values()


def audited_cells(report):
    if report["model"] != "sdar" or report["status"] not in {"sealed", "running-or-interrupted"}:
        raise ValueError("expected an audited SDAR timing snapshot")
    cells, counts = [], []
    for b in report["batches"]:
        points = b["points"]
        if b["complete"] != len(points) or b["with_successor"] != sum(p["tail"] for p in points):
            raise ValueError("coverage count disagrees with point list")
        counts.append(f'BS{b["batch"]}: {len(points)}')
        for p in points:
            cells.append(dict(n=b["batch"], S=p["actual_Q"], phase=p["phase"],
                              iter=dict(p50_ms=p["iteration_ms"]), fwd=dict(p50_ms=p["forward_ms"]),
                              measurement_source=report["snapshot"]))
    note = (f'{"已封存" if report["status"] == "sealed" else "尚未封存"}；'
            f'每点预热 {report["warmup"]} 次、正式计时 {report["repeats"]} 次。'
            f'已测 {len(cells)} 点，其中含后块 {sum(b["with_successor"] for b in report["batches"])} 点。'
            f'以下是各档实测点数，0 表示无完整测点，不代表耗时为零。{"；".join(counts)}。'
            f'配置：{report["config_hash"]}')
    return report["prompt_length"], cells, note


def render(root, output, models, font, sources=(), coverage=None):
    sections, total = [], 0
    for identifier, model in models:
        coverage_note = ""
        if coverage:
            prompt, cells, coverage_note = audited_cells(json.loads(coverage.read_text()))
        elif sources:
            prompt, cells = annotated_cells(sources, identifier)
        else:
            dataset = json.loads((root/identifier/"timedb.json").read_text())
            if dataset["source_status"] != "complete":
                raise ValueError(f"{model} TimeDB is not sealed")
            prompt = dataset["config"]["prompt_length"]
            cells = dataset["cells"]
        slices = defaultdict(list)
        for r in cells:
            slices[r["n"]].append(r)
        links = "".join(f'<a href="#{identifier}-b{n}">{n}</a>' for n in sorted(slices))
        figures = "".join(render_slice(sorted(rows, key=lambda r: (r["S"], r["phase"])), identifier, model, n, font)
                          for n, rows in sorted(slices.items()))
        sections.append(f'''
<section class="model" id="{identifier}">
  <h2>{model} <span class="prompt">输入 {prompt} token</span></h2>
  {f'<p>{escape(coverage_note)}</p>' if coverage_note else ''}
  <nav class="batch-index" aria-label="{model} Batch 目录"><span>Batch</span>{links}</nav>
  <div class="slices">{figures}</div>
</section>''')
        total += len(slices)
    links = "".join(f'<a href="#{identifier}">{model}</a>' for identifier, model in models)
    display = ("仅展示逐次记录核验通过的完整测点；整轮包括模型前向及其前后处理，不是交付吞吐。" if coverage else
               "每个坐标采用最近一次有效测量，数值表逐点注明配置。"
               if sources else "折线连接同一执行阶段的实测点。")
    gemma_note = "Gemma 的双块测点含头块写回。" if any(key == "gemma" for key, _ in models) else ""
    output.write_text(f'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Mixed-Q 运行时 · 固定 Batch 切片</title>
  <style>
    :root {{ color-scheme: light; font: 16px/1.55 system-ui, "PingFang SC", sans-serif; color: #17243b; background: #f4f6fa; }}
    body {{ max-width: 1130px; margin: 0 auto; padding: clamp(18px, 4vw, 44px); }}
    h1 {{ margin: 0; font-size: clamp(1.65rem, 3.7vw, 2.5rem); line-height: 1.2; }}
    p {{ margin: .55rem 0; }}
    .meta, .note, .batch-index span {{ color: #52637a; }}
    .note {{ max-width: 64ch; font-size: .91rem; }}
    .models, .batch-index {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: .35rem 1rem; margin-top: .75rem; }}
    a {{ color: #2354bd; text-underline-offset: .25em; }}
    .model {{ margin-top: 2.1rem; }}
    .model h2 {{ margin: 0; font-size: 1.35rem; }}
    .prompt {{ margin-inline-start: .45rem; font-size: .85rem; font-weight: 400; color: #52637a; }}
    .batch-index {{ margin-top: .4rem; margin-bottom: .7rem; font-size: .92rem; }}
    .slices {{ display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); align-items: start; gap: 1rem; }}
    .slice {{ min-width: 0; scroll-margin-top: 1rem; background: #fff; border: 1px solid #dce4ef; border-radius: .55rem; overflow: hidden; }}
    .slice img {{ width: 100%; height: auto; display: block; }}
    details {{ padding: .55rem .85rem .65rem; border-top: 1px solid #e4ebf4; font-size: .86rem; }}
    summary {{ cursor: pointer; color: #2354bd; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: .5rem; font-variant-numeric: tabular-nums; }}
    th, td {{ padding: .24rem .24rem; border-bottom: 1px solid #edf1f6; text-align: right; }}
    th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
    @media (max-width: 750px) {{ .slices {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Mixed-Q 运行时 · 固定 Batch 切片</h1>
    <p class="meta">H800 · BF16 · 固定输入 · {total} 张图</p>
    <p class="note">每张图独立设置坐标范围。{display}圆点表示当前块，菱形表示双块。{gemma_note}容量边界和未成功的配置见归档覆盖表。</p>
    <nav class="models" aria-label="模型目录">{links}</nav>
  </header>
  {"".join(sections)}
</main>
</body>
</html>
''', encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="parent of the sealed model TimeDB folders")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=[identifier for identifier, _ in SUPPORTED_MODELS])
    parser.add_argument("--sdar-coverage", type=Path,
                        help="plot a single audited timedb_coverage.py --points snapshot without sealing it")
    parser.add_argument("--measured-source", action="append", nargs=2, metavar=("LABEL", "PATH"),
                        help="one-model report with per-point provenance, in precedence order")
    parser.add_argument("--font", type=Path, default=DEFAULT_FONT if DEFAULT_FONT.exists() else None,
                        help="font supporting Simplified Chinese text")
    args = parser.parse_args()
    if args.measured_source and not args.model:
        parser.error("annotated measurement sources require an explicit model")
    if args.sdar_coverage and (args.model != "sdar" or args.measured_source):
        parser.error("--sdar-coverage requires --model sdar and cannot merge other sources")
    models = tuple(pair for pair in SUPPORTED_MODELS if pair[0] == args.model) if args.model else MODELS
    sources = [(label, Path(path)) for label, path in args.measured_source or []]
    render(args.root, args.output, models, args.font, sources, args.sdar_coverage)


if __name__ == "__main__":
    main()

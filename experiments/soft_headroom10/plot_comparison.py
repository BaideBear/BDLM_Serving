"""Render the warmed LLaDA service comparison from the two aggregate receipts."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


HERE = Path(__file__).resolve().parent
BATCH = (16, 32, 64, 128, 256)
# Larger hollow markers leave overlapping measurements visible.
SERIES = (
    ("mixedq", "Mixed-Q 历史原版", "#52667a", "s", "--", 9),
    ("control", "Mixed-Q 同轮原版", "#273a4a", "+", ":", 6),
    ("positive", "10%：仅升正收益", "#007b79", "o", "-", 7),
    ("include_zero", "10%：允许零收益", "#ce5920", ".", "-", 4),
    ("optimus", "Optimus IBS + T2T", "#2758b0", "^", "--", 6),
    ("native-llada", "SGLang 原生 LLaDA", "#8f4679", "D", "--", 6),
)


def load():
    points = {}
    hashes = set()
    for line in (HERE.parents[1] / "docs/mixedq/serving-speed-matrix.jsonl").read_text().splitlines():
        r = json.loads(line)
        method = r["method"]
        if method not in {"optimus", "native-llada", "mixedq"}:
            continue
        assert r["status"] == "complete"
        hashes.add(r["queue_sha256"])
        q = r["actual_q"] / r["decoder_forwards"] if "actual_q" in r else None
        key = method, r["batch"]
        assert key not in points
        points[key] = (r["tpf"], r["output_tokens_per_s"], q)
    assert len(hashes) == 1
    for line in (HERE / "results.txt").read_text().splitlines()[1:]:
        batch, arm, _, done, *cols = line.split()
        key = arm, int(batch)
        assert key not in points and int(done) == 2048
        points[key] = tuple(map(float, cols[:3]))
    assert set(points) == {(s[0], b) for s in SERIES for b in BATCH}
    return points


def draw():
    points = load()
    font = font_manager.FontProperties(fname="/System/Library/Fonts/Hiragino Sans GB.ttc")
    plt.rcParams.update({"font.family": [font.get_name(), "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.2))
    fig.subplots_adjust(left=.055, right=.985, top=.765, bottom=.395, wspace=.24)
    fig.text(.055, .935, "LLaDA 2.1-mini  |  放宽单轮时间预算后，服务性能如何变化？", fontsize=23)
    fig.text(.055, .878, "H800 单卡 · 每档预热后完成同一队列的 2,048 个请求 · 横轴为最大活跃请求数，不代表实算 Q 相同", fontsize=12)
    def style(s):
        return dict(color=s[2], marker=s[3], linestyle=s[4], markersize=s[5],
                    markerfacecolor="none" if s[0] != "include_zero" else s[2], linewidth=1.7)
    fig.legend([Line2D([], [], **style(s)) for s in SERIES], [s[1] for s in SERIES],
               loc="center left", bbox_to_anchor=(.05, .83), ncol=6, frameon=False,
               columnspacing=1.5, fontsize=10)
    for i, (ax, title) in enumerate(zip(axes, ["每轮解码量 · TPF", "交付吞吐 · token/s", "每轮实算预算 · Q/forward"])):
        ax.set_title(title, loc="left", fontsize=15)
        ax.set_xticks(range(5), BATCH)
        ax.set_xlim(-.17, 4.17)
        ax.set_ylim(0, [465, 4200, 1450][i])
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3e9", lw=.7)
        data = []
        for s in SERIES:
            y = [points[s[0], b][i] for b in BATCH]
            if any(v is not None for v in y):
                ax.plot(range(5), y, **style(s))
            data.append([s[1]] + ["未采集" if v is None else f"{v:,.{1 if i == 2 else 2}f}" for v in y])
        table = ax.table(cellText=data, colLabels=["最大并发", *map(str, BATCH)],
                         cellLoc="right", colLoc="right", colWidths=[.33]+[.134]*5,
                         bbox=[-.07, -.69, 1.10, .56])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row, col), cell in table.get_celld().items():
            cell.set_linewidth(.45)
            cell.set_edgecolor("white")
            cell.set_facecolor("#dde7ec" if row == 0 else ("#eff4f6" if row % 2 else "#f9fafb"))
            if col == 0:
                cell.get_text().set_ha("left")
                if row:
                    cell.get_text().set_color(SERIES[row-1][2])
    fig.text(.055, .084, "TPF = 整批 MASK→token 总数 / decoder forward 次数；预算 = decoder 实算 Q 总数 / decoder forward 次数，不含 prefill。", fontsize=10.5)
    fig.text(.055, .047, "10% 指相对原调度方案的预测单轮时间余量。SGLang 原生未采集逐轮 M2T、Q；并发 256 使用 1 GiB FlashInfer 工作区。", fontsize=10.5)
    fig.savefig(HERE / "serving-comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()

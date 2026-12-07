"""Plot archived native-only and matched SDAR FIFO receipts; no imputed scores."""
from pathlib import Path
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


BATCHES = (16, 32, 64, 128, 256)
METRICS = (("TPF", "每轮解码量 · TPF"),
           ("tokens_per_second", "交付吞吐 · token/s"),
           ("q_per_forward", "每轮实算预算 · Q/forward"))
METHODS = (("native", "sglang_native", "SGLang native", "o--"),
           ("optimus", "optimus_ibs", "Optimus IBS", "s--"),
           ("mixedq-h10", "mixedq", "Mixed-Q 10%", "D-"))


def comparison(root):
    rows = []
    for prefix, method, label, style in METHODS:
        for bs in BATCHES:
            path = root / f"{prefix}-bs{bs}.json"
            row = dict(method=method, batch=bs, status="missing")
            if path.exists():
                r = json.loads(path.read_bytes())
                if r["method"] != method or r["batch"] != bs:
                    raise ValueError(f"receipt identity mismatch: {path}")
                if r.get("status") == "oom":
                    if not r.get("run_log_sha256"):
                        raise ValueError(f"missing OOM evidence: {path}")
                    row["status"] = "oom"
                else:
                    if r["measured_requests"] != 2048 or min(r["F"], r["wall_seconds"], r["request_participations"]) <= 0:
                        raise ValueError(f"incomplete FIFO measurement: {path}")
                    for key, value in (("TPF", r["M2T"]/r["F"]), ("tokens_per_second", r["delivered"]/r["wall_seconds"]),
                                       ("mean_q", r["Q"]/r["request_participations"])):
                        if not math.isfinite(value) or value < 0 or not math.isclose(value, r[key]):
                            raise ValueError(f"invalid {key}: {path}")
                        row[key] = r[key]
                    row["q_per_forward"] = r["Q"] / r["F"]
                    row["status"] = "measured"
            rows.append(row)
    with (root/"comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "batch", "status", *(k for k, _ in METRICS), "mean_q"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    draw(root/"comparison.png", rows, METHODS)
    draw(root/"native.png", rows, METHODS[:1])


def draw(path, rows, methods):
    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    families = [font_manager.FontProperties(fname=font).get_name()] if font.exists() else ["Noto Sans CJK SC"]
    plt.rcParams.update({"font.family": families + ["DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False})
    styles = {"sglang_native": ("#8f4679", "D--"), "optimus_ibs": ("#2758b0", "^--"), "mixedq": ("#ce5920", "o-")}
    fig, axes = plt.subplots(1, 3, figsize=(17, 8.2))
    fig.subplots_adjust(left=.055, right=.985, top=.765, bottom=.395, wspace=.24)
    fig.text(.055, .935, "SDAR-8B-Chat B32  |  不同并发下的推理性能", fontsize=23)
    fig.text(.055, .878, "H800 单卡 · 每档预热 256 个请求，再计时同一队列的 2,048 个请求 · 横轴为最大活跃请求数", fontsize=12)
    for ax, (key, title) in zip(axes, METRICS):
        data = []
        for _, method, label, _ in methods:
            cells = [r for r in rows if r["method"] == method]
            color, style = styles[method]
            vals = [r.get(key, math.nan) for r in cells]
            if any(map(math.isfinite, vals)):
                ax.plot(range(len(BATCHES)), vals, style, color=color, label=label, markerfacecolor="none")
            data.append([label] + [f"{v:,.{1 if key == 'q_per_forward' else 2}f}" if math.isfinite(v)
                                   else ("OOM" if r["status"] == "oom" else "未测") for r,v in zip(cells,vals)])
        ax.set(xticks=range(len(BATCHES)), xticklabels=BATCHES, xlim=(-.17,4.17), ylim=(0,None))
        ax.set_title(title, loc="left", fontsize=15)
        ax.grid(axis="y", color="#dce3e9", linewidth=.7)
        table = ax.table(cellText=data, colLabels=["最大并发", *map(str, BATCHES)], cellLoc="right",
                         colLoc="right", colWidths=[.33]+[.134]*5, bbox=[-.07,-.60,1.10,.46])
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        for (row,col), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#dde7ec" if not row else ("#eff4f6" if row % 2 else "#f9fafb"))
            if not col:
                cell.get_text().set_ha("left")
                if row:
                    cell.get_text().set_color(styles[methods[row-1][1]][0])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center left", bbox_to_anchor=(.05,.83), ncol=3, frameon=False)
    fig.text(.055,.084,"TPF = 整批 MASK→token 总数 / decoder forward 次数；预算 = decoder 实算 Q 总数 / decoder forward 次数，不含 prefill。",fontsize=10.5)
    fig.text(.055,.047,"吞吐 = 首个 EOS 前交付的非特殊 token 数 / 计时区间墙钟秒数。OOM 与未测均不画成零。",fontsize=10.5)
    fig.savefig(path,dpi=165,facecolor="white")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[2] / "archive/sdar-serving-fifo"
    comparison(root)


if __name__ == "__main__":
    main()

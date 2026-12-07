"""Render cross-margin comparisons only from collected FIFO receipts."""
import argparse
import csv
import json
from pathlib import Path


def plot(folder, only=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [json.loads(line) for line in (folder/"verified.jsonl").read_text().splitlines()]
    failures = folder/"failures.jsonl"
    if failures.exists():
        data.extend(json.loads(line) for line in failures.read_text().splitlines())
    rows = {(r["model"], r["headroom_percent"], r["batch"]): r for r in data}
    models = [(k, title) for k, title in (("llada21", "LLaDA 2.1-mini"), ("sdar", "SDAR B32"))
              if only is None or only == k]
    assert len(data) == len(rows)
    metrics = (("TPF", "M2T / decoder forward"),
               ("tokens_per_second", "Delivered tokens / second"),
               ("q_per_forward", "Actual Q / decoder forward"))
    batches = (16, 32, 64, 128, 256)
    text = ["# Mixed-Q 时间余量对照", "",
            "后续实验按模型固定时间余量：**LLaDA 2.1-mini 为 10%，SDAR B32 为 0%**。"
            "各并发档沿用同一模型的设定，不逐档选参。SDAR 的 0% 仍保留原有软 Q 预算，只关闭基于时间余量的追加升档。", "",
            "同一模型、同一档 BS 使用冻结请求序列。每点正式计时 2,048 条，输出上限 512，含补位与排空。"
            "SDAR 各档预热 256 条；LLaDA BS256 预热 512 条，其余 256 条。0% 保留软预算，关闭追加升档。"
            "10%、20%、30% 允许在相对预测时间上限内追加预算，包括预测增益为零的升档。"
            "百分比不是实测墙钟上限。10% 和 LLaDA 0% 来自此前冻结的测量，其余是本轮补测。每个配置一次，不据此推断质量或统计显著性。",
            "", "TPF = 整批 MASK→token 总数 ÷ decoder forward 数；实际 Q/forward = 实际执行的 Q 行总数 ÷ 同一 forward 数。"
            "吞吐 = 正式阶段交付的普通 token 总数 ÷ 端到端墙钟秒数。BS 是同时执行请求的上限，不是每轮都满批的保证。"]
    for model, title in models:
        assert all((model, pct, n) in rows for pct in (0, 10, 20, 30) for n in batches)
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
        for ax, (key, label) in zip(axes, metrics):
            for pct, color, mk in zip((0,10,20,30), ("#637381","#1f77b4","#bf6127","#36826b"), "osD^"):
                ys = [rows[model, pct, n].get(key, float("nan")) for n in batches]
                ax.plot(range(5), ys, marker=mk, color=color, label=f"{pct}%",
                        linestyle="--" if pct==10 else "-")
            ax.set_xticks(range(5), batches)
            ax.grid(axis="y", alpha=.22)
            ax.set_xlabel("Concurrent request limit")
            ax.set_title(label)
        axes[0].legend(title="Time headroom", frameon=False)
        fig.suptitle(title + " | Mixed-Q headroom sweep")
        fig.savefig(folder/f"{model}.png", dpi=145)
        if model == "sdar":
            baseline = folder.parent / "sdar-serving-fifo" / "buffered" / "verified.jsonl"
            controls = {(r["method"], r["batch"]): r for line in baseline.read_text().splitlines()
                        if (r := json.loads(line))["method"] in ("sglang_native", "optimus_ibs")}
            series = [(f"Mixed-Q {p}%", [rows[model, p, n] for n in batches]) for p in (0, 10, 20, 30)]
            for name, key, color, marker in (("SGLang native", "sglang_native", "#875197", "x"),
                                            ("Optimus IBS", "optimus_ibs", "#292929", "+")):
                values = [controls[key, n] for n in batches]
                series.append((name, values))
                for ax, (metric, _) in zip(axes, metrics):
                    ax.plot(range(5), [r[metric] for r in values], "--", marker=marker,
                            color=color, label=name)
            for ax in axes:
                ax.lines[1].set_linestyle("-")
            axes[0].get_legend().remove()
            fig.suptitle("SDAR B32 | Mixed-Q vs serving baselines")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncols=6, frameon=False)
            fig.savefig(folder/"sdar-comparison.png", dpi=180)
            with (folder/"sdar-comparison.csv").open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["method", "BS", *[k for k, _ in metrics]])
                for name, values in series:
                    for n, r in zip(batches, values):
                        writer.writerow([name, n, *[r.get(k) for k, _ in metrics]])
            text.extend(["", "### SDAR 与基线的对比", "",
                         "![SDAR、Optimus IBS、SGLang 原生](sdar-comparison.png)", "",
                         "[30 个点的精确数值](sdar-comparison.csv)。"
                         "仅 BS16 的 30% 点使用 EOS 收尾修复；BS32 保留原始测速。"])
        plt.close(fig)
        text.extend(["", "## "+title, "", f"![{title}]({model}.png)", "",
                     "| BS | 时间余量 | TPF | 交付 token/s | 吞吐相对同 BS 的 10% | 实际 Q/forward | 计时秒数 |",
                     "|---:|---:|---:|---:|---:|---:|---:|"])
        for n in batches:
            for pct in (0,10,20,30):
                r = rows[model, pct, n]
                if r.get("status") == "failed":
                    text.append(f"| {n} | {pct}% | 失败 | 无有效测速 | — | — | — |")
                    continue
                delta = r["tokens_per_second"] / rows[model, 10, n]["tokens_per_second"] - 1
                text.append(f"| {n} | {pct}% | {r['TPF']:.2f} | {r['tokens_per_second']:.2f} | "
                            f"{delta:+.1%} | {r['q_per_forward']:.2f} | {r['wall_seconds']:.2f} |")
        for r in data:
            if r["model"] == model and r.get("status") == "failed":
                text.extend(["", f"BS{r['batch']}、{r['headroom_percent']}% 缺测：`{r['error']}`。"
                             "未用预热或部分请求估算吞吐。"])
    text.extend(["", "复现：`bash experiments/sdar-serving/run_margin_sweep.sh prepare` 初始化新的集群目录，再分别以参数 `0`、`4` 启动。"
                 "同目录的 `collect_margin_sweep.py <runtime> --require-complete` 校验后输出 `verified.jsonl`；"
                 "`plot_margin_sweep.py <归档目录>` 重建图表。原始逐轮记录保留在 n164。"])
    (folder/(f"{only}.md" if only else "README.md")).write_text("\n".join(text)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--model", choices=("llada21", "sdar"))
    args = ap.parse_args()
    plot(args.folder, args.model)

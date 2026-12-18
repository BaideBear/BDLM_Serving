#!/usr/bin/env python3
"""Render the LLaDA 2.0/2.1 TP1 historical retests as one self-contained HTML."""

from __future__ import annotations

import csv
import html
import json
from pathlib import Path
import statistics
import sys

MODELS = (("llada20", "LLaDA 2.0-mini"), ("llada21", "LLaDA 2.1-mini"))
DATASETS = (("sharegpt", "ShareGPT"), ("wildchat", "WildChat"), ("longbench", "LongBench"))
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RATES = tuple(range(1, 11))
COLORS = {"old": "#7b8794", "new": "#1769aa"}


def rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value in ("", None, "None"):
        return None
    return float(value)


def fmt(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def nice_max(values):
    high = max((value for value in values if value is not None), default=1.0)
    magnitude = 10 ** max(0, len(str(int(max(high, 1.0)))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        candidate = step * magnitude
        if candidate >= high * 1.08:
            return candidate
    return 10 * magnitude


def line_chart(title, xs, series, *, x_label):
    width, height = 560, 320
    left, right, top, bottom = 64, 22, 48, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    xpos = {
        value: left + index * plot_w / max(1, len(xs) - 1)
        for index, value in enumerate(xs)
    }
    ymax = nice_max(value for points in series.values() for value in points.values() if value is not None)
    ypos = lambda value: top + plot_h * (1 - value / ymax)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="24" class="chart-title">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        value = ymax * tick / 4
        y = ypos(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{value:,.0f}</text>')
    for value in xs:
        parts.append(
            f'<text x="{xpos[value]:.1f}" y="{height-bottom+22}" text-anchor="middle" class="axis">{value}</text>'
        )
    parts.append(
        f'<text x="{left+plot_w/2}" y="{height-7}" text-anchor="middle" class="axis-label">{html.escape(x_label)}</text>'
    )
    for key, label in (("old", "HTML 历史值"), ("new", "本轮 TP1 重测")):
        points = [(xpos[x], ypos(y), x, y) for x in xs if (y := series[key].get(x)) is not None]
        if not points:
            continue
        path = " ".join(
            f'{"M" if index == 0 else "L"}{x:.1f},{y:.1f}'
            for index, (x, y, _, _) in enumerate(points)
        )
        parts.append(f'<path d="{path}" fill="none" stroke="{COLORS[key]}" stroke-width="2.6"/>')
        for x, y, original_x, value in points:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{COLORS[key]}">'
                f"<title>{label} {x_label}={original_x}: {value:,.3f}</title></circle>"
            )
    lx = left + 155
    for index, (key, label) in enumerate((("old", "HTML 历史值"), ("new", "本轮 TP1 重测"))):
        x = lx + index * 190
        parts.append(f'<line x1="{x}" y1="39" x2="{x+24}" y2="39" stroke="{COLORS[key]}" stroke-width="3"/>')
        parts.append(f'<text x="{x+30}" y="43" class="legend">{label}</text>')
    parts.append("</svg>")
    return "".join(parts)


def table(headers, data):
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
        for row in data
    )
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def delta(new, old):
    if new is None or old in (None, 0):
        return "—"
    return f"{100.0 * (new / old - 1.0):+.2f}%"


def main():
    if len(sys.argv) != 7:
        raise SystemExit("report.py SPEED.csv SLO.csv HIST_SPEED.csv HIST_SLO.csv VERIFY.json OUTPUT.html")
    speed = rows(sys.argv[1])
    slo = rows(sys.argv[2])
    hist_speed = rows(sys.argv[3])
    hist_slo = rows(sys.argv[4])
    verify = json.loads(Path(sys.argv[5]).read_text())
    output = Path(sys.argv[6])
    si = {(r["model"], r["dataset"], int(r["batch"])): r for r in speed}
    hi = {(r["cohort"], r["dataset"].lower(), int(r["batch"])): r for r in hist_speed}
    li = {(r["model"], r["corpus"], int(r["nominal_rate"])): r for r in slo}
    hli = {(r["model"], r["corpus"], int(r["nominal_rate"])): r for r in hist_slo}

    sections = []
    for model, model_label in MODELS:
        cards = []
        detail = []
        for dataset, dataset_label in DATASETS:
            old_global = {b: number(hi[model, dataset, b]["global_tps"]) for b in BATCHES}
            new_global = {b: number(si[model, dataset, b]["global_tps"]) for b in BATCHES}
            old_cuda = {b: number(hi[model, dataset, b]["cuda_tps"]) for b in BATCHES}
            new_cuda = {b: number(si[model, dataset, b]["decode_cuda_tps"]) for b in BATCHES}
            cards.append(
                "<section class='model-card'>"
                f"<h3>{html.escape(model_label)} · {html.escape(dataset_label)}</h3>"
                "<div class='charts'>"
                + line_chart(
                    f"{model_label} / {dataset_label} 全局吞吐",
                    BATCHES,
                    {"old": old_global, "new": new_global},
                    x_label="BS",
                )
                + line_chart(
                    f"{model_label} / {dataset_label} Decode CUDA 吞吐",
                    BATCHES,
                    {"old": old_cuda, "new": new_cuda},
                    x_label="BS",
                )
                + "</div></section>"
            )
            for batch in BATCHES:
                new = si[model, dataset, batch]
                old = hi[model, dataset, batch]
                detail.append(
                    [
                        dataset_label,
                        batch,
                        fmt(number(old["global_tps"])),
                        fmt(number(new["global_tps"])),
                        delta(number(new["global_tps"]), number(old["global_tps"])),
                        fmt(number(old["cuda_tps"])),
                        fmt(number(new["decode_cuda_tps"])),
                        delta(number(new["decode_cuda_tps"]), number(old["cuda_tps"])),
                        fmt(number(new["delivered_tpf"]), 3),
                        fmt(number(new["token_efficiency_pct"]), 3),
                        fmt(number(new["time_headroom_pct"]), 0),
                    ]
                )
        sections.append(
            f"<h2>{html.escape(model_label)} · 固定速度重测</h2>"
            + "".join(cards)
            + "<h3>固定速度精确表</h3>"
            + table(
                [
                    "数据集",
                    "BS",
                    "旧全局 tok/s",
                    "新全局 tok/s",
                    "全局变化",
                    "旧 Decode CUDA",
                    "新 Decode CUDA",
                    "Decode 变化",
                    "新交付 TPF",
                    "新 Token efficiency %",
                    "余量%",
                ],
                detail,
            )
        )

    slo_sections = []
    slo_detail = []
    for model, model_label in MODELS:
        cards = []
        for corpus, corpus_label in DATASETS:
            series = {}
            for metric, label in (
                ("p90_tpot_ms", "标准 TPOT P90 (ms/token)"),
                ("p90_including_wait_ms", "含等待 P90 (ms/token)"),
                ("goodput_req_s", "SLO goodput (req/s)"),
            ):
                old = {r: number(hli[model, corpus, r][metric]) for r in RATES}
                new = {r: number(li[model, corpus, r][metric]) for r in RATES}
                cards.append(
                    line_chart(
                        f"{model_label} / {corpus_label} {label}",
                        RATES,
                        {"old": old, "new": new},
                        x_label="req/s",
                    )
                )
            for rate in RATES:
                new = li[model, corpus, rate]
                old = hli[model, corpus, rate]
                slo_detail.append(
                    [
                        model_label,
                        corpus_label,
                        rate,
                        fmt(number(old["p90_tpot_ms"])),
                        fmt(number(new["p90_tpot_ms"])),
                        fmt(number(old["p90_including_wait_ms"])),
                        fmt(number(new["p90_including_wait_ms"])),
                        fmt(number(old["goodput_req_s"]), 3),
                        fmt(number(new["goodput_req_s"]), 3),
                        new["joint_slo"],
                        fmt(number(new["time_headroom"]), 2),
                    ]
                )
        slo_sections.append(
            f"<h2>{html.escape(model_label)} · SLO 重测</h2>"
            f"<div class='charts'>{''.join(cards)}</div>"
        )

    ratios = [
        float(r["global_tps"]) / float(hi[r["model"], r["dataset"], int(r["batch"])]["global_tps"])
        for r in speed
    ]
    slo_goodput = [float(r["goodput_req_s"]) for r in slo]
    ab = verify["ab"]
    ab_rows = [
        [
            "LLaDA 2.0-mini" if model == "llada20" else "LLaDA 2.1-mini",
            f"{ab[model]['off_wall_s']:.2f}",
            f"{ab[model]['on_wall_s']:.2f}",
            f"{ab[model]['wall_speedup']:.3f}×",
            f"{ab[model]['cuda_speedup']:.3f}×",
            "相同" if ab[model]["same_output_sha"] else "不同",
            "相同" if ab[model]["same_counts"] else "不同",
        ]
        for model in ("llada20", "llada21")
    ]
    html_text = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LLaDA 2.0 / 2.1 TP1 历史结果重测</title>
<style>
body{{font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#17212b;background:#f3f6f8;margin:0}}
main{{max-width:1320px;margin:0 auto;padding:32px 24px 64px;background:#fff}}
h1{{margin:0 0 8px}} h2{{margin-top:38px;border-bottom:2px solid #dbe3e9;padding-bottom:8px}}
h3{{margin-top:26px}} .meta,.subtle{{color:#536171}}
.pill{{display:inline-block;padding:5px 11px;border-radius:999px;background:#e7f3ed;color:#185c3b;font-weight:600;margin:4px 6px 4px 0}}
.warn{{background:#fff3d6;color:#74520a}}
.algorithm{{background:#f6f8fa;border:1px solid #dbe3e9;border-radius:8px;padding:14px 18px;margin:18px 0}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}}
svg{{width:100%;height:auto;background:#fff;border:1px solid #dbe3e9;border-radius:6px}}
.grid{{stroke:#e4e9ee;stroke-width:1}} .axis{{font-size:11px;fill:#556473}}
.axis-label{{font-size:12px;fill:#324150}} .chart-title{{font-size:14px;font-weight:700;fill:#17212b}}
.legend{{font-size:12px;fill:#324150}}
.table-wrap{{overflow:auto;margin:14px 0 28px}}
table{{border-collapse:collapse;width:100%;font-size:12px}}
th,td{{border-bottom:1px solid #dbe3e9;padding:6px 8px;text-align:right;white-space:nowrap}}
th{{background:#edf2f6;text-align:center;position:sticky;top:0}}
td:first-child{{text-align:left}}
</style></head><body><main>
<h1>LLaDA 2.0 / 2.1 · TP1 历史结果重测</h1>
<p class="meta">全部测试均为单卡、tensor parallel size = 1。新 Mixed-Q 结果使用 0% 时间余量；历史 LLaDA 2.1 SLO 使用 10%，因此 SLO 变化包含时间余量调整。FOCUS、FlowBlock、原生 SGLang 不变，沿用 HTML 历史值。</p>
<span class="pill">固定速度 {len(speed)}/54 点</span>
<span class="pill">SLO {len(slo)}/60 窗</span>
<span class="pill {'warn' if verify['errors'] else ''}">{'审计通过' if not verify['errors'] else '存在审计错误'}</span>
<div class="algorithm">
<strong>CUDA Graph 0% 余量确认</strong>：单卡 BS1、16 条请求、4 条预热；off 为不启用分段 MLP CUDA Graph，on 启用。
LLaDA 2.0 墙钟 {ab['llada20']['wall_speedup']:.3f}×，LLaDA 2.1 墙钟 {ab['llada21']['wall_speedup']:.3f}×。
固定速度重测对 BS1–8 统一启用 <code>MAX_Q=256</code> 的分段 MLP graph，BS16–256 关闭；SLO 使用同一 graph 上限。
图化路径在短 A/B 中产生输出与计数漂移，完整记录见审计文件；速度结论不表述为逐 token 一致。
</div>
{table(["模型", "off 墙钟 s", "on 墙钟 s", "墙钟加速", "Decode CUDA 加速", "输出 SHA", "F/Q/M2T"], ab_rows)}
<p class="subtle">固定速度全局吞吐相对历史 Mixed-Q 的几何均值倍率：{statistics.geometric_mean(ratios):.3f}×。新 SLO goodput 中位数：{statistics.median(slo_goodput):.3f} req/s。</p>
{''.join(sections)}
<h2>在线 SLO 重测</h2>
<p class="subtle">同一组 1–10 req/s 整数速率、并发上限 128、历史到达轨迹、同一负载预演后正式 60 秒窗口。所有新窗口均由专用 <code>run-online-llada.py --policy slo-pd-burst --active-watermark 128</code> 路径运行，回执记录 <code>online_policy=slo-pd-burst</code>、<code>admission_schedule.policy=slo_pd_burst</code>、<code>active_watermark=128</code>，且均为 <code>time_headroom=1.0</code>。</p>
{''.join(slo_sections)}
<h3>SLO 精确表</h3>
{table(["模型", "负载", "req/s", "旧 TPOT P90", "新 TPOT P90", "旧含等待 P90", "新含等待 P90", "旧 goodput", "新 goodput", "联合 SLO", "余量"], slo_detail)}
<p class="subtle">历史值取自 <code>BDLM-serving-paper-experiments.html</code>（2026-12-15 核验版）；新值来自本轮仅含 Mixed-Q 的 TP1 重测。审计详情见同目录 <code>verify.json</code> 和原始 CSV。</p>
</main></body></html>"""
    output.write_text(html_text, encoding="utf-8")
    print(f"{len(speed)} speed + {len(slo)} SLO rows -> {output}")


if __name__ == "__main__":
    main()

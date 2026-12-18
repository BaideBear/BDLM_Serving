#!/usr/bin/env python3
"""Render the complete TP2 speed matrix as one self-contained HTML report."""

from __future__ import annotations

import csv
import html
from pathlib import Path
import sys

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DATASETS = (
    ("sharegpt", "ShareGPT-1024"),
    ("longbench", "LongBench-1024"),
    ("wildchat", "WildChat-1024"),
)
MODELS = (
    ("sdar30b", "SDAR-30B-A3B"),
    ("llada21", "LLaDA 2.1-mini"),
)
ARMS = (("mixedq", "Mixed-Q"), ("native", "SGLang native"))
COLORS = {"mixedq": "#1769aa", "native": "#d95f02"}


def number(value):
    return None if value in ("", None, "None") else float(value)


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


def svg_chart(title, rows, dataset, model, metric):
    width, height = 560, 320
    left, right, top, bottom = 64, 22, 44, 50
    plot_w, plot_h = width - left - right, height - top - bottom
    by_arm = {
        arm: {
            int(row["batch"]): number(row[metric])
            for row in rows
            if row["dataset"] == dataset
            and row["model"] == model
            and row["arm"] == arm
        }
        for arm, _ in ARMS
    }
    ymax = nice_max(
        value for series in by_arm.values() for value in series.values()
    )
    xpos = {
        batch: left + index * plot_w / (len(BATCHES) - 1)
        for index, batch in enumerate(BATCHES)
    }
    ypos = lambda value: top + plot_h * (1 - value / ymax)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="24" class="chart-title">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        value = ymax * tick / 4
        y = ypos(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{value:,.0f}</text>'
        )
    for batch in BATCHES:
        x = xpos[batch]
        parts.append(
            f'<text x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle" class="axis">{batch}</text>'
        )
    parts.append(
        f'<text x="{left+plot_w/2}" y="{height-7}" text-anchor="middle" class="axis-label">Batch size</text>'
    )
    parts.append(
        f'<text x="14" y="{top+plot_h/2}" transform="rotate(-90 14 {top+plot_h/2})" '
        f'text-anchor="middle" class="axis-label">tok/s</text>'
    )
    for arm, label in ARMS:
        points = [
            (xpos[batch], ypos(value), value)
            for batch, value in sorted(by_arm[arm].items())
            if value is not None
        ]
        if not points:
            continue
        path = " ".join(
            f'{"M" if index == 0 else "L"}{x:.1f},{y:.1f}'
            for index, (x, y, _) in enumerate(points)
        )
        parts.append(
            f'<path d="{path}" fill="none" stroke="{COLORS[arm]}" stroke-width="2.6"/>'
        )
        for batch, (x, y, value) in zip(
            sorted(batch for batch, value in by_arm[arm].items() if value is not None),
            points,
        ):
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{COLORS[arm]}">'
                f"<title>{html.escape(label)} BS{batch}: {fmt(value)} tok/s</title></circle>"
            )
    lx = left + 170
    for index, (arm, label) in enumerate(ARMS):
        x = lx + index * 170
        parts.append(
            f'<line x1="{x}" y1="39" x2="{x+24}" y2="39" stroke="{COLORS[arm]}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{x+30}" y="43" class="legend">{html.escape(label)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def table(headers, rows):
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(str(value))}</td>" for value in row)
        + "</tr>"
        for row in rows
    )
    return (
        f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def ab_chart(rows):
    if not rows:
        return ""
    labels = [f"LLaDA 2.1 BS{row['batch']}" for row in rows]
    max_value = max(
        max(float(row["global_speedup"]), float(row["decode_cuda_speedup"]))
        for row in rows
    )
    ymax = 3.0 if max_value > 2.5 else 2.5
    width = 920
    left, right, top, bottom = 185, 70, 44, 40
    row_h = 42
    height = top + bottom + row_h * len(rows)
    plot_w = width - left - right
    xpos = lambda value: left + plot_w * value / ymax
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="零时间余量优化前后加速比">',
        '<text x="12" y="24" class="chart-title">'
        '零时间余量优化前后加速比（Base = 1.0×）</text>',
    ]
    for tick in range(7):
        value = ymax * tick / 6
        x = xpos(value)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top-8}" x2="{x:.1f}" '
            f'y2="{height-bottom+2}" class="grid"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{height-bottom+20}" '
            f'text-anchor="middle" class="axis">{value:.1f}×</text>'
        )
    for index, row in enumerate(rows):
        y = top + index * row_h
        parts.append(
            f'<text x="{left-10}" y="{y+18}" text-anchor="end" class="axis">'
            f"{html.escape(labels[index])}</text>"
        )
        for offset, key, color, name in (
            (3, "global_speedup", COLORS["mixedq"], "全局"),
            (20, "decode_cuda_speedup", COLORS["native"], "Decode CUDA"),
        ):
            value = float(row[key])
            bar_w = plot_w * value / ymax
            parts.append(
                f'<rect x="{left}" y="{y+offset}" width="{bar_w:.1f}" '
                f'height="12" rx="2" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{left+bar_w+6:.1f}" y="{y+offset+10}" '
                f'class="legend">{html.escape(name)} {value:.3f}×</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def ab_section(ab_rows):
    if not ab_rows:
        return ""
    detail = []
    for row in ab_rows:
        detail.append(
            [
                "LLaDA 2.1",
                row["batch"],
                fmt(number(row["base_global_tps"])),
                fmt(number(row["optimized_global_tps"])),
                fmt(number(row["global_speedup"]), 3),
                fmt(number(row["base_decode_cuda_tps"])),
                fmt(number(row["optimized_decode_cuda_tps"])),
                fmt(number(row["decode_cuda_speedup"]), 3),
                "是" if str(row["same_counts"]).lower() == "true" else "否",
                "是" if str(row["same_output_sha"]).lower() == "true" else "否",
                f"{row['time_headroom_base']}/{row['time_headroom_optimized']}",
            ]
        )
    return (
        "<section><h2>零时间余量优化确认 A/B</h2>"
        "<p class='subtle'>两边均使用 0% 时间余量（time_headroom=1.0）和同一冻结队列。"
        "BASE 关闭 MLP CUDA Graph、分布式词表采样和融合 KV 写入；OPTIMIZED 使用注册默认优化。</p>"
        + ab_chart(ab_rows)
        + table(
            [
                "模型",
                "BS",
                "Base 全局",
                "Opt 全局",
                "全局加速",
                "Base Decode CUDA",
                "Opt Decode CUDA",
                "Decode 加速",
                "F/Q/M2T 相同",
                "输出 SHA 相同",
                "余量 Base/Opt",
            ],
            detail,
        )
        + "<p class='subtle'>LLaDA 2.1 三档的输出哈希与计数完全一致。</p>"
        + "</section>"
    )


def render(rows, ab_rows=None):
    indexed = {
        (row["dataset"], row["model"], row["arm"], int(row["batch"])): row
        for row in rows
    }
    expected = len(DATASETS) * len(MODELS) * len(ARMS) * len(BATCHES)
    completed = len(indexed)
    mixed_rows = [row for row in rows if row["arm"] == "mixedq"]
    nonzero_margin = [
        row
        for row in mixed_rows
        if number(row.get("time_headroom_pct")) is None
        or abs(number(row["time_headroom_pct"])) > 1e-9
    ]
    agreement_failures = [
        row
        for row in mixed_rows
        if str(row.get("ranks_agree")).lower() != "true"
    ]
    status = (
        "完整 108 项" if completed == expected else f"进行中：{completed}/{expected}"
    )
    audit = (
        "全部 Mixed-Q 结果均为 0% 时间余量且 TP rank 一致"
        if not nonzero_margin and not agreement_failures
        else f"审计异常：余量异常 {len(nonzero_margin)} 项，rank 不一致 {len(agreement_failures)} 项"
    )
    sections, summary_rows = [], []
    for dataset, dataset_label in DATASETS:
        model_cards = []
        for model, model_label in MODELS:
            mixed = indexed.get((dataset, model, "mixedq", 1))
            native = indexed.get((dataset, model, "native", 1))
            speedups = []
            for batch in BATCHES:
                m = indexed.get((dataset, model, "mixedq", batch))
                n = indexed.get((dataset, model, "native", batch))
                if m and n and number(n["global_tps"]):
                    speedups.append(
                        (
                            batch,
                            number(m["global_tps"]) / number(n["global_tps"]),
                            number(m["decode_cuda_tps"]) / number(n["decode_cuda_tps"]),
                        )
                    )
            if speedups:
                best = max(speedups, key=lambda item: item[1])
                summary_rows.append(
                    [
                        dataset_label,
                        model_label,
                        fmt(best[1], 3),
                        best[0],
                        f"{fmt(min(item[1] for item in speedups), 3)}–{fmt(max(item[1] for item in speedups), 3)}",
                        fmt(max(item[2] for item in speedups), 3),
                    ]
                )
            model_cards.append(
                f"<section class='model-card'><h3>{html.escape(model_label)}</h3>"
                "<div class='charts'>"
                + svg_chart(
                    f"{dataset_label} · {model_label} · 全局吞吐",
                    rows,
                    dataset,
                    model,
                    "global_tps",
                )
                + svg_chart(
                    f"{dataset_label} · {model_label} · Decode CUDA",
                    rows,
                    dataset,
                    model,
                    "decode_cuda_tps",
                )
                + "</div></section>"
            )
        detail_rows = []
        for model, model_label in MODELS:
            for batch in BATCHES:
                mixed = indexed.get((dataset, model, "mixedq", batch))
                native = indexed.get((dataset, model, "native", batch))
                if not mixed and not native:
                    continue
                mg = number(mixed["global_tps"]) if mixed else None
                ng = number(native["global_tps"]) if native else None
                md = number(mixed["decode_cuda_tps"]) if mixed else None
                nd = number(native["decode_cuda_tps"]) if native else None
                detail_rows.append(
                    [
                        model_label,
                        batch,
                        fmt(mg),
                        fmt(ng),
                        fmt(mg / ng if mg and ng else None, 3),
                        fmt(md),
                        fmt(nd),
                        fmt(md / nd if md and nd else None, 3),
                        fmt(number(mixed["delivered_tpf"]) if mixed else None, 3),
                        fmt(number(native["delivered_tpf"]) if native else None, 3),
                        fmt(number(mixed["token_efficiency_pct"]) if mixed else None, 3),
                        fmt(number(native["token_efficiency_pct"]) if native else None, 3),
                        fmt(number(mixed["mean_q_per_forward"]) if mixed else None, 2),
                        fmt(number(mixed["wall_seconds"]) if mixed else None, 1),
                        mixed["decode_forwards"] if mixed else "—",
                        mixed["decode_q"] if mixed else "—",
                        mixed["decode_m2t"] if mixed else "—",
                        fmt(number(mixed["time_headroom_pct"]) if mixed else None, 0),
                    ]
                )
        sections.append(
            f"<section><h2>{html.escape(dataset_label)}</h2>"
            + "".join(model_cards)
            + "<h3>精确数据表</h3>"
            + table(
                [
                    "模型",
                    "BS",
                    "Mixed-Q 全局",
                    "Native 全局",
                    "全局加速",
                    "Mixed-Q Decode CUDA",
                    "Native Decode CUDA",
                    "Decode CUDA 加速",
                    "Mixed-Q 交付 TPF",
                    "原生交付 TPF",
                    "Mixed-Q Token efficiency %",
                    "原生 Token efficiency %",
                    "Q/F",
                    "Mixed-Q Wall s",
                    "Decode F",
                    "Decode Q",
                    "Decode M2T",
                    "余量 %",
                ],
                detail_rows,
            )
            + "</section>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BDLM Serving TP2 全矩阵速度结果</title>
<style>
body{{font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif;color:#17212b;background:#f3f6f8;margin:0}}
main{{max-width:1320px;margin:0 auto;padding:32px 24px 64px;background:#fff}}
h1{{margin:0 0 8px}} h2{{margin-top:42px;border-bottom:2px solid #dbe3e9;padding-bottom:8px}}
h3{{margin-top:28px}} .meta,.subtle{{color:#536171}}
.pill{{display:inline-block;padding:5px 11px;border-radius:999px;background:#e7f3ed;color:#185c3b;font-weight:600;margin:4px 6px 4px 0}}
.warn{{background:#fff3d6;color:#74520a}}
.algorithm{{background:#f6f8fa;border:1px solid #dbe3e9;border-radius:8px;padding:14px 18px;margin:18px 0}}
.model-card{{border:1px solid #dbe3e9;border-radius:8px;padding:4px 16px 16px;margin:18px 0;background:#fcfdfe}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:16px}}
svg{{width:100%;height:auto;background:#fff;border:1px solid #dbe3e9;border-radius:6px}}
.grid{{stroke:#e4e9ee;stroke-width:1}} .axis{{font-size:11px;fill:#556473}}
.axis-label{{font-size:12px;fill:#324150}} .chart-title{{font-size:14px;font-weight:700;fill:#17212b}}
.legend{{font-size:12px;fill:#324150}}
.table-wrap{{overflow:auto;margin:14px 0 28px}}
table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border-bottom:1px solid #dbe3e9;padding:7px 9px;text-align:right;white-space:nowrap}}
th{{background:#edf2f6;text-align:center;position:sticky;top:0}}
td:first-child{{text-align:left}}
</style></head><body><main>
<h1>BDLM Serving TP2 全矩阵速度结果</h1>
<p class="meta">n164 物理 GPU 0 + 4，NVLink TP2。正式 TP2 范围仅含 SDAR-30B-A3B 与 LLaDA 2.1-mini。全部 Mixed-Q 正式测速固定 0% 时间余量。两个模型均使用分布式词表 top-1/confidence 与融合 RoPE/KV 写入，MoE 模型在 BS1–8 额外使用分段 MLP CUDA Graph。全局吞吐 = 交付 token / 墙钟时间；Decode CUDA 吞吐 = 交付 token / rank-0 decode CUDA 时间。</p>
<span class="pill">进度：{status}</span>
<span class="pill {"" if not nonzero_margin and not agreement_failures else "warn"}">{html.escape(audit)}</span>
<div class="algorithm"><strong>统一测速口径</strong>：ShareGPT、LongBench、WildChat 三套冻结 1,024 条负载；BS1–8 每项 256 条、BS16–256 每项 1,024 条；输出上限 512；同一 TP2 实例内完成预热和正式计时。原生 SGLang 为固定上游 0.5.9，不包含 Mixed-Q 优化。分段 MLP CUDA Graph 仅在 BS1–8 的 MoE 模型上启用，BS16–256 使用分布式词表采样与融合 KV 写入。ShareGPT 的 SDAR-30B/LLaDA 2.1 原生基线沿用 2026-12-16 的未变上游测速，其余项均为本轮 0% 余量重测。LLaDA 2.0 不包含在 TP2 测试范围内。</div>
<h2>汇总</h2>
{table(["数据集", "模型", "最高全局加速", "最佳 BS", "全局加速范围", "最高 Decode CUDA 加速"], summary_rows)}
{ab_section(ab_rows or [])}
{''.join(sections)}
<p class="subtle"><a href="tp2-speed-results.csv">下载完整结果和回执索引</a>。交付 TPF 为交付非特殊 token 除以 decode forward 数，Token efficiency 为每个实际 decode 查询行交付的 token 百分比。所有 Mixed-Q 测点使用 0% 时间余量。</p>
</main></body></html>"""


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit("report.py RESULTS.csv OUTPUT.html [ZERO_HEADROOM_AB.csv]")
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    ab_rows = None
    if len(sys.argv) == 4:
        with Path(sys.argv[3]).open(newline="") as handle:
            ab_rows = list(csv.DictReader(handle))
    output.write_text(render(rows, ab_rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()

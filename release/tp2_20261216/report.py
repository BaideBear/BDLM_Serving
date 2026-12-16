#!/usr/bin/env python3
"""Render the TP2 ShareGPT sweep CSV as a self-contained HTML report."""
from __future__ import annotations

import csv
import html
from pathlib import Path
import sys

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MODELS = (
    ("sdar30b", "SDAR-30B-A3B"),
    ("llada21", "LLaDA 2.1"),
)
ARMS = (("mixedq", "Mixed-Q"), ("native", "SGLang native"))
COLORS = {"mixedq": "#1769aa", "native": "#d95f02"}


def number(value):
    return None if value in ("", None) else float(value)


def fmt(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"


def nice_max(values):
    high = max(values, default=1.0)
    magnitude = 10 ** max(0, len(str(int(high))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        candidate = step * magnitude
        if candidate >= high * 1.08:
            return candidate
    return 10 * magnitude


def svg_chart(title, rows, model, metric):
    width, height = 560, 330
    left, right, top, bottom = 62, 22, 44, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    by_arm = {
        arm: {int(r["batch"]): number(r[metric]) for r in rows
              if r["model"] == model and r["arm"] == arm}
        for arm, _ in ARMS
    }
    values = [v for series in by_arm.values() for v in series.values() if v is not None]
    ymax = nice_max(values)
    xpos = {batch: left + i * plot_w / (len(BATCHES) - 1)
            for i, batch in enumerate(BATCHES)}
    ypos = lambda value: top + plot_h * (1 - value / ymax)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="25" class="chart-title">{html.escape(title)}</text>',
    ]
    for tick in range(5):
        value = ymax * tick / 4
        y = ypos(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="axis">{value:,.0f}</text>')
    for batch in BATCHES:
        x = xpos[batch]
        parts.append(f'<text x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle" class="axis">{batch}</text>')
    parts.append(f'<text x="{left+plot_w/2}" y="{height-8}" text-anchor="middle" class="axis-label">Batch size</text>')
    parts.append(f'<text x="15" y="{top+plot_h/2}" transform="rotate(-90 15 {top+plot_h/2})" text-anchor="middle" class="axis-label">tok/s</text>')
    for arm, label in ARMS:
        points = [(xpos[b], ypos(v), v) for b, v in sorted(by_arm[arm].items()) if v is not None]
        if not points:
            continue
        path = " ".join(f'{"M" if i == 0 else "L"}{x:.1f},{y:.1f}'
                        for i, (x, y, _) in enumerate(points))
        parts.append(f'<path d="{path}" fill="none" stroke="{COLORS[arm]}" stroke-width="2.5"/>')
        for x, y, value in points:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{COLORS[arm]}">'
                f'<title>{html.escape(label)} BS{int(round((x-left)/(plot_w/(len(BATCHES)-1))))}: '
                f'{fmt(value)}</title></circle>'
            )
    lx = left + 150
    for i, (arm, label) in enumerate(ARMS):
        x = lx + i * 150
        parts.append(f'<line x1="{x}" y1="22" x2="{x+22}" y2="22" stroke="{COLORS[arm]}" stroke-width="3"/>')
        parts.append(f'<text x="{x+28}" y="26" class="legend">{html.escape(label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def table(headers, rows):
    head = "".join(f"<th>{html.escape(str(value))}</th>" for value in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def render(rows):
    expected = len(MODELS) * len(ARMS) * len(BATCHES)
    indexed = {(r["model"], r["arm"], int(r["batch"])): r for r in rows}
    banners = []
    if len(rows) != expected:
        banners.append(
            f"<div class='banner'>In progress: {len(rows)} / {expected} completed configurations.</div>"
        )
    charts = []
    for model, model_label in MODELS:
        charts.append(
            "<section><h2>" + html.escape(model_label) + "</h2><div class='charts'>"
            + svg_chart(f"{model_label}: global throughput", rows, model, "global_tps")
            + svg_chart(f"{model_label}: Decode CUDA throughput", rows, model, "decode_cuda_tps")
            + "</div></section>"
        )
    speed_rows = []
    for model, model_label in MODELS:
        for batch in BATCHES:
            mixed = indexed.get((model, "mixedq", batch))
            native = indexed.get((model, "native", batch))
            if not mixed or not native:
                continue
            mg, ng = number(mixed["global_tps"]), number(native["global_tps"])
            md, nd = number(mixed["decode_cuda_tps"]), number(native["decode_cuda_tps"])
            speed_rows.append([
                model_label, batch,
                fmt(mg), fmt(ng), fmt(mg / ng if mg and ng else None, 3),
                fmt(md), fmt(nd), fmt(md / nd if md and nd else None, 3),
            ])
    detail_rows = []
    for row in sorted(rows, key=lambda r: (r["model"], r["arm"], int(r["batch"]))):
        detail_rows.append([
            row["model"], row["arm"], row["batch"], row["requests"], row["warmup_requested"],
            fmt(number(row["wall_seconds"])), fmt(number(row["delivered_tokens"]), 0),
            fmt(number(row["global_tps"])), fmt(number(row["decode_cuda_tps"])),
            fmt(number(row["tpf"]), 3), row["decode_forwards"], row["decode_q"],
            row["ranks_agree"], row["device_uuids"],
        ])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BDLM Serving TP2 ShareGPT sweep</title>
<style>
body{{font:15px/1.55 system-ui,sans-serif;color:#1c2530;background:#f4f6f8;margin:0}}
main{{max-width:1180px;margin:auto;padding:32px 24px 64px;background:#fff}}
h1{{margin:0 0 6px}} h2{{border-bottom:2px solid #dde4ea;padding-bottom:6px}}
.meta,.banner{{color:#526170}} .banner{{background:#fff4ce;border:1px solid #e2c65d;padding:10px 14px;border-radius:6px}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:18px}}
svg{{width:100%;height:auto;background:#fbfcfd;border:1px solid #dde4ea;border-radius:6px}}
.grid{{stroke:#e5eaef;stroke-width:1}} .axis{{font-size:11px;fill:#53616f}}
.axis-label{{font-size:12px;fill:#344250}} .chart-title{{font-size:14px;font-weight:700;fill:#1c2530}}
.legend{{font-size:12px;fill:#344250}} .table-wrap{{overflow:auto;margin:16px 0 28px}}
table{{border-collapse:collapse;width:100%;font-size:13px}} th,td{{border-bottom:1px solid #dde4ea;padding:7px 9px;text-align:right;white-space:nowrap}}
th{{background:#edf2f6;text-align:center}} td:first-child,td:nth-child(2){{text-align:left}}
</style></head><body><main>
<h1>TP2 ShareGPT throughput sweep</h1>
<p class="meta">n164 physical GPUs 0 + 4, NVLink TP2. Each row uses the registered ShareGPT queue, cap 512, and per-batch warmup. Global throughput is delivered tokens / wall time. Decode CUDA throughput is delivered tokens / rank-0 decode CUDA time.</p>
{''.join(banners)}
{''.join(charts)}
<h2>Mixed-Q relative to native SGLang</h2>
{table(['Model', 'Batch', 'Mixed-Q global', 'Native global', 'Global speedup', 'Mixed-Q decode CUDA', 'Native decode CUDA', 'Decode speedup'], speed_rows)}
<h2>Exact result table</h2>
{table(['Model', 'Arm', 'Batch', 'Requests', 'Warmup', 'Wall s', 'Delivered', 'Global tok/s', 'Decode CUDA tok/s', 'TPF', 'Decode F', 'Decode Q', 'Ranks agree', 'GPU UUIDs'], detail_rows)}
</main></body></html>
"""


def main():
    if len(sys.argv) != 3:
        raise SystemExit("report.py RESULTS.csv OUTPUT.html")
    source, output = Path(sys.argv[1]), Path(sys.argv[2])
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    output.write_text(render(rows), encoding="utf-8")
    print(f"{len(rows)} rows -> {output}")


if __name__ == "__main__":
    main()

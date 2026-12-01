"""Render the comparison with the Python standard library; no model files needed."""

import argparse
from html import escape
import json
from pathlib import Path

from reduce import ARMS


GROUPS = (
    ("all90", "All 90"), ("original30", "Original 30"), ("new60", "Added 60"),
    ("outside84", "Outside screen (84)"), ("screening6", "Screen (6)"),
)
LABELS = ("Fill head (paired)", "Verify paid (paired)", "Native Q256 (historical)",
          "Capped IBS (historical)")
COLORS = ("#59717e", "#00775d", "#4355a1", "#a45125")
METRICS = (
    ("correct", "Correct answers", 100, (0, 25, 50, 75, 100), "%"),
    ("macro_TPF", "Macro tokens per forward", 30, (0, 10, 20, 30), ""),
    ("pooled_TE_decoder_Q", "Pooled decoder efficiency", 14, (0, 4, 8, 12), "%"),
)


def render(data):
    cohorts = data["cohorts"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="563" '
        'viewBox="0 0 1140 563" role="img" aria-labelledby="title desc">',
        '<title id="title">DiffusionGemma Q256: retain verification, fuse the paid drain</title>',
        '<desc id="desc">Accuracy, tokens per forward and decoder token efficiency. '
        'Solid bars are same-card arms; dashed bars are historical references.</desc>',
        '<rect width="1140" height="563" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif" fill="#18252b">',
    ]

    def text(x, y, words, size=12, color=None, **attrs):
        attr = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
        if color:
            attr += f' fill="{color}"'
        out.append(f'<text x="{x}" y="{y}" font-size="{size}"{attr}>{escape(words)}</text>')

    def line(x1, y1, x2, y2, color, width, dashed=False):
        dash = ' stroke-dasharray="4 3"' if dashed else ""
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{color}" stroke-width="{width}"{dash}/>')

    text(24, 37, "DiffusionGemma Q256: retain verification, fuse the paid drain",
         25, font_weight="700")
    text(24, 64, "Same frozen tasks and seeds; 77 v1 certificates + 13 v2 layerwise certificates.", 14)
    for j, (label, color) in enumerate(zip(LABELS, COLORS)):
        x = 24 + 270*j
        line(x, 91, x+25, 91, color, 3, j >= 2)
        text(x+34, 95, label, 13)
    for m, (key, title, limit, ticks, units) in enumerate(METRICS):
        x0, bar = 176 + 315*m, 255
        text(x0, 135, title, 15, font_weight="650")
        for tick in ticks:
            x = round(x0 + bar*tick/limit, 2)
            line(x, 162, x, 493, "#e0e6e8", 1)
            text(x, 153, f"{tick}{units}", 10, "#516168", text_anchor="middle")
        for i, (name, cohort_label) in enumerate(GROUPS):
            group = cohorts[name]
            y0 = 177 + 65*i
            if m == 0:
                text(24, y0+15, cohort_label, 14, font_weight="650")
                n = group["certificate_counts"]
                text(24, y0+34, f'{n["v1"]} v1 / {n["v2"]} v2', 11, "#516168")
            for j, (arm, color) in enumerate(zip(ARMS, COLORS)):
                row = group["arms"][arm]
                v = row[key]
                if key == "correct":
                    label = f'{v}/{row["requests"]}'
                    v *= 100/row["requests"]
                else:
                    v *= 100 if units else 1
                    label = f"{v:.2f}{units}"
                y = y0 + 13*j
                x = round(x0 + bar*v/limit, 2)
                line(x0, y, x, y, color, 2, j >= 2)
                out.append(f'<circle cx="{x}" cy="{y}" r="2.6" fill="{color}"/>')
                text(x+6, y+3.5, label, 10, color)
    t = cohorts["all90"]
    text(24, 538, f'{t["fused_F"]} fewer generation forwards; all {t["retained_verify_F"]} '
         f'verifications retained; {t["saved_decoder_Q"]:,} fewer decoder projection rows.', 13)
    return "\n".join(out + ["</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("svg", type=Path)
    a = parser.parse_args()
    a.svg.write_text(render(json.loads(a.comparison.read_text(encoding="utf-8"))), encoding="utf-8")


if __name__ == "__main__":
    main()

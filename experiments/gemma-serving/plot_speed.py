"""Plot sanitized audited FIFO summaries. Missing or OOM points break a line."""
import argparse
import csv
import json
import math
from pathlib import Path

SIZES = (2, 4, 8, 16, 32, 64)
METHODS = {"native": "SGLang native", "optimus": "Optimus IBS",
           **{f"mixedq-{p}": f"Mixed-Q {p}%" for p in (0, 10, 20, 30)}}
INPUT_SHA = "4025003d89f6c011ec7fdf45ae1465e392ef2bda923d507cc1fd7eacdaa4fdcf"
METRICS = (("tpf", "M2T / physical decoder forward"),
           ("tokens_per_second", "Delivered tokens / second"),
           ("mean_q", "Physical Q / request participation"))

def upgrade_counts(r):
    p = r["planning"]
    waves, parts = r["decoder_F"], r["participations"]
    if (any(type(p[k]) is not int or p[k] < 0 for k in (
            "waves", "fallback_waves", "upgraded_waves", "upgraded_requests",
            "zero_gain_upgrades", "base_rows", "additional_rows")) or
            p["waves"] != waves or not 0 <= p["fallback_waves"] <= waves or
            not 0 <= p["upgraded_waves"] <= min(waves, p["upgraded_requests"]) or
            not 0 <= p["zero_gain_upgrades"] <= p["upgraded_requests"] <= parts or
            bool(p["upgraded_waves"]) != bool(p["upgraded_requests"]) or
            p["additional_rows"] < p["upgraded_requests"] or
            bool(p["upgraded_requests"]) != bool(p["additional_rows"]) or
            p["base_rows"] + p["additional_rows"] != r["physical_Q"] or
            (r["headroom_percent"] == 0 and p["upgraded_requests"])):
        raise ValueError("inconsistent observed headroom counts")
    return dict(batch_size=r["batch_size"], headroom_percent=r["headroom_percent"],
                decoder_F=waves, participations=parts, **p,
                upgraded_wave_fraction=p["upgraded_waves"]/waves,
                upgraded_participation_fraction=p["upgraded_requests"]/parts,
                extra_q_per_participation=p["additional_rows"]/parts)


def assemble(records, partial):
    cells = {}
    for r in records:
        if r.get("diagnostic_only"):
            raise ValueError("legacy diagnostic receipts do not belong in the matrix")
        method = r["method"]
        if method not in ("native", "optimus", "mixedq"):
            raise ValueError(f"unexpected method: {method}")
        if method == "mixedq":
            if type(r.get("headroom_percent")) is not int or r["headroom_percent"] not in (0, 10, 20, 30):
                raise ValueError("missing measured Mixed-Q headroom setting")
            method = f"mixedq-{r['headroom_percent']}"
        elif "headroom_percent" in r:
            raise ValueError("baseline receipt must not have a Mixed-Q headroom setting")
        key = method, r["batch_size"]
        if key[0] not in METHODS or key[1] not in SIZES or key in cells:
            raise ValueError(f"unexpected or duplicate cell: {key}")
        if r["schema"] != "gemma-serving-audit-v1" or not r["run"]:
            raise ValueError("not an audited summary")
        if r["status"] == "measured":
            if (r["requests"] != 2048 or r["full_waves"] < 1 or
                    r["measurement_input_sha256"] != INPUT_SHA):
                raise ValueError(f"not the full matched serving workload: {key}")
            if key[0] == "optimus" and r.get("native_batch_rows_verified") is not True:
                raise ValueError("Optimus is missing the native engine/row audit")
            if method.startswith("mixedq-"):
                upgrade_counts(r)
            for field, numerator, denominator in (
                    ("tpf", "m2t", "decoder_F"), ("tokens_per_second", "delivered_tokens", "seconds"),
                    ("mean_q", "physical_Q", "participations")):
                value = r[numerator] / r[denominator]
                if not math.isfinite(value) or value < 0 or not math.isclose(r[field], value):
                    raise ValueError(f"inconsistent {field} for {key}")
        elif r["status"] != "oom" or not r.get("failure_sha256"):
            raise ValueError(f"unsupported or unevidenced status: {key}")
        cells[key] = r
    missing = [(m, b) for m in METHODS for b in SIZES if (m, b) not in cells]
    if missing and not partial:
        raise ValueError(f"matrix incomplete: {missing}")
    return cells


def matched_margins(cells):
    for bs in SIZES:
        base = cells.get(("mixedq-0", bs), {})
        for pct in (10, 20, 30):
            arm = cells.get((f"mixedq-{pct}", bs), {})
            row = dict(batch_size=bs, headroom_percent=pct,
                       control_status=base.get("status", "missing"),
                       arm_status=arm.get("status", "missing"))
            if row["control_status"] == row["arm_status"] == "measured":
                for k in ("tokens_per_second", "tpf", "mean_q", "physical_Q",
                          "decoder_F", "delivered_tokens", "seconds"):
                    if base[k] > 0:
                        row[f"{k}_change_pct"] = 100 * (arm[k] - base[k]) / base[k]
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries", type=Path, help="one audited JSON object per line")
    p.add_argument("output", type=Path)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    records = [json.loads(s) for s in a.summaries.read_text().splitlines() if s.strip()]
    cells = assemble(records, a.partial)
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "versus-zero-margin.csv").open("w", newline="") as f:
        fields = ("tokens_per_second", "tpf", "mean_q", "physical_Q", "decoder_F",
                  "delivered_tokens", "seconds")
        w = csv.DictWriter(f, fieldnames=("batch_size", "headroom_percent", "control_status",
                           "arm_status", *(f"{k}_change_pct" for k in fields)), lineterminator="\n")
        w.writeheader()
        w.writerows(matched_margins(cells))
    with (a.output / "matrix.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("method", "batch_size", "status", *(k for k, _ in METRICS), "run"))
        for method in METHODS:
            for b in SIZES:
                r = cells.get((method, b), {})
                w.writerow((method, b, r.get("status", "missing"),
                            *(r.get(k) if r.get("status") == "measured" else None
                              for k, _ in METRICS), r.get("run")))
    with (a.output / "headroom.csv").open("w", newline="") as f:
        cols = ("batch_size", "headroom_percent", "decoder_F", "participations",
                "waves", "fallback_waves", "upgraded_waves", "upgraded_requests",
                "zero_gain_upgrades", "base_rows", "additional_rows",
                "upgraded_wave_fraction", "upgraded_participation_fraction", "extra_q_per_participation")
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for b in SIZES:
            for pct in (0, 10, 20, 30):
                r = cells.get((f"mixedq-{pct}", b))
                if r and r["status"] == "measured":
                    w.writerow(upgrade_counts(r))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, (field, label) in zip(axes, METRICS):
        for (method, name), style in zip(METHODS.items(), ("o--", "s--", "D-", "^-", "v-", "P-"), strict=True):
            rows = [cells.get((method, b), {}) for b in SIZES]
            values = [r[field] if r.get("status") == "measured" else math.nan
                      for r in rows]
            if not any(map(math.isfinite, values)):
                continue
            line, = ax.plot(range(len(SIZES)), values, style, label=name)
            for x, value in enumerate(values):
                if math.isfinite(value):
                    dy = {"native": 7, "optimus": -15}.get(method, 12)
                    ax.annotate(f"{value:,.2f}", (x, value), (0, dy),
                                textcoords="offset points", ha="center",
                                fontsize=8, color=line.get_color())
        ax.set(xticks=range(6), xticklabels=SIZES, xlabel="Maximum concurrent requests",
               ylabel=label)
        ax.set_xlim(-.35, len(SIZES) - .65)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(frameon=False)
    ooms = [f"{METHODS[m]} BS{b}" for (m, b), r in cells.items() if r["status"] == "oom"]
    note = ("Partial matrix. " if a.partial else "") + ("OOM: " + ", ".join(ooms) if ooms else "")
    fig.suptitle("DiffusionGemma serving" + ("\n" + note if note else ""))
    fig.savefig(a.output / "serving.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Audit both remote speed stages and assemble the six-threshold ShareGPT table."""
import argparse
import csv
import json
from math import prod
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
DEST = WORKSPACE / "outputs/threshold-plateau-20261216"
STAGES = {
    "n164": ("/data1/project_data/gx-erqw-20261123/runtime/mixedq-v2-1211/threshold-plateau-speed-20261216-v1",
             "/data1/project_data/gx-erqw-20261123/runtime/mixedq-srt-1201/venv/bin/python"),
    "n33": ("/data0/gs/mixedq-n33-20261209/runs/threshold-plateau-speed-20261216-v1",
            "/data0/gs/mixedq-n33-20261209/venv/bin/python"),
}
BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
THRESHOLDS = ("0.70", "0.75", "0.80", "0.85", "0.90", "0.95")
DEFAULT = "0.85"


def audit(host):
    stage, python = STAGES[host]
    reply = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", host,
                            f"cd {stage} && {python} audit-plateau.py {stage} {host}"],
                           capture_output=True, text=True, timeout=120)
    if reply.returncode:
        raise RuntimeError(f"{host}: {reply.stderr[-1500:]}")
    result = json.loads(reply.stdout)
    (HERE / f"audit-{host}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def geometric(values):
    return prod(values) ** (1 / len(values))


def paired(rows):
    """Same-card change of every threshold against the 0.85 default."""
    index = {(row["batch"], row["mask_threshold"]): row for row in rows}
    table = []
    for threshold in THRESHOLDS:
        batches = [batch for batch in BATCHES if (batch, threshold) in index and (batch, DEFAULT) in index]
        if not batches:
            continue
        item = {"model": "LLaDA 2.1-mini", "mask_threshold": threshold, "reference": DEFAULT,
                "corpus": "ShareGPT", "time_margin": "0%", "soft_q_cap": "off",
                "paired_batches": len(batches), "batches": " ".join(map(str, batches))}
        for metric in ("global_tok_s", "decode_cuda_tok_s", "delivered_tokens_per_decoder_forward",
                       "token_efficiency_pct", "requests_per_s", "average_output_tokens"):
            ratios = [index[batch, threshold][metric] / index[batch, DEFAULT][metric] for batch in batches]
            key = {"global_tok_s": "global", "decode_cuda_tok_s": "decode_cuda",
                   "delivered_tokens_per_decoder_forward": "tpf", "token_efficiency_pct": "token_efficiency",
                   "requests_per_s": "requests_per_s",
                   "average_output_tokens": "avg_output_tokens"}[metric]
            item[f"{key}_geomean_change_pct"] = round(100 * (geometric(ratios) - 1), 4)
            item[f"{key}_min_change_pct"] = round(100 * (min(ratios) - 1), 4)
            item[f"{key}_max_change_pct"] = round(100 * (max(ratios) - 1), 4)
        table.append(item)
    return table


def main(final):
    rows, failed, expected = [], {}, {}
    for host in STAGES:
        result = audit(host)
        failed.update({f"{host}:{name}": reason for name, reason in result["failed"].items()})
        expected.update({batch: host for batch in result["expected_batches"]})
        for row in result["rows"]:
            row = dict(row, protocol="threshold-plateau-20261216 (main-table runtime, 0% margin, soft Q cap off)",
                       corpus="ShareGPT", edit_threshold=0.50,
                       token_efficiency_pct=100 * row["tokens"] / row["decoder_query_rows"])
            rows.append(row)
    keys = [(row["batch"], row["mask_threshold"]) for row in rows]
    assert len(keys) == len(set(keys)), "a batch was measured on two hosts"
    for row in rows:
        assert expected[row["batch"]] == row["host"], row
    by_batch = {(row["batch"], row["mask_threshold"]): row for row in rows}
    for row in rows:
        default = by_batch.get((row["batch"], DEFAULT))
        for metric in ("global_tok_s", "decode_cuda_tok_s", "delivered_tokens_per_decoder_forward"):
            row[f"{metric}_change_vs_085_pct"] = (
                round(100 * (row[metric] / default[metric] - 1), 4) if default else "")
    rows.sort(key=lambda row: (row["batch"], row["mask_threshold"]))
    complete = {row["batch"] for row in rows} == set(BATCHES) and len(rows) == 54
    if final:
        assert complete and not failed, (len(rows), failed)
    DEST.mkdir(parents=True, exist_ok=True)
    suffix = "" if final else ".partial"
    for name, table in (("llada21-threshold-plateau-speed", rows),
                        ("llada21-threshold-plateau-speed-paired", paired(rows))):
        if not table:
            continue
        with (DEST / f"{name}{suffix}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print(f"{len(rows)} audited speed points, complete batches {sorted({r['batch'] for r in rows})}, "
          f"failed {failed}, complete={complete}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    main(args.final)

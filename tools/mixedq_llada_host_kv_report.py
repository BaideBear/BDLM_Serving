"""Verify a completed same-card Host KV vs. frozen Optimus pair."""
import argparse
import json
from pathlib import Path

from tools.mixedq_scheduler_report import MEASURED, equal_q_metrics, load_json, read_steady_row_targets


def read_pair(mixed_lane, optimus_lane, n, row_target, corpus, checkpoint):
    for lane in (mixed_lane, optimus_lane):
        if (lane / "exit").read_text().strip() != "0":
            raise ValueError(f"{lane}: the run and holder restore must exit successfully")
    mixed_path = mixed_lane / f"1-q{row_target}" / f"n{n}"
    optimus_path = optimus_lane / "reference" / "elastic"
    pair = read_steady_row_targets([mixed_path], optimus_path, corpus, checkpoint)
    mixed, = pair["sglang"]
    opt = pair["optimus"]
    meta = load_json(optimus_path / "summary.json")
    env = load_json(mixed_path / "1-tuned_decoder_moe" / "environment.json")
    if (pair["n"] != n or pair["seed"] != {128: 20261204, 256: 20261206}[n]
            or mixed["target_Q"] != row_target or mixed["decoder_F"] != 2 * MEASURED
            or mixed["underfilled"] or opt["underfilled"] or mixed["fallback_rounds"]
            or any(block["numeric_fallback_rounds"] for block in mixed["blocks"])
            or mixed["first_window"]["row_target_overruns"]
            or env.get("host_kv_leases") is not True
            or meta["fifo_backlog"] != n or meta["prefill_row_limit"] != 8192
            or meta["admission_trace"] or meta.get("forward_profile")):
        raise ValueError("run differs from the registered same-card online protocol")
    windows = [equal_q_metrics(a, b) for a, b in zip(mixed["blocks"], opt["blocks"], strict=True)]
    pooled = equal_q_metrics(mixed, opt)
    return dict(n=n, row_target=row_target, pair=pair, pooled=pooled, windows=windows,
                meets_latency_goal=pooled["meets_latency_goal"]
                and all(w["meets_latency_goal"] for w in windows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed_lane", type=Path)
    parser.add_argument("optimus_lane", type=Path)
    parser.add_argument("--n", type=int, choices=(128, 256), required=True)
    parser.add_argument("--row-target", type=int, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(read_pair(args.mixed_lane, args.optimus_lane, args.n, args.row_target,
                               args.corpus, args.checkpoint), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

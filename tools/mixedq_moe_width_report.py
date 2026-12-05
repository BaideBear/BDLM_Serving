"""Join and validate same-device LLaDA MoE width measurements."""

import argparse
import csv
import json
import sys
from pathlib import Path


def read_rows(path, backend):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["layer"], row["seed"], row["scale"], row["width"]
        if row["backend"] != backend or key in rows:
            raise ValueError(f"unexpected or duplicate {backend} row: {key}")
        rows[key] = row
    return rows


def join(optimus, sglang, *, compare_cutlass=False, compare_cutedsl=False):
    if not optimus or optimus.keys() != sglang.keys():
        raise ValueError("incomplete paired width data")
    for key, reference in sorted(optimus.items()):
        current = sglang[key]
        for field in ("input_sha256", "expert_histogram", "routes", "gpu"):
            if current[field] != reference[field]:
                raise ValueError(f"{key}: mismatch in {field}")
        o = reference["variants"]["frozen"]
        candidates = current["variants"]
        a = candidates["active"]
        copy = candidates["input_copy_control"]
        if not o["finite"] or not a["finite"]:
            raise ValueError(f"{key}: non-finite baseline")
        # A candidate is only eligible for full-model confirmation when the
        # sampled outputs are exactly equal, not just close to the other engine.
        eligible = {k: v for k, v in candidates.items()
                    if k != "flashinfer_cutedsl" and v.get("finite")
                    and v.get("active_sample_max_abs") == 0.0}
        name = min(eligible, key=lambda candidate: eligible[candidate]["cuda_ms"])
        b = eligible[name]
        histogram = current["expert_histogram"]
        row = {
            "layer": key[0], "seed": key[1], "scale": key[2], "actual_q": key[3],
            "routed_rows": current["routes"], "experts_used": current["experts_used"],
            "max_rows_per_expert": max(histogram),
            "optimus_cuda_ms": o["cuda_ms"], "sglang_active_cuda_ms": a["cuda_ms"],
            "sglang_copy_control_ms": copy["cuda_ms"],
            "optimus_submit_ms": o["submit_ms"], "sglang_active_submit_ms": a["submit_ms"],
            "optimus_sync_wall_ms": o["batch_sync_wall_ms"],
            "sglang_active_sync_wall_ms": a["batch_sync_wall_ms"],
            "active_aligned_rows": a["aligned_rows"], "active_tile_m": a["config"]["BLOCK_SIZE_M"],
            "active_rel_l2_vs_optimus": a["optimus_sample_rel_l2"],
            "sample_equal_candidate": name, "candidate_cuda_ms": b["cuda_ms"],
            "candidate_aligned_rows": b.get("aligned_rows"),
        }
        if compare_cutlass or compare_cutedsl:
            candidate = "flashinfer_cutedsl" if compare_cutedsl else "flashinfer_cutlass"
            for backend in ("active_out_of_place", candidate):
                result = candidates[backend]
                if not result["finite"]:
                    raise ValueError(f"{key}: non-finite {backend}")
                for field in ("cuda_ms", "submit_ms", "batch_sync_wall_ms",
                              "optimus_sample_rel_l2", "active_sample_max_abs"):
                    row[f"{backend}_{field}"] = result[field]
        if compare_cutedsl:
            result = candidates["flashinfer_cutedsl"]
            if not result["full_finite"]:
                raise ValueError(f"{key}: non-finite full CuTe DSL output")
            for field in ("full_repeat_equal", "full_max_abs_vs_active", "full_rel_l2_vs_active",
                          "flashinfer_version"):
                row[f"flashinfer_cutedsl_{field}"] = result[field]
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    candidates = p.add_mutually_exclusive_group()
    candidates.add_argument("--compare-cutlass", action="store_true")
    candidates.add_argument("--compare-cutedsl", action="store_true")
    args = p.parse_args()
    rows = list(join(read_rows(args.run_dir / "optimus.jsonl", "optimus"),
                     read_rows(args.run_dir / "sglang.jsonl", "sglang"),
                     compare_cutlass=args.compare_cutlass, compare_cutedsl=args.compare_cutedsl))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()

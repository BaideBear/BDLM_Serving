"""Write a numeric CSV from one completed five-backend LLaDA diagnostic."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


FIXTURES = ("pair", "uniform", "mixed", "mixed_second_input")
BACKENDS = ("sglang_triton", "flashinfer_fa2", "flashinfer_unified", "sgl_fa3",
            "optimus_native_ragged_paged")
CONTRASTS = (
    "full_vs_native", "native_seed_sparse_vs_native", "own_seed_sparse_vs_own",
    "own_seed_sparse_vs_native", "native_seed_forced_native_routing_vs_native",
)


def summarize(body, run_dir, target):
    report = json.loads(body)
    if report["mode"] != "optimus" or report["status"] != "diagnostic_complete":
        raise ValueError("Not a completed Optimus full-model comparison")
    cases = report["cases"]
    expected = {(f, b) for f in FIXTURES for b in BACKENDS}
    if len(cases) != len(expected) or {(c["fixture"], c["backend"]) for c in cases} != expected:
        raise ValueError("Missing or duplicated fixture/backend results")
    writer = csv.writer(target, lineterminator="\n")
    writer.writerow(("source_dir", "json_sha256", "fixture", "sparse_q", "backend", "comparison",
                     "rows", "argmax_disagreements", "logits_max_row_rel_l2", "logits_min_row_cos",
                     "logits_max_abs", "hidden_max_row_rel_l2", "hidden_min_row_cos", "hidden_max_abs",
                     "passed_both", "layer0_attn_max_row_rel_l2", "first_expert_set_change_layer"))
    digest = hashlib.sha256(body).hexdigest()
    for c in cases:
        mixed = c["fixture"].startswith("mixed")
        for contrast in CONTRASTS if mixed else CONTRASTS[:-1]:
            m = c[contrast]
            trace = (c["sparse_layer_deltas"] if contrast == "native_seed_sparse_vs_native" else
                     c["full_layer_deltas"] if contrast == "full_vs_native" else ())
            first = next((d["layer"] for d in trace if d.get("rows_with_different_experts")), "")
            writer.writerow((run_dir, digest, c["fixture"], "/".join(map(str, c["q"])),
                             c["backend"], contrast, m["rows"], m["native_argmax_different"],
                             *(m[t][k] for t in ("logits", "hidden") for k in (
                                 "max_row_relative_l2", "min_row_cosine", "max_abs")),
                             m["passes"], trace[0]["attn_max_rel_l2"] if trace else "", first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    args = p.parse_args()
    summarize(args.input.read_bytes(), args.input.parent.name, sys.stdout)

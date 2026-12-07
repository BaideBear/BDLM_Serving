"""Build one compact table from complete FIFO receipts for all three treatments."""
import csv
import json
import sys
from pathlib import Path

from audit import ARMS, BATCHES, audit

TAGS = ("soft-headroom10-fifo-r1", "fixed-batch-interp-r1", "fixed-batch-edge-r2")
root = Path(sys.argv[1])
checked = audit(root, TAGS[-1])
assert checked["completed"] == 10
out = csv.writer(sys.stdout)
out.writerow(["experiment", "batch", "arm", "TPF", "delivered_token_per_s", "Q_per_forward",
              "total_forwards", "full_forwards", "full_min_row_fallback",
              "gain_only_drain", "edge_low_final", "edge_high_final", "full_waves_with_head_close"])
for tag in TAGS:
    for n in BATCHES:
        for arm in ARMS:
            lane, = root.glob(f"{tag}-{arm}-n{n}-h*")
            assert (lane/"exit").read_text().strip() == "0" or (lane/"holder-reconciled.json").is_file()
            d = lane / f"b{n}/n{n}/1-tuned_decoder_moe"
            s = json.loads((d/"summary.json").read_text())
            rr = [json.loads(line) for line in (d/"rounds.jsonl").open()]
            full = [r for r in rr if r["n_actual"] == n]
            assert s["status"] == "complete" and s["request_count"] == 2048
            assert [s["queue_sha256"]] == checked["queue"] and len(rr) == s["decoder_F"]
            out.writerow([tag, n, arm, f"{s['tpf']:.2f}", f"{s['committed_tps']:.2f}",
                          f"{s['actual_Q']/len(rr):.1f}", len(rr), len(full),
                          sum(r["fallback"]=="no_supported_runtime_use_minimum_legal_rows" for r in full),
                          sum(r["fallback"]=="missing_batch_gain_only" for r in rr),
                          *([sum(r["chosen_clock"]==k for r in rr) for k in ("edge_low","edge_high")]
                            + [sum(r["closed_heads"]>0 for r in full)] if tag == TAGS[-1] else [""]*3)])

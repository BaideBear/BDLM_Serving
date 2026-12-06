"""Read only completed FIFO outputs; emit compact paired results and scoped copy accounting."""
import json
import sys
from pathlib import Path
from statistics import mean

from compare_joint import read


def run(root):
    names = ["rtedge-f3-fast-witness-n256-h0", "gpacket-a1-witness-h0",
             "gpacket-a1-control-h0", "gpacket-a1-time-h0",
             "gpacket-a1-control-h4", "gpacket-a1-time-h4", "gpacket-a1-phases-h4",
             "gpacket-b1-witness-h0", "gpacket-b1-time-h4", "gpacket-b1-time-h0",
             "gpacket-b1-detail-phases-h4"]
    runs = [read(root/name) for name in names]
    for k in ("queue_sha256", "rounds_digest", "actual_Q", "M2T", "committed", "decoder_F", "stop_reasons"):
        assert all(r[k] == runs[0][k] for r in runs)
    assert {r["path_digest"] for r in runs if r["path_digest"]} == {runs[0]["path_digest"]}
    assert runs[0]["path_digest"] is not None
    f = root/names[-1]/"b256/n256/1-tuned_decoder_moe/rounds.jsonl"
    waves = [json.loads(s) for s in f.read_text().splitlines()]
    # CPU-read lengths (int32), absolute positions, slots and owners (int64).
    saved = sum(16*r["actual_Q"]+12*r["n_actual"] for r in waves)
    full = [w for w in waves[8:] if w["n_actual"] == 256]
    parts = [w["runtime_timing"]["planner_split_ms"] for w in full]
    p = {k: mean(x[k] for x in parts) for k in parts[0]}
    return dict(runs=runs, decoder_column_D2H_bytes_removed_from_source=saved,
                decoder_column_D2H_calls_removed_from_source=4*len(waves),
                full_after8_waves=len(full), candidate_planner_ms=p,
                full_after8_candidate_phase_ms={k: mean(w["runtime_timing"]["phases"][k] for w in full)
                                                for k in full[0]["runtime_timing"]["phases"]})


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))

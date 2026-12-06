"""Check FIFO parity, export small timing summaries, never export raw answers."""
import json
import sys
from pathlib import Path
from statistics import mean

from compare_joint import read


def main(root):
    anchor = read(root / "rtedge-f3-fast-witness-n256-h0")
    labels = ("ab0-h0", "set0-h0", "set4-h4", "ab4-h4", "score0-h0", "both4-h4",
              "both-witness-h0", "event0-h0", "event4-h4", "event-witness-h0",
              "finalcontrol-h4", "phases-base-h0", "phases-event-h0")
    result = []
    for label in labels:
        lane = root / ("extsettle-" + label)
        row = read(lane)
        for k in ("rounds_digest", "queue_sha256", "actual_Q", "M2T", "committed", "decoder_F", "stop_reasons"):
            assert row[k] == anchor[k], (label, k)
        if "witness" in label:
            assert row["path_digest"] == anchor["path_digest"]
        if "phases" in label:
            path = lane / "b256/n256/1-tuned_decoder_moe/rounds.jsonl"
            rounds = [json.loads(line) for line in path.read_text().splitlines()]
            compact = label == "phases-event-h0"
            for r in rounds:
                assert r["runtime_timing"]["compact_events"] == (r["n_actual"] if compact else 0)
            full = [r for r in rounds[8:] if r["n_actual"] == 256]
            row["full_after8"] = dict(rounds=len(full), **{
                k: mean(r["runtime_timing"]["settlement_ms"][k] for r in full)
                for k in ("controller_ms", "scores_ms", "ledger_audit_ms", "bookkeeping_ms")})
        result.append(row)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

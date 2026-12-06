"""Export only aggregates; check full FIFO and per-round parity before reporting speed."""
import json
import sys
from pathlib import Path

from compare import digest


def read(lane):
    assert (lane / "exit").read_text().strip() == "0", lane
    arm = lane / "b256/n256/1-tuned_decoder_moe"
    s = json.loads((arm / "summary.json").read_text())
    r = [json.loads(x) for x in (arm / "rounds.jsonl").read_text().splitlines()]
    assert s["status"] == "complete" and s["allocator_restored"] and len(r) == s["decoder_F"]
    assert s["request_count"] == 2048 and s["warmup_requests"] == 512
    hashes = [x["path_sha256"] for x in r if "path_sha256" in x]
    assert len(hashes) == (len(r) if "witness" in lane.name else 0)
    stable = [{k: v for k, v in x.items() if k not in
               {"decoder_ms", "planner_ms", "runtime_timing", "path_sha256"}} for x in r]
    return dict(lane=lane.name, **{k: s[k] for k in (
        "queue_sha256", "committed", "M2T", "actual_Q", "decoder_F", "stop_reasons",
        "committed_tps", "wall_ms", "tpf", "warmup_requests", "request_count")},
        rounds_digest=digest(stable), path_digest=digest(hashes) if hashes else None)


if __name__ == "__main__":
    rows = [read(Path(p)) for p in sys.argv[1:]]
    for key in ("rounds_digest", "queue_sha256", "actual_Q", "M2T", "committed", "decoder_F", "stop_reasons"):
        assert all(row[key] == rows[0][key] for row in rows), key
    assert len({r["path_digest"] for r in rows if r["path_digest"]}) == 1
    print(json.dumps(rows, indent=2))

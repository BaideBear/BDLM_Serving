"""Read completed cluster lanes, assert invariants, emit compact shareable results."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(root, n, label):
    if label == "frozen":
        name = f"fixed-batch-edge-r2-include-zero-n{n}"
    elif label in ("reference", "one_read"):
        name = f"rtbind-f1-{int(label == 'one_read')}-n{n}"
    elif label == "prefix":
        name = f"rtprefix-f2-w-n{n}"
    else:
        name = f"rtedge-f3-{label}-n{n}"
    lane, = root.glob(name + "-h[04]")
    assert (lane / "exit").read_text().strip() == "0", lane
    path = lane / f"b{n}/n{n}/1-tuned_decoder_moe"
    s = json.loads((path / "summary.json").read_text())
    rows = [json.loads(line) for line in (path / "rounds.jsonl").read_text().splitlines()]
    assert s["status"] == "complete" and s["allocator_restored"] and len(rows) == s["decoder_F"]
    assert s["request_count"] == 2048 and s["warmup_requests"] == max(256, 2*n)
    path_hashes = [r["path_sha256"] for r in rows if "path_sha256" in r]
    assert not path_hashes or len(path_hashes) == len(rows)
    assert bool(path_hashes) == (label in ("reference", "one_read", "prefix", "fast-witness"))
    counts = {k:s[k] for k in ("queue_sha256", "actual_Q", "M2T", "committed", "decoder_F",
                               "prefill_F", "prompt_Q", "stop_reasons")}
    stable_rows = [{k:v for k,v in r.items() if k not in ("path_sha256", "decoder_ms", "planner_ms", "runtime_timing")}
                   for r in rows]
    extra = {}
    if "runtime_timing" in rows[0]:
        extra["phase_ms_per_F"] = {k:mean(r["runtime_timing"]["phases"][k] for r in rows)
                                   for k in rows[0]["runtime_timing"]["phases"]}
        extra.update({k:mean(r["runtime_timing"][k] for r in rows)
                      for k in ("forward_cuda_ms", "refill_ms", "initial_ms")})
    return dict(lane=lane.name, label=label, batch=n, **counts, round_digest=digest(stable_rows),
                path_digest=digest(path_hashes) if path_hashes else None,
                wall_ms=s["wall_ms"], tok_s=s["committed_tps"], tpf=s["tpf"],
                planner_ms_per_F=mean(r["planner_ms"] for r in rows),
                decoder_ms_per_F=mean(r["decoder_ms"] for r in rows), **extra)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--labels", nargs="+", default=[
        "frozen", "reference", "one_read", "prefix", "fast-witness", "base1", "fast1"])
    p.add_argument("--batches", type=int, nargs="+", default=[128, 256])
    args = p.parse_args()
    outputs = []
    for n in args.batches:
        records = [run(args.root, n, label) for label in args.labels]
        for k in ("round_digest", "queue_sha256", "actual_Q", "M2T", "committed", "decoder_F",
                  "prompt_Q", "prefill_F", "stop_reasons"):
            assert all(r[k] == records[0][k] for r in records), (n, k, [(r["label"],r[k]) for r in records])
        assert len({r["path_digest"] for r in records if r["path_digest"]}) <= 1, n
        outputs.extend(records)
    print(json.dumps(outputs, indent=2))


if __name__ == "__main__":
    main()

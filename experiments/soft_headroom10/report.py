"""Summarize completed runs without copying per-round traces off the cluster."""
import json
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
tag = sys.argv[2]
settings = json.loads(Path(__file__).with_name("settings.json").read_text())
print("batch arm gpu done TPF token/s Q/F changed/F zero_upgrades bound_p50% planner_p95_ms fallback/F")
for n in settings["concurrency"]:
    queues = set()
    for arm in settings["arms"]:
        for run in root.glob(f"{tag}-{arm.replace('_','-')}-n{n}-h*"):
            path = run / f"b{n}/n{n}/1-tuned_decoder_moe"
            if not (run / "exit").is_file():
                continue
            exit_code = (run / "exit").read_text().strip()
            if exit_code != "0" and not (exit_code == "92" and (run/"holder-reconciled.json").is_file()):
                continue
            summary = json.loads((path / "summary.json").read_text())
            rounds = [json.loads(line) for line in (path / "rounds.jsonl").read_text().splitlines()]
            waves = summary["decoder_F"]
            assert len(rounds) == waves and summary["status"] == "complete"
            assert summary["request_count"] == settings["requests"]
            queues.add(summary["queue_sha256"])
            hrs = [r["hr"] for r in rounds]
            assert all(h["arm"] == arm and h["margin"] == settings["decoder_latency_margin"] for h in hrs)
            active = [h for h in hrs if h["changed"]]
            assert all(h["upper_fraction"] <= settings["decoder_latency_margin"] + 1e-10 for h in active)
            assert all(h.get("actual_q", h["base_q"]) == r["actual_Q"] for h, r in zip(hrs, rounds))
            costs = sorted(r["planner_ms"] for r in rounds)
            print(n, arm, run.name.split("-")[-1], summary["request_count"], round(summary["tpf"], 2),
                  round(summary["committed_tps"], 2), round(summary["actual_Q"]/waves, 1),
                  f"{len(active)}/{waves}", sum(h.get("zero", 0) for h in active),
                  round(100*statistics.median(h["upper_fraction"] for h in active), 2) if active else "-",
                  round(costs[math.ceil(.95*len(costs))-1], 3), f"{summary['fallback_waves']}/{waves}")
    assert len(queues) <= 1, "FIFO mismatch between arms"

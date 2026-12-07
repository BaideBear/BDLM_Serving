"""Read the frozen baselines and new FIFO runs on n164; export only aggregate data."""
import argparse
import hashlib
from importlib import import_module
import json
from math import isclose
from pathlib import Path

BATCHES = (16, 32, 64, 128, 256)
QUEUE = "eaf25258dc1b63b9b85de2cfc1f1994c1839631d3b1360d2d8ff8534c677c54e"


def llada(root, bs, pct):
    tag = ("fixed-batch-edge-r2-" + ("control" if not pct else "include-zero")
           if pct in (0, 10) else f"llada-edge-margin-r1-h{pct}")
    lane = list(root.glob(f"{tag}-n{bs}-h*"))
    if not lane or not (lane[0] / "exit").is_file():
        return None
    assert len(lane) == 1
    path = lane[0]
    assert (path / "exit").read_text().strip() == "0"
    p = path / f"b{bs}/n{bs}/1-tuned_decoder_moe"
    s = json.loads((p / "summary.json").read_bytes())
    raw = (p / "rounds.jsonl").read_bytes()
    waves = [json.loads(line) for line in raw.splitlines()]
    assert s["status"] == "complete" and s["allocator_restored"] and s["n_target"] == bs
    assert (s["warmup_requests"], s["request_count"], s["queue_sha256"]) == (max(256, 2*bs), 2048, QUEUE)
    assert sum(s["stop_reasons"].values()) == sum(w["completed"] for w in waves) == 2048
    f, q, m = len(waves), sum(w["actual_Q"] for w in waves), sum(w["M2T"] for w in waves)
    assert (f, q, m) == (s["decoder_F"], s["actual_Q"], s["M2T"])
    for w in waves:
        h = w["hr"]
        assert h["arm"] == ("include_zero" if pct else "control")
        assert 1 <= w["n_actual"] <= bs and w["actual_Q"] == h.get("actual_q", h["base_q"])
        assert not pct or isclose(h["margin"], pct/100)
        assert not h["changed"] or 0 < pct and h["upper_fraction"] <= pct/100 + 1e-9
    t = s["wall_ms"]/1000
    assert isclose(s["committed_tps"], s["committed"]/t) and isclose(s["tpf"], m/f)
    return dict(F=f, Q=q, M2T=m, delivered=s["committed"], wall_seconds=t,
                tokens_per_second=s["committed"]/t, TPF=m/f, q_per_forward=q/f,
                run=path.name, queue_sha256=QUEUE, raw_ledger_sha256=hashlib.sha256(raw).hexdigest())


def collect(root, include_failures=False):
    sdar = import_module("experiments.sdar-serving.mixedq_fifo_summary")
    rows = []
    for bs in BATCHES:
        for pct in (0, 10, 20, 30):
            for model in ("llada21", "sdar"):
                if model == "llada21":
                    r = llada(root, bs, pct)
                else:
                    bundle = "sdar-mixedq-buffered-h10-r1" if pct == 10 else "sdar-llada-margin-sweep-r1"
                    run = root/bundle/f"h{pct}-bs{bs}"
                    journal = run/"handoff.json"
                    if not journal.is_file():
                        continue
                    hand = json.loads(journal.read_bytes())
                    if "ok" not in hand:
                        continue
                    if hand["ok"] is False:
                        log = run/"run.log"
                        lines = log.read_text().splitlines() if log.is_file() else []
                        reason = next((line.split("IllegalQLegality:", 1)[1].strip() for line in reversed(lines)
                                       if "mixedq_plan.IllegalQLegality:" in line), None)
                        r = dict(status="failed", error=reason or hand.get("error", "unknown"),
                                 exit_code=hand["exit_code"], holder_restored=hand["holder_restored"],
                                 handoff_sha256=hashlib.sha256(journal.read_bytes()).hexdigest(), run=run.name)
                        failure = dict(r, model=model, batch=bs, headroom_percent=pct, historical=pct==10)
                        repair = root / "sdar-resident-drain-r1" / run.name
                        if (bs, pct) == (16, 30) and (repair / "handoff.json").is_file():
                            r = sdar.summarize(repair, bs, pct)
                            r.update(run=f"{repair.parent.name}/{repair.name}", superseded_failure=failure)
                        elif include_failures:
                            rows.append(failure)
                            continue
                        else:
                            raise ValueError(f"No verified replacement for {run}")
                    else:
                        r = sdar.summarize(run, bs, pct)
                if r is not None:
                    rows.append(dict(r, model=model, batch=bs, headroom_percent=pct,
                                     historical=(pct == 10 or model == "llada21" and pct == 0)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runtime", type=Path)
    cli.add_argument("--require-complete", action="store_true")
    cli.add_argument("--include-failures", action="store_true", help="Emit status-only rows for failed attempts")
    args = cli.parse_args()
    rows = collect(args.runtime, args.include_failures)
    verified = sum(r.get("status") != "failed" for r in rows)
    if args.require_complete and verified != 40:
        cli.error(f"only {verified}/40 verified rows")
    for row in rows:
        print(json.dumps(row, sort_keys=True, allow_nan=False))

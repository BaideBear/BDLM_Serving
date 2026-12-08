"""Stage-time a native SDAR replay using a completed formal GSM8K receipt."""

import argparse
from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path


def profile(reference, destination, gpu):
    from . import cli, runner_native
    from .workload import build_queue, load_workload

    receipt = json.loads((reference / "sdar-gsm/receipt.json").read_text())
    argv = json.loads((reference / "handoff.json").read_text())["command"]
    cfg = cli.parse_args(argv[argv.index("--workload"):])
    tokenizer = cli._tokenizer(cfg.checkpoint)
    plan = build_queue(load_workload(cfg.workload), tokenizer, batch=cfg.batch)
    if (receipt["arm"] != "native" or receipt["status"] != "complete"
            or plan.queue_sha256 != receipt["queue_sha256"] or plan.count != receipt["queue_count"]
            or len(plan.warmup) != receipt["summary"]["warmup"]["completed_requests"]):
        raise ValueError("native profile must match the completed reference FIFO")

    stages = destination / "native-stage-ledger.jsonl"
    os.environ["SDAR_NATIVE_STAGE_LEDGER"] = str(stages.resolve())
    result = runner_native.run_native(
        plan=plan, checkpoint=cfg.checkpoint, sglang_root=cfg.sglang_root,
        output=destination / "diagnostic-only", tokenizer=tokenizer,
        max_total_tokens=receipt["max_total_tokens"], gpu=gpu,
        mem_fraction_static=cfg.mem_fraction_static,
    )
    counts = Counter()
    agg = {}
    with stages.open() as source:
        for line in source:
            row = json.loads(line)
            if row["phase"] != "measurement":
                continue
            calls = row["model"]
            kinds = set()
            for call in calls:
                d, p = call["decoder_q"], call["prompt_rows"]
                kind = "mixed" if d and p else "decode" if d else "prompt"
                kinds.add(kind)
                target = agg.setdefault(kind, Counter())
                target.update(forwards=1, graph_forwards=int(call["graph"]),
                              host_ns=call["host_ns"], stream_span_ms=call["stream_span_ms"],
                              prompt_rows=p, decoder_q=d)
            # Usually homogeneous; if a scheduler iteration contains multiple
            # kinds it cannot be attributed as an exclusive stage.
            combined = next(iter(kinds)) if len(kinds) == 1 else "mixed"
            counts[combined] += row["low_confidence_ns"]
    measurement = result["summary"]["measurement"]
    if (sum(v["decoder_q"] for v in agg.values()) != measurement["decoder_q"]
            or sum(agg.get(k, {}).get("forwards", 0) for k in ("decode", "mixed"))
            != measurement["decoder_forwards"]):
        raise RuntimeError("native stage attribution disagrees with the physical decoder ledger")
    keys = ("rid", "output_ids", "decoder_q", "decoder_forwards", "decoder_m2t", "stop")
    with (reference / "sdar-gsm/outputs.jsonl").open() as original, \
            (destination / "diagnostic-only/outputs.jsonl").open() as replay:
        matches = 0
        for a, b in zip(original, replay, strict=True):
            left, right = json.loads(a), json.loads(b)
            matches += all(left[k] == right[k] for k in keys)
    (destination / "stages.json").write_text(json.dumps(dict(
        batch=plan.batch, count=plan.count, source_queue_sha256=plan.queue_sha256,
        matching_reference_requests=matches, summary=measurement,
        low_confidence_ns=counts, model=agg), indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("guard", "child"))
    p.add_argument("reference", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--gpu", type=int, choices=(0, 4), required=True)
    args = p.parse_args()
    if args.action == "child":
        profile(args.reference, args.destination, args.gpu)
        return
    hand = import_module("experiments.sdar-serving.gpu_handoff")
    hand.ENTRIES["sdar-native-stage-profile"] = __name__
    hand.child_args = lambda *_: [
        "-B", "-u", "-m", "release.sdar_gsm.profile_native_large_batch", "child",
        str(args.reference), str(args.destination), "--gpu", str(args.gpu),
    ]
    hand.main(["sdar-native-stage-profile", "--gpu", str(args.gpu),
               "--python", os.environ["PROFILE_PYTHON"],
               "--run-dir", str(args.destination), "--timeout", "1800", "--execute", "--"])


if __name__ == "__main__":
    main()

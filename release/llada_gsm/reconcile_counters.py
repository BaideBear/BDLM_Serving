"""Reconcile a native B32 counter replay against the frozen timed FIFO."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def geometry(prompt, output):
    # Includes the part of the final decoded block discarded on EOS or cap.
    blocks = (prompt % 32 + output + 31) // 32
    return blocks, 32 * blocks - prompt % 32


def reconcile(original, replay):
    summary = {}
    for run in [original, replay]:
        r = json.loads((run / "native-gsm/receipt.json").read_text())
        h = json.loads((run / "handoff.json").read_text())
        assert r["status"] == "complete" and h["holder_restored"] and h["exit_code"] == 0
    def read(run):
        root = run / "native-gsm"
        prompts = {r["rid"]: r["input_ids_length"] for r in rows(root/"queue-manifest.jsonl")
                   if r["phase"] == "measurement"}
        answers = {r["rid"]: r["output_ids"] for r in rows(root/"outputs.jsonl")}
        assert prompts.keys() == answers.keys() and all(answers.values())
        geo = [geometry(p, len(answers[rid])) for rid,p in prompts.items()]
        return answers, dict(requests=len(prompts), blocks=sum(b for b,_ in geo),
                             initial_mask_positions=sum(m for _,m in geo))
    a, summary["original"] = read(original)
    b, summary["replay"] = read(replay)
    assert a.keys() == b.keys()
    assert (original/"native-gsm/queue-manifest.jsonl").read_bytes() == (replay/"native-gsm/queue-manifest.jsonl").read_bytes()
    summary["identical_output_requests"] = sum(v == b[k] for k,v in a.items())
    ledger = replay/"counter-blocks.jsonl"
    counts = Counter()
    for r in rows(ledger):
        assert r["q"] == 32*r["width"]*r["f"] and r["f"] > 0
        counts.update(r)
    assert counts["width"] == summary["replay"]["blocks"]
    assert counts["masks_in"] == summary["replay"]["initial_mask_positions"]
    assert counts["m2t"]-counts["to_mask"] == counts["masks_in"]-counts["masks_out"]
    summary.update(ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
                   sums=dict(counts), tpf=counts["m2t"]/counts["f"], q_per_forward=counts["q"]/counts["f"])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconcile(args.original,args.replay),indent=2))

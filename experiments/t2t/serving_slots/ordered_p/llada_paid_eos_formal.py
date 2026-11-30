"""Six paired 15-question shards of fixed-Q4 LLaDA. Never filter on EOS exposure."""
import argparse
import os
from pathlib import Path

from . import llada_paid_eos_probe as probe
from .llada_eos_frontier import opportunity
from .llada_successor_writes import SAMPLES_SHA
from tools.frozen90_six_shards import BOARDS, split

PROTOCOL = "llada-fixed-q4-paid-eos-frozen90-v1"
LANES = dict(zip(("H0","H4","A0","A1","A2","A3"), BOARDS))
MOD = "experiments/t2t/serving_slots/ordered_p/"


def compare(parent, candidate, origin):
    oracle = opportunity(dict(parent, origin=origin, cap=probe.CAP), offer=probe.OFFER)
    s, e = parent["trace"], candidate["trace"]
    trigger, k = oracle["triggered"], oracle["signal_F"]
    signal = k if trigger else None
    expected = dict(eos_signal_F=signal, eos_stop=oracle["stop"], output_ids=oracle["ids"],
                    F=oracle["F"], Q=oracle["Q"], eos_settle_F=oracle["pay_F"],
                    eos_settle_Q=oracle["pay_Q"], failure=None if trigger else parent["failure"])
    if (any(candidate[key] != val for key,val in expected.items())
            or len(e) != candidate["F"] or sum(v["q"] for v in e) != candidate["Q"]):
        raise ValueError("Real bill or delivered tokens differ from online replay")
    if probe.digest(s[:k]) != probe.digest(e[:k]):
        raise ValueError("Measured trajectory changed before the decision")
    debt = oracle["debt"]
    for j, event in enumerate(e[k:]):
        rows, left = debt[j*4:(j+1)*4], debt[(j+1)*4:]
        if (not rows or event["phase"] != "paid_eos" or event["updates"] or event["sampled"]
                or event["retired"] or event["promoted"] or event["discarded_debt"]
                or event["rows"] != rows or event["dirty_paid"] != rows
                or event["dirty_before"] != rows + left or event["dirty_after"] != left
                or event["F"] != 1 or event["F_index"] != k+j+1 or event["q"] != len(rows)
                or event["lm_head_q"] != len(rows) or event["layer_physical_q"] != [len(rows)]*20
                or event["layer_kv_writes"] != [len(rows)]*20):
            raise ValueError("Final KV write did not match measured debt")
    return dict(triggered=trigger, signal_F=signal, pay_F=oracle["pay_F"],
                pay_Q=oracle["pay_Q"], same_ids=oracle["same_ids"])


def arm(report, tok, task):
    from bdlm_serving.evaluation.scoring import score
    ids = report["output_ids"]
    correct = not report["failure"] and bool(score(tok.decode(ids,skip_special_tokens=True),
                                                  task)["correct"])
    special = set(tok.all_special_ids) | {probe.EOS, probe.MASK}
    return dict(N=sum(t not in special for t in ids), F=report["F"], Q=report["Q"],
                correct=bool(correct), failure=report["failure"], ids_sha256=probe.digest(ids),
                trace_sha256=probe.digest(report["trace"]))


def main():
    from bdlm_serving.evaluation import frozen90
    from .. import shared_llada_worker as worker
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("run","preflight"))
    ap.add_argument("--lane", required=True, choices=LANES)
    for name in ("root","samples","reference","checkpoint"):
        ap.add_argument("--"+name, type=Path, required=name != "checkpoint")
    a = ap.parse_args()
    probe.require(probe.sha256_file(a.samples) == SAMPLES_SHA, "Wrong frozen panel")
    tasks = split(frozen90.load_tasks(a.samples))[LANES[a.lane]]
    indices = [t["index"] for t in tasks]
    _, refs = probe._load_inputs(a.samples,a.reference,indices)
    names = [MOD+name+".py" for name in ("llada_paid_eos_formal","llada_fixed_eos",
             "llada_fixed_request","llada_eos_frontier","llada_v5_2b","llada_open32",
             "llada_open32_cuda","llada_paid_eos_probe")]
    names += ["tools/frozen90_six_shards.py", "bdlm_serving/methods/t2t/active_coverage.py",
              "bdlm_serving/methods/t2t/unified_rows.py",
              "experiments/t2t/serving_slots/shared_llada_worker.py"]
    files = {p:probe.sha256_file(a.root/p) for p in names}
    probe.require(files[MOD+"llada_fixed_eos.py"] == probe.FIXED_EOS_SHA
                  and files[MOD+"llada_eos_frontier.py"] == probe.FRONTIER_SHA, "Model source drift")
    reg = dict(protocol=PROTOCOL,lane=a.lane,indices=indices,offer=4,p=[1,8],thresholds=[.85,.50],
               cap=probe.CAP,samples_sha256=SAMPLES_SHA,sources=files,source_sha256=probe.digest(files))
    probe.emit("registration", **reg)
    if a.command == "preflight":
        return
    import torch
    from ..shared_fixed_shard import DEVICES
    uuid = DEVICES[LANES[a.lane]]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or a.checkpoint is None:
        raise ValueError("Wrong physical GPU or missing checkpoint")
    h = worker.load(a.checkpoint)
    actual = str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
    probe.require(actual == uuid[4:].lower(), "Runtime GPU identity mismatch")
    probe.require(h["mask_id"] == probe.MASK and h["eos_id"] == probe.EOS, "Tokenizer drift")
    probe.emit("start", lane=a.lane, gpu=uuid, weights=h["weights"], scorer=h["scorer"])
    hashes = []
    for task in tasks:
        i = task["index"]
        prompt, _ = worker.canonical_prompt(h["tok"],task,refs[i])
        s,e = probe._run_one(h,task,prompt,4,task["seed"])
        checks = compare(s,e,len(prompt))
        row = dict(index=i,task_id=task["task_id"],seed=task["seed"],dataset=task["dataset"],
                   input_sha256=probe.digest(prompt),checks=checks,S=arm(s,h["tok"],task),
                   paid=arm(e,h["tok"],task))
        hashes.append(probe.digest(row))
        probe.emit("case", **row, hash=hashes[-1])
    probe.emit("complete", lane=a.lane, cases=hashes, indices=indices)


if __name__ == "__main__":
    main()

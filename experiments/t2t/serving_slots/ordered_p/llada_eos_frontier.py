"""Trace-prefix replay of an online EOS stop with fully billed final KV settlement."""
import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import mean

from . import llada_successor_writes as parent

B, MASK, EOS = 32, 156895, 156892


def terminal_end(ids, origin, head, end, eos, mask):
    """Absolute exclusive EOS boundary, or None if a still-masked row precedes it."""
    for pos in range(max(origin, head), min(end, head + B)):
        value = ids[pos]
        if value == mask:
            return None
        if value == eos:
            return pos + 1
    return None


def opportunity(c, eos=EOS, mask=MASK, offer=64):
    """Keep parent forwards through the signal; project all dirty rows without sampling.

    The returned `ids` are the actual proposed output, not the archived final answer.
    No logits or sampled IDs after the trigger enter the decision.
    """
    trace, origin = c["trace"], c["origin"]
    end = origin + c.get("cap", 2048)
    if (type(offer) is not int or not 1 <= offer <= 2*B or c["F"] != len(trace)
            or any(type(e["q"]) is not int or not 1 <= e["q"] <= offer for e in trace)
            or c["Q"] != sum(e["q"] for e in trace)):
        raise ValueError("Invalid trace bill or regular offer")
    ids = [mask]*end
    charged = 0
    for i, e in enumerate(trace,1):
        if e["F_index"] != i or e["F"] != 1:
            raise ValueError("Nonsequential generation bill")
        charged += e["q"]
        for r, old, new in e["updates"]:
            if not origin <= r < end or ids[r] != old:
                raise ValueError("Token replay mismatch")
            ids[r] = new
        # An already-completed parent does not need an alternative stop.
        if i == len(trace) and not c.get("failure"):
            break
        head = e["retired"][-1]+B if e["retired"] else e["head_start"]
        stop = terminal_end(ids, origin, head, end, eos, mask)
        if stop is None:
            continue
        output = ids[origin:stop]
        if mask in output or eos in output[:-1]:
            raise ValueError("Incomplete earlier block or repeated EOS")
        debt = sorted(e["dirty_after"])
        if len(set(debt)) != len(debt):
            raise ValueError("Duplicate debt")
        return dict(triggered=True, signal_F=i, signal_Q=charged, stop=stop,
                    debt=debt, pay_F=ceil(len(debt)/offer), pay_Q=len(debt),
                    F=i+ceil(len(debt)/offer), Q=charged+len(debt),
                    ids=output, same_ids=output==c["output_ids"])
    return dict(triggered=False, signal_F=c["F"], signal_Q=c["Q"], stop=None, debt=[],
                pay_F=0, pay_Q=0, F=c["F"], Q=c["Q"], ids=c["output_ids"], same_ids=True)


def compact(c, result, special, score_ids):
    ids = result["ids"]
    n = sum(t not in special for t in ids)
    same = result["same_ids"]
    if same and n != c["N"]:
        raise ValueError("Delivery count did not reproduce")
    return dict(index=c["index"], task_id=c["task_id"], seed=c["seed"],
                original=dict(correct=c["correct"], F=c["F"], Q=c["Q"], N=c["N"]),
                proposed=dict(correct=c["correct"] if same else score_ids(ids),
                              N=n, F=result["F"], Q=result["Q"]),
                triggered=result["triggered"], same_ids=same,
                signal_F=result["signal_F"], pay_F=result["pay_F"], pay_Q=result["pay_Q"])


def summarize(rows):
    def arm(key):
        rs=[r[key] for r in rows]
        n,f,q=(sum(r[k] for r in rs) for k in ("N","F","Q"))
        return dict(correct=sum(r["correct"] for r in rs), N=n, F=f, Q=q,
                    macro_TPF=mean(r["N"]/r["F"] for r in rs), decoder_TE=n/q)
    return dict(cases=len(rows), original=arm("original"), proposed=arm("proposed"),
                triggered=sum(r["triggered"] for r in rows), same_ids=sum(r["same_ids"] for r in rows),
                pay_F=sum(r["pay_F"] for r in rows), pay_Q=sum(r["pay_Q"] for r in rows),
                original_only=sum(r["original"]["correct"] and not r["proposed"]["correct"] for r in rows),
                proposed_only=sum(r["proposed"]["correct"] and not r["original"]["correct"] for r in rows))


def main():
    from transformers import AutoTokenizer
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.evaluation.scoring import score
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("archive","checkpoint","samples"):
        ap.add_argument("--"+arg, type=Path, required=True)
    a=ap.parse_args()
    seal_raw=(a.archive/"paired-sealed.json").read_bytes()
    if sha256(seal_raw).hexdigest()!=parent.PARENT or sha256(a.samples.read_bytes()).hexdigest()!=parent.SAMPLES_SHA:
        raise ValueError("Unregistered archive or panel")
    seal=json.loads(seal_raw)
    parent.validate_seal(seal,90,30)
    tok=AutoTokenizer.from_pretrained(str(a.checkpoint),trust_remote_code=True,local_files_only=True)
    if tok.eos_token_id!=EOS or tok.convert_tokens_to_ids("<|mask|>")!=MASK:
        raise ValueError("Tokenizer identity mismatch")
    tasks=load_tasks(a.samples)
    rows=[]
    for lane in ("H0","H4"):
        if (a.archive/lane/"exit").read_text().strip()!="0":
            raise ValueError("Incomplete parent")
        reg, _, complete, _=parent.validate_lane(a.archive,lane,seal,90)
        for i in reg["indices"]:
            c=parent.load_case(a.archive,lane,i,seal["cases"][i],complete)["single"]["case"]
            if c["failure"] or c["task_id"]!=tasks[i]["task_id"] or c["seed"]!=tasks[i]["seed"]:
                raise ValueError("Parent failure or task mismatch")
            r=opportunity(c)
            rows.append(compact(c,r,set(tok.all_special_ids)|{MASK,EOS},
                                lambda ids:bool(score(tok.decode(ids,skip_special_tokens=True),tasks[i])["correct"])))
    rows.sort(key=lambda r:r["index"])
    if [r["index"] for r in rows]!=list(range(90)):
        raise ValueError("Missing rows")
    print(json.dumps(dict(schema="llada-paid-eos-replay-v1", q=64, parent=parent.PARENT,
                          method="GPU parent trace prefixes; final writeback cost replayed, not executed",
                          all90=summarize(rows), original30=summarize(rows[:30]),
                          new60=summarize(rows[30:]), cases=rows), indent=2))


if __name__ == "__main__":
    main()

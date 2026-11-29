"""Reduce the paired fourth-arm screen after the three-arm receipt verifier passes."""
import argparse
import json
import hashlib
import statistics
import subprocess
import sys
from pathlib import Path


def reduce(run):
    triple = json.loads(subprocess.check_output([sys.executable, "-B", str(run/"verify.py")]))
    reg = json.loads((run/"registration.json").read_bytes())
    q, cases = reg["q"], reg["cases"]
    records = [json.loads((run/"receipts"/f"case-{i:02}.json").read_bytes()) for i in cases]
    values = []
    for row in records:
        ref = row["ungated"]
        assert type(ref["correct"]) is bool and ref["N"] >= 0
        bill = ref["bill"]
        assert bill["F"] == bill["D"] + bill["E"] and bill["peak_decoder_Q"] == q
        assert 0 < bill["D"] <= bill["Q"] <= q * bill["D"]
        if ref["fork_tick"] is None:
            assert (ref["output_sha256"] == row["output_sha256"]["apply"]
                    and ref["bill"] == row["arms"]["apply"]["bill"]
                    and ref["N"] == row["arms"]["apply"]["N"]
                    and ref["correct"] == row["arms"]["apply"]["correct"])
        for arm in ("observer", "apply"):
            for e in row["arms"][arm]["agreement"]["extra_events"]:
                edge = max((p for p,t in zip(e["positions"],e["native"]) if t), default=-1)
                assert all(p <= edge for p in e["extra"])
        values.append(ref)
    d = {k: sum(x["bill"][k] for x in values) for k in ("D","E","F","Q","encoder_Q")}
    d.update(correct=sum(x["correct"] for x in values), N=sum(x["N"] for x in values))
    d.update(macro_tpf=statistics.mean(x["N"]/x["bill"]["F"] for x in values), decoder_te=d["N"]/d["Q"])
    return dict(schema="gemma-stock-native-span-six-v1", q=q, n=len(values),
                metrics=dict(stock=triple["metrics"]["stock"], unrestricted=d, restricted=triple["metrics"]["apply"]),
                fork_cases=[r["index"] for r in records if r["ungated"]["fork_tick"] is not None],
                cases=[dict(index=r["index"], seed=r["seed"], first_cut=r["ungated"]["fork_tick"],
                            correct=[r["arms"]["stock"]["correct"], r["ungated"]["correct"], r["arms"]["apply"]["correct"]])
                       for r in records], sha256=triple["sha256"], policy_sha256=reg["native_span_sha256"],
                wrapper_sha256=hashlib.sha256((run/"gemma_native_span_screen.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    print(json.dumps(reduce(p.parse_args().run),indent=2))

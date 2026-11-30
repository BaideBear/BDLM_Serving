"""Fixed small-offer GPU qualification. Emit one complete candidate receipt per task."""
import argparse
import json
import os
import socket
from hashlib import sha256
from pathlib import Path

from .llada_paid_eos_probe import CAP, EOS, MASK, digest, require

TIERS = (16, 8, 4)
CANDIDATE = "a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8"
SEALS = {4: "11bce4fedcc90c0ad6811b15a6e540f6bd11cba4c4421ca5624a3949571dd9c9",
         8: "ca2c96e1b830f514c8c28c0b97ed5ece637ab6ddaa2bbd0af84941db562f8511",
         16: "46fef7d07487cbb9b719b04e957b48ae1b60af42a7e6dfcd23bcaf8b52b58752"}
PROTOCOL = "llada-fixed-small-eos-release90-v1"


def checked_stop(report, q, origin):
    trace, ids = report["trace"], report["output_ids"]
    signal, end = report["eos_signal_F"], report["eos_stop"]
    require(len(trace) == report["F"] and sum(e["q"] for e in trace) == report["Q"],
            "unreconciled forward ledger")
    require(not report["joint_F"] and not report["OPEN_F"], "unexpected successor")
    for k, e in enumerate(trace, 1):
        n = e["q"]
        require(0 < n <= q and e["offer"] == q and e["F_index"] == k and e["F"] == 1
                and n == e["lm_head_q"] == len(set(e["rows"])) == len(e["rows"])
                and e["layer_physical_q"] == e["layer_kv_writes"] == [n]*20,
                f"unbilled geometry at {k}")
        require(e["phase"] == ("paid_eos" if signal is not None and k > signal else "ordinary"),
                "unexpected phase")
    if signal is None:
        require(end is None and report["eos_settle_F"] == report["eos_settle_Q"] == 0,
                "fabricated stop")
        return {"early_stop": False, "delivered_eos": EOS in ids, "settle_F": 0, "settle_Q": 0}
    require(1 <= signal <= len(trace) and ids and ids[-1] == EOS and EOS not in ids[:-1]
            and MASK not in ids and len(ids) == end-origin and not report["failure"],
            "invalid published EOS")
    debt = trace[signal-1]["dirty_after"]
    billed = 0
    for e in trace[signal:]:
        rows, rest = debt[:q], debt[q:]
        require(rows and e["rows"] == e["dirty_paid"] == rows and e["dirty_before"] == debt
                and e["dirty_after"] == rest and not any(e[k] for k in
                    ("sampled", "updates", "retired", "promoted", "discarded_debt")),
                "terminal step sampled, discarded or failed to pay a changed row")
        billed += len(rows)
        debt = rest
    require(not debt and report["eos_settle_F"] == len(trace)-signal
            and report["eos_settle_Q"] == billed, "unpaid terminal debt")
    return {"early_stop": True, "delivered_eos": True, "settle_F": len(trace)-signal, "settle_Q": billed}


def emit(kind, **row):
    print(json.dumps(dict(kind=kind, **row), allow_nan=False, separators=(",", ":")), flush=True)


def main():
    from .llada_combined_request import open_combined_request
    from .llada_open32 import NONCONVERGENT
    from .llada_paid_eos_formal import arm
    from .llada_v5_2b_run import load_inputs, SAMPLES_SHA
    from .. import shared_llada_worker as worker
    from ..shared_fixed_shard import DEVICES
    import torch
    import transformers

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", choices=("A2", "A3"))
    ap.add_argument("--skip", default="", help="already sealed Q:index pairs, comma separated")
    a = ap.parse_args()
    uuid = DEVICES["A800:"+a.lane[1:]]
    here = Path(__file__).resolve().parent
    require(sha256((here/"llada_combined_request.py").read_bytes()).hexdigest() == CANDIDATE,
            "candidate changed")
    require(socket.gethostname().split(".")[0] == "n1" and os.environ.get("CUDA_VISIBLE_DEVICES") == uuid
            and torch.cuda.device_count() == 1 and "A800" in torch.cuda.get_device_name(0)
            and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == uuid[4:].lower(), "unexpected GPU")
    history = {}
    for q in TIERS:
        raw = (here/"paired_results"/f"llada-paid-eos-q{q}.json").read_bytes()
        require(sha256(raw).hexdigest() == SEALS[q], "unregistered parent receipt")
        history[q] = {r["index"]: r for r in json.loads(raw)["rows"]}
    tasks, refs = load_inputs(Path("/gs/code/samples.json"), Path("/dev/shm/llada-refs/llada21"))
    def assigned(q, i):
        orig = history[q][i]["lane"]
        return orig if orig in ("A2", "A3") else history[16][i]["lane"]
    plan = [(q, i) for i in range(90) for q in TIERS if assigned(q, i) == a.lane]
    skip = {tuple(map(int, t.split(":"))) for t in a.skip.split(",") if t}
    require(skip <= set(plan), "unregistered skip")
    jobs = [k for k in plan if k not in skip]
    emit("registration", protocol=PROTOCOL, lane=a.lane, uuid=uuid, samples=SAMPLES_SHA,
         candidate=CANDIDATE, runner=sha256(Path(__file__).read_bytes()).hexdigest(),
         plan=plan, skip=sorted(skip), cap=CAP, p=[1, 8], thresholds=[.85, .50],
         history=SEALS, prompt_ids_sha256=digest(refs))
    if not jobs:
        return
    handle = worker.load(Path("/gs/models/LLaDA2.1-mini"))
    require((handle["mask_id"], handle["eos_id"]) == (MASK, EOS), "wrong tokenizer")
    emit("start", uuid=uuid, torch=torch.__version__, transformers=transformers.__version__,
         cuda=torch.version.cuda, weights=handle["weights"], fingerprint=handle["fingerprint"],
         scorer=handle["scorer"])
    hashes = []
    for q, i in jobs:
        task, old = tasks[i], history[q][i]
        prompt, _ = worker.canonical_prompt(handle["tok"], task, refs[i])
        require(all(old[k] == task[k] for k in ("index", "seed", "dataset", "task_id"))
                and old["input_sha256"] == digest(prompt), "task identity changed")
        model = handle["model"]
        with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
            torch.manual_seed(task["seed"])
            req = open_combined_request(model, prompt, q, CAP, MASK, [EOS])
            failure = None
            while not req.done:
                try:
                    req.step()
                except RuntimeError as exc:
                    if str(exc) != NONCONVERGENT:
                        raise
                    failure = NONCONVERGENT
                    break
            report = dict(req.report(), failure=failure)
        stop = checked_stop(report, q, len(prompt))
        score = arm(report, handle["tok"], task)
        row = dict(protocol=PROTOCOL, candidate=CANDIDATE, q=q, lane=a.lane, uuid=uuid,
                   **{k:task[k] for k in ("index", "task_id", "seed", "dataset")},
                   input_sha256=old["input_sha256"], origin=len(prompt), score=score, eos=stop,
                   historical_lane=old["lane"], same_historical_device=(old["lane"] == a.lane),
                   agrees_with_parent=(score == old["paid"]), output_ids=report["output_ids"])
        hashes.append(digest(row))
        emit("case", sha256=hashes[-1], row=row)
    emit("complete", lane=a.lane, cases=hashes)


if __name__ == "__main__":
    main()

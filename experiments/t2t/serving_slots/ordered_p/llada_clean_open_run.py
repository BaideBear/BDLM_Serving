"""A2/A3 fixed-Q4 paired deployment for the user-owned llada_clean_open module.

arm='L' is the original strategy; arm='C' is the single-variable correction.
Both run on the same GPU, prompt and seed.  The S row is the frozen Q4 reference,
never a same-card claim.  The user's module supplies run_case/audit_pair; this
file only orchestrates, records and streams.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from .llada_open32 import Law, OFFERS, SHARES

Q = 4
CAP = 2048
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
P_SCHEMA = "llada21-ordered-mask-right-prefix-frozen-v1"
LANES = {
    "A2": ("GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5", 2),
    "A3": ("GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c", 3),
}
S_SOURCE = "frozen llada21-S-evidence; not same-card"


class DeployError(RuntimeError):
    pass


def need(ok, reason):
    if not ok:
        raise DeployError(reason)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def shard(lane):
    need(lane in LANES, "unknown lane")
    return tuple(range(0 if lane == "A2" else 1, 90, 2))


def module():
    from . import llada_clean_open
    return llada_clean_open


def check_api():
    m = module()
    for name in ("run_case", "audit_pair"):
        need(callable(getattr(m, name, None)), f"module has no callable {name}")
    params = list(inspect.signature(m.run_case).parameters)
    need(params[:7] == ["handle", "task", "prompt", "cap", "q", "law", "arm"],
         f"run_case signature changed: {params}")
    need(list(inspect.signature(m.audit_pair).parameters)[:3] ==
         ["stock", "candidate", "q"], "audit_pair signature changed")


def frozen_p(path):
    raw = Path(path).read_bytes()
    rec = json.loads(raw)
    need(rec.get("schema") == P_SCHEMA and rec.get("status") == "frozen"
         and rec.get("selection_arms") == ["S"]
         and rec.get("samples_sha256") == SAMPLES_SHA
         and tuple(rec.get("p", ())) == (1, 8), "wrong frozen Q4 p registration")
    return Law(*rec["p"]), sha256(raw).hexdigest()


def reference_rows(ref_dir):
    out = {}
    for i in range(90):
        path = Path(ref_dir) / f"{i:02d}-native32.json"
        rec = json.loads(path.read_bytes())
        need(rec["index"] == i and rec["generation_cap"] == CAP,
             f"bad native reference {i}")
        out[i] = rec
    return out


def s_rows(root, law):
    root = Path(root)
    evidence = json.loads((root / "llada21-S-evidence.json").read_bytes())
    label = f"{law.num}/{law.den}"
    out = {}
    for i in range(90):
        sub = root / ("H4" if i % 2 else "H0")
        path = sub / f"q4-{i:02d}-{law.num}of{law.den}.json"
        raw = path.read_bytes()
        need(sha256(raw).hexdigest() == evidence["source_rows"][f"{i}:4:{label}"],
             f"changed frozen S parent {i}")
        case = json.loads(raw)
        a = case["actual"]
        need(a["index"] == i and a["q"] == Q, f"wrong S parent {i}")
        out[i] = dict(index=i, dataset=a["dataset"], task_id=a["task_id"], seed=a["seed"],
                      input_sha256=a["input_sha256"], correct=bool(a["correct"]),
                      N=a["N"], F=a["F"], Q=a["decoder_Q"], score=a["score"],
                      failure=a.get("failure"), source=S_SOURCE,
                      source_sha256=sha256(raw).hexdigest())
    return out


def bill(row):
    need(row.get("index") is not None and "input_sha256" in row, "malformed run_case row")
    ids = row.get("output_ids")
    return dict(
        arm=row["arm"], N=row["N"], F=row["F"], Q=row["Q"],
        decoder_Q=row.get("decoder_Q", row["Q"]), correct=bool(row["correct"]),
        score=row["score"], failure=row.get("failure"),
        input_sha256=row["input_sha256"],
        ids_sha=(digest(ids) if ids is not None else row.get("ids_sha")),
        prepay_F=row.get("prepay_F"), prepay_Q=row.get("prepay_Q"),
    )


def paired(handle, task, prompt, law, m):
    stock = m.run_case(handle, task, prompt, CAP, Q, law, arm="L")
    cand = m.run_case(handle, task, prompt, CAP, Q, law, arm="C")
    need(stock["arm"] == "L" and cand["arm"] == "C", "arm changed")
    need(stock["index"] == cand["index"] == task["index"], "task changed")
    need(stock["seed"] == cand["seed"] == task["seed"], "seed changed")
    need(stock["input_sha256"] == cand["input_sha256"], "prompt hash changed")
    audit = m.audit_pair(stock, cand, Q)
    need(isinstance(audit, dict), "audit_pair did not return a dict")
    return stock, cand, audit


def visible_open(trace):
    return any(e.get("phase") == "open32" or e.get("open", {}).get("kind") == "tail"
               for e in trace)


def physical_gpu(uuid):
    out = subprocess.check_output(
        ["nvidia-smi", "-i", uuid, "--query-gpu=index,name,uuid",
         "--format=csv,noheader"], text=True).strip()
    idx, name, seen = [x.strip() for x in out.split(",")]
    need(seen == uuid, "nvidia-smi reports a different UUID")
    return dict(index=int(idx), name=name, uuid=seen)


def stack(handle, args, law):
    import torch
    import transformers
    src = Path(__file__).resolve().parents[4]
    phys = physical_gpu(os.environ["CUDA_VISIBLE_DEVICES"])
    torch_uuid = str(torch.cuda.get_device_properties(0).uuid)
    need(torch_uuid.lower().removeprefix("gpu-") ==
         os.environ["CUDA_VISIBLE_DEVICES"].lower().removeprefix("gpu-"),
         "torch sees a different physical GPU")
    need(torch.cuda.get_device_name(0) == phys["name"], "GPU name mismatch")
    files = {}
    for name in ("experiments/t2t/serving_slots/ordered_p/llada_clean_open.py",
                 "experiments/t2t/serving_slots/ordered_p/llada_clean_open_run.py",
                 "bdlm_serving/evaluation/scoring.py",
                 "bdlm_serving/methods/t2t/llada_budget_request.py",
                 "experiments/t2t/serving_slots/shared_llada_worker.py"):
        files[name] = file_sha(src / name)
    return dict(protocol="llada21-clean-open-q4-L-C-v1", host=socket.gethostname(),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"], lane=args.lane,
                physical_index=phys["index"], gpu_name=phys["name"],
                torch_uuid=torch_uuid,
                cuda=torch.version.cuda, torch=torch.__version__,
                transformers=transformers.__version__,
                checkpoint=handle["fingerprint"], weights=handle["weights"],
                scorer=handle["scorer"], q=Q, p=[law.num, law.den], cap=CAP,
                indices=list(shard(args.lane)), files=files)


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"),
                     allow_nan=False), flush=True)


def read_preflight(path):
    for line in Path(path).read_bytes().splitlines():
        if line.startswith(b'{"kind":"preflight"'):
            return json.loads(line)
    raise DeployError("missing preflight row")


def load_handle(checkpoint, before=None):
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    if before is not None:
        before()
    return worker.load(checkpoint)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("check", "preflight", "run"))
    ap.add_argument("--lane", choices=tuple(LANES), required=False)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--frozen-p", type=Path)
    ap.add_argument("--samples", type=Path)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--s-root", type=Path)
    ap.add_argument("--preflight-json", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    if a.mode == "check":
        need(a.frozen_p and a.samples and a.reference, "missing inputs")
        need(file_sha(a.samples) == SAMPLES_SHA, "wrong frozen-90 samples")
        law, p_sha = frozen_p(a.frozen_p)
        refs = reference_rows(a.reference)
        s = s_rows(a.s_root, law) if a.s_root else None
        check_api()
        cover = set()
        for lane in LANES:
            part = set(shard(lane))
            need(len(part) == 45 and not cover & part, "overlapping A2/A3 shard")
            cover |= part
        need(cover == set(range(90)), "A2/A3 shards do not cover the frozen 90")
        emit("check", q=Q, p=[law.num, law.den], frozen_p_sha=p_sha,
             samples_sha=SAMPLES_SHA, refs=len(refs), s_rows=(len(s) if s else None),
             shards={lane: list(shard(lane)) for lane in LANES},
             api="ok", amd_arm="C", control_arm="L", same_card_S=False)
        return 0

    need(a.lane in LANES, "lane is required")
    uuid = LANES[a.lane][0]
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "wrong lane GPU")
    need(a.checkpoint and a.frozen_p and a.samples and a.reference,
         "missing inputs")
    law, p_sha = frozen_p(a.frozen_p)
    need(file_sha(a.samples) == SAMPLES_SHA, "wrong frozen-90 samples")
    m = module()
    check_api()

    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from bdlm_serving.evaluation.frozen90 import load_tasks

    need(torch.cuda.device_count() == 1, "expected one lane GPU")
    tasks = load_tasks(a.samples)
    refs = reference_rows(a.reference)
    s = s_rows(a.s_root, law) if a.s_root else None
    handle = load_handle(a.checkpoint)
    stack_doc = stack(handle, a, law)
    emit("start", mode=a.mode, lane=a.lane, gpu=uuid, q=Q, p=[law.num, law.den],
         cap=CAP, indices=list(shard(a.lane)), samples_sha=SAMPLES_SHA,
         frozen_p_sha=p_sha, same_card_S=False, stack=stack_doc)

    if a.mode == "preflight":
        witness = None
        for i in list(shard(a.lane))[:3]:
            prompt, _ = worker.canonical_prompt(handle["tok"], tasks[i], refs[i]["prompt_ids"])
            stock, cand, audit = paired(handle, tasks[i], prompt, law, m)
            need(audit.get("prepay_F") == cand.get("prepay_F")
                 and audit.get("prepay_Q") == cand.get("prepay_Q"),
                 "audit prepay does not match the C row")
            if (audit.get("prepay_F", 0) > 0 and audit.get("prepay_Q", 0) > 0
                    and visible_open(cand["trace"])):
                witness = (i, stock, cand, audit)
                break
        need(witness is not None,
             "no qualifying prepay + visible OPEN witness in the first 3 shard cases")
        i, stock, cand, audit = witness
        emit("preflight", lane=a.lane, index=i, L=bill(stock), C=bill(cand),
             audit=audit, stack_sha256=digest(stack_doc), same_card_S=False,
             s_reference=(s[i] if s else None))
        return 0

    need(a.preflight_json and a.preflight_json.is_file(), "formal run needs preflight")
    pre = read_preflight(a.preflight_json)
    need(pre.get("stack_sha256") == digest(stack_doc), "preflight stack changed")
    indices = list(shard(a.lane))
    if a.limit is not None:
        need(0 < a.limit <= len(indices), "invalid limit")
        indices = indices[:a.limit]
    rows = []
    for i in indices:
        prompt, _ = worker.canonical_prompt(handle["tok"], tasks[i], refs[i]["prompt_ids"])
        stock, cand, audit = paired(handle, tasks[i], prompt, law, m)
        need(audit.get("prepay_F") == cand.get("prepay_F")
             and audit.get("prepay_Q") == cand.get("prepay_Q"),
             "audit prepay does not match the C row")
        row = dict(lane=a.lane, gpu=uuid, index=i,
                   dataset=tasks[i]["dataset"], task_id=tasks[i]["task_id"],
                   seed=tasks[i]["seed"], q=Q, p=[law.num, law.den],
                   input_sha256=stock["input_sha256"],
                   L=bill(stock), C=bill(cand), audit=audit,
                   S_frozen=(s[i] if s else None),
                   same_card_S=False)
        rows.append(row)
        emit("case", **row)
    emit("complete", lane=a.lane, cases=len(rows),
         audit_errors=0,
         L_correct=sum(r["L"]["correct"] for r in rows),
         C_correct=sum(r["C"]["correct"] for r in rows),
         L_N=sum(r["L"]["N"] for r in rows), C_N=sum(r["C"]["N"] for r in rows),
         L_F=sum(r["L"]["F"] for r in rows), C_F=sum(r["C"]["F"] for r in rows),
         L_Q=sum(r["L"]["Q"] for r in rows), C_Q=sum(r["C"]["Q"] for r in rows),
         prepay_F=sum((r["C"]["prepay_F"] or 0) for r in rows),
         prepay_Q=sum((r["C"]["prepay_Q"] or 0) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

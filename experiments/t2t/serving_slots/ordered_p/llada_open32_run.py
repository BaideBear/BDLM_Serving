"""Foreground-only CUDA entry point; never acquires, releases or replaces a GPU holder."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket

from .llada_open32 import Law, NONCONVERGENT, OFFERS, Request, SHARES

ROOT = Path(__file__).resolve().parents[4]
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
PROTOCOL = "llada21-tail-open32-v5-no-E"
P_SCHEMA = "llada21-ordered-mask-right-prefix-frozen-v1"
REQUIRED_SOURCE = (
    "bdlm_serving/methods/t2t/active_coverage.py",
    "bdlm_serving/methods/t2t/budget_family.py",
    "bdlm_serving/methods/t2t/unified_rows.py",
    "bdlm_serving/methods/t2t/llada_budget_request.py",
    "bdlm_serving/methods/t2t/llada_sparse.py",
    "bdlm_serving/methods/optimus/upstream.py",
    "bdlm_serving/runtime/serial.py",
    "experiments/t2t/serving_slots/unified_llada.py",
    "experiments/t2t/serving_slots/cross_race_llada.py",
    "experiments/t2t/serving_slots/llada_fixed_family_eval.py",
    "experiments/t2t/serving_slots/shared_llada_worker.py",
    *("experiments/t2t/serving_slots/ordered_p/llada_open32" + suffix + ".py"
      for suffix in ("", "_cuda", "_probe", "_run")),
)


def freeze(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Frozen-p registration SHA256 mismatch")
    record = json.loads(raw)
    p = record.get("p")
    evidence = record.get("p_only_evidence_sha256")
    if (record.get("schema") != P_SCHEMA or record.get("status") != "frozen"
            or record.get("selection_arms") != ["S"] or record.get("samples_sha256") != SAMPLES_SHA
            or not isinstance(p, list) or tuple(p) not in SHARES
            or not all(type(x) is int for x in p)
            or not isinstance(evidence, str) or len(evidence) != 64
            or not all(c in "0123456789abcdef" for c in evidence)):
        raise ValueError("Expected a frozen model-wide p chosen from the registered S-only search")
    return Law(*p)


def write(path, result):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def stack_identity(handle, args, law):
    import torch
    import transformers

    return dict(protocol=PROTOCOL, host=socket.gethostname(), gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                gpu_name=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                torch=torch.__version__, transformers=transformers.__version__,
                checkpoint=handle["fingerprint"], weights=handle["weights"], scorer=handle["scorer"],
                files={name: sha256((ROOT/name).read_bytes()).hexdigest() for name in REQUIRED_SOURCE},
                q=args.q, p=[law.num, law.den], m2t=.85, t2t=.50, batch=1)


def run_case(handle, task, prompt, cap, q, law, arm):
    import torch
    from bdlm_serving.evaluation import scoring
    from .llada_open32_cuda import CudaBackend

    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    failure = None
    with torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]):
        torch.manual_seed(task["seed"])
        request = Request(CudaBackend(model, len(prompt)+cap), prompt, cap=cap, q=q, arm=arm,
                          law=law, mask_id=mask, eos_ids=[eos])
        while not request.done:
            try:
                request.step()
            except RuntimeError as exc:
                if str(exc) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
    result = request.report()
    output = result["output_ids"]
    if not failure and (not output or mask in output or eos in output[:-1]
                        or not (len(output) == cap or (len(output) < cap and output[-1] == eos))):
        raise RuntimeError("Invalid final delivery")
    special = set(tok.all_special_ids) | {mask, eos}
    n = sum(v not in special for v in output)
    score = ({"correct": False, "reason": "generation_failed"} if failure
             else scoring.score(tok.decode(output, skip_special_tokens=True), task))
    return dict(**{k: task[k] for k in ("index", "dataset", "task_id", "seed")},
                **result, decoder_F=result["F"], decoder_Q=result["Q"], encoder_F=0,
                N=n, TPF=n/result["F"], arm=arm, score=score, correct=bool(score["correct"]),
                input_sha256=sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest(),
                failure=failure)


def confirm_parent(row, case_path, expected_sha, law, q):
    raw = case_path.read_bytes()
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Changed S-only parent case")
    case = json.loads(raw)
    a = case["actual"]
    from fractions import Fraction
    if row["arm"] != "S" or Fraction(case["p"]) != Fraction(law.num, law.den) or a["q"] != q:
        raise ValueError("Wrong S-only parent assignment")
    for key in ("index", "dataset", "task_id", "seed", "prefill_Q", "input_sha256", "output_ids",
                "correct", "score", "failure", "F", "N", "decoder_Q"):
        if row[key] != a[key]:
            raise ValueError(f"S differs from S-only parent: case={row['index']} q={q} {key}")
    if len(row["trace"]) != len(a["trace"]) or len(a["trace"]) != a["F"]:
        raise ValueError("Different numbers of paid calls in S and parent")
    for t, (x, y) in enumerate(zip(row["trace"], a["trace"])):
        for key in ("rows", "sampled", "prefix", "cold", "dirty_before", "dirty_after", "layer_physical_q"):
            if x[key] != y[key]:
                raise ValueError(f"S differs from parent: case={row['index']} q={q} t={t} {key}")
    return expected_sha


def arm_order(index, include_d):
    arms = ("S", "L", "D") if include_d else ("S", "L")
    offset = index % len(arms)
    return arms[offset:] + arms[:offset]


def main(argv=None, handle=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    probe = sub.add_parser("probe", help="protocol only; never opens a frozen-90 dataset")
    formal = sub.add_parser("formal", help="paired S/L (optional D) on explicit frozen-90 indices")
    for p in (probe, formal):
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--q", type=int, choices=OFFERS, required=True)
        p.add_argument("--out", type=Path, required=True, help="new output path (file for probe, dir for formal)")
    probe.add_argument("--p", choices=tuple(f"{n}/{d}" for n, d in SHARES), required=True,
                       help="qualification parameter only; does not select or freeze p")
    formal.add_argument("--frozen-p", type=Path, required=True)
    formal.add_argument("--frozen-p-sha256", required=True)
    formal.add_argument("--parent-root", type=Path, required=True, help="sealed S-only H0/H4 receipts")
    formal.add_argument("--qualification", type=Path, required=True)
    formal.add_argument("--samples", type=Path, required=True)
    formal.add_argument("--reference", type=Path, required=True)
    formal.add_argument("--indices", nargs="+", type=int, required=True)
    formal.add_argument("--with-d", action="store_true", help="extra boundary attribution; S and L still run")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("--out must not exist")
    if args.mode == "formal":
        law = freeze(args.frozen_p, args.frozen_p_sha256)
        if (any(not 0 <= i < 90 for i in args.indices)
                or len(set(args.indices)) != len(args.indices)):
            parser.error("--indices must be unique and in [0,89]")
        if sha256(args.samples.read_bytes()).hexdigest() != SAMPLES_SHA:
            raise ValueError("Incorrect frozen-90 samples digest")
        probe_bytes = args.qualification.read_bytes()
        receipt = json.loads(probe_bytes)
        if (receipt.get("qualification", {}).get("status") != "pass"
                or receipt.get("stack", {}).get("p") != [law.num, law.den]
                or receipt.get("stack", {}).get("q") != args.q):
            raise ValueError("Need a passing qualification for the same fixed p and q")
    else:
        law = Law(*(int(s) for s in args.p.split("/")))

    if args.mode == "formal":
        from .freeze_s import read
        from fractions import Fraction
        evidence = read(args.parent_root/"llada21-S-evidence.json",
                        json.loads(args.frozen_p.read_bytes())["p_only_evidence_sha256"])
        label = str(Fraction(law.num, law.den))
        parents = {i: (args.parent_root/("H4" if i % 2 else "H0")/
                       f"q{args.q}-{i:02d}-{law.num}of{law.den}.json",
                       evidence["source_rows"][f"{i}:{args.q}:{label}"]) for i in args.indices}

    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from .llada_open32_probe import qualification

    if handle is None:
        handle = worker.load(args.checkpoint)
    stack = stack_identity(handle, args, law)
    if args.mode == "probe":
        result = qualification(handle, args.q, law)
        write(args.out, dict(stack=stack, qualification=result))
        print(json.dumps(result), flush=True)
        return
    if receipt["stack"] != stack:
        raise RuntimeError("Qualification was not produced by this GPU/stack/source/profile")

    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots.llada_fixed_family_eval import CAP

    tasks = load_tasks(args.samples)
    if len(tasks) != 90 or any(t["index"] != i for i, t in enumerate(tasks)):
        raise ValueError("Invalid frozen-90 task order")
    prompts = {}
    for i in args.indices:
        native = json.loads((args.reference/f"{i:02d}-native32.json").read_bytes())
        if native["index"] != i or native["generation_cap"] != CAP:
            raise ValueError(f"Wrong native prompt/cap for index {i}")
        prompts[i], _ = worker.canonical_prompt(handle["tok"], tasks[i], native["prompt_ids"])
    args.out.mkdir(mode=0o700)
    arms = ["S", "L", "D"] if args.with_d else ["S", "L"]
    registration = args.out/"registration.json"
    write(registration, dict(stack=stack, primary=["S", "L"], arms=arms, indices=args.indices,
                             samples_sha256=SAMPLES_SHA, cap=CAP,
                             qualification_sha256=sha256(probe_bytes).hexdigest(),
                             frozen_p_sha256=args.frozen_p_sha256))
    reg_sha = sha256(registration.read_bytes()).hexdigest()
    cases = {}
    for i in args.indices:
        for arm in arm_order(i, args.with_d):
            row = run_case(handle, tasks[i], prompts[i], CAP, args.q, law, arm)
            if arm == "S":
                row["parent_sha256"] = confirm_parent(row, *parents[i], law, args.q)
            dst = args.out/f"{i:02d}-{arm}.json"
            write(dst, dict(registration_sha256=reg_sha, **row))
            cases[dst.name] = sha256(dst.read_bytes()).hexdigest()
            print(json.dumps({k: row[k] for k in ("index", "arm", "correct", "N", "F", "Q", "OPEN_F")}),
                  flush=True)
    write(args.out/"complete.json", dict(registration_sha256=reg_sha, cases=cases))


if __name__ == "__main__":
    main()

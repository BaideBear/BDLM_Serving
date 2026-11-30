"""Four fixed requests, five real CUDA offers; no performance extrapolation."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .llada_open32_run import REQUIRED_SOURCE, ROOT, SAMPLES_SHA, freeze, stack_identity, write
from .llada_v5_2b import B, CAP, FROZEN_P_SHA, NONCONVERGENT, audit, digest, require

PROTOCOL = "llada-fixed-parity-h-v1"
MODULE_SHA = "24fce5cc88ab83268f91d3b441762b735cbd15863141ca0953953f9d7837a36d"
PRE_JSON_WORKER_SHA = "b5ea330d886e57b7871fb99e662823e0994a41884614656ac690665a5cfbd1ca"
OFFERS = (4, 8, 16, 32, 64)
LANES = {
    "H0": ("GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb", (0, 30)),
    "H4": ("GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e", (1, 31)),
}
TASKS = {0: ("gsm8k/167", 17000), 30: ("gsm8k/291", 17030),
         1: ("gsm8k/251", 17001), 31: ("gsm8k/472", 17031)}
# Exact complete.json bytes, not only the hashes listed inside those files.
MANIFESTS = {
    ("H0", 4): "9d7303f16d0632094a34f334b4f0a1e3c6a94ad0e78abe02ed39fcf60a1ef91e",
    ("H0", 8): "5bbe9e652a04a9970e0e846271e51aeda3e42d960ab5e1ed102d984e7c291408",
    ("H0", 16): "3e76aab89c2fdbc999b0e3c7869466cd5b826ecf5a76c42001a17b9408a6184e",
    ("H0", 64): "290c5320e8d005da38818575ac57f3d3e4587f5cd6faa518a42d46e753815f0c",
    ("H4", 4): "6340134ff8b65c35fef71597f85ab412b433f4c925def5c4410a5d86cf51ca5c",
    ("H4", 8): "a6846e055a77b4b481bdfd3d69d39551459efec3868f369455d937ed338ed943",
    ("H4", 16): "ac0e2e52d89e4973fd60840543663520eae434c2e83e5c56b043f66bc975f7a4",
    ("H4", 64): "cba8737035a6e7ab30211843ae1349f3b225d38cdda29516e5ba9644a1068a93",
}
REG64 = {
    "H0": "d0d89aa49ba3b37d618cd4ce4bc325e255cbdb224b9b7b5cf99e8eb6bc4ac52e",
    "H4": "733ac7fd5d595adfb96782a862245a3e351355288dd20076e914890265d397cb",
}
SEALED64 = "ff2d84c6a1cb807a865fe4b21a49a1f396837df612dfa92da455122bf73b7dc3"
STACK_KEYS = ("host", "gpu", "gpu_name", "cuda", "torch", "transformers", "checkpoint",
              "weights", "scorer", "files", "p", "m2t", "t2t", "batch")
PROJECT = ("F", "q", "visible_kv", "layer_physical_q", "expert_extra_calls",
           "layer_kv_writes", "lm_head_q")
EVENT = PROJECT + ("phase", "rows", "masked_kv", "F_index", "head_start", "offer",
                   "head_rows", "tail_rows", "cold", "sampled", "prefix", "dirty_before",
                   "dirty_paid", "dirty_after", "discarded_debt", "updates", "retired", "promoted")
TOTAL = ("F", "Q", "ordinary_F", "ordinary_Q", "OPEN_F", "OPEN_Q", "early_OPEN_F",
         "boundary_OPEN_F", "max_decoder_Q", "prefill_F", "prefill_Q", "rebuild_F", "rebuild_Q",
         "discarded_tail_Q", "tail_Q", "ordinary_tail_Q", "promoted", "discarded",
         "retirement_F", "signals", "output_ids", "failure")
META = ("index", "dataset", "task_id", "seed")


def read(path, expected=None):
    raw = path.read_bytes()
    checksum = sha256(raw).hexdigest()
    require(expected is None or checksum == expected, f"SHA-256 mismatch: {path}")
    return json.loads(raw), checksum


def task_identity(row, i):
    require(row["index"] == i and row["dataset"] == "gsm8k"
            and (row["task_id"], row["seed"]) == TASKS[i], f"Frozen task mismatch: #{i}")


def archived(base, lane):
    gpu, indices = LANES[lane]
    result = {}
    root = base / "results"
    joint = root / "ordered-mask-right-prefix-1130-v1" / "llada-q64-secondary-fallback-h-v1"
    seal, _ = read(joint/"paired-sealed.json", SEALED64)
    require(seal["q"] == 64 and seal["p"] == [1, 8] and seal["thresholds"] == [.85, .50]
            and seal["samples_sha256"] == SAMPLES_SHA, "Wrong Q64 seal")
    for q in (4, 8, 16, 64):
        folder = joint/lane if q == 64 else root/"ordered-open32-paired-h-v1"/lane/f"q{q}"
        complete, manifest = read(folder/"complete.json", MANIFESTS[lane, q])
        reg, reg_sha = read(folder/"registration.json",
                            REG64[lane] if q == 64 else complete["registration_sha256"])
        stack = reg["stack"]
        require(stack["gpu"] == gpu and stack["q"] == q and stack["p"] == [1, 8]
                and (stack["m2t"], stack["t2t"], stack["batch"]) == (.85, .50, 1)
                and all(i in reg["indices"] for i in indices), "Wrong archived device/profile")
        if q == 64:
            require(reg["protocol"] == seal["protocol"] == "q64-secondary-fallback-v1"
                    and reg["gate"]["status"] == "pass"
                    and reg["samples"] == SAMPLES_SHA and reg_sha == seal["registration_sha256"][lane]
                    and (folder/"exit").read_text().strip() == "0", "Incomplete Q64 archive")
        else:
            require(reg["samples_sha256"] == SAMPLES_SHA and reg["cap"] == CAP
                    and reg["frozen_p_sha256"] == FROZEN_P_SHA and "S" in reg["arms"],
                    "Wrong archived S protocol")
        for i in indices:
            name = f"{i:02d}.json" if q == 64 else f"{i:02d}-S.json"
            row, checksum = read(folder/name, complete["files" if q == 64 else "cases"][name])
            if q == 64:
                require(row["index"] == i, "Wrong Q64 outer receipt")
                row = row["single"]["case"]
                summary = seal["cases"][i]
                require(all(summary[k] == row[k] for k in META)
                        and all(row[k] == v for k, v in summary["single"].items()), "Wrong Q64 arm")
            else:
                require(row["arm"] == "S" and row["registration_sha256"] == reg_sha,
                        "Wrong S arm/registration")
            task_identity(row, i)
            result[i, q] = row, dict(kind="archived_single" if q == 64 else "archived_S",
                                    path=str(folder/name), sha256=checksum, manifest_sha256=manifest,
                                    registration_sha256=reg_sha), stack
    return result


def normalized(row, q, origin, mask, eos):
    # The allowlist omits head_dense (RequestB only), family/report aliases,
    # scorer presentation, and timing. No projection or update field is omitted.
    trace = [{k: e[k] for k in EVENT} for e in row["trace"]]
    for e in trace:
        e["updates"] = [list(update) for update in e["updates"]]
    require(all("open" not in e for e in row["trace"]), "Unexpected OPEN")
    out = {k: row[k] for k in TOTAL}
    out["retirement_F"] = {str(k): v for k, v in out["retirement_F"].items()}
    out["trace"] = trace
    out["early_resident"] = row["early_resident"] if "early_resident" in row else row["opened"]
    out["joint_F"] = sum(e["phase"] == "dense_joint" for e in trace)
    out["joint_Q"] = sum(e["q"] for e in trace if e["phase"] == "dense_joint")
    for k in ("joint_F", "joint_Q"):
        require(k not in row or row[k] == out[k], f"Incorrect {k}")
    audit(out, origin, CAP, mask, eos, offer=q)
    return out


def verify_projections(tape, row, prompt, mask):
    ids = list(prompt) + [mask]*CAP
    require(len(tape) == row["F"] + row["prefill_F"], "Unreported physical forward")
    p, v, clean, end, proof = tape[0]
    require(p == list(range(len(prompt))) and v == prompt and clean == p and end == len(prompt)
            and proof["q"] == row["prefill_Q"] and proof["F"] == row["prefill_F"], "Physical prefill")
    for (p, v, clean, end, proof), e in zip(tape[1:], row["trace"], strict=True):
        require(p == e["rows"] and v == [ids[r] for r in p] and end == e["visible_kv"]
                and set(clean) == set(range(end))-set(e["masked_kv"])
                and all(proof[k] == e[k] for k in PROJECT),
                f"Real input/projection mismatch at F={e['F_index']}")
        for r, old, new in e["updates"]:
            require(ids[r] == old, f"Old token mismatch at F={e['F_index']}")
            ids[r] = new


def execute(handle, task, prompt, q, law, *, reference=False):
    import torch
    from .llada_fixed_request import open_request
    from .llada_open32_cuda import CudaBackend
    from .llada_v5_b32 import RequestB

    model, mask, eos = (handle[k] for k in ("model", "mask_id", "eos_id"))
    tape, failure = [], None
    project = CudaBackend.project

    def capture(self, rows, inputs, clean, end):
        proof, logits = project(self, rows, inputs, clean, end)
        tape.append((list(rows), list(inputs), sorted(clean), end, {k: proof[k] for k in PROJECT}))
        return proof, logits

    with (torch.inference_mode(), torch.random.fork_rng(devices=[model.device.index]),
          patch.object(CudaBackend, "project", capture)):
        torch.manual_seed(task["seed"])
        if reference:
            require(q == B, "RequestB control only runs at Q32")
            req = RequestB(CudaBackend(model, len(prompt)+CAP), list(prompt),
                           cap=CAP, arm="S", law=law, mask_id=mask, eos_ids=[eos])
        else:
            req = open_request(model, list(prompt), offer=q, cap=CAP, mask_id=mask, eos_ids=[eos])
        for _ in range(((len(prompt) % B + CAP + B - 1)//B + 1)*(8*B+2)):
            if req.done:
                break
            try:
                req.step()
            except RuntimeError as exc:
                if str(exc) != NONCONVERGENT:
                    raise
                failure = NONCONVERGENT
                break
        require(req.done != bool(failure), "Unexpected request termination")
        rng = digest([torch.random.get_rng_state().tolist(),
                      torch.cuda.get_rng_state(model.device).tolist()])
    row = normalized(dict(req.report(), failure=failure), q, len(prompt), mask, eos)
    verify_projections(tape, row, prompt, mask)
    return row, rng, digest(tape)


def differences(a, b):
    fields = [k for k in a if k != "trace" and a[k] != b[k]]
    for i, (x, y) in enumerate(zip(a["trace"], b["trace"]), 1):
        keys = [k for k in EVENT if x[k] != y[k]]
        if keys:
            return dict(fields=fields, first_different_F=i, event_fields=keys)
    extra = min(len(a["trace"]), len(b["trace"])) + 1 if a["F"] != b["F"] else None
    return dict(fields=fields, first_different_F=extra, event_fields=[])


def certified_comparison(row, a, b, q, worker_sha):
    def same_execution(x, y):
        return x == y and (q != B or all(
            row[f"candidate_{k}_sha256"] == row[f"reference_{k}_sha256"]
            for k in ("projection", "rng")))

    def outcome(x, y):
        if not same_execution(x, y):
            return "mismatch"
        return "matched_nonconvergence" if x["failure"] else "match"

    def with_tuples(x):
        return dict(x, trace=[dict(e, updates=[tuple(v) for v in e["updates"]]) for e in x["trace"]])

    # Reproduce the old worker's in-memory verdict, but decide parity only on
    # the stored JSON. Do not drop, sort, or otherwise change any write.
    old_a, old_b = a, b
    if worker_sha == PRE_JSON_WORKER_SHA:
        old_a = with_tuples(a)
        if q == B:
            old_b = with_tuples(b)
    require(row["difference"] == differences(old_a, old_b)
            and row["outcome"] == outcome(old_a, old_b), "Raw verdict not reproduced")
    return outcome(a, b), differences(a, b)


def run(args):
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from .llada_v5_2b_run import load_inputs
    base = args.base
    samples = base/"runtime/t2t-native-1125/prefix90/samples.json"
    ref = base/"runtime/t2t-native-1125/frozen90-native/llada21"
    law = freeze(args.frozen_p, FROZEN_P_SHA)
    here = Path(__file__).resolve().parent
    src = {n: sha256((here/n).read_bytes()).hexdigest() for n in
           ("llada_fixed_request.py", "llada_fixed_parity.py", "llada_v5_2b.py",
            "llada_v5_b32.py", "llada_open32.py", "llada_open32_cuda.py")}
    require(src["llada_fixed_request.py"] == MODULE_SHA, "Unapproved candidate SHA-256")
    gpu, indices = LANES[args.lane]
    old = archived(base, args.lane)
    reference_sources = {n: sha256((ROOT/n).read_bytes()).hexdigest() for n in REQUIRED_SOURCE}
    require(all(prior["files"] == reference_sources for _, _, prior in old.values()),
            "Archived baseline source drift")
    if args.preflight:
        from .llada_fixed_request import open_request
        from .llada_v5_b32 import RequestB

        require(callable(open_request) and callable(RequestB), "Missing candidate or live control")
        require(sha256(samples.read_bytes()).hexdigest() == SAMPLES_SHA, "Wrong samples")
        tasks = load_tasks(samples)
        for i in indices:
            task_identity(tasks[i], i)
        print(json.dumps(dict(phase="preflight", lane=args.lane, archived_cases=len(old),
                              indices=indices, sources=src)), flush=True)
        return

    import torch
    from experiments.t2t.serving_slots import shared_llada_worker as worker

    require(args.out is not None and args.out.is_dir() and not (args.out/"registration.json").exists()
            and args.checkpoint is not None, "Expected a fresh output directory and checkpoint")
    require(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1
            and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
            == gpu.lower().removeprefix("gpu-"), "Wrong CUDA board")
    tasks, refs = load_inputs(samples, ref)
    handle = worker.load(args.checkpoint)
    stack = stack_identity(handle, SimpleNamespace(q=64), law)
    for (i, q), (_, _, prior) in old.items():
        require(all(stack[k] == prior[k] for k in STACK_KEYS), f"Stack drift for #{i} Q{q}")
    reg = dict(protocol=PROTOCOL, lane=args.lane, offers=OFFERS, indices=indices, cap=CAP,
               stack=stack, sources=src, samples_sha256=SAMPLES_SHA, frozen_p_sha256=FROZEN_P_SHA)
    registration = args.out/"registration.json"
    write(registration, reg)
    _, reg_sha = read(registration)
    complete, mask, eos = {}, handle["mask_id"], handle["eos_id"]
    for q in OFFERS:
        for i in indices:
            task, name = tasks[i], f"q{q}-{i:02d}.json"
            task_identity(task, i)
            prompt, _ = worker.canonical_prompt(handle["tok"], task, refs[i])
            input_sha = digest(prompt)
            rng_ref = proof_ref = None
            if q == B:
                control, rng_ref, proof_ref = execute(handle, task, prompt, q, law, reference=True)
                ref_info = dict(kind="live_RequestB_S", source_sha256=src["llada_v5_b32.py"])
            else:
                raw, ref_info, _ = old[i, q]
                require(raw["input_sha256"] == input_sha, f"Prompt drift for #{i} Q{q}")
                control = normalized(raw, q, len(prompt), mask, eos)
            candidate, rng, proof = execute(handle, task, prompt, q, law)
            diff = differences(candidate, control)
            same = candidate == control and (q != B or (rng, proof) == (rng_ref, proof_ref))
            outcome = "matched_nonconvergence" if same and candidate["failure"] else (
                "match" if same else "mismatch")
            receipt = dict(**{k: task[k] for k in META}, lane=args.lane, q=q,
                           input_sha256=input_sha, registration_sha256=reg_sha, reference=ref_info,
                           outcome=outcome, difference=diff, candidate_projection_sha256=proof,
                           reference_projection_sha256=proof_ref, candidate_rng_sha256=rng,
                           reference_rng_sha256=rng_ref)
            path = args.out/name
            write(path, dict(**receipt, candidate=candidate, control=control))
            _, complete[name] = read(path)
            print(json.dumps(dict(index=i, q=q, outcome=outcome, F=candidate["F"],
                                  Q=candidate["Q"], **diff)), flush=True)
    write(args.out/"complete.json", dict(registration_sha256=reg_sha, cases=complete))


def seal(args):
    result, lanes, source_stack = [], {}, None
    for lane, (gpu, indices) in LANES.items():
        root = args.run/lane
        require((root/"worker.exit").read_text().strip() == "0"
                and (root/"launcher.exit").read_text().strip() == "0", f"Incomplete {lane}")
        holder, holder_sha = read(root/"holder-verified.json")
        require(holder["gpu_uuid"] == gpu and holder["before_pid"] != holder["after_pid"]
                and holder["sole_compute_pid"] == holder["after_pid"], f"Holder not restored: {lane}")
        complete, manifest = read(root/"complete.json")
        reg, reg_sha = read(root/"registration.json", complete["registration_sha256"])
        require(reg["protocol"] == PROTOCOL and reg["lane"] == lane and reg["indices"] == list(indices)
                and reg["offers"] == list(OFFERS) and reg["sources"]["llada_fixed_request.py"] == MODULE_SHA
                and reg["stack"]["gpu"] == gpu and reg["samples_sha256"] == SAMPLES_SHA,
                f"Wrong run registration: {lane}")
        require(source_stack is None or source_stack == reg["sources"], "Source drift between boards")
        source_stack = reg["sources"]
        expected = {f"q{q}-{i:02d}.json" for q in OFFERS for i in indices}
        require(set(complete["cases"]) == expected, f"Missing or extra cases: {lane}")
        for q in OFFERS:
            for i in indices:
                name = f"q{q}-{i:02d}.json"
                row, sha = read(root/name, complete["cases"][name])
                task_identity(row, i)
                require(row["q"] == q and row["lane"] == lane and row["registration_sha256"] == reg_sha,
                        "Wrong case identity")
                a, b = (row.pop(k) for k in ("candidate", "control"))
                status, diff = certified_comparison(row, a, b, q, source_stack["llada_fixed_parity.py"])
                row["raw_worker_outcome"], row["raw_worker_difference"] = row["outcome"], row["difference"]
                row["outcome"], row["difference"] = status, diff
                for key, arm in (("candidate", a), ("control", b)):
                    row[key] = dict(F=arm["F"], Q=arm["Q"], failure=arm["failure"],
                                    output_sha256=digest(arm["output_ids"]), trace_sha256=digest(arm["trace"]),
                                    output_length=len(arm["output_ids"]), peak_q=arm["max_decoder_Q"])
                result.append(dict(**row, receipt_sha256=sha))
        lanes[lane] = dict(gpu=gpu, holder=holder, holder_receipt_sha256=holder_sha,
                           registration_sha256=reg_sha, completion_sha256=manifest)
    counts = {k: sum(r["outcome"] == k for r in result)
              for k in ("match", "matched_nonconvergence", "mismatch")}
    print(json.dumps(dict(protocol=PROTOCOL, status="pass" if counts["match"] == 20 else "not_passed",
                          counts=counts, offers=OFFERS, samples_sha256=SAMPLES_SHA, sources=source_stack,
                          verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          run=str(args.run), lanes=lanes, cases=result), indent=2, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--base", type=Path, required=True)
    worker.add_argument("--lane", choices=LANES, required=True)
    worker.add_argument("--frozen-p", type=Path, required=True)
    worker.add_argument("--checkpoint", type=Path)
    worker.add_argument("--out", type=Path)
    worker.add_argument("--preflight", action="store_true")
    report = sub.add_parser("seal")
    report.add_argument("run", type=Path)
    args = ap.parse_args()
    (run if args.command == "worker" else seal)(args)


if __name__ == "__main__":
    main()

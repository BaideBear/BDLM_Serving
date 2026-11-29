"""A0/A1 frozen Gemma boundary-only D launch and paired S/D receipts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.t2t.serving_slots.ordered_p.gemma_next_boundary_common import (
    B, OPEN, EOS, SAMPLES_SHA, SCORER_SHA, Auth, boundary_positions,
    check_boundaries, finalize_boundaries, mother_check, need,
)

LANES = {
    "A0": dict(index=0, q=64,
               gpu="GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1",
               protocol="gemma-q64-p1of4-boundary-d-v1"),
    "A1": dict(index=1, q=128,
               gpu="GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
               protocol="gemma-q128-p1of4-boundary-d-v1"),
}
FORBIDDEN = {
    2: "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
    3: "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c",
}
QUALIFY = (0, 1, 2, 3, 4, 5)
MODEL = Path("/gs/models/diffusiongemma-cd40195")
SAMPLES = Path("/gs/code/samples.json")


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), separators=(",", ":"),
                     allow_nan=False), flush=True)


def nvidia(*query):
    return subprocess.check_output(["nvidia-smi", *query],
                                   text=True).strip()


def assert_lane(lane):
    import torch
    cfg = LANES[lane]
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == cfg["gpu"],
         f"{lane} CUDA_VISIBLE_DEVICES is not its exact UUID")
    rows = nvidia("--query-gpu=index,uuid", "--format=csv,noheader,nounits")
    mapping = {}
    for row in rows.splitlines():
        index, uuid = [x.strip() for x in row.split(",", 1)]
        mapping[int(index)] = uuid
    need(mapping.get(cfg["index"]) == cfg["gpu"],
         f"physical index/UUID mismatch for {lane}: {mapping}")
    for index, uuid in FORBIDDEN.items():
        need(mapping.get(index) == uuid, f"physical map changed at A{index}")
    need(torch.cuda.is_available() and torch.cuda.device_count() == 1,
         f"{lane} must see exactly one GPU")
    actual = str(torch.cuda.get_device_properties(0).uuid).lower()
    want = cfg["gpu"].lower().removeprefix("gpu-")
    need(actual.removeprefix("gpu-") == want,
         f"visible CUDA UUID is not {cfg['gpu']}: {actual}")
    return mapping


def assert_stack(torch, transformers):
    need(torch.__version__ == "2.6.0+cu124" and
         transformers.__version__ == "5.12.0", "stack drift")
    need(sha256(SAMPLES.read_bytes()).hexdigest() == SAMPLES_SHA,
         "frozen samples changed")
    from bdlm_serving.evaluation import scoring
    need(sha256(Path(scoring.__file__).read_bytes()).hexdigest() == SCORER_SHA,
         "frozen scorer changed")
    need(tempfile.gettempdir() == "/tmp",
         "scorer must use the validated /tmp parent")


def load_context():
    import torch
    import transformers
    from bdlm_serving.evaluation import frozen90
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    assert_stack(torch, transformers)
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B and
         set(model.generation_config.eos_token_id) == EOS,
         "wrong model/EOS")
    tasks = frozen90.load_tasks(SAMPLES)
    need(len(tasks) == 90 and [t["index"] for t in tasks] == list(range(90)),
         "bad frozen task order")
    return model, proc, tasks


def data_for(proc, task):
    return proc.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True,
        add_generation_prompt=True, return_dict=True,
        return_tensors="pt").to("cuda:0")


def q64_s(model, data, task, proc):
    import run
    from unittest.mock import patch
    import zero_factor

    def install(req, enabled, notes, torch_, *rest, **kw):
        need(enabled is False and req.prefix_order == "right" and
             not getattr(req, "shared_ordinary", False) and
             (req.law.num, req.law.den) == (1, 4), "Q64 stock install guard")
        req.shared_ordinary = True
        zero_factor.install(req, False, notes, torch_, q=64, den=4, num=1)
    # Staged run.arm is a plain sealed function returning (out, trace).
    with patch.object(run, "install", install):
        return run.arm(model, data, task, 64, 4, False, proc, num=1)


def q128_s(model, data, task, proc):
    import strong128
    from unittest.mock import patch
    import zero_factor128

    def install(req, enabled, notes, torch_, *rest, **kw):
        need(enabled is True and (req.law.num, req.law.den) == (1, 4) and
             req.prefix_order == "right", "Q128 stock install guard")
        req.shared_ordinary = True
        zero_factor128.install(req, False, notes, torch_, dose=(1, 4))
    with patch.object(strong128, "install", install):
        out, trace = strong128.run_arm(model, data, task, 128, 4, True,
                                       proc, num=1)
    strong128.verify_arm(out, json.loads(json.dumps(
        dict(trace, notes=[]), allow_nan=False)), 128)
    return out, trace


def q64_d(model, data, task, proc):
    """Run staged stock Q64 arm with only fresh-head first calls narrowed."""
    from unittest.mock import patch
    import run
    import zero_factor
    from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest

    ledger, auth = [], Auth()

    def install(req, enabled, fingerprints, torch_, *rest, **kw):
        need(enabled is False and req.prefix_order == "right" and
             not getattr(req, "shared_ordinary", False) and
             (req.law.num, req.law.den) == (1, 4), "Q64 D install guard")
        # Match the sealed stock S install exactly before adding the hook.
        req.shared_ordinary = True
        zero_factor.install(req, False, fingerprints, torch_, q=64, den=4, num=1)
        parent = req._apply

        def apply(states, pos, sample, prefix, cold, offer, route):
            if not auth.take(req.ordinal, req.tick):
                event = parent(states, pos, sample, prefix, cold, offer, route)
                auth.observe(event, ready=req.status == "ready",
                             ordinal=req.ordinal)
                return event
            head, = states
            expected = boundary_positions(req.origin, req.ordinal)
            need(offer == 64 and req.ordinal > 0 and req.status == "ready"
                 and req.tail is None and not req.rebuild and req.cursor == 0
                 and not req.bank.live and not req.rows._pending
                 and not req.rows.initialized and not req.rows.dirty
                 and not req.rows.accepted and not req.sampler.sc
                 and req.sampler.age == req.rows.age == 0
                 and req.sampler.phase == "sample"
                 and req.cache.get_seq_length() == expected[0]
                 and len(req.tokens) == B * req.ordinal,
                 "not a fresh Q64 head")
            event = FixedFamilyRequest._apply(req, [head], expected,
                                              set(expected), (), expected,
                                              offer, "sparse")
            part, = event["parts"]
            need(event["q"] == OPEN and event["decoder_F"] == 1
                 and not event["encoded"] and not event["encoder_F"]
                 and part["rows"] == part["sampled"] == list(range(OPEN))
                 and set(req.bank._written) == set(range(30))
                 and all(set(expected) == rows
                         for rows in req.bank._written.values()),
                 "Q64 boundary accounting")
            ledger.append(dict(tick=event["tick"], ordinal=head.ordinal,
                               positions=list(expected), decoder_F=1,
                               decoder_Q=OPEN))
            return event
        req._apply = apply

    with patch.object(run, "install", install):
        out, trace = run.arm(model, data, task, 64, 4, False, proc, num=1)
    finalize_boundaries(out, trace, ledger)
    return out, trace


def q128_d(model, data, task, proc):
    import strong128
    from unittest.mock import patch
    from bdlm_serving.methods.t2t import serving_profiles
    from bdlm_serving.methods.t2t.budget_family import Law
    from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest
    import zero_factor128

    ledger, auth = [], Auth()
    stock_open = serving_profiles.open_strict_gemma

    def opened(*args, **kwargs):
        handle = stock_open(*args, **kwargs)
        req = handle._request
        laws = tuple(handle._laws)
        need(laws[handle.offers.index(128)] == req.law == Law(1, 4),
             "Q128 D open dose mismatch")
        step = handle.step

        def observed(q):
            event = step(q)
            auth.observe(event, ready=req.status == "ready",
                         ordinal=req.ordinal)
            return event
        handle.step = observed
        return handle

    def install(req, enabled, notes, torch_, *rest, **kw):
        need(enabled is True and (req.law.num, req.law.den) == (1, 4) and
             req.prefix_order == "right", "Q128 D install guard")
        req.shared_ordinary = True
        zero_factor128.install(req, False, notes, torch_, dose=(1, 4))
        parent = req._apply

        def apply(states, pos, sample, prefix, cold, offer, route):
            if not auth.take(req.ordinal, req.tick):
                return parent(states, pos, sample, prefix, cold, offer, route)
            head, = states
            expected = boundary_positions(req.origin, req.ordinal)
            need(offer == 128 and req.ordinal > 0 and req.status == "ready"
                 and req.tail is None and not req.rebuild and req.cursor == 0
                 and not req.bank.live and not req.rows._pending
                 and not req.rows.initialized and not req.rows.dirty
                 and not req.rows.accepted and not req.sampler.sc
                 and req.sampler.age == req.rows.age == 0
                 and req.sampler.phase == "sample"
                 and req.cache.get_seq_length() == expected[0]
                 and len(req.tokens) == B * req.ordinal,
                 "not a fresh Q128 head")
            event = FixedFamilyRequest._apply(
                req, [head], expected, set(expected), (), expected, offer,
                "sparse")
            part, = event["parts"]
            need(event["q"] == OPEN and event["decoder_F"] == 1
                 and not event["encoded"] and not event["encoder_F"]
                 and part["rows"] == part["sampled"] == list(range(OPEN))
                 and set(req.bank._written) == set(range(30))
                 and all(set(expected) == rows
                         for rows in req.bank._written.values()),
                 "Q128 boundary accounting")
            ledger.append(dict(tick=event["tick"], ordinal=head.ordinal,
                               positions=list(expected), decoder_F=1,
                               decoder_Q=OPEN))
            return event
        req._apply = apply

    with patch.object(strong128, "install", install), \
         patch.object(serving_profiles, "open_strict_gemma", opened):
        out, trace = strong128.run_arm(model, data, task, 128, 4, True,
                                       proc, num=1)
    finalize_boundaries(out, trace, ledger)
    return out, trace



def run_arm(model, data, task, q, proc, arm):
    if q == 64:
        return (q64_s if arm == "S" else q64_d)(model, data, task, proc)
    if q == 128:
        return (q128_s if arm == "S" else q128_d)(model, data, task, proc)
    raise ValueError(q)


def pair(model, tasks, proc, q, index, controls, lane):
    task = tasks[index]
    need(task["index"] == index and task["seed"] == 17000 + index,
         "frozen case identity")
    data = data_for(proc, task)
    s_out, s_trace = run_arm(model, data, task, q, proc, "S")
    d_out, d_trace = run_arm(model, data, task, q, proc, "D")
    mother = controls[str(index)]
    s_check = mother_check(s_out, s_trace, mother)
    boundaries = check_boundaries(d_out, d_trace, d_trace["boundaries"])
    if boundaries:
        cut = boundaries[0]
        pre_equal = (s_out["tape"][:cut] == d_out["tape"][:cut]
                     and s_trace["positions"][:cut] == d_trace["positions"][:cut]
                     and [e["tick"] for e in s_trace["steps"][:cut]] ==
                         [e["tick"] for e in d_trace["steps"][:cut]]
                     and [e["ordinal"] for e in s_trace["steps"][:cut]] ==
                         [e["ordinal"] for e in d_trace["steps"][:cut]])
        need(pre_equal, "D diverged before its first boundary")
    else:
        pre_equal = (s_out == d_out and s_trace["positions"] == d_trace["positions"]
                     and s_trace["steps"] == d_trace["steps"]
                     and s_trace["notes"] == d_trace["notes"])
        need(pre_equal, "no-boundary D is not stock-equal")
    identity = {k: task[k] for k in ("index", "seed", "dataset", "task_id")}
    emit("pair", index=index, identity=identity, q=q, p=[1, 4],
         s_mother=s_check,
         s_bills={k: s_out[k] for k in
                  ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")},
         d_bills={k: d_out[k] for k in
                  ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")},
         boundary_ticks=boundaries, boundary_calls=len(boundaries),
         boundary_Q=OPEN * len(boundaries), pre_boundary_equal=pre_equal,
         no_boundary_stock_equal=not boundaries,
         terminal="eos" if d_out["output_ids"][-1] in EOS else "cap")
    return dict(index=index, identity=identity, s_bills=s_out, d_bills=d_out,
                s_trace=s_trace, d_trace=d_trace, boundary_ticks=boundaries)


def summarize(rows):
    def arm_total(key, field):
        return sum(r[key][field] for r in rows)
    s = {f: arm_total("s_bills", f) for f in
         ("correct", "N", "F", "decoder_F", "encoder_F", "decoder_Q")}
    d = {f: arm_total("d_bills", f) for f in s}
    return dict(S=s, D=d,
                S_TPF=s["N"] / s["F"] if s["F"] else None,
                D_TPF=d["N"] / d["F"] if d["F"] else None,
                S_macro_TPF=sum(r["s_bills"]["N"] / r["s_bills"]["F"]
                                for r in rows) / len(rows),
                D_macro_TPF=sum(r["d_bills"]["N"] / r["d_bills"]["F"]
                                for r in rows) / len(rows),
                boundary_calls=sum(len(r["boundary_ticks"]) for r in rows),
                exposed_cases=sum(bool(r["boundary_ticks"]) for r in rows))


def load_mother(path, q):
    """Validate the sealed envelope, then return exactly its 90 row entries."""
    doc = json.loads(Path(path).read_text())
    need(doc.get("schema") == "gemma-next-frozen-S-mother-v1" and
         doc.get("q") == q and doc.get("p") == [1, 4],
         f"unexpected S-mother envelope for Q{q}")
    rows = doc.get("rows")
    need(isinstance(rows, dict) and len(rows) == 90 and
         set(map(int, rows)) == set(range(90)),
         f"incomplete sealed S mother for Q{q}")
    return rows


def main(lane, mode, controls_path, out):
    cfg = LANES[lane]
    mapping = assert_lane(lane)
    controls = load_mother(controls_path, cfg["q"])
    emit("start", lane=lane, protocol=cfg["protocol"], q=cfg["q"], p=[1, 4],
         physical_index=cfg["index"], gpu=cfg["gpu"], pid=os.getpid(),
         physical_map=mapping, mode=mode, controls_sha=sha256(
             Path(controls_path).read_bytes()).hexdigest(),
         tmpdir=tempfile.gettempdir())
    model, proc, tasks = load_context()
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    if mode == "qualify":
        rows = [pair(model, tasks, proc, cfg["q"], i, controls, lane)
                for i in QUALIFY]
        gate = dict(protocol=cfg["protocol"], lane=lane, q=cfg["q"], p=[1, 4],
                    indices=list(QUALIFY), rows=[r["boundary_ticks"] for r in rows],
                    summary=summarize(rows), mother="exact_same_card")
        path = out / "qualified.json"
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                               0o600), "w") as stream:
            json.dump(gate, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        emit("qualified", **{k: v for k, v in gate.items() if k != "rows"})
        return
    if mode == "formal":
        qualified = json.loads((out / "qualified.json").read_text())
        need(qualified["protocol"] == cfg["protocol"] and
             qualified["lane"] == lane and qualified["indices"] == list(QUALIFY)
             and qualified["mother"] == "exact_same_card" and
             sum(len(x) for x in qualified["rows"]) > 0,
             "formal requires passing same-card qualification")
        rows = []
        for i in range(90):
            rows.append(pair(model, tasks, proc, cfg["q"], i, controls, lane))
            emit("formal_progress", index=i, completed=len(rows))
        total = summarize(rows)
        need(total["S"]["correct"] == sum(r["s_bills"]["correct"] for r in rows)
             and total["D"]["correct"] == sum(r["d_bills"]["correct"] for r in rows),
             "formal aggregate mismatch")
        emit("complete", protocol=cfg["protocol"], lane=lane, q=cfg["q"],
             cases=90, summary=total)
        return
    raise ValueError(mode)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=tuple(LANES))
    ap.add_argument("mode", choices=("qualify", "formal"))
    ap.add_argument("--controls", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    try:
        main(args.lane, args.mode, args.controls, Path(args.out))
    except BaseException as exc:
        emit("fatal", lane=args.lane, mode=args.mode, error=repr(exc))
        raise

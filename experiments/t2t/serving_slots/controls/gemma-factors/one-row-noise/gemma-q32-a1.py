"""A1 Q32 fixed-offer Gemma physical qualification and gated frozen90."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import traceback

Q, B, CAP = 32, 256, 2048
PANEL = (13, 2)
UUID = "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff"
PROFILE = "dense_stop_joint_verified_eos"
SAMPLES = Path("/gs/code/samples.json")
CKPT = Path("/gs/models/diffusiongemma-cd40195")
CORE = Path("experiments/t2t/serving_slots/gemma_full_admission.py")
SCORER = Path("bdlm_serving/evaluation/scoring.py")


def check(ok, text):
    if not ok:
        raise RuntimeError(text)


def packed(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(packed(obj).encode()).hexdigest()


def file_hash(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def emit(kind, **fields):
    print(packed(dict(kind=kind, **fields)), flush=True)


def guard(loaded):
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True).split()
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-gpu=uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True).strip()
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == UUID and
          (apps == [str(os.getpid())] and gpu.startswith(UUID+",") if loaded
           else not apps and gpu == UUID+", 0, 0"), "A1 ownership drift")


def collect(model, proc, task, opener, board):
    import torch
    from bdlm_serving.evaluation.scoring import score
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors

    data = proc.apply_chat_template([{"role": "user", "content": task["prompt"]}],
                                    tokenize=True, add_generation_prompt=True, return_dict=True,
                                    return_tensors="pt").to(model.device)
    prompt = data["input_ids"][0].tolist()
    torch.manual_seed(task["seed"])
    torch.cuda.manual_seed(task["seed"])
    eos = set(model.generation_config.eos_token_id)
    special = set(proc.tokenizer.all_special_ids) | eos | {model.generation_config.pad_token_id}
    enc, dec, argmax, events, entry = [], [], [], [], {}
    ids = score_row = error = None

    def capture(tape, pos_key, ids_key):
        def hook(_, args, kw):
            p, x = kw[pos_key], kw[ids_key]
            check(p.shape == x.shape and p.ndim == 2 and p.shape[0] == 1, "Not physical batch one")
            tape.append((p[0].tolist(), x[0].tolist()))
        return hook

    with ExitStack() as stack:
        layers, positions = stack.enter_context(projectors(model))
        work = stack.enter_context(observe(model))
        stack.enter_context(model.register_forward_pre_hook(
            capture(dec, "decoder_position_ids", "decoder_input_ids"), with_kwargs=True))
        stack.enter_context(model.model.encoder.register_forward_pre_hook(
            capture(enc, "position_ids", "input_ids"), with_kwargs=True))
        # The close sampler consumes actual paid logits; save only the verified argmax.
        stack.enter_context(model.register_forward_hook(
            lambda _, a, out: argmax.append(out.logits[0].argmax(-1).tolist())))
        h = None
        try:
            h = opener(model, data, seed=task["seed"], initial_offer=Q, max_new_tokens=CAP)
            check(h.opened_prefill_q == len(prompt), "Wrong prefill width")
            while h.status == "ready":
                check(len(events) < 12000, "Request exceeds physical-call guard")
                req = h._request
                if req.ordinal > 0 and not req.rows.initialized:
                    entry[str(len(events))] = dict(ids=req.sampler.ids[0].tolist(),
                        debt=sorted(req.rows.dirty), accepted=sorted(req.rows.accepted),
                        age=req.sampler.age, sc=len(req.sampler.sc))
                events.append(h.step(Q))
            check(h.status == "done", "Request did not finish")
            ids = list(h.result())
            score_row = score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)
        except Exception as exc:
            error = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        finally:
            if h is not None and h.status == "ready":
                h.close()
    row = {k: task[k] for k in ("index", "task_id", "seed", "dataset")}
    return dict(identity=row, provenance=board, prompt_sha256=digest(prompt), prompt=prompt,
                decoder=dec, positions=positions, encoder=enc, work=work, argmax=argmax,
                layers={f"{i}:{role}": widths for (i, role), widths in layers.items()},
                layer_count=len(model.model.decoder.layers), events=events, entry=entry, output=ids,
                eos=sorted(eos), special=sorted(special), score=score_row, error=error)


def audit(raw, candidate):
    prompt, dec, enc, events = (raw[k] for k in ("prompt", "decoder", "encoder", "events"))
    check(raw["error"] is None, raw["error"])
    origin = len(prompt)
    check(enc[0] == (list(range(origin)), prompt), "Physical prefill differs from prompt")
    widths = [len(p) for p, _ in dec]
    layers = raw["layers"]
    check(all(f"{i}:{name}" in layers for i in range(raw["layer_count"]) for name in ("q_proj", "k_proj"))
          and all(v == widths for v in layers.values())
          and raw["positions"] == [p for p, _ in dec] and len(dec) == len(events) == len(raw["argmax"]),
          "Independent physical layer or forward mismatch")
    work, debt, seen, checked, delivered = [("encoder", origin)], set(), set(), [], []
    head, ei, age, admission, extra = 0, 1, 0, 0, 0
    first = None
    for tick, (e, (pos, tokens)) in enumerate(zip(events, dec, strict=True)):
        p, = e["parts"]
        base = origin + head * B
        physical, sampled, writes = set(pos), set(e["sampled_absolute"]), set(e["written_absolute"])
        check(e["tick"] == tick and e["offer"] == Q and e["ordinal"] == p["ordinal"] == head
              and e["positions"] == pos == sorted(physical) == [base+x for x in p["rows"]]
              and 0 < len(pos) == e["q"] == e["decoder_Q"] == e["history_Q"] and e["decoder_F"] == 1
              and len(tokens) == len(pos) and p["age_before"] == age
              and p["age_after"] == age + bool(sampled), "Original planner or physical rows drift")
        check(writes <= sampled <= physical and sampled == {base+x for x in p["sampled"]}
              and writes == {base+x for k in ("admitted", "revoked", "input_changed") for x in p[k]}
              and set(e["dirty_before_absolute"]) == debt == {base+x for x in p["dirty_before"]}
              and set(sorted(debt)[:Q]) <= physical, "Unpaid sample/write or missing debt")
        debt = (debt - physical) | writes
        check(set(e["dirty_after_absolute"]) == debt == {base+x for x in p["dirty_after"]}, "Debt recurrence")
        novel = head > 0 and head not in seen
        cert = e.get("full_admission")
        if novel and first is None:
            first = dict(tick=tick, ordinal=head, q=len(pos), rows=pos)
        if cert is not None:
            check(candidate and novel and p["phase"] == "sample" and age == 0 and
                  not e["dirty_before_absolute"] and e["route"] == "sparse"
                  and cert["ordinal"] == head and cert["nominal_q"] == Q and cert["explainable"]
                  and cert["physical_q"] == len(pos) == B and pos == list(range(base, base+B))
                  and sampled == physical, "Unqualified full admission")
            cold = raw["entry"][str(tick)]
            check(tokens == cold["ids"] and not any(cold[k] for k in ("debt", "accepted", "age", "sc"))
                  and cert["rows"] == list(range(B)), "New head was not the pristine native-noise canvas")
            admission += 1
            extra += len(pos)-Q
        else:
            check(len(pos) <= Q and not (candidate and novel), "Missing admission or ordinary overflow")
        work.append(("decoder", len(pos)))
        seen.add(head)
        age = p["age_after"]
        verify = p["phase"] == "verify"
        check(not checked or verify, "Sampling resumed during close")
        if verify:
            top = raw["argmax"][tick]
            check(not sampled and top is not None and len(top) == len(pos) and
                  pos == list(range(base+len(checked), base+len(checked)+len(pos))), "Unpaid EOS or verify gap")
            checked.extend(top)
        ef = e["encoder_F"]
        check(ef in (0, 1) and e["encoder_Q"] == ef*B and bool(e["encoded"]) == bool(ef)
              and not e.get("discarded"), "Unexpected encoder or discarded tail")
        if ef:
            check(len(checked) == B and not debt and not (set(checked) & set(raw["eos"])) and
                  enc[ei] == (list(range(base, base+B)), checked), "Encoder did not consume verified rows")
            work.append(("encoder", B))
            delivered.extend(checked)
            checked, head, age, ei = [], head+1, 0, ei+1
    match = next((i+1 for i, t in enumerate(checked) if t in raw["eos"]), None)
    ids = raw["output"]
    check(not debt and checked and ids == delivered+checked[:match] and ei == len(enc)
          and raw["work"] == work and (match is not None or len(ids) == CAP), "Terminal or physical bill mismatch")
    check(type(raw["score"]["correct"]) is bool, "Scoring missing")
    return dict(raw["identity"], correct=raw["score"]["correct"],
                N=sum(t not in raw["special"] for t in ids),
                decoder_F=len(dec), decoder_Q=sum(widths), encoder_F=ei-1, encoder_Q=B*(ei-1),
                F=len(dec)+ei-1, prefill_Q=origin, peak_Q=max(widths), admission_F=admission,
                over_offer_Q=extra, first=first, output_sha256=digest(ids),
                terminal="eos" if match is not None else "cap")


def pair(parent, treatment, strict, full):
    fork = full["first"]
    check(strict["first"] and fork and full["admission_F"] and strict["peak_Q"] <= Q, "No exposed pair")
    n = fork["tick"]
    check(strict["first"]["tick"] == n and strict["first"]["ordinal"] == fork["ordinal"]
          and parent["prompt"] == treatment["prompt"] and parent["identity"] == treatment["identity"]
          and parent["decoder"][:n] == treatment["decoder"][:n]
          and parent["events"][:n] == treatment["events"][:n]
          and parent["encoder"][:fork["ordinal"]+1] == treatment["encoder"][:fork["ordinal"]+1],
          "Trajectory drift prior to admission")
    certificate = treatment["events"][n]["full_admission"]
    base = len(parent["prompt"])+B*fork["ordinal"]
    check(strict["first"]["q"] == Q and fork["q"] == B
          and parent["entry"][str(n)] == treatment["entry"][str(n)] and
          certificate["parent_rows"] == [p-base for p in strict["first"]["rows"]] and
          set(strict["first"]["rows"]) < set(fork["rows"]), "First fork is not parent 32 to full 256")
    return dict(tick=n, ordinal=fork["ordinal"], parent_Q=Q, full_Q=B)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--commit", required=True)
    p.add_argument("--source-sha", required=True)
    p.add_argument("--qualification-only", action="store_true")
    args = p.parse_args()
    check(file_hash("source.sha256") == args.source_sha, "Source manifest drift")
    guard(False)
    import torch
    import transformers
    from importlib.metadata import version
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from bdlm_serving.methods.t2t.serving_profiles import open_strict_gemma
    from bdlm_serving.runtime.diffusiongemma import check_snapshot
    from experiments.t2t.serving_slots.gemma_full_admission import open_full_admission
    from bdlm_serving.evaluation.scoring import score

    check(torch.__version__ == "2.6.0+cu124" and transformers.__version__ == "5.12.0"
          and str(transformers.__file__).startswith("/gs/env/deps/")
          and version("math-verify") == "0.8.0"
          and file_hash(SAMPLES) == "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
          and file_hash(SCORER) == "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692",
          "Frozen software/manifest/scorer drift")
    check(score("def f(): return 23", {"dataset": "humaneval", "source": {
        "entry_point": "f", "prompt": "", "test": "def check(f): assert f() == 23"}})["correct"],
        "Official code scorer preflight failed")
    reg = dict(commit=args.commit, executor_sha256=file_hash(CORE), source_sha256=args.source_sha,
               samples_sha256=file_hash(SAMPLES), scorer_sha256=file_hash(SCORER),
               checkpoint_manifest=file_hash("benchmarks/checkpoints/diffusiongemma.json"),
               uuid=UUID, pid=os.getpid(), host=socket.gethostname(), offer=Q, cap=CAP,
               torch=torch.__version__, transformers=transformers.__version__, dtype="bf16",
               attn="sdpa", experts="grouped_mm", profile=PROFILE, panel=PANEL)
    emit("registered", **reg)
    check_snapshot(CKPT)
    emit("checkpoint_verified", manifest=reg["checkpoint_manifest"])
    check(torch.cuda.device_count() == 1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
          == UUID[4:], "CUDA-visible board differs from physical A1")
    proc = AutoProcessor.from_pretrained(CKPT, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(CKPT, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm", device_map={"": "cuda:0"}).eval()
    tasks = load_tasks(SAMPLES)

    def strict(*a, **kw):
        return open_strict_gemma(*a, **kw, profile=PROFILE)

    def run_one(i, candidate):
        arm = "full" if candidate else "strict"
        guard(True)
        emit("case_start", index=i, arm=arm)
        raw = collect(model, proc, tasks[i], open_full_admission if candidate else strict, reg)
        emit("tape", arm=arm, index=i, sha=digest(raw), raw=raw)
        summary = audit(raw, candidate)
        emit("case", arm=arm, summary=summary, tape_sha=digest(raw))
        return raw, summary

    with torch.inference_mode():
        for i in PANEL:
            a, x = run_one(i, False)
            b, y = run_one(i, True)
            emit("paired", index=i, first=pair(a, b, x, y), parent=x, candidate=y)
        emit("qualification", status="qualified", **reg)
        if not args.qualification_only:
            emit("formal_start", indices=list(range(90)), reuse=PANEL, **reg)
            for i in range(90):
                if i not in PANEL:
                    run_one(i, True)
            emit("formal_complete", count=90, **reg)


if __name__ == "__main__":
    main()

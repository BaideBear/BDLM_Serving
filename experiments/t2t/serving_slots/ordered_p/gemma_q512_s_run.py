"""A2 qualification and fail-closed frozen90 measurement for fixed Gemma S."""
from contextlib import ExitStack
from copy import copy
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from unittest.mock import patch

from .gemma_q512_s import B, CAP, P, Q, digest, geometry, need, request_class, terminal


GPU = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"
CKPT = Path("/gs/models/diffusiongemma-cd40195")
SAMPLES = Path("/gs/code/samples.json")
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
SCORER_SHA = "a72cec90206f69616b9de436d052f6df54cf075ba9abeac4a75a11e46587d692"
SERVING_PROFILES_SHA = "fc03939e45e5a8343d30b08b2db0e581e1762a0181a04f6e78e3c0c487f7819d"
EVIDENCE_SHA = "e1022baa2e0283452de2d2f055b8009a4f44fccd4c9fccf8d5934fbfa544b4ad"
GATE = (0, 10, 20)
EOS = {1, 50, 106}


def emit(kind, **data):
    raw = json.dumps(dict(kind=kind, **data), separators=(",", ":"), allow_nan=False).encode()
    sys.stdout.buffer.write(raw + b"\n")
    sys.stdout.buffer.flush()
    return digest(raw)


def apps():
    return subprocess.check_output(["nvidia-smi", "-i", GPU, "--query-compute-apps=pid,gpu_uuid",
                                    "--format=csv,noheader,nounits"], text=True).strip()


def audit(trace, origin, input_ids, cap, output, widths, pos, tops, phys, enc, proj,
          expert_tape, projection_tape):
    need(trace and [e["q"] for e in trace] == widths and len(proj) == 85
         and all(v == widths for v in proj.values()), "Physical LM head/QKV bill differs")
    expected_enc = [(input_ids, list(range(origin)))]
    expected_phys = [("encoder", origin)]
    ids, debt, ord_, ages = [], set(), 0, {}
    admitted = set()
    eof = False
    need(len(trace) == len(pos) == len(tops) == len(expert_tape) == len(projection_tape),
         "Missing physical decoder observation")
    for i, (event, pp, top, moe, snap) in enumerate(zip(
            trace, pos, tops, expert_tape, projection_tape)):
        want = list(geometry(origin, ord_, cap))
        base = want[0]
        two = len(want) == Q
        fresh = two and ord_+1 not in admitted
        if fresh:
            admitted.add(ord_+1)
        refresh = i > 0 and bool(trace[i-1]["encoded"])
        need(not eof and event["tick"] == i and event["ordinal"] == ord_
             and event["offer"] == Q and event["q"] == len(pp) == len(top)
             and pp == want == event["positions"] and event["open_F"] == 0
             and event["joint_admission"] == fresh and event["epoch_refresh"] == refresh
             and snap["mask_layers"] == 30 and (moe is not None) == two,
             "Physical geometry, promotion or OPEN accounting differs")
        expected_phys.append(("decoder", len(pp)))
        need(debt == set(event["dirty_before_absolute"]) and debt <= set(pp), "Not all debt was paid")
        written = set(event["written_absolute"])
        debt = (debt - set(pp)) | written
        need(debt == set(event["dirty_after_absolute"]), "Debt ledger mismatch")
        parts = event["parts"]
        need(len(parts) == len(pp)//B, "Missing physical block receipt")
        sampled = set()
        for j, p in enumerate(parts):
            need(p["ordinal"] == ord_+j and p["rows"] == list(range(B))
                 and p["age_before"] == ages.get(ord_+j, 0)
                 and p["age_after"] == p["age_before"]+bool(p["sampled"]),
                 "Sampler age or full participation differs")
            ages[ord_+j] = p["age_after"]
            sampled.update(base+j*B+k for k in p["sampled"])
        if event["route"] == "s_full_sample":
            need(sampled and written <= sampled and not event["encoded"], "Invalid normal sampler tick")
        elif event["route"] == "s_full_verify":
            need(not sampled and not debt and top[:B] == event["verified_head_ids"],
                 "Physical argmax does not match the sealed head")
            e = terminal(top[:B], EOS)
            ids.extend(top[:B][:e])
            eof = e is not None or len(ids) == cap
            need(e == event["verified_eos_end"] and event["encoded"] == (not eof)
                 and event["promoted"] == (ord_+1 if not eof else None)
                 and event["discarded"] == ([ord_+1] if eof and two else []),
                 "Unverified EOS or bad committed epoch")
            if not eof:
                expected_phys.append(("encoder", B))
                expected_enc.append((top[:B], pp[:B]))
                ord_ += 1
        else:
            raise RuntimeError("Unexpected route")
    need(eof and ids == output and not debt and expected_phys == phys and expected_enc == enc,
         "Delivery, encoder inputs or post-prefill physical billing mismatch")
    enc_f = len(enc)-1
    return dict(decoder_F=len(trace), decoder_Q=sum(widths), encoder_F=enc_f, encoder_Q=B*enc_f,
                F=len(trace)+enc_f, Q=sum(widths)+B*enc_f, physical_widths=widths,
                mixed_calls=widths.count(Q), mask_layer_calls=sum(s["mask_layers"] for s in projection_tape),
                expert_group_calls=sum(s["expert_group_calls"] for s in expert_tape if s),
                ordinary_F=sum(e["route"] == "s_full_sample" for e in trace),
                verify_F=sum(e["route"] == "s_full_verify" for e in trace),
                open_F=0, sampled_eos_while_dual=sum(e["sampled_head_eos"] and e["q"] == Q for e in trace),
                measured_eos=trace[-1]["verified_eos_end"], epoch_refreshes=enc_f)


def run_case(cls, model, proc, task, *, cap=CAP, qualify=False):
    import torch
    from bdlm_serving.evaluation import scoring
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    data = inputs(model, proc, task)
    prompt = data["input_ids"][0].tolist()
    trace, widths, tops, sampler_tape = [], [], [], []
    live_logits = None
    replayed = set()

    def tap_logits(_mod, _args, out):
        nonlocal live_logits
        tops.append(out.logits[0].argmax(-1).tolist())
        if qualify:
            live_logits = out.logits

    consume = SelectedRowSampler.consume

    def checked_consume(sampler, rows, logits, **kwargs):
        ordinal = (sampler.rng.initial_seed() - task["seed"]) % (1 << 64)
        measured = pos[-1]
        start = prompt_len + B*ordinal
        offset = measured.index(start)
        reference = live_logits[:, offset:offset+B]
        need(tuple(rows) == tuple(range(B)) and logits.shape == reference.shape
             and logits.data_ptr() == reference.data_ptr()
             and not kwargs, "Sampler did not read the exact paid block logits or changed noise law")
        sc_before = len(sampler.sc)
        key = (sc_before, ordinal > 0)
        check = key not in replayed
        if check:
            replayed.add(key)
            shadow = copy(sampler)
            shadow.ids, shadow.accepted = sampler.ids.clone(), sampler.accepted.clone()
            shadow.sc = dict(sampler.sc)
            shadow.rng = torch.Generator(device=sampler.ids.device)
            shadow.rng.set_state(sampler.rng.get_state())
            expect = consume(shadow, rows, reference)
        actual = consume(sampler, rows, logits, **kwargs)
        if check:
            need(actual == expect and torch.equal(sampler.ids, shadow.ids)
                 and torch.equal(sampler.accepted, shadow.accepted)
                 and torch.equal(sampler.rng.get_state(), shadow.rng.get_state())
                 and sampler.sc.keys() == shadow.sc.keys()
                 and all(torch.equal(sampler.sc[r], shadow.sc[r]) for r in sampler.sc),
                 "Frozen sampler replay drifted in IDs, acceptances, RNG or SC")
        sampler_tape.append(dict(tick=len(trace), ordinal=ordinal, sample_q=len(rows), age=sampler.age,
                                 sc_before=sc_before, sc_after=len(sampler.sc),
                                 real_decoder_logits=True, replay=check,
                                 ids_sha=digest(sampler.ids.cpu().numpy().tobytes()),
                                 rng_sha=digest(sampler.rng.get_state().numpy().tobytes())))
        return actual

    prompt_len = len(prompt)
    torch.manual_seed(task["seed"])
    with torch.inference_mode(), ExitStack() as stack:
        phys = stack.enter_context(observe(model))
        proj, pos = stack.enter_context(projectors(model))
        enc = stack.enter_context(encoder_tape(model))
        stack.callback(model.lm_head.register_forward_pre_hook(
            lambda _, a: widths.append(a[0].shape[1])).remove)
        stack.callback(model.register_forward_hook(tap_logits).remove)
        if qualify:
            stack.enter_context(patch.object(SelectedRowSampler, "consume", checked_consume))
        req = cls(model, data, seed=task["seed"], cap=cap)
        need(req.eos == EOS and getattr(req, "request_rng", None) is None,
             "EOS or RNG profile differs from fixed S")
        while req.status == "ready":
            need(len(trace) < 2*(cap//B)*50, "No bounded decoder progress")
            trace.append(req.step())
            live_logits = None
    need(req.status == "done", "Request did not reach measured completion")
    summary = audit(trace, len(prompt), prompt, cap, req.tokens, widths, pos, tops, phys, enc,
                    proj, req.expert_tape, req.projection_tape)
    if qualify:
        need([(r["tick"], r["ordinal"], r["sample_q"], r["age"]) for r in sampler_tape] ==
             [(e["tick"], p["ordinal"], len(p["sampled"]), p["age_after"])
              for e in trace for p in e["parts"] if p["sampled"]],
             "Sampler consumed rows outside the independently audited work tape")
        summary.update(sampler_tape=sampler_tape, sampler_replays=len(replayed),
                       verified_projection_sites=len(proj), encoder_tape_matches=True)
    ids = req.tokens
    n = sum(i not in set(proc.tokenizer.all_special_ids) | EOS for i in ids)
    correct = (scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)["correct"]
               if cap == CAP else None)
    return dict(**{k: task[k] for k in ("index", "seed", "task_id", "dataset")},
                **summary, cap=cap, input_sha256=input_digest(data), N=n, correct=correct,
                output_ids=ids, trace=trace, encoder=enc[1:], projection=req.projection_tape)


def inputs(model, proc, task):
    return proc.apply_chat_template([dict(role="user", content=task["prompt"])], tokenize=True,
                                    add_generation_prompt=True, return_dict=True,
                                    return_tensors="pt").to(model.device)


def stack_imports():
    """Exercise the same request, observer, loader and scoring imports before CUDA."""
    import torch
    import transformers
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion
    from bdlm_serving.evaluation import scoring, frozen90
    from bdlm_serving.runtime.diffusiongemma import check_snapshot, observe
    from bdlm_serving.methods.t2t import active_coverage, serving_profiles
    from experiments.t2t.serving_slots import (
        gemma_fixed_dual, gemma_strict_request, gemma_strict_sampler, gemma_wave_kv,
        shared_gemma_worker,
    )
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    hooks = (AutoProcessor, DiffusionGemmaForBlockDiffusion, check_snapshot, observe, encoder_tape,
             projectors, input_digest, gemma_wave_kv.WaveKV, gemma_wave_kv.wave_attention)
    need(all(callable(f) for f in hooks), "Incomplete runtime import closure")
    return (request_class(), frozen90.load_tasks(SAMPLES), shared_gemma_worker, scoring, torch,
            transformers, [active_coverage, gemma_fixed_dual, gemma_strict_request,
                           gemma_strict_sampler, gemma_wave_kv, serving_profiles, scoring])


def scorer_fixtures(scoring):
    task = {"dataset": "humaneval", "source": {"entry_point": "f", "prompt": "",
                                              "test": "def check(fn):\n    assert fn(1) == 2"}}
    checks = {name: scoring.score(f"def f(x):\n    return {body}", task)
              for name, body in (("sbox_pass", "x+1"), ("sbox_fail", "x"))}
    for name, code in (("sbox_pass", 0), ("sbox_fail", 1)):
        result = checks[name]
        need(result["metric"] == "humaneval_base_pass1" and result.get("exit_code") == code
             and result["correct"] == (code == 0), f"Sandbox fixture {name} failed")
    math = scoring.score(r"\boxed{0.5}", dict(dataset="math500", reference=r"\frac{1}{2}"))
    need(math["metric"] == "math_verify_0.8.0_last_box" and math["correct"], "Math fixture failed")
    return dict(scorer_sha256=SCORER_SHA, math_verify=version("math-verify"),
                sbox={name: {k: r[k] for k in ("exit_code", "correct", "metric")}
                      for name, r in checks.items()},
                math={k: math[k] for k in ("metric", "correct")})


def main():
    overlay = Path(sys.argv[1]).resolve()
    import bdlm_serving.methods.t2t as methods
    import experiments.t2t.serving_slots as slots
    for pkg in (slots, methods):
        pkg.__path__ = [str(overlay), *pkg.__path__]
    cls, tasks, shared_gemma_worker, scoring, torch, transformers, sources = stack_imports()
    active_coverage, gemma_fixed_dual = sources[:2]

    run_dir = overlay.parent
    law = json.loads((run_dir / "gemma-frozen-p.json").read_bytes())
    need(law["p"] == list(P) and law["selection_arms"] == ["S"] and law["status"] == "frozen"
         and law["model"] == "gemma" and law["samples_sha256"] == SAMPLES_SHA
         and law["p_only_evidence_sha256"] == EVIDENCE_SHA, "Wrong sealed S selection")
    need(digest(SAMPLES.read_bytes()) == SAMPLES_SHA
         and digest(Path(scoring.__file__).read_bytes()) == SCORER_SHA and version("math-verify") == "0.8.0"
         and digest(Path(sources[-2].__file__).read_bytes()) == SERVING_PROFILES_SHA
         and transformers.__version__ == "5.12.0" and torch.__version__ == "2.6.0+cu124", "Stack drift")
    need(Path(active_coverage.__file__).parent == Path(gemma_fixed_dual.__file__).parent == overlay,
         "Unbound S overlay")
    need(len(tasks) == 90 and all(i == t["index"] for i,t in enumerate(tasks)), "Frozen tasks differ")
    if sys.argv[2:] == ["--preflight"]:
        need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Preflight must run with all CUDA hidden")
        emit("preflight_pass", cuda_hidden=True, imports="pass", scorer="pass",
             constructor_bind="pass", parent_signature=cls.parent_signature,
             fixtures=scorer_fixtures(scoring),
             stage_sha=digest((run_dir / "q512.sha256").read_bytes()))
        return
    need(not sys.argv[2:], "Unexpected worker arguments")
    need(socket.gethostname().split(".")[0] == "n1" and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU
         and torch.cuda.device_count() == 1 and not apps()
         and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == GPU[4:],
         "Wrong A2 physical card or active foreign process")
    start = emit("start", pid=os.getpid(), gpu=GPU, gpu_index=2, q=Q, B=B, p=P, sample_sha=SAMPLES_SHA,
                 evidence_sha=EVIDENCE_SHA, qualification_indices=GATE, torch=torch.__version__,
                 transformers=transformers.__version__, cap=CAP,
                 stage_sha=digest((run_dir / "q512.sha256").read_bytes()),
                 sources={m.__name__:digest(Path(m.__file__).read_bytes()) for m in sources})
    score_sha = emit("scorer_pass", **scorer_fixtures(scoring))
    h = shared_gemma_worker.load(CKPT)
    need(apps() == f"{os.getpid()}, {GPU}", "A2 ownership changed during load")
    emit("loaded", pid=os.getpid(), gpu=GPU)
    task = tasks[0]
    diagnostics = {}
    target = {"cold", "warm_both", "warm_head_cold_tail"}
    with torch.inference_mode():
        req = cls(h.model, inputs(h.model, h.processor, task), seed=task["seed"], diagnostics=diagnostics)
        while req.status == "ready" and set(diagnostics) != target and req.tick < 100:
            req.step()
        del req
    d_sha = emit("counterfactual", checks=diagnostics, same_device=True, diagnostics_only=True)
    need(set(diagnostics) == target, "Missing warm/cold and post-promotion counterfactual exposure")
    gate_rows = []
    gate_shas = []
    for i in GATE:
        need(apps() == f"{os.getpid()}, {GPU}", "A2 ownership changed")
        r = run_case(cls, h.model, h.processor, tasks[i], qualify=True)
        gate_shas.append(emit("qualification_case", **r))
        gate_rows.append({k: r[k] for k in ("mixed_calls", "encoder_F", "measured_eos", "sampler_replays")})
    last = run_case(cls, h.model, h.processor, tasks[20], cap=B)
    last_sha = emit("last_block_diagnostic", **last)
    need(all(r["mixed_calls"] > 0 for r in gate_rows)
         and all(r["sampler_replays"] >= 3 for r in gate_rows)
         and sum(r["encoder_F"] > 0 for r in gate_rows) >= 2
         and any(r["measured_eos"] is not None for r in gate_rows)
         and set(last["physical_widths"]) == {B} and not last["encoder_F"], "Incomplete physical gate")
    gate = emit("qualification_pass", start_sha=start, scorer_sha=score_sha, panel=GATE, case_shas=gate_shas,
                last_sha=last_sha, counterfactual_sha=d_sha, diagnostics=sorted(target))
    emit("formal_start", qualification_sha=gate, cases=90, pid=os.getpid())
    chain = sha256()
    totals = dict(N=0, F=0, decoder_Q=0, encoder_F=0, encoder_Q=0, correct=0)
    macro = 0.
    for i, task in enumerate(tasks):
        need(apps() == f"{os.getpid()}, {GPU}", "A2 ownership changed")
        r = run_case(cls, h.model, h.processor, task)
        chain.update(bytes.fromhex(emit("formal_case", qualification_sha=gate, **r)))
        for key in totals:
            totals[key] += r[key]
        macro += r["N"]/r["F"]
    emit("complete", cases=90, qualification_sha=gate, ordered_receipts_sha=chain.hexdigest(),
         totals=totals, macro_TPF=macro/90, pooled_decoder_TE=totals["N"]/totals["decoder_Q"])


if __name__ == "__main__":
    main()

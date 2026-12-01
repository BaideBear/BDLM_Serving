"""H4 harness for the unified Gemma fixed request: parent refs + full pairing."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

H4 = "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"
MODEL = Path("/data1/project_data/gx-erqw-20261123/models/diffusiongemma-cd40195")
SAMPLES = Path("/data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json")
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
TRIGGERS = {256: 0, 512: 0}
B = 256
PROTOCOL = "gemma-combined-h4-v1"
EOS = (1, 50, 106)
STEPS_PER_CASE_CAP = 2 * (2048 // B) * 50


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(raw):
    return sha256(raw).hexdigest()


def jsha(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def emit(kind, **row):
    print(json.dumps(dict(kind=kind, **row), separators=(",", ":"), allow_nan=False),
          flush=True)


def stack_probe():
    import torch
    import transformers
    from importlib.metadata import version
    import math_verify
    from bdlm_serving.evaluation import scoring
    return dict(torch=torch.__version__, transformers=transformers.__version__,
                math_verify=version("math-verify"), math_verify_file=math_verify.__file__,
                scorer=sha(Path(scoring.__file__).read_bytes()),
                model=str(MODEL), model_ok=MODEL.is_dir(), samples=str(SAMPLES),
                samples_sha=sha(SAMPLES.read_bytes()) if SAMPLES.is_file() else None)


def combined_module():
    try:
        from . import gemma_combined_request as mod
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not callable(getattr(mod, "open_combined_request", None)):
        return None, "no callable open_combined_request"
    import inspect
    sig = inspect.signature(mod.open_combined_request)
    if not {"model", "data", "q", "seed", "cap"} <= set(sig.parameters):
        return None, f"signature drift: {sig}"
    req = getattr(mod, "CombinedRequest", None)
    if req is None or not callable(getattr(req, "step", None)):
        return None, "CombinedRequest.step missing"
    return mod, None


def route_class(route):
    if route in ("dense_single", "s_full_sample", "sample", "sparse"):
        return "sample"
    if route in ("verify", "verify_paid", "verify_paid_prefix", "s_full_verify"):
        return "verify"
    if route == "drain":
        return "drain"
    return route


def canonical_part(part, origin):
    off = origin + B * part["ordinal"]
    writes = sorted(set(part.get("admitted", [])) | set(part.get("edited", []))
                   | set(part.get("revoked", [])) | set(part.get("input_changed", [])))
    return dict(ordinal=part["ordinal"], phase=part.get("phase"),
                rows=sorted(set(part["rows"])), sampled=sorted(set(part["sampled"])),
                dirty_before=sorted(set(part["dirty_before"])),
                dirty_after=sorted(set(part["dirty_after"])),
                writes=[off + i for i in writes],
                age_before=part["age_before"], age_after=part["age_after"])


def canonical_step(step, origin):
    parts = [canonical_part(p, origin) for p in step.get("parts") or []]
    base = origin + B * step["ordinal"]
    db = (sorted(step["dirty_before_absolute"]) if "dirty_before_absolute" in step else
          sorted(base + i for p in step.get("parts") or [] for i in p["dirty_before"]))
    da = (sorted(step["dirty_after_absolute"]) if "dirty_after_absolute" in step else
          sorted(base + i for p in step.get("parts") or [] for i in p["dirty_after"]))
    return dict(tick=step["tick"], ordinal=step["ordinal"], q=step["q"],
                positions=list(step["positions"]), route=route_class(step.get("route")),
                decoder_F=step.get("decoder_F", 1),
                decoder_Q=step.get("decoder_Q", step["q"]),
                encoder_F=step.get("encoder_F", 0), encoder_Q=step.get("encoder_Q", 0),
                encoded=bool(step.get("encoded")), promoted=step.get("promoted"),
                verified_head_ids=step.get("verified_head_ids"),
                verified_eos_end=step.get("verified_eos_end"),
                dirty_before=db, dirty_after=da, parts=parts)


def bind_encoder(steps, encoder_F, encoder_Q):
    """A parent may omit per-step encoder fields; bind them to its encoded epochs."""
    if not encoder_F:
        return
    encoded = [s for s in steps if s["encoded"]]
    if len(encoded) != encoder_F or sum(s["encoder_F"] for s in encoded) != 0:
        return
    if encoder_Q != B * encoder_F:
        return
    for s in encoded:
        s["encoder_F"], s["encoder_Q"] = 1, B


def canonical_row(row, q, origin):
    steps = row.get("trace", row.get("steps"))
    need(steps is not None, "row has no trace/steps")
    ids = row["output_ids"] if "output_ids" in row else row["ids"]
    out = [canonical_step(s, origin) for s in steps]
    bind_encoder(out, row["encoder_F"], row["encoder_Q"])
    return dict(q=q, origin=origin, output_ids=list(ids), N=row["N"], correct=row["correct"],
                F=row["F"], decoder_F=row["decoder_F"], encoder_F=row["encoder_F"],
                decoder_Q=row["decoder_Q"], encoder_Q=row["encoder_Q"], steps=out)


def encoder_inputs(row):
    enc = row.get("encoder")
    if enc is None:
        return None, False
    return [jsha(list(x)) if not isinstance(x, dict) else jsha(x) for x in enc], True


def rng_sc_tape(row):
    tape = row.get("sampler_tape")
    if tape is None:
        return None, False
    keys = ("tick", "ordinal", "sample_q", "age", "sc_before", "sc_after", "rng_sha")
    return [{k: t.get(k) for k in keys} for t in tape], True


def compare(parent, combined, q, origin):
    a, b = canonical_row(parent, q, origin), canonical_row(combined, q, origin)
    for key in ("q", "output_ids", "N", "correct", "F", "decoder_F", "encoder_F",
                "decoder_Q", "encoder_Q"):
        if a[key] != b[key]:
            return dict(ok=False, first_diff=dict(level="row", key=key, parent=a[key],
                                                  combined=b[key]), parent=a, combined=b)
    if len(a["steps"]) != len(b["steps"]):
        return dict(ok=False, first_diff=dict(level="count", key="steps",
                                              parent=len(a["steps"]), combined=len(b["steps"])),
                    parent=a, combined=b)
    for i, (x, y) in enumerate(zip(a["steps"], b["steps"])):
        for key in ("tick", "ordinal", "q", "positions", "route", "decoder_F", "decoder_Q",
                    "encoder_F", "encoder_Q", "encoded", "promoted", "dirty_before",
                    "dirty_after", "parts"):
            if x[key] != y[key]:
                return dict(ok=False, first_diff=dict(level="step", step=i, key=key,
                                                      parent=x[key], combined=y[key],
                                                      parent_step=x, combined_step=y),
                            parent=a, combined=b)
        for key in ("verified_head_ids", "verified_eos_end"):
            if x[key] is not None and y[key] is not None and x[key] != y[key]:
                return dict(ok=False, first_diff=dict(level="step", step=i, key=key,
                                                      parent=x[key], combined=y[key]),
                            parent=a, combined=b)
    pe, pe_ok = encoder_inputs(parent)
    ce, ce_ok = encoder_inputs(combined)
    enc_match = (pe == ce) if pe_ok and ce_ok else None
    if enc_match is False:
        return dict(ok=False, first_diff=dict(level="encoder", key="encoder_inputs"),
                    parent=a, combined=b, encoder_inputs_match=False)
    pr, pr_ok = rng_sc_tape(parent)
    cr, cr_ok = rng_sc_tape(combined)
    rng_match = (pr == cr) if pr_ok and cr_ok else None
    if rng_match is False:
        return dict(ok=False, first_diff=dict(level="rng_sc", key="sampler_tape"),
                    parent=a, combined=b, rng_sc_match=False)
    return dict(ok=True, steps=len(a["steps"]), F=a["F"],
                Q_decoder=a["decoder_Q"], Q_encoder=a["encoder_Q"],
                Q_total=a["decoder_Q"] + a["encoder_Q"],
                output_ids_sha=jsha(a["output_ids"]),
                verified_eos=[s["verified_eos_end"] for s in a["steps"]],
                encoder_inputs_match=enc_match, rng_sc_match=rng_match)


def witnessed(steps):
    w = []
    for s in steps:
        w.append(dict(tick=s["tick"], ordinal=s["ordinal"], parts=len(s.get("parts") or []),
                      encoded=bool(s.get("encoded")), promoted=s.get("promoted"),
                      verified_eos_end=s.get("verified_eos_end"),
                      verified_head_ids_sha=(jsha(s["verified_head_ids"])
                                             if s.get("verified_head_ids") is not None else None)))
    return dict(steps=w,
                eos=[x for x in w if x["verified_eos_end"] is not None],
                promotion=[x for x in w if x["encoded"]],
                tail_discard=[x for x in w if x["parts"] == 2 and not x["encoded"]
                              and x["verified_eos_end"] is not None])


def case_compact(row, q, origin):
    steps = row.get("trace", row.get("steps"))
    ids = row.get("output_ids", row.get("ids"))
    enc, enc_ok = encoder_inputs(row)
    rng, rng_ok = rng_sc_tape(row)
    return dict(
        schema="gemma-combined-h4-case-v1", q=q, index=row["index"], seed=row["seed"],
        dataset=row["dataset"], task_id=row["task_id"],
        input_sha256=row.get("input_sha256", row.get("input_sha")),
        output_ids=list(ids), output_ids_sha256=jsha(list(ids)),
        N=row["N"], correct=row["correct"], F=row["F"],
        decoder_F=row["decoder_F"], decoder_Q=row["decoder_Q"],
        encoder_F=row["encoder_F"], encoder_Q=row["encoder_Q"],
        Q_decoder=row["decoder_Q"], Q_encoder=row["encoder_Q"],
        Q_total=row["decoder_Q"] + row["encoder_Q"],
        macro_TPF=row["N"] / row["F"], decoder_TE=row["N"] / row["decoder_Q"],
        steps=len(steps), encoded_steps=sum(bool(s["encoded"]) for s in steps),
        routes=sorted({s.get("route") for s in steps}),
        trace_sha256=jsha([canonical_step(s, origin) for s in steps]),
        encoder_inputs_sha256=enc, encoder_inputs_observed=enc_ok,
        rng_sc_tape=rng, rng_sc_observed=rng_ok,
        witnesses=witnessed(steps))


def cohorts(cases):
    out = {}
    for name, lo, hi in (("all90", 0, 90), ("original30", 0, 30), ("new60", 30, 90)):
        part = [c for c in cases if lo <= c["index"] < hi]
        if not part:
            continue
        need(len(part) == hi - lo, f"incomplete cohort {name}")
        def agg(arm):
            cs = [c[arm] for c in part]
            return dict(n=len(cs), correct=sum(x["correct"] for x in cs),
                        N=sum(x["N"] for x in cs), F=sum(x["F"] for x in cs),
                        decoder_F=sum(x["decoder_F"] for x in cs),
                        decoder_Q=sum(x["decoder_Q"] for x in cs),
                        encoder_F=sum(x["encoder_F"] for x in cs),
                        encoder_Q=sum(x["encoder_Q"] for x in cs),
                        Q_decoder=sum(x["decoder_Q"] for x in cs),
                        Q_encoder=sum(x["encoder_Q"] for x in cs),
                        Q_total=sum(x["decoder_Q"] + x["encoder_Q"] for x in cs),
                        macro_TPF=sum(x["N"] / x["F"] for x in cs) / len(cs),
                        decoder_TE=sum(x["N"] for x in cs) / sum(x["decoder_Q"] for x in cs))
        out[name] = dict(parent=agg("parent"), combined=agg("combined"),
                         treatment_only=sum(c["combined"]["correct"] and not c["parent"]["correct"]
                                            for c in part),
                         control_only=sum(c["parent"]["correct"] and not c["combined"]["correct"]
                                          for c in part))
    return out


def load_tasks():
    from bdlm_serving.evaluation.frozen90 import load_tasks as load
    tasks = load(SAMPLES)
    need(len(tasks) == 90 and [t["index"] for t in tasks] == list(range(90)), "frozen tasks")
    return tasks


def load_h4(checkpoint):
    import torch
    from experiments.t2t.serving_slots import shared_gemma_worker as worker
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == H4 and torch.cuda.device_count() == 1
         and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
         == H4.lower().removeprefix("gpu-"), "not the registered H4 card")
    return worker.load(checkpoint)


def parent_row(q, handle, task):
    from . import gemma_q512_s_run, gemma_v5_b256_run
    from .gemma_q512_s_run import inputs
    if q == 256:
        data = inputs(handle.model, handle.processor, task)
        return gemma_v5_b256_run.run_case(handle.model, handle.processor, data, task)
    need(q == 512, "only q=256/512 registered")
    return gemma_q512_s_run.run_case(gemma_q512_s_run.request_class(), handle.model,
                                     handle.processor, task, qualify=True)


def score_ids(handle, task, ids):
    from bdlm_serving.evaluation import scoring
    special = set(handle.processor.tokenizer.all_special_ids) | set(EOS)
    n = sum(t not in special for t in ids)
    correct = bool(scoring.score(handle.processor.tokenizer.decode(ids, skip_special_tokens=True),
                                 task)["correct"])
    return n, correct


def combined_row(mod, handle, task, q, cap=2048):
    import torch
    from .gemma_q512_s_run import inputs
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
    data = inputs(handle.model, handle.processor, task)
    origin = int(data["input_ids"].shape[1])
    trace, tape = [], []
    consume = SelectedRowSampler.consume

    def tap(self, rows, logits, **kw):
        before = (sha(self.rng.get_state().numpy().tobytes()), len(self.sc))
        out = consume(self, rows, logits, **kw)
        after = (sha(self.rng.get_state().numpy().tobytes()), len(self.sc))
        tape.append(dict(tick=len(trace), ordinal=(self.rng.initial_seed() - task["seed"]) % (1 << 64),
                         sample_q=len(rows), age=self.age, sc_before=before[1],
                         sc_after=after[1], rng_sha=after[0]))
        return out

    with torch.inference_mode(), observe(handle.model) as meter, \
            projectors(handle.model) as (_, positions_tape), \
            encoder_tape(handle.model) as enc_tape, \
            patch.object(SelectedRowSampler, "consume", tap):
        req = mod.open_combined_request(handle.model, data, q=q, seed=task["seed"], cap=cap)
        while req.status == "ready":
            need(len(trace) < STEPS_PER_CASE_CAP, "unbounded decoder progress")
            trace.append(req.step())
    need(positions_tape == [e["positions"] for e in trace],
         "candidate positions differ from the external observer")
    decoder_F = len(trace)
    encoder_F = sum(e["encoder_F"] for e in trace)
    need(len(enc_tape) == encoder_F + 1, "encoder tape does not cover prefill plus epochs")
    ids = list(req.tokens)
    n, correct = score_ids(handle, task, ids)
    return dict(index=task["index"], seed=task["seed"], dataset=task["dataset"],
                task_id=task["task_id"], origin=origin,
                input_sha256=input_digest(data),
                output_ids=ids, trace=trace, sampler_tape=tape,
                encoder=enc_tape[1:], N=n, correct=correct,
                F=decoder_F + encoder_F, decoder_F=decoder_F, encoder_F=encoder_F,
                decoder_Q=sum(e["decoder_Q"] for e in trace),
                encoder_Q=sum(e["encoder_Q"] for e in trace))


def version(probe):
    src = Path(__file__).resolve()
    return dict(protocol=PROTOCOL, stack=probe,
                harness_sha256=sha(src.read_bytes()),
                request_sha256=sha(src.with_name("gemma_combined_request.py").read_bytes()),
                samples_sha256=SAMPLES_SHA)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preflight", "parent-reference", "qualify", "run"))
    ap.add_argument("--q", type=int, choices=(256, 512))
    ap.add_argument("--indices", default="")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=MODEL)
    a = ap.parse_args()

    mod, blocker = combined_module()
    probe = stack_probe()
    emit("preflight", protocol=PROTOCOL, stack=probe, combined_ready=mod is not None,
         combined_blocker=blocker, triggers=TRIGGERS)
    need(probe["samples_sha"] == SAMPLES_SHA, "frozen samples changed")
    need(probe["model_ok"], "model missing")
    need(probe["transformers"] == "5.12.0" and probe["math_verify"] == "0.8.0",
         "Gemma H4 stack drift")
    if a.mode == "preflight":
        return
    if a.mode in ("qualify", "run") and mod is None:
        raise RuntimeError(f"combined request not ready: {blocker}")
    need(a.out is not None and a.q in (256, 512), "missing out/q")
    a.out.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks()
    handle = load_h4(a.checkpoint)
    indices = ([int(x) for x in a.indices.split(",")] if a.indices else
               ([TRIGGERS[a.q]] if a.mode == "qualify" else list(range(90))))
    need(len(set(indices)) == len(indices) and all(0 <= i < 90 for i in indices), "indices")
    ver = version(probe)

    if a.mode == "parent-reference":
        rows = []
        for i in indices:
            row = parent_row(a.q, handle, tasks[i])
            compact = case_compact(row, a.q, row.get("origin", 0))
            (a.out / f"{i:02d}.json").write_text(json.dumps(compact, sort_keys=True) + "\n")
            rows.append(compact)
            emit("parent_case", **compact)
        emit("parent_complete", q=a.q, cases=[r["index"] for r in rows], version=ver)
        return

    chain = sha256()
    cases = []
    for i in indices:
        task = tasks[i]
        parent = parent_row(a.q, handle, task)
        combined = combined_row(mod, handle, task, a.q)
        origin = combined["origin"]
        diff = compare(parent, combined, a.q, origin)
        rec = dict(index=i, parent=case_compact(parent, a.q, origin),
                   combined=case_compact(combined, a.q, origin), compare=diff)
        raw = (json.dumps(rec, sort_keys=True, allow_nan=False) + "\n").encode()
        chain.update(bytes.fromhex(sha(raw)))
        rec["pair_sha256"] = sha(raw)
        (a.out / f"{i:02d}.json").write_bytes(raw)
        cases.append(rec)
        if not diff["ok"]:
            emit("paired_fail", q=a.q, index=i, first_diff=diff["first_diff"],
                 parent=rec["parent"], combined=rec["combined"], version=ver)
            raise RuntimeError(f"first divergence q={a.q} index={i}: {diff['first_diff']['key']}")
        emit("paired_case", q=a.q, index=i, steps=diff["steps"], F=diff["F"],
             Q_decoder=diff["Q_decoder"], Q_encoder=diff["Q_encoder"],
             output_ids_sha=diff["output_ids_sha"], encoder_inputs_match=diff["encoder_inputs_match"],
             rng_sc_match=diff["rng_sc_match"])
    if a.mode == "run":
        need(indices == list(range(90)), "formal run requires all 90 indices")
        summary = dict(schema="gemma-combined-h4-complete-v1", q=a.q, version=ver,
                       chain_sha256=chain.hexdigest(),
                       cases=[c["pair_sha256"] for c in cases], cohorts=cohorts(cases),
                       formal=True)
        (a.out / "complete.json").write_text(json.dumps(summary, sort_keys=True,
                                                        allow_nan=False) + "\n")
        emit("complete", q=a.q, chain_sha256=summary["chain_sha256"],
             cohorts=summary["cohorts"])
    else:
        summary = dict(schema="gemma-combined-h4-qualification-v1", q=a.q, indices=indices,
                       version=ver, chain_sha256=chain.hexdigest(),
                       cases=[c["pair_sha256"] for c in cases], cohorts=None,
                       requested_only=True, formal=False)
        (a.out / "qualification.json").write_text(json.dumps(summary, sort_keys=True,
                                                             allow_nan=False) + "\n")
        emit("qualification", q=a.q, indices=indices,
             chain_sha256=summary["chain_sha256"], requested_only=True)


if __name__ == "__main__":
    main()

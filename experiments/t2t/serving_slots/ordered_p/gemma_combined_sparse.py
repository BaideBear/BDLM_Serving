"""H0 sparse fixed-tier qualification against the byte-pinned fused parent."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch

GPU = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
ORDER = (64, 32, 128)
BILLS = ("correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")
ANCHORS = (1, 10, 20)
CAP, B = 2048, 256
EOS = {1, 50, 106}
VERIFY = {"verify", "verify_paid", "verify_paid_prefix"}
PANEL = ANCHORS + tuple(i for i in range(90) if i not in ANCHORS)
HISTORY = "d87d913f34318d461aa0911267c29165a1321cce59a7b36d60a381474ed5e6c2"


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def store(path, obj):
    with path.open("x") as dest:
        json.dump(obj, dest, sort_keys=True, separators=(",", ":"))
        dest.write("\n")


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), sort_keys=True), flush=True)


def tensor_sha(t):
    if t is None:
        return None
    import torch

    return sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@contextmanager
def physical(model):
    """Passive hooks only; no auxiliary forwards, draws, or cache writes."""
    import torch
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

    consume, extend = SelectedRowSampler.consume, WaveKV.extend
    tapes = dict(decoder=[], tops=[], rng_sc=defaultdict(list), writes=defaultdict(list))

    def decoder(_, args, kw):
        tapes["decoder"].append(dict(ids=kw["decoder_input_ids"][0].tolist(),
            sc=tensor_sha(kw.get("self_conditioning_logits"))))

    def logits(_, args, out):
        tapes["tops"].append(out.logits[0].argmax(-1).tolist())

    def sample(s, rows, logits, **kw):
        tick = len(tapes["decoder"]) - 1
        states = (s.rng, torch.random, torch.cuda)

        def rng():
            return [tensor_sha(g.get_rng_state() if g is not s.rng else g.get_state()) for g in states]

        before = rng()
        result = consume(s, rows, logits, **kw)
        tapes["rng_sc"][tick].append(dict(rows=list(rows), before=before, after=rng(),
            sc=[tensor_sha(s.sc[i]) for i in rows]))
        return result

    def write(bank, layer, q, k, v, *args, **kwargs):
        result = extend(bank, layer, q, k, v, *args, **kwargs)
        pos = tuple(bank.positions)
        need(not bank.bypass and q.shape[-2] == len(pos) and layer in bank.visited
             and set(pos) <= bank._written[layer], "physical KV write failed")
        tapes["writes"][len(tapes["decoder"])-1].append((layer, pos))
        return result

    with torch.inference_mode(), ExitStack() as stack:
        tapes["events"] = stack.enter_context(observe(model))
        tapes["widths"], tapes["positions"] = stack.enter_context(projectors(model))
        tapes["enc"] = stack.enter_context(encoder_tape(model))
        stack.callback(model.register_forward_pre_hook(decoder, with_kwargs=True).remove)
        stack.callback(model.register_forward_hook(logits).remove)
        stack.enter_context(patch.object(SelectedRowSampler, "consume", sample))
        stack.enter_context(patch.object(WaveKV, "extend", write))
        yield tapes


def canonical(q, origin, steps, t, output):
    frames, expected, delivered, sealed, debt = [], [("encoder", origin)], [], [], set()
    enc_idx = 1
    n = len(steps)
    need(n == len(t["positions"]) == len(t["decoder"]) == len(t["tops"]) == len(t["writes"])
         and len(t["widths"]) == 85 and all(len(v) == n for v in t["widths"].values()),
         "missing physical observations")
    for j, (step, pos, top, decoder) in enumerate(zip(steps, t["positions"], t["tops"], t["decoder"], strict=True)):
        part, = step["parts"]
        ordinal = enc_idx-1
        base = origin + B*ordinal
        width = len(pos)
        local = part["rows"]
        sampled = part["sampled"]
        next_debt = ((debt-set(local)) | set().union(*(set(part[k]) for k in
                     ("admitted", "revoked", "input_changed"))))
        need(step["tick"] == j and step["offer"] == q and step["ordinal"] == ordinal
             and step["decoder_Q"] == width and step["decoder_F"] == 1
             and all(v[j] == width for v in t["widths"].values())
             and 0 < width <= q and len(top) == width and local == sorted(set(local))
             and all(0 <= p < B for p in local) and pos == step["positions"] == [base+p for p in local]
             and sorted(t["writes"][j]) == [(i, tuple(pos)) for i in range(30)]
             and set(sorted(debt)[:q]) <= set(local) and part["dirty_before"] == sorted(debt)
             and part["dirty_after"] == sorted(next_debt) and set(sampled) <= set(local),
             f"invalid fixed physical ledger at tick {j}")
        rng = t["rng_sc"].get(j, [])
        need([x for r in rng for x in r["rows"]] == sampled, f"sampler ledger at tick {j}")
        expected.append(("decoder", width))
        debt = next_debt
        verify, eos, encoded = None, None, None
        if step["route"] in VERIFY:
            start, end = step.get("verify_range", (len(sealed), min(B, len(sealed)+q)))
            need(start == len(sealed) and start < end <= B and not sampled and not debt
                 and local[:end-start] == list(range(start, end)), f"unpaid EOS prefix at tick {j}")
            verify = [start, end]
            sealed.extend(top[:end-start])
            if step["route"] != "verify_paid_prefix":
                eos = next((i+1 for i, tok in enumerate(sealed) if tok in EOS), None)
            if eos is not None or end == B:
                delivered.extend(sealed[:eos])
                continuing = eos is None and len(delivered) < CAP
                need(bool(step["encoded"]) == continuing and continuing == (j+1 < n),
                     f"invalid physical stop at tick {j}")
                if continuing:
                    encoded = t["enc"][enc_idx]
                    need(encoded == (sealed, list(range(base, base+B))), f"wrong encoder epoch at tick {j}")
                    expected.append(("encoder", B))
                    enc_idx += 1
                sealed = []
            if eos is not None:
                need(j+1 == n and (end == B or step.get("verified_eos_end") == eos),
                     f"EOS was not honored at tick {j}")
        else:
            need(not sealed and not step["encoded"], f"continued sampling after close at tick {j}")
        frames.append(dict(rows=pos, sampled=sampled, input=decoder, rng_sc=rng, top=top,
            debt_before=part["dirty_before"], debt_after=part["dirty_after"],
            admitted=part["admitted"], edited=part["edited"], revoked=part["revoked"],
            age=[part["age_before"], part["age_after"]], verify=verify, eos=eos, encoded=encoded))
    need(not debt and not sealed and delivered == output and len(t["enc"]) == enc_idx
         and list(map(tuple, t["events"])) == expected and frames[-1]["verify"] is not None
         and (frames[-1]["eos"] is not None or len(output) == CAP), "incomplete physical output or bill")
    evidence = None
    if frames[-1]["eos"] is not None:
        evidence = dict(tick=n-1, head=enc_idx-1, sealed_prefix=frames[-1]["verify"],
                        eos_local_end=frames[-1]["eos"], eos_id=output[-1],
                        physical_decoder_width=len(frames[-1]["rows"]), output_length=len(output))
    return frames, evidence, sum(q for tag, q in expected if tag == "decoder"), enc_idx-1


def first_diff(parent, combined):
    for j, (a, b) in enumerate(zip(parent, combined)):
        for key in a:
            if a[key] != b[key]:
                return dict(tick=j, key=key, parent_sha256=digest(a[key]), combined_sha256=digest(b[key]),
                            parent_rows=a["rows"], combined_rows=b["rows"])
    if len(parent) != len(combined):
        return dict(tick=min(len(parent), len(combined)), key="decoder_call_count",
                    parent=len(parent), combined=len(combined))
    return None


def run_case(model, proc, data, task, q, audit, candidate):
    import torch
    from bdlm_serving.evaluation import scoring
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import open_combined_request

    torch.manual_seed(task["seed"])
    with physical(model) as tape:
        if candidate:
            req = open_combined_request(model, data, q=q, seed=task["seed"], cap=CAP)
            steps = []
            while req.status == "ready":
                need(len(steps) < 4096, "unbounded fixed request")
                steps.append(req.step())
            need(req.status == "done", "candidate did not finish")
            ids = list(req.tokens)
            score = scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)
            n = sum(i not in set(proc.tokenizer.all_special_ids) | EOS | {model.generation_config.pad_token_id}
                    for i in ids)
        else:
            out, trace = audit.arm(model, data, task, q, 4, True, proc)
            steps, ids, score, n = trace["steps"], out["output_ids"], out, out["N"]
    frames, eos, dq, enc = canonical(q, data["input_ids"].shape[1], steps, tape, ids)
    bill = dict(correct=score["correct"], N=n, F=len(steps)+enc, decoder_F=len(steps),
                decoder_Q=dq, encoder_F=enc, encoder_Q=B*enc)
    if not candidate:
        need(all(out[k] == bill[k] for k in BILLS), "parent auditor bill differs")
    return frames, eos, bill, ids


def main(mode, root):
    import torch
    from transformers import DiffusionGemmaForBlockDiffusion
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from experiments.t2t.serving_slots.ordered_p import gemma_combined_request
    import gemma_q32_closing_run as old

    audit, proc, tasks45, data, reg = old.preflight("H0")
    from bdlm_serving.evaluation import frozen90
    tasks = frozen90.load_tasks(old.SAMPLES)
    h = old.BASE / "results/gemma_q32_closing_h.orderedpay64.AgX5oNlc/H0/panel-compact.json"
    need(old.fsha(h) == HISTORY, "same-device Q64 parent receipt drift")
    history = json.loads(h.read_bytes())
    need(history["registration"]["gpu"] == GPU and history["registration"]["q"] == 64
         and history["registration"]["p"] == [1, 4], "wrong H0 parent")
    registered = {c["index"]: c for c in history["registration"]["cases"]}
    identities = [dict(frozen90.register(t), input_sha256=input_digest(data[i])) for i, t in enumerate(tasks)]
    need(all(all(registered[i][k] == v for k, v in entry.items()) for i, entry in enumerate(identities)),
         "same-device parent input drift")
    contract = dict(protocol="gemma-combined-sparse-h0-v1", gpu=GPU, offers=list(ORDER), cap=CAP, p=[1,4],
                    samples=reg["samples"], scorer=reg["scorer"], checkpoint=reg["checkpoint"], history=HISTORY,
                    sources=os.environ["GEMMA_CLOSING_SOURCE"], combined_sha=old.fsha(gemma_combined_request.__file__),
                    anchors=list(ANCHORS), cases=identities)
    if mode == "preflight":
        need(torch.cuda.device_count() == 0, "preflight sees CUDA")
        print(json.dumps(contract, sort_keys=True))
        return
    need(json.loads((root/"registration.json").read_bytes()) == contract
         and os.environ.get("CUDA_VISIBLE_DEVICES") == GPU and torch.cuda.device_count() == 1
         and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == GPU[4:]
         and not audit.apps(GPU), "H0 handoff or registration mismatch")
    torch.zeros(1, device="cuda:0")
    old.check_devices(GPU)
    emit("start", pid=os.getpid(), gpu=GPU, source_manifest=contract["sources"])
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(old.WEIGHTS, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    need(model.config.canvas_length == B and set(model.generation_config.eos_token_id) == EOS, "model geometry drift")
    for q in ORDER:
        lane = root / f"Q{q}"
        lane.mkdir()
        rows = []
        for j, index in enumerate(PANEL):
            old.check_devices(GPU)
            task, item = tasks[index], data[index].to("cuda:0")
            order = (False, True) if j % 2 == 0 else (True, False)
            result = {}
            for candidate in order:
                emit("arm", q=q, index=index, arm="combined" if candidate else "fused")
                try:
                    result[candidate] = run_case(model, proc, item, task, q, audit, candidate)
                except Exception as exc:
                    emit("blocked", q=q, index=index, arm="combined" if candidate else "fused",
                         reason=f"{type(exc).__name__}: {exc}")
                    raise
            p, pe, pb, pi = result[False]
            c, ce, cb, ci = result[True]
            diff = first_diff(p, c)
            if diff or (pe, pb, pi) != (ce, cb, ci):
                evidence = dict(q=q, index=index, first_diff=diff, parent_bill=pb, combined_bill=cb,
                                parent_eos=pe, combined_eos=ce, parent_ids=digest(pi), combined_ids=digest(ci))
                store(lane/"failure.json", evidence)
                emit("blocked", **evidence)
                raise RuntimeError("first physical/semantic divergence")
            if q == 64:
                want = history["rows"][index]["bill"]
                need(all(pb[k] == want[k] for k in BILLS), f"archived H0 bills differ, index {index}")
            row = dict(index=index, task_id=task["task_id"], seed=task["seed"], eos=ce,
                       trace_sha256=digest(c), output_sha256=digest(ci), **cb)
            store(lane/f"{index:02d}.json", row)
            rows.append(row)
            emit("pair", q=q, **row)
            if len(rows) == len(ANCHORS):
                need(any(r["eos"] is not None for r in rows), "anchors did not exercise verified EOS")
                gate = dict(q=q, gpu=GPU, indices=list(ANCHORS), eos_cases=[dict(index=r["index"], **r["eos"])
                       for r in rows if r["eos"] is not None], pairs=len(rows), source_manifest=contract["sources"])
                store(lane/"qualification.json", gate)
                emit("qualified", **gate)
        result = {}
        for label, selected in (("all90", rows), ("original30", [r for r in rows if r["index"] < 30]),
                                ("new60", [r for r in rows if r["index"] >= 30])):
            result[label] = dict(cases=len(selected), TPF=mean(r["N"]/r["F"] for r in selected),
                TE=sum(r["N"] for r in selected)/sum(r["decoder_Q"] for r in selected),
                **{k: sum(r[k] for r in selected) for k in BILLS})
        evidence = dict(q=q, gpu=GPU, cohorts=result, source_manifest=contract["sources"],
                        pairs_sha256=digest(sorted(rows, key=lambda r:r["index"])))
        store(lane/"complete.json", evidence)
        emit("complete", **evidence)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

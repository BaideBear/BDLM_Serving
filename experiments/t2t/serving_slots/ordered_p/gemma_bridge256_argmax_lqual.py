"""A1 native Q256 L witness and frozen pair; diagnostic work is billed separately."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from .gemma_bridge256_argmax import B, OPEN_ROUTE, OPEN_ROWS, REBUILD_ROUTE, require


# Fixed witness panel selected from the historical H0 native S receipt (not L):
# early EOS with an eligible mask-count window, and >=3-block continuation.
EARLY_WITNESSES = (23, 40, 39, 9, 25, 32, 30, 38)
FULL_WITNESSES = (51, 66, 16, 68)
REQUIRED_WITNESSES = ("sample", "early_eos_discard", "full_successor", "rebuilt", "boundary")


def verify_trace(report, physical, encoders):
    """Rebuild the generation ledger and the open/promote/discard lifecycle."""
    origin, cap, eos = report["origin"], report["cap"], set(report["eos"])
    require(report["status"] == "done" and not report["failures"], "Invalid request report")
    local = list(range(OPEN_ROWS))
    ordinal = age = tick = 0
    debt, delivered, expected_physical = [], [], [("encoder", origin)]
    signals, opened, parked, rebuild = {}, {}, None, None
    encoded, last = [], None
    done = False
    counts = dict(sample=0, early_eos_discard=0, full_successor=0, rebuilt=0, boundary=0)
    for s in report["signals"]:
        require(s["block_start"] not in signals, "Duplicate grant")
        signals[s["block_start"]] = s
    for e in report["trace"]:
        require(not done and e["tick"] == tick and e["ordinal"] == ordinal,
                "Unexpected step clock or ordinal")
        p, = e["parts"]
        base, route = origin + ordinal * B, e["route"]
        w = B if route == "dense_single" else OPEN_ROWS
        require(e["q"] == e["offer"] == e["decoder_Q"] == w and e["decoder_F"] == 1,
                "Mispriced D")
        expected_physical.append(("decoder", w))
        enc = int(e["encoded"])
        require(e["encoder_F"] == enc and e["encoder_Q"] == B * enc
                and e["generation_F"] == 1 + enc and e["physical_generation_Q"] == w + B * enc,
                "Mispriced generation")
        if rebuild is not None:
            require(route == REBUILD_ROUTE, "Read successor before new-epoch rebuild")
        if route == OPEN_ROUTE:
            b = e["bridge"]
            start, tail = e["opened"], report["arm"] == "L"
            signal = signals.get(start)
            require(report["arm"] in ("L", "D") and start not in opened and signal is not None
                    and start == base + B * tail and start + B <= origin + cap
                    and b["kind"] == ("tail" if tail else "boundary") and b["parked"] is tail
                    and last is not None and last["route"] == "dense_single"
                    and last["tick"] == tick-1 and signal["after_F"] == tick
                    and all(signal[k] == v for k, v in b["token"].items())
                    and b["token"]["parent_start"] == start-B
                    and b["token"]["parent_version"] == tick,
                    "Illegal OPEN grant or placement")
            require(e["epoch"] == base and not enc and e["positions"] == [start+i for i in local]
                    and p["ordinal"] == ordinal+tail and p["phase"] == "sample"
                    and p["rows"] == p["sampled"] == local
                    and p["age_before"] == 0 and p["age_after"] == 1 and not p["dirty_before"],
                    "Illegal OPEN sample")
            written = sorted(set(p["admitted"] + p["revoked"] + p["input_changed"]))
            require(p["dirty_after"] == written and b["tail_debt_after"] == [start+i for i in written],
                    "Wrong OPEN debt")
            require(bool(e["projection_widths"]) and
                    all(x == [OPEN_ROWS] for x in e["projection_widths"].values()), "Wrong projections")
            visible, masked = e["visible_head"], e["masked_head"]
            if tail:
                require(parked is None and not last["encoded"] and not last["fullstop"]["hit"]
                        and 0 < signal["unresolved"] <= B//4
                        and signal["unresolved"] == B-len(e["head_accepted_before"])
                        and masked == [base+i for i in debt] and visible
                        and visible == sorted(set(range(base, base+B)) - set(masked)),
                        "Illegal tail snapshot or signal")
                parked = start
            else:
                require(last["encoded"] and "bridge" not in last, "D did not follow encoder boundary")
                require(not visible and not masked and not age and not debt
                        and signal["unresolved"] == B, "D opened before a cold boundary")
                age, debt = 1, written
                counts["boundary"] += 1
            layer_visibility(e, len(visible), len(masked))
            opened[start] = written
            counts["sample"] += bool(written)
        elif route == REBUILD_ROUTE:
            require(rebuild == base and last["encoded"] and e["epoch"] == base and not enc
                    and e["positions"] == [base+i for i in local] and p["rows"] == local
                    and p["ordinal"] == ordinal and p["phase"] == "rebuild"
                    and not p["sampled"] and p["dirty_before"] == opened[base] == debt
                    and not p["dirty_after"] and p["age_before"] == p["age_after"] == age == 1
                    and not e["visible_head"] and not e["masked_head"]
                    and e["bridge"]["token"]["block_start"] == base,
                    "Missing new-context rebuild or dirty writeback")
            layer_visibility(e, 0, 0)
            rebuild, debt = None, []
            counts["rebuilt"] += 1
        elif route == "dense_single":
            require(e["positions"] == list(range(base, base+B)) and p["ordinal"] == ordinal
                    and p["phase"] == "sample" and p["rows"] == p["sampled"] == list(range(B))
                    and p["age_before"] == age and p["age_after"] == age+1
                    and p["dirty_before"] == e["dirty_before_paid"] == debt
                    and p["dirty_after"] ==
                    sorted(set(p["admitted"] + p["revoked"] + p["input_changed"])),
                    "Invalid dense canvas, clock or dirty payment")
            tick, age, debt = tick+1, age+1, p["dirty_after"]
            if e["fullstop"]["hit"]:
                draft = e["native_draft"]
                require(len(draft) == B and e["stop_reason"] == "native_hit"
                        and e["unread_speculative_rows"] == debt, "Missing literal hit draft")
                end = next((i+1 for i, t in enumerate(draft) if t in eos), None)
                out = list(draft if end is None else draft[:end])
                delivered.extend(out)
                done = end is not None or len(delivered) == cap
                require(list(e["delivered"]) == out and bool(enc) == (not done), "EOS/cap/encoder")
                if base in opened and len(out) == B:
                    counts["full_successor"] += 1
                if parked is not None:
                    transition = e["bridge"]
                    require(transition.get("target_ordinal") == ordinal+1
                            and transition.get("discarded_open32" if done else "promoted_open32") is True,
                            "Missing parked successor disposition")
                    if done:
                        require(end is not None, "Parked block beyond cap")
                        counts["early_eos_discard"] += int(end < B)
                    else:
                        rebuild, debt = parked, opened[parked]
                    parked = None
                if enc:
                    encoded.append((out, list(range(base, base+B))))
                    expected_physical.append(("encoder", B))
                    ordinal, age = ordinal+1, int(rebuild is not None)
                    if rebuild is None:
                        debt = []
            else:
                require(not enc and e["delivered"] is None and e["native_draft"] is None
                        and "bridge" not in e, "Non-hit delivered or advanced")
        else:
            raise ValueError(f"Unregistered generation route: {route}")
        last = e
    require(done and parked is None and rebuild is None and delivered == report["output_ids"]
            and set(signals) == set(opened) == set(report["opened"]), "Incomplete lifecycle")
    require(expected_physical == physical and encoded == encoders
            and report["F"] == len(physical)-1 and report["Q"] == sum(n for _, n in physical[1:]),
            "Actual encoder/decoder meter does not match report")
    return counts


def layer_visibility(e, visible, masked):
    layers = e["layer_visibility"]
    require({int(k) for k in layers} == set(range(30)) and len(e["projection_widths"]) == 85
            and all(w == [OPEN_ROWS] for w in e["projection_widths"].values())
            and all(l["head_visible"] == visible and l["head_masked"] == masked
                    and l["own_visible"] == OPEN_ROWS and 0 < l["prefix"] <= e["epoch"]
                    for l in layers.values()), "Missing layer visibility or physical width")


def causal_probe(req, tail, pos, previous, dirty):
    """Same-shaped model calls, using the actual Q32 mask and head-only Q256 route."""
    import torch
    from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas, WaveKV
    from experiments.t2t.serving_slots.gemma_native_argmax_request import _digest_tensor
    from experiments.t2t.serving_slots.gemma_native_visibility import representation
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors

    def open_replay(key=None):
        logits, _, _ = req._bridge_project(tail, pos, previous=previous, dirty=dirty, perturb=key)
        require(bool(torch.isfinite(logits).all()), "Nonfinite Q32 logits")
        return logits

    require(previous and dirty and set(previous)-dirty, "Probe needs visible and masked head keys")
    actual = open_replay()
    repeat = torch.equal(actual, open_replay())
    masked = torch.equal(actual, open_replay(min(dirty)))
    visible = not torch.equal(actual, open_replay(min(set(previous)-dirty)))
    del actual

    original, parked = req.bank, req.bridge_tail
    head = Canvas(req.ordinal, req.rows, req.sampler)

    def head_replay(proposal):
        tape, exposed = [], []
        req.bank, req.bridge_tail = WaveKV(B), (proposal, None)
        try:
            with ExitStack() as stack:
                stack.enter_context(representation(req, True, exposed))
                sites, seen = stack.enter_context(projectors(req.model))
                for layer in req.model.model.decoder.layers:
                    stack.enter_context(layer.register_forward_hook(
                        lambda _, args, x: tape.append(_digest_tensor(x[0] if isinstance(x, tuple) else x))))
                logits = req._project([head], previous)
            require(len(tape) == len(exposed) == 30 and seen == [list(previous)]
                    and len(sites) == 85 and all(v == [B] for v in sites.values())
                    and req.bank.live == list(previous), "Head probe touched tail or wrong shape")
            require(bool(torch.isfinite(logits).all()), "Nonfinite Q256 logits")
            return [*tape, _digest_tensor(logits)]
        finally:
            req.bank, req.bridge_tail = original, parked

    a = head_replay(tail)
    a_repeat = head_replay(tail)
    alternate = SimpleNamespace(ordinal=tail.ordinal, rows=tail.rows, sampler=SimpleNamespace(
        ids=(tail.sampler.ids+1) % tail.sampler.vocab))
    future = head_replay(alternate)
    checks = dict(open_repeat=repeat, open_masked_equal=masked, open_visible_changes=visible,
                  head_repeat=a==a_repeat, head_future_equal=a==future)
    require(all(checks.values()), f"Same-shape causal witness failed: {checks}")
    return dict(checks=checks, decoder_F=7, decoder_Q=4*OPEN_ROWS+3*B)


def force_early_eos(req):
    """One diagnostic hit after a genuine OPEN. Run the real observer and close."""
    from dataclasses import replace
    from unittest.mock import patch
    import torch

    eos = min(req.eos)
    observe = req.stop_observer.observe
    criterion = req.capture.criterion
    hits = []

    class ControlledHit:
        reset = staticmethod(criterion.reset)

        def __call__(self, draft, scores):
            require(draft[0, 0].item() == eos and not hits, "Wrong controlled EOS input")
            hits.append(eos)
            return draft.new_tensor([True], dtype=torch.bool)

    def observe_eos(current, *, phase, sample=None):
        require(req.arm == "L" and req.ordinal == 0 and req.bridge_tail is not None
                and phase == "sample" and sample is not None, "Controlled EOS needs a parked tail")
        scores = sample.scores.clone()
        scores[0, 0].fill_(-float("inf"))
        scores[0, 0, eos] = 0
        with patch.object(req.capture, "criterion", ControlledHit()):
            return observe(current, phase=phase, sample=replace(sample, scores=scores))

    return patch.object(req.stop_observer, "observe", observe_eos), hits


def run_arm(ctx, data, task, arm, *, want_probe=False, controlled_eos=False):
    import torch
    from bdlm_serving.runtime.diffusiongemma import observe
    from bdlm_serving.evaluation import scoring
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest
    from .gemma_bridge256_argmax_request import request_class
    from .gemma_open32 import P

    require(not controlled_eos or (arm == "L" and not want_probe), "Controlled witness cannot be scored")
    model = ctx.model
    key = input_digest(data)
    generation, encoded, proof = [], [], []

    def see_encoder(_, args, kw):
        encoded.append((kw["input_ids"][0].tolist(), kw["position_ids"][0].tolist()))

    def probe(req, tail, pos, previous, dirty):
        if not proof and previous and dirty and set(previous)-dirty:
            proof.append(causal_probe(req, tail, pos, previous, dirty))

    torch.manual_seed(task["seed"])
    with torch.inference_mode(), observe(model) as calls, \
            model.model.encoder.register_forward_pre_hook(see_encoder, with_kwargs=True):
        req = request_class()(model, data, arm=arm, p=P(1, 4), seed=task["seed"])
        req.bridge_probe = probe if want_probe else None
        require(calls == [("encoder", req.origin)] and
                encoded == [(data["input_ids"][0].tolist(), list(range(req.origin)))], "Prefill meter")
        generation.extend(calls)
        forced = []
        while req.status == "ready":
            start, before = len(calls), len(proof)
            if controlled_eos and req.bridge_tail is not None:
                scope, forced = force_early_eos(req)
                with scope:
                    event, = req.bridge_step()
            else:
                event, = req.bridge_step()
            measured = calls[start:]
            diag = [("decoder", OPEN_ROWS)]*4 + [("decoder", B)]*3 if len(proof) > before else []
            bill = [("decoder", event["q"])] + ([("encoder", B)] if event["encoded"] else [])
            require(measured == diag + bill, "Unexpected actual forward order or charge")
            generation.extend(bill)
        report = req.bridge_report()
        require(len(req.canvas_inits) == len(encoded) and
                [e["carried"] for e in req.canvas_inits] == [False] + [True]*(len(encoded)-1)
                and not (req.bridge_tail or req.bridge_rebuild or req.bridge_pending),
                "Native init lineage or request cleanup")
    counts = verify_trace(report, generation, encoded[1:])
    require(input_digest(data) == key, "Frozen input mutated")
    ids = report["output_ids"]
    if controlled_eos:
        require(len(forced) == 1 and ids == forced and counts["early_eos_discard"] == 1
                and report["open_F"] == 1 and report["open_Q"] == OPEN_ROWS
                and report["rebuild_F"] == 0 and not encoded[1:],
                "Unsafe early-EOS disposition")
        return report, dict(controlled=True, scored=False, delivered_ids=ids,
                            generation_encoder_F=0, open_F=1, open_Q=OPEN_ROWS, rebuild_F=0,
                            F=report["F"], Q=report["Q"], counts=counts)
    n = sum(i not in ctx.special_ids for i in ids)
    return report, dict(input_sha=key, N=n, correct=bool(scoring.score(
        ctx.processor.tokenizer.decode(ids, skip_special_tokens=True), task)["correct"]),
        F=report["F"], Q=report["Q"], counts=counts, proof=proof,
        prefill_Q=req.origin, open_F=report["open_F"], rebuild_F=report["rebuild_F"],
        parent=report["parent_bill"])


def first_block(report):
    events = [e for e in report["parent_trace"] if e["ordinal"] == 0]
    return [{k: v for k, v in e.items() if k != "bridge"} for e in events]


def verify_qualification(log, s_log, sources, gpu, six):
    import json

    def read(path):
        lines = path.read_text().splitlines()
        return [json.loads(x) for x in lines if x.startswith('{"kind":')]

    l, s = read(log), read(s_log)
    require(l[0]["kind"] == s[0]["kind"] == "start" and l[0]["gpu"] == s[0]["gpu"] == gpu
            and l[0]["sources"] == l[-1]["sources"] == sources
            and s[0]["sources"]["gemma_bridge256_argmax_request.py"] ==
            sources["gemma_bridge256_argmax_request.py"], "Qualification source/device mismatch")
    require(l[-1]["kind"] == s[-1]["kind"] == "complete" and l[-1]["mode"] == "qualify"
            and l[-1]["causal"] is True and s[-1]["multiple_blocks"] >= 2
            and all(l[-1]["witnesses"][k] > 0 for k in REQUIRED_WITNESSES),
            "A1 qualification did not complete")
    s_cases = [r for r in s if r["kind"] == "case"]
    l_cases = [r for r in l if r["kind"] == "case"]
    controlled, = [r for r in l if r["kind"] == "controlled_safety_witness"]
    require(controlled["controlled"] is True and controlled["scored"] is False
            and controlled["counts"]["early_eos_discard"] == 1
            and len(controlled["delivered_ids"]) == 1
            and controlled["open_F"] == 1 and controlled["open_Q"] == OPEN_ROWS
            and controlled["generation_encoder_F"] == controlled["rebuild_F"] == 0,
            "Controlled EOS safety receipt failed")
    require(tuple(r["index"] for r in s_cases) == six
            and tuple(r["index"] for r in l_cases) == six + EARLY_WITNESSES + FULL_WITNESSES
            and all(all(r["checks"].values()) for r in s_cases)
            and all(a["s_ids_sha"] == b["arms"]["S"]["ids_sha"]
                    and a["input_sha"] == b["arms"]["S"]["input_sha"]
                    for a, b in zip(s_cases, l_cases)), "Frozen S qualification changed")


def main(args):
    import json
    import os
    import torch
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from experiments.t2t.serving_slots import gemma_native_argmax_eval as meter
    from . import gemma_bridge256_argmax, gemma_bridge256_argmax_request
    from .gemma_open32_cuda import _data, load_stack

    def emit(kind, **kw):
        print(json.dumps(dict(kind=kind, **kw), allow_nan=False, separators=(",", ":")), flush=True)

    gpu = "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff"
    require(os.environ["CUDA_VISIBLE_DEVICES"] == gpu and torch.cuda.device_count() == 1 and
            str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") == gpu[4:],
            "Not A1")
    require(meter.file_sha(args.samples) == meter.SAMPLES_SHA, "Wrong frozen input")
    tasks = load_tasks(args.samples)
    require(len(tasks) == 90, "Incomplete frozen panel")
    sources = {Path(x).name: meter.file_sha(x) for x in (
        __file__, gemma_bridge256_argmax.__file__, gemma_bridge256_argmax_request.__file__)}
    if args.mode == "frozen90":
        require(args.qualification_log and args.s_log, "Frozen90 requires prior successful A1 gates")
        verify_qualification(args.qualification_log, args.s_log, sources, gpu, meter.SIX)
    emit("start", gpu=gpu, mode=args.mode, sources=sources, samples_sha=meter.SAMPLES_SHA, p="1/4")
    ctx = load_stack(args.checkpoint)
    totals, witnesses, saw_proof = {}, {}, False
    if args.mode == "qualify":
        task = tasks[meter.SIX[0]]
        _, row = run_arm(ctx, _data(ctx, task), task, "L", controlled_eos=True)
        emit("controlled_safety_witness", index=meter.SIX[0], seed=task["seed"], **row)
        witnesses["early_eos_discard"] = row["counts"]["early_eos_discard"]
    indices = meter.SIX + EARLY_WITNESSES + FULL_WITNESSES if args.mode == "qualify" else meter.ORDER
    for i in indices:
        task = tasks[i]
        data = _data(ctx, task)
        pair = {}
        for arm in ("S", "L", "D") if args.mode == "qualify" and i in meter.SIX else ("S", "L"):
            report, row = run_arm(ctx, data, task, arm, want_probe=(arm == "L" and
                                  args.mode == "qualify" and not saw_proof))
            if arm == "S":
                s_first = first_block(report)
            else:
                require(first_block(report) == s_first, "Changed original native head before boundary")
                require(row["input_sha"] == pair["S"]["input_sha"], "Unpaired inputs")
            pair[arm] = dict(**row, ids_sha=meter.digest(report["output_ids"]),
                             trace_sha=meter.digest(report["trace"]))
            if arm == "L":
                saw_proof |= bool(row["proof"])
                for k, v in row["counts"].items():
                    totals[k] = totals.get(k, 0) + v
                    witnesses[k] = witnesses.get(k, 0) + v
            if arm == "D":
                witnesses["boundary"] = witnesses.get("boundary", 0) + row["counts"]["boundary"]
        emit("case", index=i, task_id=task["task_id"], seed=task["seed"], arms=pair)
    if args.mode == "qualify":
        require(saw_proof and all(witnesses.get(k, 0) > 0 for k in REQUIRED_WITNESSES),
                f"Missing witnesses: {witnesses}")
    require(args.mode != "frozen90" or len(indices) == 90, "Incomplete paired cohort")
    emit("complete", mode=args.mode, cases=len(indices), L=totals, witnesses=witnesses,
         causal=saw_proof, sources=sources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("qualify", "frozen90"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--qualification-log", type=Path)
    p.add_argument("--s-log", type=Path)
    main(p.parse_args())

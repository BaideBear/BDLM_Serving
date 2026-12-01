"""A0 Q64 native-parent tail OPEN qualification."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
import sys
from pathlib import Path
from unittest.mock import patch

import q64_parent as parent


B, OPEN = 256, 32


class Boundary(Exception):
    pass


def head(req):
    from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

    return Canvas(req.ordinal, req.rows, req.sampler)


def signal(req, event):
    return (req.status == "ready" and event["ordinal"] == req.ordinal
            and bool(event["sampled_absolute"]) and 0 < 4 * (B - len(req.rows.accepted)) <= B
            and req._no_accepted_eos(head(req))
            and req.ordinal + 1 < req.max_new_tokens // B)


def stock_boundary(model, data, task, proc):
    events = []

    def wrap(install):
        def instrument(req, *args, **kwargs):
            install(req, *args, **kwargs)
            step = req.step

            def checked():
                # The preceding event has already passed the native arm's audit.
                if events and signal(req, events[-1]):
                    raise Boundary(req)
                event = step()
                events.append(event)
                return event

            req.step = checked
        return instrument

    try:
        result = parent.stock(model, data, task, proc, wrap_install=wrap)
    except Boundary as stop:
        req, = stop.args
        del req.step
        return req, events, None
    return None, events, result


@contextmanager
def mask_tape(req, positions):
    import torch
    from experiments.t2t.serving_slots.gemma_wave_kv import WaveKV

    original = WaveKV.extend
    layers = {}

    def extend(bank, layer, q, k, v, mask=None):
        actual = original(bank, layer, q, k, v, mask)
        assert bank is req.bank and bank.positions == list(positions) and layer not in layers
        live = actual[2][..., -len(bank.live):]
        key_blocks = torch.tensor([(p - req.origin) // B for p in bank.live], device=q.device)
        query_blocks = torch.tensor([(p - req.origin) // B for p in positions], device=q.device)
        expect = key_blocks[None, :] <= query_blocks[:, None]
        assert live.dtype == torch.bool and torch.equal(live, expect.expand_as(live))
        layers[layer] = list(actual[2].shape)
        return actual

    with patch.object(WaveKV, "extend", extend):
        yield layers
    assert set(layers) == set(range(30))


@contextmanager
def split_experts(model, sizes):
    import torch

    with ExitStack() as stack:
        for layer in model.model.decoder.layers:
            def split(states, indices, weights, forward=layer.experts.forward):
                assert states.shape[0] == indices.shape[0] == weights.shape[0] == sum(sizes)
                return torch.cat(tuple(forward(a, b, c) for a, b, c in zip(
                    states.split(sizes), indices.split(sizes), weights.split(sizes), strict=True)))

            stack.enter_context(patch.object(layer.experts, "forward", split))
        yield


def replay(req, a, c, pos, *, isolate):
    import torch
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors

    c_start = req.origin + B * c.ordinal
    h = sum(p < c_start for p in pos)
    bank = req.bank
    assert 0 < h < len(pos) <= parent.Q

    def execute(perturb):
        states = []
        with ExitStack() as stack:
            req.bank = deepcopy(bank)
            stack.callback(setattr, req, "bank", bank)
            if perturb in ("A", "C"):
                canvas = a if perturb == "A" else c
                start = req.origin + B * canvas.ordinal
                indices = [p - start for p in pos if start <= p < start + B]
                saved = canvas.sampler.ids[:, indices].clone()
                canvas.sampler.ids[:, indices] = (saved + 1) % canvas.sampler.vocab

                def restore():
                    canvas.sampler.ids[:, indices] = saved

                stack.callback(restore)
            masks = stack.enter_context(mask_tape(req, pos))
            widths, positions = stack.enter_context(projectors(req.model))
            if isolate:
                stack.enter_context(split_experts(req.model, (h, len(pos) - h)))
            for layer in req.model.model.decoder.layers:
                stack.enter_context(layer.register_forward_hook(
                    lambda _, args, out: states.append(out[0].detach().clone())))
            logits = req._project([a, c], pos)[0]
            assert positions == [list(pos)] and len(widths) == 85
            assert all(w == [len(pos)] for w in widths.values())
        assert len(states) == 30
        return states + [logits], masks

    baseline, masks = execute(None)
    differences = {}
    for perturb in ("repeat", "C", "A"):
        changed, test_masks = execute(perturb)
        assert test_masks == masks
        differences[perturb] = {side: [
            float((x[sl].float() - y[sl].float()).abs().max())
            for x, y in zip(baseline, changed, strict=True)]
            for side, sl in (("head", slice(0, h)), ("tail", slice(h, None)))}
    r, c_diff, a_diff = (differences[x] for x in ("repeat", "C", "A"))
    ok = (all(torch.isfinite(torch.tensor(ds)).all() for d in (r, c_diff, a_diff) for ds in d.values())
          and not any(r["head"] + r["tail"]) and not any(c_diff["head"])
          and c_diff["tail"][-1] > 0 and min(a_diff["tail"][-1], a_diff["head"][-1]) > 0)
    return dict(pass_causal=bool(ok), isolated_experts=isolate, differences=differences,
                first_mask=masks[0], layers=len(masks), diagnostic_F=4, diagnostic_Q=4 * len(pos))


def core_apply(req, states, pos, sampled, prefix, cold, offer, route, *, isolate=False):
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors

    assert 0 < len(pos) <= offer <= parent.Q and pos == tuple(sorted(set(pos)))
    assert set(sampled) <= set(pos)
    with ExitStack() as stack:
        sites, projected = stack.enter_context(projectors(req.model))
        physical = stack.enter_context(observe(req.model))
        masks = stack.enter_context(mask_tape(req, pos))
        if isolate:
            _, c = states
            start = req.origin + B * c.ordinal
            h = sum(p < start for p in pos)
            stack.enter_context(split_experts(req.model, (h, len(pos) - h)))
        event = FixedFamilyRequest._apply(req, states, pos, set(sampled), prefix, cold, offer, route)
    assert projected == [list(pos)] and len(sites) == 85
    assert all(w == [len(pos)] for w in sites.values())
    assert physical == [("decoder", len(pos))]
    assert not event["encoded"] and event["decoder_F"] == 1 and event["decoder_Q"] == len(pos)
    return dict(event, mask_layers=len(masks), mask_first_shape=masks[0])


def drain_offer(req, a, c, room):
    from bdlm_serving.methods.t2t.budget_family import choose

    facts = dict(room=room, head_accepted_eos=not req._no_accepted_eos(a),
                 tail_accepted_eos=not req._no_accepted_eos(c),
                 upstream_invalid=(req.rebuild or req.cursor != 0
                                   or c.ordinal != a.ordinal + 1
                                   or c.ordinal >= req.max_new_tokens // B),
                 tail_can_sample=c.can_sample, tail_dirty=len(c.rows.dirty),
                 tail_incomplete=c.rows.age == c.rows.max_steps and len(c.rows.initialized) != B)
    facts.update(rows=0, sampled=0, refresh=0, paid_dirty=0)
    for reason, blocked in (
        ("no_room", room <= 0), ("upstream_invalid", facts["upstream_invalid"]),
        ("head_eos", facts["head_accepted_eos"]), ("tail_eos", facts["tail_accepted_eos"]),
        ("tail_incomplete", facts["tail_incomplete"]),
    ):
        if blocked:
            return dict(facts, reason=reason), None, ()
    start = req.origin + B * c.ordinal
    debt = {start + j for j in c.rows.dirty}
    masks = frozenset(range(B)) - c.rows.accepted if c.can_sample else frozenset()
    cold = {start + j for j in range(B) if j not in c.rows.initialized} - debt if c.can_sample else ()
    plan = choose(room, B, debt, {start + j for j in masks},
                  req._clean_prefix(c, masks, start) if c.can_sample else (), law=req.law, cold=cold)
    extra = () if plan.drain_only or not c.can_sample else (plan.cold or plan.rows)
    facts.update(rows=len(plan.rows), sampled=len(extra), refresh=len(plan.rows)-len(extra),
                 paid_dirty=len(plan.dirty))
    reason = ("borrow_sample" if extra else "borrow_refresh" if plan.rows
              else "tail_no_work" if c.can_sample else "tail_ineligible_no_debt")
    return dict(facts, reason=reason), plan, extra


def treatment(model, data, task, proc, stock_trace, *, diagnose=False,
              drain=False, drain_log=None, diagnose_drain=False):
    import torch
    from bdlm_serving.methods.t2t.budget_family import choose
    from bdlm_serving.runtime.diffusiongemma import observe
    from bdlm_serving.evaluation import scoring
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    with torch.inference_mode():
        req, prefix, complete = stock_boundary(model, data, task, proc)
        assert prefix == stock_trace["steps"][:len(prefix)]
        if req is None:
            out, trace, _ = complete
            assert trace["steps"] == stock_trace["steps"]
            assert set(stock_trace) == {"steps"} or trace == stock_trace
            return dict(out=out, trace=trace["steps"], opened=[], promoted=[], discarded=[],
                        post_open_sampled_Q=0, witness={}, prefix_F=len(prefix), isolated_expert_calls=0)
        assert req.tail is None and not req.rebuild
        events = list(prefix)
        opened, promoted, discarded = set(), set(), set()
        found, drain_witness = {}, {}
        diag_calls = 0
        rear = None
        mixed_Q = mixed_calls = post_open_sampled_Q = 0
        rebuild_priority_reorders = 0
        stock_apply = req._apply
        native_apply = type(req)._apply.__get__(req)
        native_commit = req._commit

        def rebuild():
            # On promotion every initialized row needs fresh K/V, including
            # pending writes. Pay the oldest physical addresses among dirty
            # rows first, then use remaining seats for the clean rebuild.
            nonlocal rebuild_priority_reorders
            a = head(req)
            base = req.origin + B * a.ordinal
            dirty = {base + i for i in a.rows.dirty}
            missing = {base + i for i in a.rows.initialized} - set(req.bank.live)
            assert rear is None and dirty <= missing and missing
            prioritized = tuple(sorted((sorted(dirty) + sorted(missing - dirty))[:parent.Q]))
            if prioritized != tuple(sorted(missing)[:parent.Q]):
                rebuild_priority_reorders += 1
            event = native_apply([a], prioritized, (), (), (), parent.Q, "rebuild")
            assert not event["encoded"] and event["parts"][0]["sampled"] == []
            assert {base + i for i in a.rows.dirty} == dirty - set(prioritized)
            assert req.rebuild == bool(missing - set(prioritized))
            event.update(dirty_before_absolute=sorted(dirty),
                         dirty_after_absolute=sorted(dirty - set(prioritized)),
                         sampled_absolute=[], written_absolute=[])
            return event

        def commit():
            # Expose the tentative sampler only to the native full-block
            # commit. The native encoder invalidates the old bank on promotion.
            nonlocal rear
            if rear is None:
                return native_commit()
            old = rear.ordinal
            req.tail = rear
            encoded = native_commit()
            if encoded:
                assert req.tail is None and req.ordinal == old and req.rebuild
                assert not req.bank.live and req.sampler is rear.sampler
                promoted.add(old)
            else:
                discarded.add(old)
                req.tail = None
            rear = None
            return encoded

        def apply(states, pos, sampled, optional, cold, offer, route):
            nonlocal mixed_Q, mixed_calls, post_open_sampled_Q, diag_calls
            assert route != "rebuild"
            if rear is None:
                return stock_apply(states, pos, sampled, optional, cold, offer, route)
            a, = states
            pos = tuple(pos)
            room = offer - len(pos)
            # The disabled close-factor observer assumes a head-only bank.
            if route == "drain" and (drain or drain_log is not None):
                facts, plan, extra = drain_offer(req, a, rear, room)
                if drain_log is not None:
                    drain_log.append(dict(facts, tick=req.tick, head_Q=len(pos),
                                          head=a.ordinal, tail=rear.ordinal, eligible=bool(facts["rows"])))
                if not drain or plan is None or not plan.rows:
                    return native_apply(states, pos, sampled, optional, cold, offer, route)
            elif route != "sparse" or not room or not req._no_accepted_eos(a):
                return native_apply(states, pos, sampled, optional, cold, offer, route)
            c = rear
            start = req.origin + B * c.ordinal
            debt = {start + j for j in c.rows.dirty}
            if route == "sparse":
                masks = frozenset(range(B)) - c.rows.accepted
                plan = choose(room, B, debt, {start + j for j in masks},
                              req._clean_prefix(c, masks, start), law=req.law,
                              cold={start + j for j in range(B) if j not in c.rows.initialized} - debt)
                extra = () if plan.drain_only or not c.can_sample else (plan.cold or plan.rows)
            if not plan.rows:
                return native_apply(states, pos, sampled, optional, cold, offer, route)
            both = pos + tuple(plan.rows)
            proof = drain_witness if route == "drain" else found
            checking = (diagnose_drain if route == "drain" else diagnose) and not proof and (
                bool(extra) or route == "drain" and diagnose_drain == "any")
            if checking:
                original = replay(req, a, c, both, isolate=False)
                isolated = replay(req, a, c, both, isolate=True)
                proof.update(native=original, isolated=isolated, head_Q=len(pos), tail_Q=len(plan.rows))
                assert isolated["pass_causal"]
                diag_calls += original["diagnostic_F"] + isolated["diagnostic_F"]
            before = c.sampler.age
            if route == "drain":
                assert not sampled and not optional and not cold
                a_age = a.sampler.age
                a_rng = a.sampler.rng.get_state()
                a_ids = a.sampler.ids.clone()
                a_sc = dict(a.sampler.sc)
                a_accepted = a.rows.accepted
                a_debt = {start - B + j for j in a.rows.dirty}
                assert set(pos) == a_debt
            event = core_apply(req, [a, c], both, set(sampled) | set(extra),
                               tuple(optional) + tuple(plan.prefix), tuple(cold) + tuple(plan.cold),
                               offer, route, isolate=True)
            h_part, c_part = event["parts"]
            assert h_part["rows"] == [p - (start - B) for p in pos]
            assert set(c_part["rows"]) == {p - start for p in plan.rows}
            assert set(sorted(debt)[:room]) <= set(plan.rows)
            assert c_part["sampled"] == sorted(p - start for p in extra)
            assert c.sampler.age == before + bool(extra)
            mixed_calls += 1
            mixed_Q += len(plan.rows)
            post_open_sampled_Q += len(extra)
            if checking:
                proof["policy_event"] = event
            event["tail_Q"] = len(plan.rows)
            event["tail_sampled_Q"] = len(extra)
            if route == "drain":
                assert h_part["sampled"] == [] and not a.rows.dirty and a.rows.accepted == a_accepted
                assert a.sampler.age == a_age and torch.equal(a_rng, a.sampler.rng.get_state())
                assert torch.equal(a_ids, a.sampler.ids) and a_sc.keys() == a.sampler.sc.keys()
                assert all(value is a.sampler.sc[i] for i, value in a_sc.items())
                event["drain_offer"] = facts
            return event

        with (patch.object(req, "_apply", apply), patch.object(req, "_commit", commit)):
            while req.status == "ready":
                previous = events[-1]
                assert req.tick == len(events) and req.tick < 4096 and req.tail is None
                if rear is None and signal(req, previous):
                    a, rear = head(req), req._spawn()
                    assert rear.ordinal not in opened
                    assert not rear.rows.initialized and not rear.rows.accepted and rear.sampler.age == 0
                    start = req.origin + B * rear.ordinal
                    positions = tuple(range(start, start + OPEN))
                    stamp = (a.sampler.age, a.rows.accepted, a.rows.dirty, a.sampler.rng.get_state())
                    tokens_before = len(req.tokens)
                    event = core_apply(req, [rear], positions, positions, (), positions, OPEN, "sparse")
                    assert len(rear.rows.initialized) == OPEN and rear.sampler.age == 1
                    assert event["parts"][0]["sampled"] == list(range(OPEN))
                    assert stamp[:3] == (a.sampler.age, a.rows.accepted, a.rows.dirty)
                    assert torch.equal(stamp[3], a.sampler.rng.get_state())
                    assert len(req.tokens) == tokens_before and not event["encoded"]
                    opened.add(rear.ordinal)
                    event.update(route="open32", opened=rear.ordinal)
                else:
                    tokens_before = len(req.tokens)
                    before_diag = diag_calls
                    with (observe(model) as physical, projectors(model) as (sites, positions),
                          encoder_tape(model) as enc):
                        event = rebuild() if req.rebuild else req.step()
                    w = event["q"]
                    assert 0 < w <= parent.Q and event["offer"] == parent.Q
                    diagnostic = diag_calls - before_diag
                    assert positions == [event["positions"]] * (1 + diagnostic) and len(sites) == 85
                    assert all(v == [w] * (1 + diagnostic) for v in sites.values())
                    assert physical == ([("decoder", w)] * (1 + diagnostic)
                                        + ([("encoder", B)] if event["encoded"] else []))
                    assert (event["decoder_F"], event["decoder_Q"]) == (1, w)
                    if event["encoded"]:
                        base = req.origin + B * event["ordinal"]
                        assert enc == [(req.tokens[-B:], list(range(base, base + B)))]
                    else:
                        assert not enc
                    if len(req.tokens) != tokens_before:
                        assert event["route"] in ("verify", "verify_paid")
                        assert (len(req.tokens) - tokens_before == B or req.status == "done")
                assert event["tick"] == len(events)
                events.append(event)
        if rear is not None:
            discarded.add(rear.ordinal)
        assert req.status == "done" and req.tail is None
        assert opened == promoted | discarded and not promoted & discarded
        ids = req.tokens
        assert ids[-1] in req.eos or len(ids) == req.max_new_tokens
        specials = set(proc.tokenizer.all_special_ids) | set(req.eos)
        decoder_q = sum(e["decoder_Q"] for e in events)
        encoder_f = sum(e["encoder_F"] for e in events)
        out = dict(output_ids=ids, input_sha256=input_digest(data),
                   decoder_F=len(events), decoder_Q=decoder_q, encoder_F=encoder_f,
                   encoder_Q=B * encoder_f, F=len(events) + encoder_f,
                   N=sum(t not in specials for t in ids),
                   correct=bool(scoring.score(proc.tokenizer.decode(ids, skip_special_tokens=True), task)["correct"]))
        result = dict(out=out, trace=events, opened=sorted(opened), promoted=sorted(promoted),
                      discarded=sorted(discarded), witness=found, prefix_F=len(prefix),
                      mixed_calls=mixed_calls, mixed_Q=mixed_Q, post_open_sampled_Q=post_open_sampled_Q,
                      isolated_expert_calls=60 * mixed_calls,
                      rebuild_priority_reorders=rebuild_priority_reorders)
        if drain_witness:
            result["drain_witness"] = drain_witness
        return result


def main():
    indices = [int(v) for v in sys.argv[1:]]
    assert indices in ([0], [0, 5]) and __debug__
    model, proc, tasks = parent.load()
    for index in indices:
        task = tasks[index]
        data = parent.inputs(model, proc, task)
        parent.assert_own()
        stock, trace, optional = parent.stock(model, data, task, proc)
        parent.emit("stock_reference", index=index, F=stock["F"], decoder_Q=stock["decoder_Q"],
                    optional_prefix_Q=optional)
        receipt = treatment(model, data, task, proc, trace, diagnose=True)
        covered = (bool(receipt["witness"]) and receipt["post_open_sampled_Q"] > 0 if index == 0
                   else receipt["rebuild_priority_reorders"] > 0)
        good = bool(covered and receipt["promoted"]
                    and receipt["out"]["input_sha256"] == stock["input_sha256"])
        receipt["status"] = "pass" if good else "fail"
        parent.emit("qualification_summary", index=index, status=receipt["status"],
                    prefix_F=receipt["prefix_F"], head_Q=receipt["witness"].get("head_Q"),
                    tail_Q=receipt["witness"].get("tail_Q"), opened=receipt["opened"],
                    promoted=receipt["promoted"], discarded=receipt["discarded"],
                    F=receipt["out"]["F"], decoder_Q=receipt["out"]["decoder_Q"],
                    post_open_sampled_Q=receipt["post_open_sampled_Q"],
                    rebuild_priority_reorders=receipt["rebuild_priority_reorders"])
        parent.emit("qualification", index=index, build=build(), **receipt)
        if not good:
            return 2
    parent.emit("qualification_done", cases=indices, status="pass")
    return 0


def build():
    here = Path(__file__).resolve().parent
    names = ("q64_parent.py", "q64_parent_open.py", "env.sh", "run.py", "zero_factor.py", "factor.py",
             "common.py", "active_coverage.py", "gemma_fixed_dual.py", "gemma_ordinary.py", "unified_rows.py")
    return {name: sha256((here / name).read_bytes()).hexdigest() for name in names}


if __name__ == "__main__":
    raise SystemExit(main())

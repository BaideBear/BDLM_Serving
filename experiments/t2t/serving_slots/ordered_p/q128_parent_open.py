"""CUDA-only Q128 OPEN32 candidate; no CLI, GPU allocation, or formal result before qualification."""
from collections import Counter
from contextlib import ExitStack
from statistics import mean
from unittest.mock import patch

from . import q128_parent_gate as parent


B, OPEN, Q = 256, 32, parent.Q
MIXED = ("sparse", "drain")
# Frozen S only: rank continued blocks with both donors by min(sparse slack, drain slack),
# then total slack and index, taking one block per task. No correctness or L filtering.
QUALIFICATION_INDICES = (41, 84, 14, 64, 59, 47)


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def absolute(req, canvas, rows):
    return sorted(req.origin + B * canvas.ordinal + i for i in rows)


def dirty_first(dirty, missing, offer=Q):
    need(len(dirty) == len(set(dirty)) and len(missing) == len(set(missing)), "Duplicate new-epoch debt/rows")
    dirty, missing = set(dirty), set(missing)
    need(bool(missing) and dirty <= missing and offer == Q, "Invalid new-epoch debt")
    # Select in debt order; project in ascending physical order.
    return tuple(sorted((sorted(dirty) + sorted(missing - dirty))[:offer]))


def check_transaction(origin, event):
    pos = event["positions"]
    need(pos == sorted(set(pos)) and len(pos) == event["decoder_Q"], "Duplicated decoder addresses")
    covered, before, after, paid = set(), set(), set(), set()
    seen = set()
    for part in event["parts"]:
        block = part["ordinal"]
        need(block not in seen and block in (event["ordinal"], event["ordinal"] + 1), "Unexpected physical block")
        seen.add(block)
        values = {k: part[k] for k in ("rows", "dirty_before", "dirty_after", "sampled",
                                      "admitted", "revoked", "input_changed")}
        need(all(len(v) == len(set(v)) and all(type(i) is int and 0 <= i < B for i in v)
                 for v in values.values()), "Duplicate/invalid block-local positions or dirty rows")
        rows, owed, remain, sampled = (set(values[k]) for k in ("rows", "dirty_before", "dirty_after", "sampled"))
        writes = set(values["admitted"]) | set(values["revoked"]) | set(values["input_changed"])
        need(writes <= sampled <= rows and remain == (owed - rows) | writes, "Dirty lifecycle mismatch")
        base = origin + B*block
        selected = {base+i for i in rows}
        need(not covered & selected, "Duplicate absolute projected address")
        covered.update(selected)
        before.update(base+i for i in owed)
        after.update(base+i for i in remain)
        paid.update(base+i for i in owed & rows)
    need(covered == set(pos), "Projection disagrees with physical block parts")
    if event["route"] in MIXED and "tail_Q" in event:
        hp, tp = event["parts"]
        need(len(hp["rows"]) == event["head_Q"] and len(tp["rows"]) == event["tail_Q"]
             and len(tp["sampled"]) == event["tail_sampled_Q"]
             and event["tail_paid_dirty_Q"] == len(set(tp["dirty_before"]) & set(tp["rows"])),
             "Head/tail ledger mismatch")
        if event["route"] == "drain":
            need(not hp["sampled"] and hp["age_before"] == hp["age_after"], "Borrow changed the drain clock")
    return dict(dirty_before=len(before), dirty_after=len(after), dirty_paid=len(paid))


def residual(req, head, tail, route, head_q):
    """Keep the stock head decision, then apply the same law to the tail's residual offer."""
    from bdlm_serving.methods.t2t.budget_family import choose

    room = Q - head_q
    if (route not in MIXED or room <= 0 or req.cursor or req.rebuild
            or tail.ordinal != head.ordinal + 1 or tail.ordinal >= req.max_new_tokens // B
            or not req._no_accepted_eos(head) or not req._no_accepted_eos(tail)
            or tail.rows.status == "incomplete"):
        return None, ()
    start = req.origin + B * tail.ordinal
    masks = set(range(B)) - tail.rows.accepted if tail.can_sample else set()
    debt = absolute(req, tail, tail.rows.dirty)
    cold = (set(range(start, start+B)) - set(absolute(req, tail, tail.rows.initialized))
            - set(debt) if tail.can_sample else ())
    plan = choose(room, B, debt, (start+i for i in masks),
                  req._clean_prefix(tail, masks, start) if tail.can_sample else (),
                  law=req.law, cold=cold)
    sampled = () if not tail.can_sample or plan.drain_only else (plan.cold or plan.rows)
    need(set(debt[:room]) <= set(plan.rows), "Unpaid residual tail debt")
    return plan, tuple(sampled)


def open_signal(req, event, head):
    return (event is not None and event["route"] == "sparse" and bool(event["sampled_absolute"])
            and event["ordinal"] == req.ordinal and 0 < B - len(req.rows.accepted) <= B // 4
            and not req.rebuild and req.cursor == 0 and req._no_accepted_eos(head)
            and req.ordinal + 1 < req.max_new_tokens // B)


class _Boundary(BaseException):
    """Intentional transfer; must bypass the historical driver's Exception-to-error conversion."""


def stock_boundary(model, data, task, proc):
    """Replay stock up to its first legal OPEN, retaining the exact live handle and prefix."""
    from bdlm_serving.methods.t2t import serving_profiles
    from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

    native_open = serving_profiles.open_strict_gemma
    handle = None
    prefix = []
    transfer = False

    def instrument(*args, **kwargs):
        nonlocal handle
        need(handle is None, "Unexpected second stock handle")
        handle = native_open(*args, **kwargs)
        step, close = handle.step, handle.close

        def observed(q):
            nonlocal transfer
            req = handle._request
            if prefix and open_signal(req, prefix[-1], Canvas(req.ordinal, req.rows, req.sampler)):
                transfer = True
                raise _Boundary()
            event = step(q)
            prefix.append(event)
            return event

        handle.step = observed
        handle.close = lambda: None if transfer else close()
        return handle

    try:
        with patch.object(serving_profiles, "open_strict_gemma", instrument):
            complete = parent.stock(model, data, task, proc)
    except _Boundary:
        need(transfer and handle.status == "ready", "Stock boundary damaged the live handle")
        return handle, prefix, None
    finally:
        if handle is not None:
            del handle.step, handle.close
    return None, prefix, complete


class _OpenPolicy:
    def __init__(self, req, *, diagnose):
        from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas

        self.req, self.canvas = req, Canvas
        self.stock_step, self.stock_apply, self.stock_commit = req.step, req._apply, req._commit
        self.native_apply = type(req)._apply.__get__(req)
        self.rear = None  # Planner and early-EOS verification must see the original head-only request.
        self.opened, self.promoted, self.discarded = set(), set(), set()
        self.witness = {}
        self.diagnose = diagnose
        self.previous = None
        self.probe_widths = []

    def head(self):
        req = self.req
        return self.canvas(req.ordinal, req.rows, req.sampler)

    def step(self, q=Q):
        import torch
        from .gemma_stock_open_parent_lqual import mask_tape

        req = self.req
        need(q == Q and __debug__ and req.tail is None, "Expected fixed Q128 and a head-only native planner")
        self.probe_widths = []
        a = self.head()
        if req.rebuild:
            need(self.rear is None, "Cannot lend during epoch rebuild")
            missing = set(absolute(req, a, a.rows.initialized)) - set(req.bank.live)
            debt = absolute(req, a, a.rows.dirty)
            pos = dirty_first(debt, missing)
            event = self.native_apply([a], pos, (), (), (), Q, "rebuild")
            remain = sorted(set(debt) - set(pos))
            part, = event["parts"]
            need(not event["encoded"] and not part["sampled"] and part["age_after"] == part["age_before"]
                 and absolute(req, a, a.rows.dirty) == remain
                 and req.rebuild == bool(missing - set(pos)), "Rebuild sampled or skipped epoch debt")
            event.update(rebuild_missing=sorted(missing), dirty_before_absolute=debt,
                         dirty_after_absolute=remain, sampled_absolute=[], opened=None)
            return event
        if self.rear is None and open_signal(req, self.previous, a):
            c = self.rear = req._spawn()
            need(c.ordinal not in self.opened and not c.rows.initialized and not c.rows.accepted
                 and c.sampler.age == 0 and c.sampler.rng is not a.sampler.rng, "Non-cold OPEN32")
            start = req.origin + B * c.ordinal
            pos = tuple(range(start, start + OPEN))
            rng = a.sampler.rng.get_state().clone()
            stamp = (a.sampler.age, a.rows.age, a.rows.accepted, a.rows.dirty, req.cursor, len(req.tokens))
            # Pass head first for the native observer's ordinal/epoch check, but project no head rows.
            with mask_tape(req, pos) as masks:
                event = self.native_apply([a, c], pos, pos, (), pos, Q, "sparse")
            part, = event["parts"]
            need(all(masks.values()) and part["ordinal"] == c.ordinal and part["sampled"] == list(range(OPEN))
                 and c.sampler.age == 1 and not event["encoded"] and torch.equal(rng, a.sampler.rng.get_state())
                 and stamp == (a.sampler.age, a.rows.age, a.rows.accepted, a.rows.dirty, req.cursor, len(req.tokens)),
                 "OPEN32 changed the head or failed to sample the cold tail")
            self.opened.add(c.ordinal)
            return dict(event, route="open32", opened=c.ordinal, grant=OPEN, head_Q=0, tail_Q=OPEN,
                        tail_sampled_Q=OPEN, sampled_absolute=list(pos), mask_layers=len(masks))
        event = self.stock_step(q)
        self.previous = event
        if req.status == "done" and self.rear is not None:
            # An early verified EOS can end at the first 128-row chunk without calling _commit.
            self.discarded.add(self.rear.ordinal)
            event["discarded"] = [self.rear.ordinal]
            self.rear = None
        return event

    def commit(self):
        req, c = self.req, self.rear
        if c is None:
            return self.stock_commit()
        old_bank = req.bank
        req.tail = c
        try:
            encoded = self.stock_commit()
        finally:
            req.tail = None
        if encoded:
            need(req.ordinal == c.ordinal and req.sampler is c.sampler and req.rows is c.rows
                 and req.rebuild and req.bank is not old_bank and not req.bank.live,
                 "Promotion did not invalidate old K/V and retain the tail sampler")
            self.promoted.add(c.ordinal)
        else:
            self.discarded.add(c.ordinal)
        self.rear = None
        return encoded

    def apply(self, states, pos, sampled, prefix, cold, offer, route):
        import torch
        from .gemma_stock_open_parent_experts import mixed_experts
        from .gemma_stock_open_parent_lqual import mask_tape, replay

        req, tail = self.req, self.rear
        if tail is None:
            return self.stock_apply(states, pos, sampled, prefix, cold, offer, route)
        a, = states
        pos = tuple(pos)
        need(offer == Q and (route != "drain" or not sampled), "Invalid stock head offer or drain clock")
        plan, extra = residual(req, a, tail, route, len(pos))
        if plan is None or not plan.rows:
            # Disabled close-factor notes assume a head-only bank. Bypass notes only;
            # the same class method still owns paid verification and early verified EOS.
            with mask_tape(req, pos) as masks:
                event = self.native_apply(states, pos, sampled, prefix, cold, offer, route)
            need(all(masks.values()), "Head-only call could read the parked successor")
            return event
        start = req.origin + B * tail.ordinal
        both = pos + tuple(plan.rows)
        need(all(p < start for p in pos) and all(start <= p < start + B for p in plan.rows)
             and both == tuple(sorted(set(both))) and len(both) <= Q, "Incorrect physical split")
        if self.diagnose and route not in self.witness and extra:
            # Fixed positions, four forward-only replays of the same incoming state:
            # baseline, repeat, tail-token perturbation, head-token positive control.
            with mixed_experts(req, both, start) as diagnostic_experts:
                evidence = replay(req, a, tail, both)
            need(evidence["strict_equal"] and evidence["mask_all_30"]
                 and evidence["diagnostic_decoder_F"] == 4 and evidence["diagnostic_decoder_Q"] == 4*len(both)
                 and diagnostic_experts["expert_group_calls"] == 4*60,
                 f"Fixed {route} causality failed: {evidence['logits_max_delta']}")
            self.probe_widths.extend([len(both)] * 4)
            self.witness[route] = dict(evidence, tick=req.tick, positions=list(both),
                                       head_Q=len(pos), tail_Q=len(plan.rows), tail_sampled_Q=len(extra))
        h_before, t_before = a.sampler.age, tail.sampler.age
        rng = a.sampler.rng.get_state().clone() if not sampled else None
        h_debt, t_debt = sorted(a.rows.dirty), sorted(tail.rows.dirty)
        h_initialized, h_accepted = set(a.rows.initialized), set(a.rows.accepted)
        tokens, cursor, tick = len(req.tokens), req.cursor, req.tick
        with mask_tape(req, both) as masks, mixed_experts(req, both, start) as expert:
            event = self.native_apply([a, tail], both, set(sampled) | set(extra),
                                      tuple(prefix) + tuple(plan.prefix), tuple(cold) + tuple(plan.cold),
                                      offer, route)
        hp, tp = event["parts"]
        need(event["route"] == route and not event["encoded"]
             and len(req.tokens) == tokens and req.cursor == cursor and req.tick == tick + 1
             and absolute(req, a, hp["rows"]) == list(pos)
             and absolute(req, a, hp["prefix"]) == sorted(prefix)
             and absolute(req, a, hp["sampled"]) == sorted(sampled)
             and hp["dirty_before"] == h_debt and tp["dirty_before"] == t_debt
             and (hp["age_before"], hp["age_after"]) == (h_before, h_before + bool(sampled))
             and absolute(req, tail, tp["rows"]) == list(plan.rows)
             and absolute(req, tail, tp["sampled"]) == list(extra)
             and (tp["age_before"], tp["age_after"]) == (t_before, t_before + bool(extra))
             and all(masks.values()) and expert["mixed_layer_calls"] == 30 and expert["expert_group_calls"] == 60,
             "Mixed call changed stock head plan/clock or lost tail accounting")
        if route == "drain":
            need(torch.equal(rng, a.sampler.rng.get_state()) and a.rows.accepted == h_accepted
                 and a.rows.initialized == h_initialized
                 and set(hp["dirty_after"]) == set(h_debt) - set(hp["rows"]), "Tail sampling changed head drain")
        return dict(event, head_Q=len(pos), tail_Q=len(plan.rows), tail_sampled_Q=len(extra),
                    mask_layers=len(masks), expert_group_calls=expert["expert_group_calls"],
                    tail_paid_dirty_Q=len(plan.dirty),
                    tail_dirty_before_absolute=absolute(req, tail, tp["dirty_before"]),
                    tail_dirty_after_absolute=absolute(req, tail, tp["dirty_after"]))


def treatment(model, data, task, proc, stock, *, diagnose):
    import torch
    from bdlm_serving.runtime.diffusiongemma import observe
    from experiments.t2t.serving_slots.gemma_strict_eval import encoder_tape
    from experiments.t2t.serving_slots.gemma_unified_audit import projectors
    from experiments.t2t.serving_slots.mask_pair_gemma import input_digest

    need(str(model.device) == "cuda:0" and __debug__, "CUDA-only Q128 L")
    need(task["index"] == stock["i"] and task["seed"] == stock["seed"]
         and input_digest(data) == stock["input_sha256"], "Different S/L case, seed or encoded input")
    with torch.inference_mode(), observe(model) as physical, projectors(model) as (sites, positions), \
            encoder_tape(model) as encoder:
        h, events, complete = stock_boundary(model, data, task, proc)
        prefix = len(events)
        try:
            need([parent.signature(e) for e in events] == stock["tape"][:prefix]
                 and positions == stock["projections"][:prefix]
                 and parent.signature(encoder) == parent.signature(stock["encoder"][:len(encoder)]),
                 "L diverged before OPEN32")
            physical_expected = [("encoder", len(encoder[0][0]))]
            expected_positions = []
            for event in events:
                physical_expected.append(("decoder", event["decoder_Q"]))
                expected_positions.append(event["positions"])
                if event["encoder_F"]:
                    physical_expected.append(("encoder", B))
            if h is None:
                need(parent.field_hashes(stock) == parent.field_hashes(complete), "Changed no-OPEN arm")
                policy, ids = None, stock["ids"]
            else:
                req = h._request
                policy = _OpenPolicy(req, diagnose=diagnose)
                policy.previous = events[-1]
                with ExitStack() as stack:
                    for name in ("step", "apply", "commit"):
                        stack.enter_context(patch.object(req, name if name == "step" else "_" + name,
                                                         getattr(policy, name)))
                    while h.status == "ready":
                        need(len(events) < 4096, "L failed to terminate")
                        e = h.step(Q)
                        width = e["decoder_Q"]
                        need(e["tick"] == len(events) and e["offer"] == Q and 0 < width <= Q
                             and e["decoder_F"] == 1 and e["history_Q"] == width == len(e["positions"])
                             and e["encoder_F"] == int(e["encoded"]) and e["encoder_Q"] == B*e["encoder_F"],
                             "L ledger differs from native geometry")
                        physical_expected.extend(("decoder", d) for d in policy.probe_widths)
                        expected_positions.extend([e["positions"]] * len(policy.probe_widths))
                        physical_expected.append(("decoder", width))
                        expected_positions.append(e["positions"])
                        if e["encoded"]:
                            physical_expected.append(("encoder", B))
                        events.append(e)
                    ids = list(h.result())
                need(policy.rear is None and policy.opened == policy.promoted | policy.discarded
                     and not policy.promoted & policy.discarded
                     and ids and (ids[-1] in req.eos or len(ids) == req.max_new_tokens), "Invalid L lifecycle/EOS")
        finally:
            if h is not None:
                h.close()
    d, enc_f = len(events), sum(e["encoder_F"] for e in events)
    widths = [q for kind, q in physical_expected if kind == "decoder"]
    need(physical == physical_expected and positions == expected_positions and len(sites) == 85
         and all(w == widths for w in sites.values()) and len(encoder) == enc_f + 1,
         "L projection, encoder or diagnosis meter disagrees with the request")
    origin = len(encoder[0][0])
    need(all(list(v) == ids[i*B:(i+1)*B] and list(p) == list(range(origin+i*B, origin+(i+1)*B))
             for i, (v, p) in enumerate(encoder[1:])), "L encoded something other than a verified head")
    counts = Counter()
    for e in events:
        counts.update(check_transaction(origin, e))
        counts.update({f"{e['route']}_F": 1, f"{e['route']}_Q": e["decoder_Q"]})
        if e["route"] in MIXED and "tail_Q" in e:
            counts.update({f"{e['route']}_tail_Q": e["tail_Q"],
                           f"{e['route']}_tail_sampled_Q": e["tail_sampled_Q"]})
        counts.update(isolated_expert_group_calls=e.get("expert_group_calls", 0))
    diagnostic_widths = sum((w["diagnostic_decoder_Q"] for w in policy.witness.values()), 0) if policy else 0
    return dict(prefix_F=prefix, output_ids=ids, trace=events, counts=dict(counts),
                opened=sorted(policy.opened) if policy else [], promoted=sorted(policy.promoted) if policy else [],
                discarded=sorted(policy.discarded) if policy else [], witness=policy.witness if policy else {},
                decoder_F=d, decoder_Q=sum(e["decoder_Q"] for e in events), encoder_F=enc_f,
                encoder_Q=B*enc_f, F=d+enc_f, diagnostic_F=len(widths)-d, diagnostic_Q=diagnostic_widths)


def require_causal(receipts):
    witnesses = {route for r in receipts for route, w in r["witness"].items()
                 if w["strict_equal"] and w["mask_all_30"] and w["tail_sampled_Q"] > 0}
    rebuilds = [e for r in receipts for e in r["trace"] if e["route"] == "rebuild"]
    missing = sorted(set(MIXED) - witnesses)
    reordered = sum(e["positions"] != sorted(e["rebuild_missing"])[:Q] for e in rebuilds)
    need(set(MIXED) <= witnesses and any(r["promoted"] for r in receipts) and reordered > 0,
         f"Missing causal routes {missing} or dirty promotion reorder evidence")
    return dict(routes=sorted(witnesses), rebuild_F=len(rebuilds),
                reordered_rebuild_F=reordered)


def qualify_and_pair(reference, model, proc, load_case, *, qualification_indices=QUALIFICATION_INDICES,
                     formal=False, archived_s=None, report=lambda row: None):
    """Future, explicitly authorized serial GPU entry. load_case(i) -> (data, task).

    An S result must pass the full frozen panel before the callback runs. Both
    natural-route causal witnesses and promotion/rebuild must pass before a
    formal pass; witness forward calls never enter formal F or Q.
    """
    indices = tuple(qualification_indices)
    need(indices and len(set(indices)) == len(indices) and all(i in parent.PANEL for i in indices),
         "Register unique natural qualification cases before running")
    stock = {}

    def s(i):
        if archived_s is None:
            data, task = load_case(i)
            stock[i] = parent.stock(model, data, task, proc)
        else:
            stock[i] = archived_s[i]
        return stock[i]

    def l():
        from bdlm_serving.evaluation import scoring

        def measure(i, diagnose):
            data, task = load_case(i)
            return treatment(model, data, task, proc, stock[i], diagnose=diagnose), task

        diagnostics = []
        for i in indices:
            result, _ = measure(i, True)
            diagnostics.append(result)
            work = ("F", "decoder_F", "decoder_Q", "encoder_F")
            report(dict(kind="q128-L-qualification-case", i=i,
                        S={k: stock[i][k] for k in work}, L={k: result[k] for k in work},
                        diagnostic_F=result["diagnostic_F"], diagnostic_Q=result["diagnostic_Q"],
                        witnessed_routes=sorted(result["witness"]), promoted=result["promoted"],
                        witnesses={route: {k: w[k] for k in ("tick", "head_Q", "tail_Q", "tail_sampled_Q",
                                                             "logits_max_delta")}
                                   for route, w in result["witness"].items()},
                        counts=result.get("counts", {})))
        proof = require_causal(diagnostics)
        report(dict(kind="q128-L-qualified", indices=indices, **proof))
        if not formal:
            return dict(status="qualified-not-formal", proof=proof, diagnostics=diagnostics)
        cases = []
        for i in parent.PANEL:
            result, task = measure(i, False)
            ids = result["output_ids"]
            eos = model.generation_config.eos_token_id
            special = set(proc.tokenizer.all_special_ids) | set(eos if isinstance(eos, (list, tuple)) else [eos])
            special.add(model.generation_config.pad_token_id)
            end = proc.tokenizer.decode(ids, skip_special_tokens=True)
            candidate = dict(result, correct=bool(scoring.score(end, task)["correct"]),
                             N=sum(x not in special for x in ids))
            if not result["opened"]:
                need(all(candidate[k] == stock[i][k] for k in parent.BILL), "Changed no-OPEN work/score")
            cases.append(dict(i=i, seed=task["seed"], input_sha256=stock[i]["input_sha256"],
                              S={k: stock[i][k] for k in parent.BILL}, L=candidate))
            report(dict(kind="q128-L-case", i=i, seed=task["seed"], task_id=task["task_id"],
                        dataset=task["dataset"], input_sha256=stock[i]["input_sha256"],
                        S=cases[-1]["S"], L={k: candidate[k] for k in parent.BILL},
                        counts=result["counts"], opened=result["opened"], promoted=result["promoted"],
                        discarded=result["discarded"], ids_equal=ids == stock[i]["ids"]))
        arms = {}
        for arm in ("S", "L"):
            rows = [c[arm] for c in cases]
            arms[arm] = dict(correct=sum(r["correct"] for r in rows),
                             macro_TPF=mean(r["N"]/r["F"] for r in rows),
                             pooled_TE=sum(r["N"] for r in rows)/sum(r["decoder_Q"] for r in rows))
        return dict(status="formal-complete", proof=proof, arms=arms, cases=cases,
                    wins=sum(not c["S"]["correct"] and c["L"]["correct"] for c in cases),
                    losses=sum(c["S"]["correct"] and not c["L"]["correct"] for c in cases))

    if archived_s is None:
        return parent.qualify(reference, s, run_l=l, report=report)
    for i in parent.PANEL:
        expected = reference["rows"][str(i)]["fields"]
        need(parent.field_hashes(s(i)) == expected, f"Archived S row {i} failed its frozen hash")
    return l()

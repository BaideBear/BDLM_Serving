"""On-policy validation of a held-out, action-conditioned Q128/Q256 curve."""
import torch

from .gemma_formal import (B, CAP, COUNTERS, Meter, bill, increment_bill, make_template, meter_bill,
                           non_special, observed_signal, sha, terminal_record, uniform_gate)
from .gemma_switch_policy import grant, quotes


@torch.inference_mode()
def run(handle, task, data, arm, fold):
    torch.manual_seed(task["seed"])
    steps, signal, prev = [], None, None
    with Meter(handle.model) as meter:
        req = make_template(handle, task, data)
        if meter.events != [("encoder", data["input_ids"].shape[1])]:
            raise RuntimeError("unexpected prefill")
        initial = sha(req.sampler.ids[0].tolist())
        while req.status == "ready":
            if len(steps) >= 1024 or req.tail is not None:
                raise RuntimeError("unexpected stall or successor")
            ordinal = req.ordinal
            if prev != ordinal:
                offset, seen, used, prev = 0, 0, False, ordinal
            mask = ~req.sampler.accepted[0].bool()
            m = B-len(req.rows.accepted)
            live = {p-req.origin-B*ordinal for p in req.bank.live}
            paid = req.rows.initialized & live
            w = len(req.rows.dirty & paid)
            dirty = sum(1 << x for x in req.rows.dirty)
            mode = "can_open" if uniform_gate(req, signal)[0] else "head_only"
            cur, rebuild = req.cursor, bool(req.rebuild)
            plans, rates = quotes(fold, mode=mode, m=m, u=B-len(paid), warm=w, dirty=dirty,
                                  cursor=cur, rebuild=rebuild)
            q = grant(arm, offset=offset, seen_close=seen, used=used, missing=m,
                      plans=plans, delta=rates[-1][0])
            mark, length = len(meter.events), len(req.tokens)
            events = []
            while True:
                e = req.step(q)
                events.append(e)
                if not e.get("rebuild_remaining", 0):
                    break
                if len(events) >= B//q:
                    raise RuntimeError("nonterminating rebuild")
            measured, expected = increment_bill(meter.events[mark:]), bill(events)
            if any(expected[k] != measured[k] for k in ("decoder_q", "decoder_f", "encoder_q", "encoder_f")):
                raise RuntimeError("physical work differs from local bill")
            n = non_special(req.tokens[length:], handle.special_ids)
            plan = plans[q]
            if plan and (plan.decoder_q != expected["decoder_q"] or plan.decoder_f != expected["decoder_f"]
                         or (list(plan.verify) if plan.verify else None) != e.get("verify_range")
                         or (plan.delivered is not None and n != plan.delivered)):
                raise RuntimeError("online work plan mismatch")
            signal = observed_signal(req, mask, e, ordinal)
            steps.append(dict(ordinal=ordinal, block_offset=offset, seen_close=seen, used=used,
                              M=m, U=B-len(paid), D=w, dirty_hex=format(dirty, "x"), cursor=cur,
                              rebuild=rebuild, mode=mode, quotes=rates, q=q, dN=n,
                              route=e["route"], **expected))
            offset += 1
            seen += int(m == 0)
            used |= (q == 256)
        if req.status != "done":
            raise RuntimeError("unexpected termination")
        total = {k: sum(s[k] for s in steps) for k in COUNTERS}
        if any(total[k] != meter_bill(meter.events)[k] for k in ("decoder_f","decoder_q","encoder_f","encoder_q")):
            raise RuntimeError("whole-request physical bill mismatch")
        final = terminal_record(handle, task, arm, list(req.tokens), meter.events, handle.special_ids, total)
        if (sum(s["dN"] for s in steps) != final["final_non_special"]
                or len(req.tokens) > CAP or final["reason"] == "cap" and len(req.tokens) != CAP):
            raise RuntimeError("invalid final delivery")
        return dict(initial=initial, steps=steps, **final)

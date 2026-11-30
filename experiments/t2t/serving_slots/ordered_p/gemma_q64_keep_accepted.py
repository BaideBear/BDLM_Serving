"""Retain already accepted IDs on native revocation, only in warm sampling."""
from hashlib import sha256
from unittest.mock import patch


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def gate(rows):
    a, b = ([r[name] for r in rows] for name in ("control", "factor"))
    return dict(exposed=sum(r["overridden"] > 0 for r in rows),
                no_anchor_loss=all(not x["correct"] or y["correct"] for x,y in zip(a,b)),
                lower_F=sum(x["F"] for x in b) < sum(x["F"] for x in a),
                lower_Q=sum(x["decoder_Q"] for x in b) < sum(x["decoder_Q"] for x in a),
                lower_ordinary_F=sum(x["ordinary_F"] for x in b) < sum(x["ordinary_F"] for x in a),
                lower_ordinary_Q=sum(x["ordinary_Q"] for x in b) < sum(x["ordinary_Q"] for x in a),
                nondecreasing_tpf=sum(x["N"]/x["F"] for x in b) >= sum(x["N"]/x["F"] for x in a))


def passed(g):
    return g["exposed"] >= 2 and all(v for k,v in g.items() if k != "exposed")


def retain(ids, old, accepted, proposed, where):
    revoked = old & ~accepted
    accepted.logical_or_(old)
    return where(revoked, ids, proposed)


def install(req, change, receipt, torch):
    parent = req._apply

    def apply(states, pos, sample, prefix, cold, offer, route):
        head, = states
        need(offer == 64 and req.tail is None and not req.rebuild, "not the registered Q64 request")
        rows, sampler = head.rows, head.sampler
        start = req.origin + 256 * head.ordinal
        debt = {start+i for i in rows.dirty}
        need(debt <= set(pos), "unpayed previous write")
        ordinary = bool(head.can_sample) and route in ("drain", "sparse")
        warm = ordinary and route == "sparse" and not cold
        if warm:
            clean = req._clean_prefix(head, set(range(256))-rows.accepted, start)
            ordered = sorted(set(range(start, start+256)) - {start+i for i in rows.accepted} - debt)
            seats = sorted(set(pos) - debt - set(prefix))
            need(set(prefix) == set(clean[:len(prefix)]) and seats == ordered[:len(seats)],
                 "right-edge prefix or ordered MASK drift")
        revoked = []
        consume = sampler.consume

        def consume_once(selected, logits, *, on_scores=None, after_renoise=None):
            need(after_renoise is None, "unexpected second sampling factor")

            def policy(actual, sc, ids, old, accepted, proposed):
                flags = (old & ~accepted)[0].tolist()
                revoked.extend(i for i, flag in zip(actual, flags) if flag)
                if revoked and "first" not in receipt:
                    rng = sampler.rng.get_state().cpu().numpy().tobytes()
                    receipt["first"] = dict(tick=req.tick, head=head.ordinal, positions=list(pos),
                                            rows=revoked[:], rng_after_native_draws=sha256(rng).hexdigest())
                return retain(ids, old, accepted, proposed, torch.where) if change and revoked else proposed

            return consume(selected, logits, on_scores=on_scores, after_renoise=policy)

        if warm:
            with patch.object(sampler, "consume", consume_once):
                event = parent(states, pos, sample, prefix, cold, offer, route)
        else:
            event = parent(states, pos, sample, prefix, cold, offer, route)
        if ordinary:
            receipt["ordinary_F"] += event["decoder_F"]
            receipt["ordinary_Q"] += event["decoder_Q"]
        if revoked:
            part, = event["parts"]
            need(part["revoked"] == ([] if change else revoked), "native revocation ledger mismatch")
            if change:
                need(not set(revoked).intersection(part["input_changed"] + part["dirty_after"]),
                     "retained unchanged row became a new write")
            receipt["overrides"] += len(revoked)
        return event

    req._apply = apply

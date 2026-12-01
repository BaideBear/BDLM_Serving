"""First-divergent decision trace for the sibling lane batch, plus scoring.

Serial and batched siblings share the same pre-state until the first step whose
token writes differ. This module runs them in lockstep, dumps that step's
logits/confidence/margin for both sides, scores the four final outputs with the
original scorer, and isolates query-row padding at equal batch size.
"""
import torch

from bdlm_serving.evaluation.scoring import score

from .llada_lanes import CONT, ReplayBackend, _first
from .llada_packed import packed_logits
from .llada_sampling import (_clone_bank, _non_special, candidate_plan, select_edits)


def _needs(ok, why):
    if not ok:
        raise RuntimeError(why)


def _ls(lane):
    be = lane.backend
    while not hasattr(be, "last_sample"):
        be = be.real
    return be.last_sample, be.last_logits


def _row_detail(logits, index, token_id, tok):
    row = logits[0, index].float()
    top = torch.topk(row, 2)
    p = row.softmax(-1)
    return dict(token=int(token_id), text=tok.decode([int(token_id)]),
                p1=float(p[top.indices[0]]), p2=float(p[top.indices[1]]),
                margin=float(p[top.indices[0]] - p[top.indices[1]]),
                over_threshold=float(p[top.indices[0]]) - .85)


def _score(tok, task, tokens):
    text = tok.decode(tokens, skip_special_tokens=True)
    s = score(text, task)
    return dict(correct=bool(s.get("correct")), metric=s.get("metric"),
                tail=text[-160:])


def _details(tag, lane, other, tok):
    s, l1 = _ls(lane)
    b, l2 = _ls(other)
    _needs(s["sampled"] == b["sampled"], f"{tag}: sampled rows differ")
    d = (l1.float() - l2.float()).abs()
    rows = []
    for j, (r, x, y) in enumerate(zip(s["sampled"], s["draft"], b["draft"])):
        if x != y:
            rows.append(dict(row=int(r),
                             serial=_row_detail(l1, j, x, tok),
                             batched=_row_detail(l2, j, y, tok)))
    return dict(lane=tag, sampled=list(s["sampled"]),
                max_abs=float(d.max()), mean_abs=float(d.mean()),
                differing_rows=rows)


def trace_lanes(anchor, menu, special, tok, task, mask_id):
    model = anchor.backend.model
    serial = [_first(anchor, q) for q in menu]
    batched = [_first(anchor, q) for q in menu]
    first, steps = {}, 0

    # padding isolation at equal batch size, on the q=16 sibling's next step
    i16 = menu.index(16) if 16 in menu else 0
    p = candidate_plan(serial[i16], CONT)
    if p["rows"]:
        def one(pad):
            bank = _clone_bank(serial[i16].backend.bank)
            bank.begin(torch.tensor(p["rows"], device=serial[i16].backend.device), p["end"],
                       torch.tensor(sorted(set(range(p["end"])) - p["clean"]),
                                    device=serial[i16].backend.device))
            return packed_logits(model, [dict(p, ids=serial[i16].ids, bank=bank)], pad_to=pad)
        a, _ = one(0)
        b, _ = one(32)
        diff = (a[0].float() - b[0].float()).abs()
        idx = [p["rows"].index(r) for r in p["sampled"]]
        old = [serial[i16].ids[r] for r in p["sampled"]]
        ea = select_edits(p["sampled"], old,
                          *model._sample_with_temperature_topk_topp(
                              a[0][:, idx], temperature=0., top_k=None, top_p=None), mask_id)
        eb = select_edits(p["sampled"], old,
                          *model._sample_with_temperature_topk_topp(
                              b[0][:, idx], temperature=0., top_k=None, top_p=None), mask_id)
        padding = dict(rows=len(p["rows"]), pad_to=32, identical=bool(torch.equal(a[0], b[0])),
                       max_abs=float(diff.max()), mean_abs=float(diff.mean()),
                       edits_equal=ea == eb)
    else:
        padding = None

    while any(not r.done for r in serial) or any(not r.done for r in batched):
        steps += 1
        for i, r in enumerate(serial):
            if r.done:
                continue
            r.q = CONT
            r.step()
        live = [r for r in batched if not r.done]
        if live:
            plans = [candidate_plan(r, CONT) for r in live]
            banks = []
            for r, pp in zip(live, plans):
                bank = _clone_bank(r.backend.bank)
                bank.begin(torch.tensor(pp["rows"], device=r.backend.device), pp["end"],
                           torch.tensor(sorted(set(range(pp["end"])) - pp["clean"]),
                                        device=r.backend.device))
                banks.append(bank)
            logs, _ = packed_logits(model, [dict(pp, ids=r.ids, bank=bk)
                                            for r, pp, bk in zip(live, plans, banks)])
            for r, pp, bank, lg in zip(live, plans, banks, logs):
                bank.initialized.update(pp["rows"])
                r.backend = ReplayBackend(getattr(r, "_real_backend", r.backend), bank, lg, pp, r)
                r.q = CONT
                r.step()
        for i, (s, b) in enumerate(zip(serial, batched)):
            key = menu[i]
            if key in first or s.done != b.done:
                continue
            if s.records[-1]["updates"] != b.records[-1]["updates"]:
                det = _details(key, s, b, tok)
                det.update(step=steps, updates_serial=s.records[-1]["updates"],
                           updates_batched=b.records[-1]["updates"])
                first[key] = det
        if steps > 400:
            break

    out = []
    for q, s, b in zip(menu, serial, batched):
        out.append(dict(q=q, first=first.get(q),
                        serial=dict(N=_non_special(s.tokens, special), tokens=len(s.tokens),
                                    score=_score(tok, task, s.tokens)),
                        batched=dict(N=_non_special(b.tokens, special), tokens=len(b.tokens),
                                     score=_score(tok, task, b.tokens))))
    return dict(steps=steps, padding=padding, lanes=out)

"""Single-step width controls from one identical snapshot.

The same plan is projected four ways: solo (batch 1, exact width), batch 1 with
padded query rows, a homogeneous batch of four identical lanes, and a mixed
batch of the four tiers. Only one decision is applied; no trajectory is run.
"""
import torch

from .llada_packed import packed_logits
from .llada_sampling import _clone_bank, candidate_plan, select_edits


def build(req, q):
    p = candidate_plan(req, q)
    if not p["rows"]:
        return None
    bank = _clone_bank(req.backend.bank)
    bank.begin(torch.tensor(p["rows"], device=req.backend.device), p["end"],
               torch.tensor(sorted(set(range(p["end"])) - p["clean"]),
                            device=req.backend.device))
    return dict(p, ids=list(req.ids), bank=bank)


def actions(cand, edits, mask_id):
    m2t = sum(1 for r in edits if cand["ids"][r] == mask_id)
    return dict(writes=len(edits), m2t=m2t, t2t=len(edits) - m2t, noop=not edits,
                rows=len(cand["rows"]), sampled=len(cand["sampled"]))


def sample_cand(model, cand, logits, mask_id):
    idx = [cand["rows"].index(r) for r in cand["sampled"]]
    if not cand["sampled"]:
        return {}
    draft, conf = model._sample_with_temperature_topk_topp(
        logits[:, idx], temperature=0., top_k=None, top_p=None)
    return select_edits(cand["sampled"], [cand["ids"][r] for r in cand["sampled"]],
                        draft, conf, mask_id)


def run_many(model, cands, mask_id, pad_to=0):
    logs, bills = [], []
    sizes = [len(c["rows"]) for c in cands]
    # pad_to is global; per-call bill comes from packed_logits
    logs, bill = packed_logits(model, cands, pad_to=pad_to)
    out = []
    for c, lg in zip(cands, logs):
        edits = sample_cand(model, c, lg, mask_id)
        act = actions(c, edits, mask_id)
        if c["sampled"]:
            idx = [c["rows"].index(r) for r in c["sampled"]]
            p1 = lg[:, idx].float().softmax(-1).max(-1).values
            act["min_margin"] = float((p1 - .85).min())
            act["min_p1"] = float(p1.min())
        else:
            act["min_margin"] = None
            act["min_p1"] = None
        out.append(dict(cand=c, logits=lg, edits=edits, act=act))
    return out, bill


def diff(a, b, tok):
    d = (a["logits"].float() - b["logits"].float()).abs()
    first = None
    for r in a["cand"]["sampled"]:
        if a["edits"].get(r) != b["edits"].get(r):
            j = a["cand"]["sampled"].index(r)
            row = a["logits"][0, j].float()
            top = torch.topk(row, 2)
            p = row.softmax(-1)
            first = dict(row=int(r),
                         solo_token=a["edits"].get(r), batch_token=b["edits"].get(r),
                         solo_text=tok.decode([a["edits"][r]]) if r in a["edits"] else None,
                         batch_text=tok.decode([b["edits"][r]]) if r in b["edits"] else None,
                         p1=float(p[top.indices[0]]), p2=float(p[top.indices[1]]),
                         margin=float(p[top.indices[0]] - p[top.indices[1]]),
                         over_threshold=float(p[top.indices[0]]) - .85)
            break
    return dict(bitwise=bool(torch.equal(a["logits"], b["logits"])),
                max_abs=float(d.max()), mean_abs=float(d.mean()),
                writes_equal=a["edits"] == b["edits"], first_difference=first,
                other_actions=b["act"])


def layer_probe(model, cands, pad_to=0):
    caps, hooks = [], []
    def hook(module, args, out):
        caps.append((out[0] if isinstance(out, tuple) else out).detach())
    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(hook))
    try:
        packed_logits(model, cands, pad_to=pad_to)
    finally:
        for h in hooks:
            h.remove()
    return caps


def first_layer(solo, other, lane=0, n=None):
    for i, (a, b) in enumerate(zip(solo, other)):
        x = a[0, :n] if n else a[0]
        y = b[lane, :n] if n else b[lane]
        d = (x.float() - y.float()).abs()
        if not torch.equal(x, y):
            return dict(layer=i, max_abs=float(d.max()), mean_abs=float(d.mean()))
    return dict(layer=None, max_abs=0.0, mean_abs=0.0)


def width_controls(req, menu, tok, mask_id):
    model = req.backend.model
    tiers = {}
    solo = {}
    for q in menu:
        runs, bill = run_many(model, [build(req, q)], mask_id, 0)
        solo[q] = runs[0]
        tiers[q] = dict(solo=dict(act=runs[0]["act"], bill=bill),
                        padB1=None, mixed=None)
    for q in menu:
        runs, bill = run_many(model, [build(req, q)], mask_id, 32)
        tiers[q]["padB1"] = dict(diff=diff(solo[q], runs[0], tok), bill=bill)
    mixed, mbill = run_many(model, [build(req, q) for q in menu], mask_id, 0)
    for q, r in zip(menu, mixed):
        tiers[q]["mixed"] = dict(diff=diff(solo[q], r, tok), bill=mbill)
    hom, hbill = run_many(model, [build(req, 16) for _ in range(4)], mask_id, 0)
    homog = dict(vs_solo=diff(solo[16], hom[0], tok), bill=hbill,
                 lanes_identical=all(torch.equal(hom[0]["logits"], h["logits"]) for h in hom),
                 writes=[h["act"]["writes"] for h in hom])
    sl = layer_probe(model, [build(req, 16)], 0)
    hl = layer_probe(model, [build(req, 16) for _ in range(4)], 0)
    n = len(solo[16]["cand"]["rows"])
    return dict(tiers=tiers, homog=homog, first_layer=first_layer(sl, hl, 0, n),
                q16_rows=n)

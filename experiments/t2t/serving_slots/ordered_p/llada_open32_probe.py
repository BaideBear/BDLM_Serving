"""Small real-CUDA qualification. Seeded states below are not benchmark cases."""
from contextlib import ExitStack
from dataclasses import replace
import json
import sys
from unittest.mock import patch

import torch

from .llada_open32 import B, Request, ordinary
from .llada_open32_cuda import CudaBackend, LAYERS


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _physical(result, q):
    require(result["F"] == 1 and result["q"] == result["lm_head_q"] == q
            and result["layer_physical_q"] == result["layer_kv_writes"] == [q]*LAYERS,
            "Incorrect CUDA QKV, KV or LM head widths")


def _causality(model, prompt, a, b):
    rows = (B+1, 2*B, 3*B-1)

    def forward(values, blocked_value=a):
        bank = CudaBackend(model, 3*B)
        bank.project(tuple(range(B)), prompt, set(range(B)), B)
        # Include one resident but dirty row, and leave the rest of A unbuilt.
        bank.project((B,), [blocked_value], set(range(B+1)), B+1)
        trace = {}

        def record(name):
            def hook(module, args, result):
                x = result[0] if isinstance(result, tuple) else result
                trace[name] = x[:, 0].detach().clone()
            return hook

        with ExitStack() as stack:
            for i, layer in enumerate(model.model.layers):
                for name in ("attention", "mlp"):
                    stack.enter_context(getattr(layer, name).register_forward_hook(record(f"{i}:{name}")))
            event, logits = bank.project(rows, values, set(range(B)) | set(rows), 3*B)
        _physical(event, 3)
        require(bool(logits.isfinite().all()), "Non-finite logits with blocked KV")
        trace["logits"] = logits[:, 0]
        return logits, trace

    baseline, ref = forward([a, a, a])
    _, repeat = forward([a, a, a])
    right, future = forward([a, a, b])
    parent, _ = forward([b, a, a])
    suppressed, dirty = forward([a, a, a], blocked_value=b)
    summary = {}
    for case, actual in (("repeat", repeat), ("future", future), ("blocked", dirty)):
        differences = [(k, (ref[k].float()-actual[k].float()).abs().max().item())
                       for k in ref if not torch.equal(ref[k], actual[k])]
        summary[case] = dict(first=differences[:2], output=differences[-1:])
    print(json.dumps({"causal_trace": summary}), flush=True, file=sys.stderr)
    require(not summary["repeat"]["first"], "Identical input changed the CUDA execution")
    torch.testing.assert_close(baseline[:, :1], right[:, :1], rtol=0, atol=0)
    torch.testing.assert_close(baseline, suppressed, rtol=0, atol=0)
    require(not torch.equal(baseline[:, 1], right[:, 1]), "C ignored its rightward in-block key")
    require(not torch.equal(baseline[:, 1], parent[:, 1]), "C ignored a legal parent key")


def _same_single_block(model, prompt, q, law, mask, eos):
    """Check S against ordered_p/llada_h.py's p-only sampler/planner adapter."""
    from bdlm_serving.methods.t2t import unified_rows as u
    from experiments.t2t.serving_slots.unified_llada import factory

    def select(offer, b, head, next_block=None, *, opened=False, params=u.Params()):
        require(not opened and (offer, b, params) == (q, B, u.Params(0, 0)),
                "P parent unexpectedly enabled opening")
        c = ordinary(offer, head, law)
        masks = tuple(sorted(set(c.sampled) - set(c.optional_prefix)))
        cold = tuple(v for v in masks if v not in head.resident)
        return u.RowDecision(c.rows, c.paid_dirty, masks, c.optional_prefix, cold, c.sampled, False)

    ids = torch.tensor([prompt], device=model.device)
    cap = B
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(patch.object(u, "plan_rows", select))
        # Each request gets the same independent stream; no block-level reseeding.
        stack.enter_context(torch.random.fork_rng(devices=[model.device.index]))
        torch.manual_seed(811)
        old = factory(params=u.Params(0, 0))(
            model, ids, mask_id=mask, eos_ids=[eos], max_new_tokens=cap,
            seed=811, law=law, confidence_threshold=.85, editing_threshold=.50)
        old_rng = torch.cuda.get_rng_state(model.device)
        new = Request(CudaBackend(model, len(prompt)+cap), prompt, cap=cap, q=q, arm="S",
                      law=law, mask_id=mask, eos_ids=[eos])
        new_rng = torch.cuda.get_rng_state(model.device)
        compared = 0
        for _ in range(12):
            torch.cuda.set_rng_state(old_rng, model.device)
            a = old.step(q)
            old_rng = torch.cuda.get_rng_state(model.device)
            torch.cuda.set_rng_state(new_rng, model.device)
            b = new.step()
            new_rng = torch.cuda.get_rng_state(model.device)
            require(a["rows"] == b["rows"] and a["sampled"] == b["sampled"]
                    and a["dirty_after"] == b["dirty_after"] and a["q"] == b["q"]
                    and old.x[0].tolist() == new.ids and old.tokens == new.tokens
                    and torch.equal(old_rng, new_rng), "S diverged from the p-only controller")
            compared += 1
            if old.status == "done" or new.done:
                require(old.status == "done" and new.done, "S retirement differs from p-only")
                break
        return compared


def qualification(handle, q, law):
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    tokens = list(dict.fromkeys(tok.encode("The quick brown fox jumps across the old bridge.",
                                          add_special_tokens=False)))
    a, b, *_ = [x for x in tokens if x not in set(tok.all_special_ids) | {mask, eos}]
    prompt = (tokens * B)[:B]
    _causality(model, prompt, a, b)
    same = _same_single_block(model, prompt, q, law, mask, eos)

    def stage(arm="L", cap=2*B, boundary=False):
        # Start just before a known triggering ordinary forward. All KV below
        # is built by the real model. This avoids relying on a prompt happening
        # to converge at exactly the desired t / EOS position.
        r = Request(CudaBackend(model, B+cap), prompt, cap=cap, q=4, arm=arm,
                    law=law, mask_id=mask, eos_ids=[eos])
        n = B if boundary else 24
        r.ids[B:B+n] = [a]*n
        r._project(tuple(range(B, B+n)), "probe_state_setup")
        r.ids[B:B+4] = [b]*4
        r.dirty.update(range(B, B+4))
        _physical(r.step(), 4)
        return r

    for grant in (0, 31):
        r = stage()
        first = r.pending
        event = r.step(grant)
        require(first.after_F == 1 and event["phase"] == "ordinary" and not r.opened
                and any(e.get("reason") == "short_grant" for e in r.signals), "Short grant was used")

    r = stage()
    first = r.pending
    r.pending = replace(first, parent_version=first.parent_version-1)
    require(r.step()["phase"] == "ordinary" and not r.opened
            and any(e.get("reason") == "expired" for e in r.signals), "Stale token was used")

    for cap, arm in ((B+31, "L"), (B+31, "D"), (2*B, "S")):
        r = stage(arm, cap, boundary=arm == "D")
        require(r.pending is None and not r.opened, "S or ragged successor got a grant")

    d = stage("D", boundary=True)
    event = d.step()
    require(event.get("open", {}).get("kind") == "boundary" and event["F_index"] == 2
            and event["rows"] == list(range(2*B, 3*B)), "Missing paid boundary OPEN32")
    _physical(event, B)
    del d

    for eos_stop in (False, True):
        r = stage("L", cap=3*B)
        first = r.pending
        require(first.kind == "tail" and first.after_F == len(r.records) == 1, "No delayed tail signal")
        event = r.step()
        _physical(event, B)
        require(event["F_index"] == 2 and event["rows"] == list(range(2*B, 3*B))
                and not event["head_rows"] and r.pending is None
                and event["masked_kv"] == list(range(B+24, 2*B)), "OPEN32 geometry or legal KV failure")
        # Leave one A writeback so retirement and residual lending can happen
        # on the same real call. No sample can change the fixture's EOS.
        r.ids[B+24:2*B] = [a]*7 + [eos if eos_stop else a]
        r._project(tuple(range(B+24, 2*B-1)), "probe_state_setup")
        r.dirty.add(2*B-1)
        r.pending = first  # Force replay of an already consumed token.
        expected = ordinary(4, r.block(B), law)
        promoted = r.step()
        require(promoted["phase"] == "ordinary" and promoted["head_rows"] == list(expected.rows)
                and any(e.get("reason") == "duplicate" for e in r.signals),
                "C displaced A rows or reopened")
        _physical(promoted, len(promoted["rows"]))
        if eos_stop:
            require(r.done and r.tokens[-1] == eos and len(r.tokens) == B and r.discarded == {2*B}
                    and not promoted["tail_rows"] and r.report()["discarded_tail_Q"] >= B,
                    "EOS incorrectly delivered or billed C")
        else:
            require(0 < len(promoted["tail_rows"]) <= 4-len(expected.rows)
                    and 2*B in r.promoted and (r.pending is None or r.pending.block_start != 2*B)
                    and r.opened == {2*B}, "C was rebuilt or failed to promote")
    return dict(status="pass", physical_rows_per_open=B, projection_layers=LAYERS,
                S_parent_matched_forwards=same, checks=[
                    "grant_0_31_32", "duplicate", "expired", "ragged", "S_no_open",
                    "boundary", "tail_next_F", "legal_keys", "physical_causality",
                    "residual", "eos_discard", "promotion", "S_same_stack_parent",
                ])

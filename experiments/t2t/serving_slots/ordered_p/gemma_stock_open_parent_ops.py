"""Aligned operator witnesses on one native decoder layer of the first mixed call."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


@contextmanager
def operator_tape(layer, n, *, grouped=True):
    from transformers.integrations import moe

    tape = {}
    ctx = {"inside": False, "calls": 0}

    def save(key, x):
        if x.ndim == 3 and x.shape[0] == 1:
            x = x[0]
        require(x.shape[0] == n and key not in tape, f"bad operator sample: {key}")
        tape[key] = x.detach().clone()

    with ExitStack() as stack:
        for name in ("input_layernorm", "self_attn", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "mlp", "post_feedforward_layernorm_1", "pre_feedforward_layernorm_2", "router",
                     "experts", "post_feedforward_layernorm_2", "post_feedforward_layernorm"):
            component = getattr(layer, name)

            def pre(_, a, kw, name=name):
                save(name+".in", a[0] if a else kw["hidden_states"])
                if name == "experts":
                    save("experts.topk", a[1])
                    save("experts.weights", a[2])
                    ctx["inside"] = True

            def post(_, a, out, name=name):
                if name == "router":
                    for field, x in zip(("probs", "weights", "topk"), out, strict=True):
                        save("router."+field, x)
                else:
                    save(name+".out", out[0] if isinstance(out, tuple) else out)
                if name == "experts":
                    ctx["inside"] = False

            stack.enter_context(component.register_forward_pre_hook(pre, with_kwargs=True))
            stack.enter_context(component.register_forward_hook(post))

        linear = moe._grouped_linear
        def traced(x, weights, offsets, *a, **kw):
            if not ctx["inside"]:
                return linear(x, weights, offsets, *a, **kw)
            tag = ("up", "down")[ctx["calls"]]
            idx = tape["experts.topk"]
            # Reconstruct the pinned dispatch permutation and prove it with the
            # actual up-projection input and group offsets before using it.
            ids, perm = torch.sort(idx.reshape(-1))
            require(torch.equal(torch.bincount(ids, minlength=offsets.numel()).cumsum(0), offsets.long()),
                    "group offsets")
            if tag == "up":
                require(torch.equal(x, tape["experts.in"][perm // idx.shape[1]]), "dispatch mapping")
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(perm.numel(), device=perm.device)
            def aligned(key, matrix):
                save(tag+"."+key, matrix[inv].reshape(*idx.shape, matrix.shape[-1]))
            aligned("in", x)
            y = linear(x, weights, offsets, *a, **kw)
            aligned("out", y)
            ctx["calls"] += 1
            return y
        if grouped:
            stack.enter_context(patch.object(moe, "_grouped_linear", traced))
        yield tape
        require("experts.out" in tape and (not grouped or ctx["calls"] == 2), "operators not observed")


def compare(a, b, h, positions):
    require(list(a) == list(b) and 0 < h < len(positions), "incomplete operator sequence")
    diffs = {}
    first = None
    for key in a:
        x, y = a[key], b[key]
        require(x.shape == y.shape and x.dtype == y.dtype, "unmatched geometry")
        delta = (x.float()-y.float()).abs().reshape(len(positions), -1).amax(-1)
        require(bool(torch.isfinite(delta).all()), "nonfinite operator difference")
        changed = delta[:h].nonzero().flatten().tolist()
        diffs[key] = dict(shape=list(x.shape), dtype=str(x.dtype), head_max=delta[:h].max().item(),
                          tail_max=delta[h:].max().item(), changed_head_abs=[positions[i] for i in changed])
        if changed and first is None:
            first = key
    witnesses = []
    if first in ("up.out", "down.out"):
        ids = a["experts.topk"]
        changes = ((a[first][:h] != b[first][:h]).any(-1)).nonzero().tolist()
        for i, slot in changes:
            expert = int(ids[i,slot])
            witnesses.append(dict(abs_row=positions[i], slot=slot, expert=expert,
                head_routes=int((ids[:h] == expert).sum()), tail_routes_before=int((ids[h:] == expert).sum()),
                tail_routes_after=int((b["experts.topk"][h:] == expert).sum())))
    return dict(first_head=first, observations=diffs, changed_expert_slots=witnesses)

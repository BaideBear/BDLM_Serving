"""Boundary-only Gemma Q32: replace the first paid call of a fresh head."""
from hashlib import sha256
import json
from unittest.mock import patch

B, Q = 256, 32
GPU = "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5"
INDICES = (0, 13, 14, 20, 76)
PROTOCOL = "gemma-q32-p1of4-boundary-only-v1"
CONTROLS_SHA = "dbd6daa0489a10548ce88daceb1e6649fe2a27a2ecc7b528b9dd97259665b239"
SAMPLES_SHA = "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed"
STOCK_MANIFEST_SHA = "caf7e80425bb11bbdf31b930e2a735fce49a8c018d8bc9988f988458723fd8af"
STOCK_SEAL_SHA = "83f61e585ec2e07a56380fbde0fae40692ba28b2f8692adc4c9471819bda7eb1"


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def signature(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sealed(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, f"source hash: {path}")
    return raw


def boundary_rows(origin, ordinal):
    start = origin + B * ordinal
    return tuple(range(start, start + Q))


def require_plan(expected, pos, sample, prefix, cold, offer, route):
    need(tuple(pos) == tuple(cold) == expected and set(sample) == set(expected)
         and not prefix and offer == Q and route == "sparse", "boundary differs from OPEN32")


class Boundary:
    """One authorization from a real continuing encoder commit, consumed once."""
    def __init__(self):
        self.pending = None

    def observe(self, event, *, ready, ordinal, complete):
        need(self.pending is None, "boundary authorization was not consumed")
        if event["encoded"]:
            need(ready and not complete and ordinal == event["ordinal"] + 1
                 and event["encoder_F"] == 1 and event["encoder_Q"] == B
                 and event["route"] in ("verify", "verify_paid"),
                 "OPEN32 requires a nonterminal verified encoder commit")
            self.pending = (ordinal, event["tick"] + 1)

    def take(self, ordinal, tick):
        if self.pending is None:
            return False
        need(self.pending == (ordinal, tick), "stale boundary authorization")
        self.pending = None
        return True


def check_stock(receipt, expected):
    need(receipt["identity"] == expected["identity"]
         and receipt["out"]["input_sha256"] == expected["input_sha256"]
         and signature(receipt["trace"]) == expected["trace"]
         and signature(receipt["out"]) == expected["out"], "archived S trajectory drift")


def trace_boundaries(trace):
    """Check ordinary cold calls in an existing stock tape, not a GPU run."""
    origin = len(trace["encoder"][0][0])
    steps = trace["steps"]
    found = []
    for j, prev in enumerate(steps):
        if not prev["encoded"]:
            continue
        need(j + 1 < len(steps), "encoded final step")
        event = steps[j + 1]
        ordinal = prev["ordinal"] + 1
        expected = boundary_rows(origin, ordinal)
        part, = event["parts"]
        need(event["tick"] == j + 1 and event["ordinal"] == part["ordinal"] == ordinal
             and event["head_initialized_before"] == 0 and event["head_mask_before"] == B
             and part["age_before"] == 0 and part["age_after"] == 1
             and not event["dirty_before_absolute"] and not part["dirty_before"]
             and event["opened"] is event["promoted"] is None
             and event["decoder_F"] == 1 and event["q"] == event["decoder_Q"] == Q
             and not event["encoded"] and event["encoder_F"] == event["encoder_Q"] == 0
             and part["phase"] == "sample" and part["rows"] == part["sampled"] == list(range(Q))
             and trace["positions"][j + 1] == list(expected), "archived boundary geometry")
        require_plan(expected, event["positions"], event["sampled_absolute"], part["prefix"],
                     expected, event["offer"], event["route"])
        found.append(j + 1)
    need(len(found) + 1 == len(trace["encoder"]) and not steps[-1]["encoded"],
         "encoder/boundary count")
    return found


def tensor_digest(t, torch):
    return (str(t.dtype), list(t.shape),
            sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())


def state(req, torch):
    s, rows, bank = req.sampler, req.rows, req.bank
    def digest(t):
        return tensor_digest(t, torch)

    need(len(req.cache.layers) == 30, "encoder cache layer coverage")
    return dict(epoch=req.cache.get_seq_length(), ordinal=req.ordinal,
                tick=req.tick, cursor=req.cursor, accepted=sorted(rows.accepted),
                initialized=sorted(rows.initialized), dirty=sorted(rows.dirty),
                row_clock=(rows.age, rows.tick), row_stamps=rows._stamps[:],
                sampler_clock=(s.age, s.phase, s.sample_q, s.close_calls, s.close_q),
                ids=digest(s.ids), sampler_accepted=digest(s.accepted),
                sampler_rng=digest(s.rng.get_state()), cpu_rng=digest(torch.get_rng_state()),
                cuda_rng=digest(torch.cuda.get_rng_state(s.ids.device)),
                sc={i: digest(v) for i, v in sorted(s.sc.items())}, sealed=dict(s._sealed),
                bank_live=list(bank.live), bank_positions=bank.positions, bank_base=bank.base,
                visited=sorted(bank.visited), bank_written={i: sorted(p) for i,p in bank._written.items()},
                bank_kv={i: [digest(t) for t in kv] for i,kv in bank.buffers.items()},
                encoder_kv=[[digest(layer.keys), digest(layer.values)] for layer in req.cache.layers],
                committed_ids=digest(req.ids), committed_mask=digest(req.mask), tokens=list(req.tokens))


def run_arm(model, data, task, proc, *, replace):
    """Stock S or D; keep the OPEN label in a separate attribution ledger."""
    import torch
    from experiments.t2t.serving_slots.gemma_fixed_dual import FixedFamilyRequest
    if __package__:
        from .gemma_stock_open_parent import stock_prefix
        from .gemma_stock_open_parent_lqual import mask_tape
    else:
        from gemma_stock_open_parent import stock_prefix
        from gemma_stock_open_parent_lqual import mask_tape

    ledger, auth = [], Boundary()
    with stock_prefix(model, data, task, proc) as driver:
        req = driver.request
        stock, project = req._apply, req._project

        def apply(states, pos, sample, prefix, cold, offer, route):
            if not auth.take(req.ordinal, req.tick):
                return stock(states, pos, sample, prefix, cold, offer, route)
            head, = states
            expected = boundary_rows(req.origin, req.ordinal)
            require_plan(expected, pos, sample, prefix, cold, offer, route)
            need(req.ordinal > 0 and req.status == "ready" and head.ordinal == req.ordinal
                 and head.rows is req.rows and head.sampler is req.sampler and head.can_sample
                 and not req.cursor and req.tail is None and not req.rebuild
                 and not (req.bank.live or req.bank.buffers or req.rows._pending
                          or req.rows.initialized or req.rows.dirty or req.rows.accepted or req.sampler.sc)
                 and req.sampler.age == req.rows.age == 0 and req.sampler.phase == "sample"
                 and req.cache.get_seq_length() == expected[0]
                 and len(req.tokens) == B * req.ordinal, "boundary is not a fresh head in the encoded epoch")
            before, calls = signature(state(req, torch)), []

            def capture(canvas, positions):
                need(len(canvas) == 1 and canvas[0] is head and tuple(positions) == expected
                     and not calls, "unexpected boundary projection")
                with mask_tape(req, positions) as masks:
                    logits = project(canvas, positions)
                need(all(masks.values()), "boundary live mask")
                calls.append(dict(logits=signature(tensor_digest(logits, torch)), mask_layers=len(masks)))
                return logits

            with patch.object(req, "_project", capture):
                if replace:
                    # Use the paid OPEN executor on the live head, not on a second
                    # canvas. _advance still supplies stock post-call bookkeeping.
                    event = FixedFamilyRequest._apply(
                        req, [head], expected, set(expected), (), expected, Q, "sparse")
                else:
                    event = stock(states, pos, sample, prefix, cold, offer, route)
            part, = event["parts"]
            need(len(calls) == 1 and event["decoder_F"] == 1 and event["decoder_Q"] == Q
                 and not event["encoded"] and event["encoder_F"] == event["encoder_Q"] == 0
                 and part["rows"] == part["sampled"] == list(range(Q))
                 and set(req.bank._written) == set(range(30))
                 and all(set(expected) == rows for rows in req.bank._written.values()),
                 "boundary physical/sampler accounting")
            ledger.append(dict(tick=event["tick"], ordinal=head.ordinal, positions=list(expected),
                               decoder_F=1, decoder_Q=Q, **calls[0], before=before,
                               after=signature(state(req, torch))))
            return event

        with patch.object(req, "_apply", apply):
            while not driver.complete:
                event = driver.step()
                auth.observe(event, ready=req.status == "ready", ordinal=req.ordinal,
                             complete=driver.complete)
        out, trace = driver.result()
    need([e["tick"] for e in ledger] == trace_boundaries(trace),
         "missed or extra boundary, including at EOS/cap")
    return dict(identity={k: task[k] for k in ("index", "seed", "dataset", "task_id")},
                out=out, trace=trace), ledger

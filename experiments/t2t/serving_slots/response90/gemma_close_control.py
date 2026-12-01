"""Compare delivery at the frozen solo-B stopping boundary; no sparse draft reuse."""
from .gemma_formal import B, sha
from ..gemma_fixed_dual import Canvas
from ..gemma_native_argmax_request import NativeArgmaxRequest


class DraftTap:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.current = None

    def reset(self):
        self.current = None
        self.wrapped.reset()

    def __call__(self, draft, scores):
        if self.current is not None or tuple(draft.shape) != (1, B):
            raise ValueError("Expected one full current argmax")
        result = self.wrapped(draft, scores)
        self.current = draft.detach().clone()
        return result


class CloseControl:
    def __init__(self, req, direct):
        self.direct = direct
        self.tap = DraftTap(req.stop_observer.criterion)
        req.stop_observer.criterion = self.tap

    def step(self, req, q):
        if q != B or req.tail is not None or req.rebuild or req.cursor:
            raise ValueError("Closure intervention requires a solo, non-rebuilding full head")
        self.tap.current = None
        ordinal, n = req.ordinal, len(req.tokens)
        encoder_inputs = []
        def encoder_hook(module, args, kwargs):
            encoder_inputs.append(sha(kwargs["input_ids"][0].tolist()))
        hook = req.model.model.encoder.register_forward_pre_hook(encoder_hook, with_kwargs=True)
        try:
            event = req.step(q)
            info = None
            if event["route"] == "dense_single":
                part, = event["parts"]
                if (self.tap.current is None or part["sampled"] != list(range(B)) or
                        req.ordinal != ordinal or req.status != "ready"):
                    raise RuntimeError("Not a completely observed sampling step")
                if not Canvas(ordinal, req.rows, req.sampler).can_sample:
                    block = tuple(self.tap.current[0].tolist())
                    end = next((i+1 for i, v in enumerate(block) if v in req.eos), None)
                    delivered = block if end is None else block[:end]
                    reason = ("native_hit" if event["fullstop"]["hit"] else
                              "full_accept" if len(req.rows.accepted) == B else "clock")
                    if reason == "clock" and req.rows.age < req.rows.max_steps:
                        raise RuntimeError("Unexplained closure")
                    info = dict(reason=reason, draft_sha=sha(block), draft_eos=end is not None,
                                draft_len=len(delivered), draft_delivery_sha=sha(delivered),
                                dirty=len(req.rows.dirty), post_canvas_sha=sha(req.sampler.ids[0].tolist()),
                                accepted_sha=sha(sorted(req.rows.accepted)),
                                rng_sha=sha(req.sampler.rng.get_state().cpu().tolist()))
                    if self.direct:
                        # No stale bank/SC is read. A continuing request encodes the
                        # delivered IDs and creates a new canvas in the new epoch.
                        old_bank = req.bank
                        actual, encoded = NativeArgmaxRequest._deliver_native(req, block)
                        if actual != delivered or req.bank is old_bank:
                            raise RuntimeError("Unexpected delivery or stale decoder bank")
                        event.update(encoded=encoded, encoder_F=int(encoded), encoder_Q=B*int(encoded),
                                     dirty_after_absolute=[])
            elif self.direct or not event["route"].startswith("verify"):
                raise RuntimeError(f"Unregistered closure route: {event['route']}")
        finally:
            hook.remove()
            self.tap.current = None
        ids = req.tokens[n:]
        delivery_sha = sha(ids) if ids else None
        if encoder_inputs != ([delivery_sha] if event["encoded"] else []):
            raise RuntimeError("Encoder did not consume the exact delivered block")
        return event, dict(close=info, delivery_sha=delivery_sha,
                           encoder_input_sha=encoder_inputs[0] if encoder_inputs else None)


def common_close(verify, direct):
    if verify["initial"] != direct["initial"]:
        raise RuntimeError("Different initial canvases")
    for i, (v, d) in enumerate(zip(verify["steps"], direct["steps"])):
        if v["close"] is None and d["close"] is None and v == d:
            continue
        if v["close"] is None or v["close"] != d["close"]:
            raise RuntimeError("Different first closure state or divergence beforehand")
        changed = {"delivery_sha", "encoder_input_sha", "encoded", "encoder_f", "encoder_q", "dN"}
        if (any(v[k] != d[k] for k in v if k not in changed)
                or v["delivery_sha"] is not None or d["delivery_sha"] != v["close"]["draft_delivery_sha"]):
            raise RuntimeError("Unexpected difference at the first delivery intervention")
        return i
    raise RuntimeError("No complete first closure")

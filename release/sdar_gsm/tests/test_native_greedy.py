from importlib import import_module
from types import SimpleNamespace

import torch

from bdlm_serving.runtime.mixedq_request import RequestSpec


def test_paid_projection_native_block_decisions():
    wave = import_module("experiments.sdar-serving.srt_wave")
    spec = RequestSpec("fixture", tuple([7] * 32), 32, 512)
    for offer, full in [(4, False), (32, True), (64, False), (64, True)]:
        request = wave.ServingRequest(spec, 17, "cpu")
        request.backend.use_native_greedy()
        request.finish_prefill(32)
        state = request.controller
        if offer == 64:
            state.gate = dict(head=state.head, complete=True, fired=True)
        call = request.select(offer)
        logits = torch.zeros(len(call.rows), 16)
        if full:
            logits[0, 9] = 12
            logits[1, 7] = 16
        before = request.backend.generator.get_state()
        ids, probs = request.backend.sample(logits)
        assert torch.equal(ids, logits.argmax(-1))
        assert torch.equal(probs, torch.softmax(logits, -1).gather(-1, ids[:, None])[:, 0])
        expected = {}
        for block in sorted({r // 32 for r in call.sampled}):
            candidates = [r for r in call.sampled if r // 32 == block]
            p = torch.full((32,), -torch.inf)
            for r in candidates:
                p[r % 32] = probs[call.rows.index(r)]
            transfer = p > .9
            if not transfer.any():
                transfer[p.topk(1).indices] = True
            for i in transfer.nonzero().flatten().tolist():
                r = block * 32 + i
                expected[r] = ids[call.rows.index(r)].item()
        event = request.settle(call, logits)
        assert {r: token for r, _, token in event["updates"]} == expected
        assert event["T2T"] == 0
        assert torch.equal(before, request.backend.generator.get_state())
        state.eos_stop = state.head + 1
        drain = request.select(32)
        assert not drain.sampled
        event = request.settle(drain, torch.zeros(len(drain.rows), 16))
        assert event["M2T"] == 0

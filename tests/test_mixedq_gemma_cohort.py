from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan
from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows
from integrations.sglang.gemma_cohort import _Exchange, _tick, pack_wave
from integrations.sglang.gemma_runner import GemmaForwardPayload
from tools.mixedq_gemma_packed_fixture import all_tier_fixture


def test_pack_preserves_independent_encoder_and_cold_conditioning():
    fixture = all_tier_fixture((15, 19, 27, 34, 23))
    rows = fixture.receipt.requests[:2]
    submissions = []
    for i, r in enumerate(rows):
        p = build_plan(GemmaReceipt((r,)))
        sc = None if not i else torch.ones((p.flat_size, 4))
        valid = None if not i else torch.arange(p.flat_size) % 2 == 0
        submissions.append((GemmaForwardPayload(p, {r.request_id: r}, sc, valid),
                            torch.full((p.flat_size,), i)))
    merged, ids = pack_wave(submissions)
    assert ids.tolist() == [0]*32 + [1]*64
    assert merged.plan.group_qlens == (32, 64)
    assert merged.encoder_caches == {r.request_id:r for r in rows}
    assert merged.conditioning_mask.tolist() == [False]*32 + [True, False]*32
    assert not merged.conditioning[:32].any() and merged.conditioning[32:].all()


def test_pack_borrows_sampler_rows_in_request_order():
    fixture = all_tier_fixture((15, 19, 27, 34, 23))
    first, second = (build_plan(GemmaReceipt((r,))) for r in fixture.receipt.requests[:2])
    signal = torch.ones(4, dtype=torch.bfloat16)
    rows = GemmaConditioningRows((signal, None)*32)
    merged, _ = pack_wave([
        (GemmaForwardPayload(first), torch.zeros(first.flat_size, dtype=torch.long)),
        (GemmaForwardPayload(second, conditioning=rows), torch.ones(second.flat_size, dtype=torch.long)),
    ])
    assert merged.conditioning_mask is None
    assert all(row is None for row in merged.conditioning.values[:32])
    assert all(a is b for a, b in zip(merged.conditioning.values[32:], rows.values))


def test_request_failure_releases_the_other_parked_step():
    first, second = _Exchange(), _Exchange()
    observed = []

    def park():
        try:
            first(None, None)
        except RuntimeError as exc:
            observed.append(str(exc))
            raise

    def fail():
        raise ValueError("before projection")

    active = [(SimpleNamespace(step=fn), None, lane) for fn, lane in [(park, first), (fail, second)]]
    with ThreadPoolExecutor(max_workers=2) as executor, pytest.raises(ValueError, match="before projection"):
        _tick(None, active, executor, None)
    assert observed == ["cohort aborted; discard all touched KV"]
    assert all(lane.reply is lane.ready is None for lane in (first, second))

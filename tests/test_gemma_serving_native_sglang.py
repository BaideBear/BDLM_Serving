"""CPU geometry checks for the dense native SRT leaf (GPU qualification is separate)."""
from importlib import import_module

import pytest

native = import_module("experiments.gemma-serving.native_sglang")


def test_native_dense_plan_64_requests_is_16384_real_rows_without_canvas_reuse():
    from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan

    requests = tuple(native.native_dense_receipt(f"r{i}", 19, i * 1024, 1) for i in range(64))
    plan = build_plan(GemmaReceipt(requests, max_query_rows=64 * 256))
    assert plan.flat_size == 16384
    assert plan.group_count == 64
    assert plan.group_qlens == (256,) * 64
    for receipt in requests:
        assert receipt.query_positions == tuple(range(19, 275))
        assert all(r.position < 19 and r.read_only for r in receipt.resident)
        assert len(receipt.writes) == 256


def test_native_promotion_pays_new_epoch_and_uses_absolute_full_canvas():
    receipt = native.native_dense_receipt("r", 275, 1000, 2)
    assert receipt.kv_epoch == 2
    assert receipt.prefix_end == 275
    assert receipt.query_positions == tuple(range(275, 531))
    assert [w.slot for w in receipt.writes] == list(range(1275, 1531))
    assert len(receipt.resident) == 275


def test_native_dense_receipt_does_not_hide_cross_request_aliasing():
    from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, build_plan
    from bdlm_serving.runtime.mixedq_plan import CrossRequestAlias

    a = native.native_dense_receipt("a", 19, 0, 1)
    b = native.native_dense_receipt("b", 19, 0, 1)
    with pytest.raises(CrossRequestAlias):
        build_plan(GemmaReceipt((a, b)))

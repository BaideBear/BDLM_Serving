import logging
import sys

import pytest
import torch

from bdlm_serving.runtime import mixedq_optimus as optimus
from tools.mixedq_optimus_error import B, HQ, SEED, Case, cases, fp32_attention, layout, metrics


def test_q64_is_a_single_open_request_with_two_distinct_visibility_groups():
    plan, native, (slots,) = layout(Case("dual", (64,), 2048), SEED)
    assert plan.request_count == 1 and plan.actual_q == 64
    assert native.q_lens == (32, 32)
    assert native.kv_lens == (2080, 2112)
    assert plan.group_read_slots == (slots[:2080], slots)
    assert native.groups[0].block_ids == native.groups[1].block_ids[:-1]
    assert native.tiles_per_group == (4, 4)
    assert native.seq_tile_offsets == (0, 4)


@pytest.mark.parametrize("prefix", [0, 2048])
def test_mixed_and_uniform_hold_work_and_resident_pages_fixed(prefix):
    _, uniform, slots_a = layout(Case("a", (16, 16, 16, 16), prefix), SEED)
    _, mixed, slots_b = layout(Case("b", (32, 16, 8, 8), prefix), SEED)
    assert slots_a == slots_b
    assert uniform.q_lens != mixed.q_lens
    assert uniform.total_q == mixed.total_q == 64
    assert uniform.kv_lens == mixed.kv_lens
    assert uniform.block_offsets == mixed.block_offsets
    assert uniform.visible_qk_pairs == mixed.visible_qk_pairs == HQ * 64 * (prefix + B)


def test_coverage_and_partial_page():
    shapes = {case.name: case for case in cases()}
    for q in (4, 8, 16, 32, 64):
        for label in ("short", "long"):
            _, native, _ = layout(shapes[f"q{q}_{label}"], SEED)
            assert native.total_q == q
    plan, native, _ = layout(shapes["ragged_final_page"], SEED)
    assert native.kv_lens == (55, 55)
    assert all(len(g.block_ids) == 2 for g in native.groups)
    assert all(len(slots) == 55 for slots in plan.group_read_slots)


def test_fp32_oracle_head_cannot_read_tail_but_tail_can_read_head():
    q = torch.zeros((64, 2, 1), dtype=torch.bfloat16)
    k = torch.zeros((64, 1, 1), dtype=torch.bfloat16)
    v = torch.cat((torch.full((32, 1, 1), 2), torch.full((32, 1, 1), 6))).bfloat16()
    actual = fp32_attention(q, k, v, 0)
    assert actual.dtype == torch.float32
    assert torch.equal(actual[:32], torch.full((32, 2, 1), 2.0))
    assert torch.equal(actual[32:], torch.full((32, 2, 1), 4.0))


def test_fp32_oracle_uses_contiguous_gqa_head_mapping():
    q = torch.zeros((2, 4, 1))
    k = torch.zeros((3, 2, 1))
    v = torch.tensor([[[1.0], [3.0]]] * 3)
    assert fp32_attention(q, k, v, 0).squeeze(-1).tolist() == [[1, 1, 3, 3]] * 2


def test_metrics_measure_each_token_not_the_whole_tensor():
    ref = torch.tensor([[[1., 0.]], [[2., 0.]]])
    actual = torch.tensor([[[1., 0.]], [[0., 2.]]])
    score = metrics(actual, ref)
    assert score == pytest.approx(dict(max_row_rel_l2=2**.5, min_row_cosine=0, max_abs=2))
    with pytest.raises(ValueError, match="Non-finite"):
        metrics(torch.full_like(actual, float("nan")), ref)


def test_standalone_import_uses_exact_source_and_only_local_logger_shim(tmp_path):
    kernel, util = tmp_path / "pagedattention.py", tmp_path / "utils.py"
    args = ", ".join(optimus.OPTIMUS_CALLABLE_ARGS)
    kernel_body = (
        "from lmdeploy.utils import get_logger\n"
        "from .utils import props\n"
        f"def ragged_paged_attention_fwd({args}):\n"
        "    return get_logger('lmdeploy'), props()\n"
    ).encode()
    util_body = b"def props():\n    return 'upstream dependency'\n"
    # Different bytes on disk prove that source is not silently re-imported.
    kernel.write_bytes(b"raise AssertionError('unexpected import')\n")
    util.write_bytes(b"raise AssertionError('unexpected import')\n")
    sys_path = list(sys.path)
    logger_before = sys.modules.get("lmdeploy.utils")
    fn = optimus._standalone_callable(kernel, util, kernel_body, util_body)
    assert fn(*([None] * len(optimus.OPTIMUS_CALLABLE_ARGS))) == (
        logging.getLogger("lmdeploy"), "upstream dependency",
    )
    assert optimus._standalone_callable(kernel, util, kernel_body, util_body) is fn
    assert sys.path == sys_path and sys.modules.get("lmdeploy.utils") is logger_before


def test_loader_rejects_source_changed_after_audit(tmp_path):
    kernel = tmp_path / optimus.OPTIMUS_KERNEL_REL
    kernel.parent.mkdir(parents=True)
    kernel.write_text("modified kernel\n")
    audit = optimus.OptimusSourceAudit(
        str(tmp_path), True, optimus.OPTIMUS_COMMIT, optimus.OPTIMUS_LMDEPLOY_VERSION,
        optimus.OPTIMUS_CALLABLE, optimus.OPTIMUS_CALLABLE_ARGS,
        tuple(optimus.OPTIMUS_SOURCE_SHA256.items()), "Apache-2.0", (),
    )
    with pytest.raises(optimus.OptimusNativeUnavailable, match="changed since the Optimus audit"):
        optimus._load_native_callable(audit)


def test_loaded_source_is_pinned_but_shape_metadata_is_fresh(monkeypatch):
    from dataclasses import replace

    audit = optimus.OptimusSourceAudit(
        "/original", True, optimus.OPTIMUS_COMMIT, optimus.OPTIMUS_LMDEPLOY_VERSION,
        optimus.OPTIMUS_CALLABLE, optimus.OPTIMUS_CALLABLE_ARGS, (), "Apache-2.0", (),
    )
    audits = iter((audit, replace(audit, blockers=("checkout changed",))))
    loads = []

    def load(value):
        loads.append(value)
        return lambda: None

    monkeypatch.setattr(optimus, "audit_optimus_source", lambda root=None: next(audits))
    monkeypatch.setattr(optimus, "_load_native_callable", load)
    monkeypatch.setattr(optimus.OptimusK3Contract, "tensorize",
                        lambda self, device, dtype: object())
    opt = optimus.sample_contract()
    try:
        first = optimus.loaded_native_arm(opt).prepare("cuda")
        second = optimus.loaded_native_arm(opt).prepare("cuda")
        with pytest.raises(optimus.OptimusNativeUnavailable, match="checkout changed"):
            optimus.native_arm(opt)
        assert loads == [audit]
        assert first.function is second.function
        assert first.metadata is not second.metadata
    finally:
        optimus._pinned_native_source.cache_clear()

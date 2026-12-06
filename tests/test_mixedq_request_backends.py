from types import SimpleNamespace

import pytest
import torch

from tools import mixedq_gemma_operator_replay as gemma
from tools import mixedq_request_smoke as llada


@pytest.mark.parametrize("hq,hkv", [(16, 4), (32, 8)])
def test_all_tp1_bind_routes_use_checkpoint_heads(monkeypatch, hq, hkv):
    from bdlm_serving.runtime import mixedq_srt
    from bdlm_serving.runtime.mixedq_request_srt import _tp1_attention_kwargs
    from tools.mixedq_llada_runner import make_plan

    geometry = _tp1_attention_kwargs(dict(num_attention_heads=hq, num_key_value_heads=hkv, head_dim=128))
    layouts = []

    def capture(_fb, _backend, q, kv, dim, *args, **kwargs):
        layouts.append((q, kv, dim))
        return SimpleNamespace()

    monkeypatch.setattr(mixedq_srt, "_bind_layout", capture)
    plan, _, _ = make_plan((4, 16), (tuple(range(1, 33)), tuple(range(41, 73))))
    jobs = ((SimpleNamespace(row=0, state=SimpleNamespace(origin=1), slots=(81,)), (0,), 1, 0),)
    private = SimpleNamespace(flat_size=plan.flat_size, requests=plan.requests, groups=plan.groups,
                              positions=plan.request_order_positions, write_slots=plan.writes.slots)
    mixedq_srt.bind(None, plan, "sglang_triton", **geometry)
    mixedq_srt.bind_private_layout(None, private, "flashinfer_fa2", **geometry)
    mixedq_srt.bind_prompt(None, jobs, "sglang_triton", **geometry)
    mixedq_srt.bind_prompt(None, jobs, "sglang_triton", packed_metadata=True, unique_ownership=True, **geometry)
    mixedq_srt.bind_prompt_decode(None, plan, jobs, decoder_backend="flashinfer_fa2",
                                  prompt_backend="sglang_triton", **geometry)
    assert layouts == [(hq, hkv, 128)] * 5


def test_mixed_prompt_decode_keeps_physical_block_reads_and_decoder_permutation(monkeypatch):
    from bdlm_serving.runtime import mixedq_srt
    from tools.mixedq_llada_runner import make_plan

    decoder = (tuple(range(1, 33)), tuple(range(41, 73)))
    plan, _, _ = make_plan((4, 16), decoder)
    slots = tuple(range(81, 114))
    prompt = SimpleNamespace(state=SimpleNamespace(origin=33), slots=slots)

    def capture(_fb, _backend, _hq, _hkv, _dim, _scale, lengths, positions, writes, qlens, reads,
                groups, pack, restore, *, prompt_suffix):
        assert lengths == [4, 16, 33]
        assert positions == plan.request_order_positions + tuple(range(33))
        assert writes == plan.restore_request_order(plan.writes.slots) + slots
        assert qlens == (*plan.group_qlens, 32, 1)
        assert reads == (*plan.group_read_slots, slots[:32], slots)
        assert groups[-2:] == [(2, tuple(range(32))), (2, tuple(range(33)))]
        assert pack == plan.flat_to_request_order + tuple(range(20, 53))
        assert restore == plan.request_order_to_flat + tuple(range(20, 53))
        assert prompt_suffix == (2, "sglang_triton")
        return SimpleNamespace()

    monkeypatch.setattr(mixedq_srt, "_bind_layout", capture)
    jobs = ((prompt, tuple(range(33)), 33, 0),)
    bound = mixedq_srt.bind_prompt_decode(None, plan, jobs, decoder_backend="flashinfer_fa2",
                                          prompt_backend="sglang_triton")
    assert bound.decoder_logit_rows == 20
    prompt.slots = (decoder[0][0], *slots[1:])
    with pytest.raises(ValueError, match="separately owned"):
        mixedq_srt.bind_prompt_decode(None, plan, jobs, decoder_backend="flashinfer_fa2",
                                     prompt_backend="sglang_triton")


def test_decoder_logits_hook_preserves_unmarked_batches_and_checks_packed_rows():
    from bdlm_serving.runtime.mixedq_srt import selective_decoder_logits

    class Logits(torch.nn.Module):
        def forward(self, ids, hidden, _head, _batch):
            assert ids.shape[0] == hidden.shape[0]
            return hidden

    module = Logits()
    runner = SimpleNamespace(model=SimpleNamespace(logits_processor=module))
    batch = SimpleNamespace(
        bdlm_mixedq=None, bdlm_mixedq_transport=None, extend_num_tokens=5,
        forward_mode=SimpleNamespace(is_dllm_extend=lambda: True),
    )
    ids, hidden = torch.arange(5), torch.arange(20).reshape(5, 4)
    with selective_decoder_logits(runner):
        assert module(ids, hidden, None, batch) is hidden
        batch.bdlm_mixedq = SimpleNamespace(decoder_logit_rows=2)
        assert torch.equal(module(ids, hidden, None, batch), hidden[:2])
        batch.extend_num_tokens = 4
        with pytest.raises(RuntimeError, match="mixed-forward logit selection"):
            module(ids, hidden, None, batch)
        batch.extend_num_tokens = 5
        batch.bdlm_mixedq = SimpleNamespace(sampled_logit_rows=torch.tensor([3, 1]))
        assert torch.equal(module(ids, hidden, None, batch), hidden[[3, 1]])
        assert [value.item() for value in batch.bdlm_mixedq.decoder_hidden_extrema] == [0, 19]
        batch.bdlm_mixedq.decoder_logit_rows = 2
        with pytest.raises(RuntimeError, match="sampled decoder logit selection"):
            module(ids, hidden, None, batch)
    assert module(ids, hidden, None, batch) is hidden


@pytest.mark.parametrize("async_uploads", [False, True])
def test_private_device_validation_deduplicates_reads_but_rechecks_live_slots(async_uploads):
    from bdlm_serving.runtime.mixedq_srt import PreparedReadOwnership, _private_device_columns_flag

    def group(index, kind, positions, slots):
        return SimpleNamespace(request_index=index, kind=kind,
                               read=SimpleNamespace(positions=positions, slots=slots, kv_len=len(slots)))

    head = group(0, "head", (0, 2), (10, 12))
    tail = group(0, "tail", (0, 2, 4), (10, 12, 14))
    tail_only = group(1, "tail", (1, 6), (21, 26))
    plan = SimpleNamespace(groups=(head, tail, tail_only))
    table = torch.zeros((3, 7), dtype=torch.int32)
    table[1, [0, 2, 4]] = torch.tensor([10, 12, 14], dtype=table.dtype)
    table[2, [1, 6]] = torch.tensor([21, 26], dtype=table.dtype)
    lengths, positions, writes, owners = [2, 1], (2, 4, 6), (12, 14, 26), (1, 2)
    fb = SimpleNamespace(extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
                         positions=torch.tensor(positions), out_cache_loc=torch.tensor(writes),
                         req_pool_indices=torch.tensor(owners))
    full = PreparedReadOwnership(plan, owners, table)
    fused = PreparedReadOwnership(plan, owners, table, deduplicate=True, async_uploads=async_uploads)
    def valid():
        return _private_device_columns_flag(
            fb, lengths, positions, writes, owners, table, fused, async_uploads=async_uploads).item()

    assert full.checked_rows == 7 and fused.checked_rows == 5
    assert torch.equal(full.slots, fused.slots)
    assert valid()
    table[1, 0] = 30  # Read-only, unselected by Q, present in both attention groups.
    assert not valid()
    assert not full.matches(table)
    table[1, 0] = 10
    table[1, 4] = 30  # Tail-exclusive key.
    assert not valid()
    table[1, 4] = 14
    fb.req_pool_indices[0] = 0
    assert not valid()
    plan.groups = (group(0, "head", (0, 2), (11, 12)), tail, tail_only)
    with pytest.raises(ValueError, match="physical read prefix"):
        PreparedReadOwnership(plan, owners, table, deduplicate=True)


@pytest.mark.parametrize("async_uploads", [False, True])
def test_unique_prompt_ownership_checks_every_slot_and_rejects_real_device_drift(async_uploads):
    from bdlm_serving.runtime.mixedq_srt import _check_prompt_device_ownership

    owners, lengths = (3, 1), [35, 7]
    positions = tuple(range(35)) + tuple(range(7))
    writes = tuple(range(40, 75)) + tuple(range(85, 92))
    table = torch.zeros((4, 40), dtype=torch.int32)
    table[3, :35] = torch.tensor(writes[:35], dtype=torch.int32)
    table[1, :7] = torch.tensor(writes[35:], dtype=torch.int32)
    fb = SimpleNamespace(extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
                         seq_lens=torch.tensor(lengths), positions=torch.tensor(positions),
                         out_cache_loc=torch.tensor(writes), req_pool_indices=torch.tensor(owners))

    def matches():
        return _check_prompt_device_ownership(
            fb, lengths, positions, writes, owners, table, async_uploads=async_uploads)

    assert matches()
    table[3, 34] = 83  # The tail of a clipped prompt block.
    assert not matches()
    table[3, 34] = writes[34]
    fb.positions[0] = 99  # Detect drift without indexing outside the table.
    assert not matches()
    fb.positions[0] = positions[0]
    fb.req_pool_indices[1] = 99
    assert not matches()


def test_packed_triton_prompt_attention_metadata_preserves_ragged_order():
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    fields = GroupedAttention((2, 1, 3), [(1, 2), (1, 2, 3), (7, 8, 9)], "cpu")._packed_triton_metadata()
    assert [x.tolist() for x in fields] == [[0, 2, 3, 6], [0, 2, 5, 8],
                                            [1, 2, 1, 2, 3, 7, 8, 9], [0, 0, 0]]
    assert all(x.dtype == torch.int32 and x.is_contiguous() for x in fields)

def test_timing_only_keeps_matched_warm_cohorts(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    calls = []

    def arm(receipt, name, audit):
        calls.append((name, audit))
        receipt.update(prefill_waves=[], decoder_waves=[1], requests={"id": name})

    report = {}
    llada._compare_requests(SimpleNamespace(device="cpu"), arm, report, ("a", "b"), 2)
    assert calls[:2] == [("a", True), ("b", True)]
    assert [x["backend"] for x in report["timed_cohorts"]] == ["a", "b", "b", "a"]
    assert report["audit_comparison"] == dict(prefill_waves=True, decoder_waves=True, requests=False)

    def changed(receipt, name, audit):
        arm(receipt, name, audit)
        receipt["decoder_waves"] = [audit]

    with pytest.raises(RuntimeError, match="trajectory"):
        llada._compare_requests(SimpleNamespace(device="cpu"), changed, {}, ("a", "b"), 2)


@pytest.mark.parametrize("additive", [False, True])
def test_decoder_only_preserves_visibility_and_restores_dispatch(monkeypatch, additive):
    from experiments.t2t.serving_slots import gemma_wave_kv

    decoder = SimpleNamespace(layer_idx=0)
    encoder = torch.nn.Sequential(torch.nn.Identity())
    model = SimpleNamespace(model=SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(self_attn=decoder)]), encoder=encoder))
    native = lambda *a, **kw: "native"
    registry = {"sdpa": native}
    monkeypatch.setattr(gemma_wave_kv, "_attention_functions", lambda: registry)
    received = []

    def replay(name, q, k, v, mask, kw):
        received.append((k.flatten().tolist(), v.flatten().tolist()))
        return lambda: q[0].transpose(0, 1)

    monkeypatch.setattr(gemma, "replay_op", replay)
    q = torch.zeros(1, 1, 2, 1)
    k = torch.arange(3).reshape(1, 1, 3, 1)
    visible = torch.tensor([True, False, True]).expand(1, 1, 2, 3)
    mask = torch.where(visible, 0.0, float("-inf")) if additive else visible
    visits = []
    with pytest.raises(ValueError, match="Query-dependent"):
        with gemma.generate_decoder(model, "test", visits):
            assert registry["sdpa"](encoder[0], q, k, k, mask) == "native"
            registry["sdpa"](decoder, q, k, k + 5, mask)
            bad = mask.clone()
            bad[0, 0, 1, 0] = float("-inf") if additive else False
            registry["sdpa"](decoder, q, k, k, bad)
    assert visits == [0] and received == [([0, 2], [5, 7])]
    assert registry["sdpa"] is native

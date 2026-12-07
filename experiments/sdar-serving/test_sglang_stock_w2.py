"""CPU-only checks for the stock W2 SGLang forward boundary.

No SGLang package, CUDA, model weights or FlowBlock controller source is
needed here. The fake runner executes the same explicit ForwardBatch fields
that the real adapter submits.
"""
from importlib import import_module
import json
from types import SimpleNamespace

import pytest
import torch
from transformers.cache_utils import DynamicCache

from bdlm_serving.methods.flowblock import control
from bdlm_serving.runtime.mixedq_request import RequestSpec
from bdlm_serving.runtime.mixedq_request_srt import _Driver

module = import_module("experiments.sdar-serving.sglang_stock_w2")
B = module.B


class FakeRequestPool:
    def __init__(self, size):
        self.req_to_token = torch.zeros((4, size), dtype=torch.int32)
        self.free_rows = list(range(4))

    def alloc(self, n):
        assert n == 1 and self.free_rows
        return torch.tensor([self.free_rows.pop(0)])

    def write(self, where, values):
        row, columns = where
        self.req_to_token[row, columns] = values

    def free(self, row):
        self.req_to_token[row].zero_()
        self.free_rows.append(row)

    def available_size(self):
        return len(self.free_rows)


class FakeAllocator:
    def __init__(self, size):
        self.size, self.used = size, 0

    def alloc(self, n):
        if self.used + n > self.size:
            return None
        out = torch.arange(self.used, self.used + n)
        self.used += n
        return out

    def free(self, allocation):
        self.used -= len(allocation)

    def available_size(self):
        return self.size - self.used


class FakeKVPool:
    def __init__(self, size, layers, heads, dim):
        self.size = size
        self.buffers = [
            (torch.zeros((size, heads, dim)), torch.zeros((size, heads, dim)))
            for _ in range(layers)
        ]

    def get_kv_buffer(self, layer):
        return self.buffers[layer]


class FakeRunner:
    device = torch.device("cpu")
    vocab, layers, heads, dim = 17, 2, 1, 2

    def __init__(self, size=512):
        self.req_to_token_pool = FakeRequestPool(size)
        self.token_to_kv_pool = FakeKVPool(size, self.layers, self.heads, self.dim)
        self.token_to_kv_pool_allocator = FakeAllocator(size)
        self.attn_backend, self.spec_algorithm = None, None
        self.model_config = SimpleNamespace(
            vocab_size=self.vocab, num_hidden_layers=self.layers, hidden_size=4,
        )
        self.forward_calls = []

    def forward(self, batch):
        self.forward_calls.append(batch)
        positions = torch.as_tensor(batch.positions, dtype=torch.float32)
        tokens = torch.as_tensor(batch.input_ids, dtype=torch.float32)
        for layer in range(self.layers):
            k, v = self.token_to_kv_pool.get_kv_buffer(layer)
            value = (tokens + positions * .01 + layer).view(-1, 1, 1).expand(
                -1, self.heads, self.dim)
            k[batch.out_cache_loc] = value
            v[batch.out_cache_loc] = value + 1
        logits = torch.zeros((len(batch.input_ids), self.vocab))
        logits[torch.arange(len(batch.input_ids)), torch.tensor(batch.input_ids) % self.vocab] = 1
        return SimpleNamespace(full_logits=logits), False


def batch_factory(runner, input_ids, positions, out_cache_loc, *, visible,
                  prefix, lengths, row):
    return SimpleNamespace(
        input_ids=list(input_ids), positions=list(positions),
        out_cache_loc=list(out_cache_loc), visible=visible, prefix=prefix,
        lengths=lengths, row=row,
    )


def make_forward(*, physical_end=96, capacity=None):
    runner = FakeRunner()
    config = {"vocab_size": runner.vocab, "num_hidden_layers": runner.layers}
    driver = _Driver(runner, config, {}, {}, schedule_transport=False,
                     frozen=False, audit_kv=False)
    spec = RequestSpec("stock-test", (1, 2, 3), B, 64)
    state = SimpleNamespace(spec=spec, origin=3, mask_id=99, head=0, dirty=set())
    live = driver.admit(state)
    driver.reserve(live, capacity or physical_end + 64)
    forward = module.SglangStockForward(
        runner, driver, live, physical_end=physical_end, mask_id=99, seed=7,
        batch_factory=batch_factory,
    )
    return runner, driver, live, forward


def tail_cache(runner, forward, visible):
    ids = torch.tensor(forward.slots[:visible])
    layers = []
    for k, v in runner.token_to_kv_pool.buffers:
        layers.append(torch.stack((
            k.index_select(0, ids).transpose(0, 1).unsqueeze(0),
            v.index_select(0, ids).transpose(0, 1).unsqueeze(0),
        )))
    data = torch.stack(layers)
    return control.TailCache(data, 64)


def test_prefill_batch_uses_prefix_slots_and_real_logits():
    runner, _, live, forward = make_forward()
    cache = DynamicCache()
    logits = forward.prefill([1, 2, 3], [0, 1, 2], 3, cache)
    batch = runner.forward_calls[0]
    assert batch.input_ids == [1, 2, 3]
    assert batch.positions == [0, 1, 2]
    assert batch.out_cache_loc == list(forward.slots[:3])
    assert batch.visible == 3 and batch.prefix == 0 and batch.lengths == 3
    assert logits.shape == (1, 3, runner.vocab)
    assert cache.get_seq_length() == 3
    k, v = runner.token_to_kv_pool.get_kv_buffer(0)
    slots = torch.tensor(forward.slots[:3])
    cached_k, cached_v = list(cache.to_legacy_cache())[0]
    assert torch.equal(cached_k[0], k.index_select(0, slots).transpose(0, 1))
    assert torch.equal(cached_v[0], v.index_select(0, slots).transpose(0, 1))
    assert live.kv_ids[:3] == [1, 2, 3]


def test_packed_batch_clamps_virtual_positions_but_writes_64_slots():
    runner, _, _, forward = make_forward()
    cache = tail_cache(runner, forward, 128)
    tokens = [1 + i % 15 for i in range(64)]
    positions = [min(64 + i, 95) for i in range(64)]
    forward.pending = dict(q_tokens=tokens, head=64, right=1, commit=0)
    logits = forward.packed(tokens, positions, 128, cache, 64)
    batch = runner.forward_calls[-1]
    assert batch.positions == positions
    assert batch.positions[32] == 95 and batch.positions[-1] == 95
    assert batch.out_cache_loc == list(forward.slots[64:128])
    assert len(set(batch.out_cache_loc)) == 64
    assert batch.visible == 128 and batch.prefix == 64 and batch.lengths == 64
    assert logits.shape == (1, 64, runner.vocab)
    assert forward.audit[-1]["virtual_query_rows"] == 32
    assert forward.audit[-1]["write_rows"] == list(range(64, 128))


def test_packed_plan_reads_prefix_plus_head_and_tail_slots():
    _, _, _, forward = make_forward()
    forward.live.kv_ids = list(range(160))
    head = 32
    slots = list(range(head, head + 64))
    plan = forward._packed_plan(head, slots)
    assert plan.group_qlens == (32, 32)
    assert plan.group_read_slots[0] == tuple(range(0, 64))
    assert plan.group_read_slots[1] == tuple(range(0, 96))

    virtual_head = 64
    virtual_slots = list(range(virtual_head, virtual_head + 64))
    virtual = forward._packed_plan(virtual_head, virtual_slots)
    assert virtual.group_read_slots[0] == tuple(range(0, 96))
    assert virtual.group_read_slots[1] == tuple(range(0, 128))


def test_kv_prefix_mismatch_is_rejected_before_forward():
    runner, _, _, forward = make_forward()
    cache = tail_cache(runner, forward, 128)
    forward.pending = dict(q_tokens=[3] * 64, head=64, right=1, commit=0)
    cache.data[0, 0, 0, 0, 5, 0] += 1
    before = len(runner.forward_calls)
    with pytest.raises(module.SglangStockW2Unsupported, match="KV prefix diverged"):
        forward.packed([3] * 64, [min(64 + i, 95) for i in range(64)],
                       128, cache, 64)
    assert len(runner.forward_calls) == before


def test_request_to_token_mapping_mismatch_is_rejected():
    runner, _, live, _ = make_forward()
    runner.req_to_token_pool.req_to_token[live.row, 9] = 999
    with pytest.raises(module.SglangStockW2Unsupported, match="request-to-token"):
        module.SglangStockForward(
            runner, SimpleNamespace(layers=2, vocab=17), live,
            physical_end=96, mask_id=99, seed=1, batch_factory=batch_factory,
        )


def test_wrong_positions_and_wrong_visible_canvas_are_rejected():
    runner, _, _, forward = make_forward()
    cache = tail_cache(runner, forward, 128)
    forward.pending = dict(q_tokens=[3] * 64, head=64, right=1, commit=0)
    with pytest.raises(module.SglangStockW2Unsupported, match="positions drift"):
        forward.packed([3] * 64, list(range(64)), 128, cache, 64)
    with pytest.raises(module.SglangStockW2Unsupported, match="visible/prefix"):
        forward.packed([3] * 64, [min(64 + i, 95) for i in range(64)],
                       127, cache, 64)


def test_candidate_scan_cannot_fall_back_to_active_w2_or_transformers():
    _, _, _, forward = make_forward()
    backend = module.SglangStockBackend(
        forward, capacity=96, physical_end=96, seed=1,
    )
    with pytest.raises(module.SglangStockW2Unsupported, match="no branch owner"):
        backend.project((1, 2), (1, 2), frozenset((1, 2)), 3, "test")


def test_side_probe_installs_stock_bank_and_uses_driver_projection():
    runner = FakeRunner()
    mother_slots = list(range(0, 160))
    probe_slots = list(range(160, 320))
    runner.req_to_token_pool.req_to_token[0, :160] = torch.tensor(mother_slots)
    runner.req_to_token_pool.req_to_token[1, :160] = torch.tensor(probe_slots)
    live = SimpleNamespace(row=0, slots=mother_slots, kv_ids=[], state=None)
    probe_live = SimpleNamespace(row=1, slots=probe_slots, kv_ids=[], state=None)
    calls = []

    def forward(jobs, *, selected):
        calls.append((jobs, selected))
        driver.physical_forwards += 1
        call = selected[0][1]
        slots = torch.tensor([probe_slots[r] for r in call.rows])
        for layer in range(runner.layers):
            for buf in runner.token_to_kv_pool.get_kv_buffer(layer):
                assert buf[slots].isnan().all()
                buf.index_fill_(0, slots, 0.0)
        return torch.zeros((len(call.rows), runner.vocab)), SimpleNamespace(
            flat_size=len(call.rows),
            request_order_positions=tuple(call.rows),
            request_qo_indptr=(0, len(call.rows)),
        )

    driver = SimpleNamespace(
        layers=runner.layers, vocab=runner.vocab, physical_forwards=0,
        backend="fake", forward=forward,
    )
    forwarder = module.SglangStockForward(
        runner, driver, live, physical_end=96, mask_id=99, seed=1,
        batch_factory=batch_factory, probe_live=probe_live,
    )
    owner = SimpleNamespace(
        spec=RequestSpec("probe", (1, 2, 3), B, 64),
        origin=3, end=8, head=0, mask_id=99,
        ids=[99] * 96, dirty=set(),
        backend=SimpleNamespace(bank=SimpleNamespace(initialized=set(range(8)), buffers=[])),
    )
    for layer in range(runner.layers):
        k = torch.arange(96 * runner.dim, dtype=torch.float32).view(
            1, 1, 96, runner.dim) + layer
        owner.backend.bank.buffers.append((k, k + 100))
    logits, bill = forwarder.project(
        owner, (0, 4), (1, 2), frozenset(range(8)), 8, "probe", offer=4,
    )
    jobs, selected = calls[0]
    call = selected[0][1]
    assert jobs[0][0] is probe_live and jobs[0][1] == (0, 4) and jobs[0][2] == 8
    assert call.rows == (0, 4) and call.keys == frozenset(range(8))
    assert call.sampled == (0, 4) and call.requested_q == 4
    assert logits.shape == (1, 2, runner.vocab) and bill["Q"] == 2
    assert probe_live.state.ctrl.initialized == set(range(8))
    assert probe_live.state.cached_end == 8
    assert probe_live.kv_ids[:8] == owner.ids[:8]
    assert bill["backend"] == "fake"
    assert bill["lm_head_rows"] == 2
    assert bill["layer_query_rows"] == bill["layer_kv_writes"] == [2] * runner.layers
    for layer, (k, v) in enumerate(owner.backend.bank.buffers):
        pool_k, pool_v = runner.token_to_kv_pool.get_kv_buffer(layer)
        rest = [r for r in range(96) if r not in call.rows]
        slots = torch.tensor([probe_slots[r] for r in rest])
        assert torch.equal(pool_k[slots], k[0].transpose(0, 1)[rest])
        assert torch.equal(pool_v[slots], v[0].transpose(0, 1)[rest])


def test_run_compares_logits_to_batch_device_not_runner_device_string():
    logits = torch.zeros((2, 17))
    fake = SimpleNamespace(
        vocab=17, device="cuda",
        runner=SimpleNamespace(
            forward=lambda batch: (SimpleNamespace(full_logits=logits), False)),
    )
    batch = SimpleNamespace(input_ids=torch.zeros(2, dtype=torch.long))
    assert module.SglangStockForward._run(fake, batch, [1, 2]) is logits

    meta_batch = SimpleNamespace(
        input_ids=torch.empty(2, dtype=torch.long, device="meta"))
    with pytest.raises(module.SglangStockW2Unsupported, match="device"):
        module.SglangStockForward._run(fake, meta_batch, [1, 2])

    no_full = SimpleNamespace(
        vocab=17, device=torch.device("cpu"),
        runner=SimpleNamespace(forward=lambda batch: (SimpleNamespace(
            full_logits=None, next_token_logits=torch.zeros((1, 17))), False)),
    )
    with pytest.raises(module.SglangStockW2Unsupported, match="full-logits"):
        module.SglangStockForward._run(no_full, batch, [1, 2])


def test_forward_prefill_tolerates_cache_without_present():
    class NoPresent:
        def update(self, k, v, layer, cache_kwargs=None):
            return k, v

    def prefill(ids, positions, visible, cache):
        for layer in range(2):
            cache.update(torch.zeros(1, 1, len(ids), 1),
                         torch.zeros(1, 1, len(ids), 1), layer)
        return torch.zeros(1, len(ids), 17)

    fake = SimpleNamespace(
        _sg_forward=SimpleNamespace(layers=2, prefill=prefill),
        pending=None, calls=[],
    )
    cache = NoPresent()
    out = module.SglangStockW2._forward(
        fake,
        ids=torch.tensor([[1, 2, 3]]),
        positions=torch.tensor([[0, 1, 2]]),
        mask=torch.ones(1, 1, 3),
        cache=cache,
        phase="prefill",
    )
    assert out.logits.shape == (1, 3, 17)
    assert out.past_key_values is cache


def test_transformers_style_runner_and_unobserved_mode_are_rejected():
    with pytest.raises(module.SglangStockW2Unsupported, match="ModelRunner"):
        module.SglangStockW2(
            SimpleNamespace(model=object()), [1, 2, 3], cap=8,
            mask_id=99, eos_ids=[7], seed=1,
        )
    with pytest.raises(module.SglangStockW2Unsupported, match="observe=True"):
        module.SglangStockW2(
            FakeRunner(), [1, 2, 3], cap=8, mask_id=99, eos_ids=[7],
            seed=1, observe=False,
        )


def test_constructor_allocates_stock_canvas_and_close_restores_lease(monkeypatch):
    runner = FakeRunner()
    monkeypatch.setattr(module.flow2, "source_directory", lambda *a, **k: None)
    monkeypatch.setattr(module.flow2.StockW2, "_build", lambda self: None)
    mother = module.SglangStockW2(
        runner, [1, 2, 3], cap=64, mask_id=99, eos_ids=[7], seed=1,
    )
    try:
        assert len(mother._sg_live.slots) == 96 + 64
        assert mother._sg_forward.physical_end == 96
        assert mother._sg_forward.slots == tuple(mother._sg_live.slots)
    finally:
        mother.close()
    assert mother._sg_driver.available() == mother._sg_before


def test_check_mode_needs_no_cuda_or_checkpoint_load(monkeypatch, capsys, tmp_path):
    frozen = dict(entries=[], ordered_ids_sha256="input", config_sha256="config")
    monkeypatch.setattr(module.atlas, "frozen_inputs", lambda *a: (
        SimpleNamespace(all_special_ids=[]), [], frozen))
    monkeypatch.setattr(module.flow2, "source_directory", lambda *a: tmp_path)
    runner_module = import_module("tools.mixedq_llada_runner")
    protocol_module = import_module("experiments.sdar-serving.atlas_sampler_backend")
    monkeypatch.setattr(protocol_module, "checkpoint_protocol",
                        lambda *a: dict(mask_id=99, eos_ids=[7]))
    monkeypatch.setattr(runner_module, "check_checkout", lambda *a, **k: tmp_path)
    assert module.main([
        "--original", str(tmp_path / "o"), "--extension", str(tmp_path / "e"),
        "--checkpoint", str(tmp_path / "c"), "--checkout", str(tmp_path / "k"),
        "--mode", "check",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "checked" and report["gpu_executed"] is False
    assert report["scan_policy"] == "side_probes"

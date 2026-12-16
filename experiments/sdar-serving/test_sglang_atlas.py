"""CPU contract tests; no model load, CUDA context or GPU lease."""
from importlib import import_module
import json
import subprocess
from types import SimpleNamespace

import pytest
import torch

from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.methods.t2t.unified_rows import Block
from bdlm_serving.runtime.mixedq_llada_v1 import _ordinary_head_choice
from bdlm_serving.runtime.mixedq_request import RequestSpec


atlas = import_module("experiments.sdar-serving.atlas_sampler")
adapter = import_module("experiments.sdar-serving.sglang_atlas")
backend = import_module("experiments.sdar-serving.sglang_atlas_backend")
audit_module = import_module("experiments.sdar-serving.sglang_atlas_audit")


def test_stock_w2_cannot_be_relabelled_as_a_sglang_probe():
    adapter.require_paths(("native", "uniform"))
    with pytest.raises(adapter.StockW2Unavailable, match="physical64"):
        adapter.require_paths(("native", "flow2", "uniform"))


def test_q8_old_sdar_is_a_negative_control_for_frozen_ordinary():
    state = object.__new__(backend.SglangAtlasRequest)
    state.ids = [42] * 8 + [151669] * 24
    state.mask_id = 151669
    state.head, state.origin, state.end, state.physical_end = 0, 0, 32, 32
    state.done, state.opened, state.gate = False, set(), None
    state.dirty = set()
    state.backend = SimpleNamespace(bank=SimpleNamespace(initialized=set(range(16))))
    old_rows = state._plan(8)
    block = Block(0, 32, frozenset(range(8, 32)),
                  frozenset(), frozenset(range(16)))
    frozen = _ordinary_head_choice(8, block, Law(1, 8))
    assert old_rows == tuple(range(16, 24))
    assert frozen.rows == tuple(range(7, 15))
    assert old_rows != frozen.rows
    state = backend.frozen_request(state)
    rows, sampled = state._call_plan(8)
    assert rows == frozen.rows
    assert sampled == tuple(range(8, 15))


def test_frozen_probe_requires_shared_controller(monkeypatch):
    monkeypatch.delattr(atlas, "FrozenAtlasRequest", raising=False)
    with pytest.raises(RuntimeError, match="FrozenAtlasRequest"):
        backend.frozen_request(SimpleNamespace())


class FakeDriver:
    def __init__(self):
        self.k = torch.zeros((4, 2))
        self.v = torch.zeros((4, 2))
        self.runner = SimpleNamespace(
            device="cpu",
            token_to_kv_pool=SimpleNamespace(
                get_kv_buffer=lambda layer: (self.k, self.v),
            ),
        )
        self.layers, self.vocab, self.physical_forwards = 1, 32, 0
        self.backend = "fake_paid_forward"

    def forward(self, jobs, *, selected):
        live, rows, end, _ = jobs[0]
        assert selected[0][0] is live
        assert selected[0][1].requested_q == self.expected_grant
        assert live.state.backend.owner is live.state.controller
        self.physical_forwards += 1
        self.k[live.slots[rows[0]]] = live.state.ids[rows[0]]
        self.v[live.slots[rows[0]]] = self.physical_forwards
        live.kv_ids = [live.state.ids[0], live.state.ids[rows[0]]]
        plan = SimpleNamespace(
            flat_size=len(rows),
            request_order_positions=rows,
            request_qo_indptr=(0, len(rows)),
        )
        return torch.zeros(len(rows), self.vocab), plan


def test_fork_restores_kv_rng_and_token_versions_between_probes():
    driver = FakeDriver()
    state = SimpleNamespace(spec=SimpleNamespace(request_id="r"),
                            version=0, ids=[5, 9])
    live = SimpleNamespace(state=state, slots=[0, 1, 2, 3],
                           kv_ids=[5, None])
    owner = SimpleNamespace(
        ids=[5, 9], mask_id=151669, dirty=set(),
        backend=SimpleNamespace(bank=SimpleNamespace(initialized={0})),
    )
    base = backend.SglangAtlasBackend(driver, live, owner, seed=321)
    base.bank.initialized.add(0)
    left, right = base.fork(), base.fork()
    driver.expected_grant = 4
    left.offer = right.offer = 4
    left.owner = SimpleNamespace(ids=[5, 11], mask_id=151669, dirty=set())
    right.owner = SimpleNamespace(ids=[5, 12], mask_id=151669, dirty=set())
    state.ids = left.owner.ids
    left.project((1,), (11,), {0, 1}, 2, "denoise")
    assert left.kv_ids == [5, 11]
    state.ids = right.owner.ids
    right.project((1,), (12,), {0, 1}, 2, "denoise")
    assert right.kv_ids == [5, 12]
    assert right.saved[0][1].tolist() == [12, 12]
    assert left.saved[0][1].tolist() == [11, 11]
    assert torch.equal(left.generator.get_state(), right.generator.get_state())
    state.ids = left.owner.ids
    left.project((1,), (11,), {0, 1}, 2, "validation")
    assert driver.k[1].tolist() == [11, 11]
    assert live.kv_ids == [5, 11]
    assert right.kv_ids == [5, 12]


def test_native_prompt_only_pays_complete_blocks_and_frozen_fork_pays_suffix():
    spec = RequestSpec("r", tuple(range(1, 46)), 32, 512)
    state = backend.AtlasServingRequest(spec, 4, "cpu")
    assert state.prefill_end == 32
    assert state.cached_end == 0
    state.finish_prefill(32)
    mother = state.controller
    assert type(mother) is atlas.AtlasRequest
    assert mother.head == 32
    assert mother.prefill["Q"] == 32
    assert mother.backend.bank.initialized == set(range(32))

    class ForkBackend:
        def __init__(self, bank):
            self.bank = bank
            self.offer = None
            self.prompt_suffix = None
            self.paid = []

        def fork(self):
            return type(self)(SimpleNamespace(
                capacity=self.bank.capacity,
                initialized=set(self.bank.initialized),
            ))

        def project(self, rows, inputs, clean, end, phase):
            assert self.offer == 32
            self.bank.initialized.update(rows)
            self.paid.append((tuple(rows), tuple(inputs), set(clean), end, phase))
            return None, dict(F=1, Q=len(rows), grant_q=self.offer, phase=phase)

    mother.__class__ = backend.SglangAtlasRequest
    mother.backend = ForkBackend(mother.backend.bank)
    candidate = backend.frozen_request(mother.fork())
    assert candidate.frozen_mixedq
    assert candidate.backend.paid == [(
        tuple(range(32, 45)), spec.prompt_ids[32:],
        set(range(45)), 45, "prompt_suffix",
    )]
    assert candidate.backend.prompt_suffix["Q"] == 13
    assert candidate.backend.bank.initialized == set(range(45))
    assert mother.backend.bank.initialized == set(range(32))
    assert mother.backend.paid == []


def test_actual_partial_rows_keep_legal_grant_and_physical_bill():
    driver = FakeDriver()
    driver.expected_grant = 32
    state = SimpleNamespace(spec=SimpleNamespace(request_id="r"),
                            version=0, ids=list(range(4)))
    live = SimpleNamespace(state=state, slots=[0, 1, 2, 3],
                           kv_ids=[0, None])
    owner = SimpleNamespace(ids=[0, 1, 2, 3], mask_id=151669, dirty=set(),
                            backend=SimpleNamespace(bank=SimpleNamespace(initialized={0})))
    paid = backend.SglangAtlasBackend(driver, live, owner, seed=1)
    paid.offer = 32
    _, bill = paid.project((1,), (1,), {0, 1}, 2, "denoise")
    assert (bill["grant_q"], bill["Q"]) == (32, 1)


def test_uniform_shadow_gate_pays_its_own_q32_grant():
    spec = RequestSpec("r", tuple(range(1, 33)), 32, 512)
    state = backend.AtlasServingRequest(spec, 4, "cpu")
    state.finish_prefill(32)
    mother = state.controller
    mother.__class__ = backend.SglangAtlasRequest

    class GateBackend:
        def __init__(self, bank):
            self.bank = bank
            self.offer = None
            self.prompt_suffix = None
            self.owner = None
            self.calls = []

        def fork(self):
            return type(self)(SimpleNamespace(
                capacity=self.bank.capacity,
                initialized=set(self.bank.initialized),
            ))

        def project(self, rows, inputs, clean, end, phase):
            assert self.offer == 32
            assert tuple(rows) == tuple(range(32, 64))
            assert phase == "gate_observation"
            self.calls.append((phase, len(rows), self.offer))
            return torch.zeros((1, len(rows), 4)), dict(F=1, Q=len(rows), grant_q=self.offer)

        def sample(self, logits):
            shape = logits.shape[:-1]
            return torch.zeros(shape, dtype=torch.long), torch.ones(shape)

    mother.backend = GateBackend(mother.backend.bank)
    uniform = backend.frozen_request(mother.fork())
    gate = uniform.shadow_gate()
    assert gate["F"] == 1 and gate["Q"] == 32
    assert gate["source"] == "shadow_pre_mother"
    assert uniform.backend.offer is None
    assert uniform.backend.calls == []


def test_scoped_gpu_roster_retries_but_never_assumes_empty(monkeypatch):
    guard = adapter.guard
    calls = []

    def query(command, *, text, timeout):
        calls.append((command, timeout))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        return f"{guard.UUID[4]}, 123\n"

    monkeypatch.setattr(guard.subprocess, "check_output", query)
    assert guard.scoped_compute_pids(guard.UUID[4]) == [123]
    assert len(calls) == 2
    assert calls[0][0][1:3] == ["-i", guard.UUID[4]]
    assert calls[0][1] == 30

    monkeypatch.setattr(guard.subprocess, "check_output",
                        lambda command, *, text, timeout: "unknown, 123\n")
    with pytest.raises(ValueError, match="invalid GPU process roster"):
        guard.scoped_compute_pids(guard.UUID[4])


def test_frozen_fork_free_retires_clean_cap_without_native_padding_debt():
    spec = RequestSpec("r", tuple(range(1, 82)), 32, 512)
    state = backend.AtlasServingRequest(spec, 7, "cpu")
    state.finish_prefill(64)
    mother = state.controller
    mother.__class__ = backend.SglangAtlasRequest
    mother.head = 576
    mother.ids[81:593] = [7] * 512
    mother.dirty = set(range(593, 608))
    mother.events = [dict(F=1, Q=32)]

    class BankBackend:
        def __init__(self):
            self.bank = SimpleNamespace(capacity=608, initialized=set(range(608)))
            self.generator = torch.Generator().manual_seed(7)
            self.offer = None
            self.prompt_suffix = None
            self.calls = []

        def fork(self):
            other = type(self)()
            other.generator.set_state(self.generator.get_state().clone())
            return other

        def project(self, *args):
            raise AssertionError("a clean frozen cap must retire without a forward")

    mother.backend = BankBackend()
    snapshot = mother.snapshot()
    scan = adapter.scan_frozen(mother)
    assert scan["arms"] == []
    assert scan["frozen_done"]
    assert scan["free_retired"] == [576]
    assert scan["padding_dirty_ignored"] == tuple(range(593, 608))
    normalized = scan["normalized_probe_state"]
    assert normalized["head"] == 576
    assert (normalized["M"], normalized["U"], normalized["D"], normalized["valid"]) == (
        0, 0, 0, 17)
    assert normalized["menu"] == ()
    assert mother.snapshot() == snapshot
    assert mother.dirty == set(range(593, 608))


def test_audit_attributes_probe_to_normalized_head_without_rewriting(tmp_path):
    root = tmp_path / "shard"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({
        "schema": "sdar-sglang-atlas-qualification-v1",
        "inputs": {"ordered_ids_sha256": "same"},
        "code_sha256": {"sglang_atlas.py": "revision"},
        "completed_trajectories": [[3, "native"]],
    }))
    raw = [
        {
            "kind": "decision",
            "state": {"head": 32, "menu": [4], "M": 0, "U": 0, "D": 0},
            "normalized_probe_state": {"head": 64, "menu": [4], "M": 32,
                                       "U": 32, "D": 0},
            "scan": [{
                "offer": 4, "head_before": 64, "probe_target_head": 64,
                "rows": [64, 65, 66, 67], "updates": [[64, 151669, 1]],
                "M2T": 1, "m2t_by_block": {"2": 1},
            }],
        },
        {"kind": "summary", "status": "complete"},
    ]
    target = root / "003-native.jsonl"
    target.write_text("\n".join(json.dumps(r) for r in raw) + "\n")
    before = target.read_bytes()
    assert audit_module.audit([root])["trajectories"] == 1
    assert target.read_bytes() == before
    raw[0]["normalized_probe_state"]["head"] = 32
    target.write_text("\n".join(json.dumps(r) for r in raw) + "\n")
    with pytest.raises(ValueError, match="probe head changed"):
        audit_module.audit([root])


def test_scan_targets_new_head_after_free_retiring_clean_old_head():
    spec = RequestSpec("r", tuple(range(1, 33)), 32, 512)
    state = backend.AtlasServingRequest(spec, 7, "cpu")
    state.finish_prefill(32)
    mother = state.controller
    mother.__class__ = backend.SglangAtlasRequest
    mother.ids[32:64] = [7] * 32
    mother.events = [dict(F=1, Q=32)]

    class ProbeBackend:
        def __init__(self):
            self.bank = SimpleNamespace(capacity=544, initialized=set(range(64)))
            self.generator = torch.Generator().manual_seed(7)
            self.owner = None
            self.offer = None
            self.prompt_suffix = None
            self.padding_dirty_ignored = ()
            self.calls = []

        def fork(self):
            other = type(self)()
            other.bank.initialized = set(self.bank.initialized)
            other.generator.set_state(self.generator.get_state().clone())
            return other

        def project(self, rows, inputs, clean, end, phase):
            assert self.offer in (4, 8, 16, 32)
            assert rows[0] >= 64
            self.bank.initialized.update(rows)
            return torch.zeros((1, len(rows), 10)), dict(
                F=1, Q=len(rows), grant_q=self.offer, rows=list(rows),
                visible_kv=end, phase=phase,
            )

        def sample(self, logits):
            shape = logits.shape[:-1]
            return torch.ones(shape, dtype=torch.long), torch.ones(shape)

    mother.backend = ProbeBackend()
    before = mother.snapshot()
    scan = adapter.scan_frozen(mother)
    normalized = scan["normalized_probe_state"]
    assert before["head"] == 32
    assert scan["free_retired"] == [32]
    assert normalized["head"] == 64
    assert (normalized["M"], normalized["U"], normalized["D"]) == (32, 32, 0)
    assert [arm["offer"] for arm in scan["arms"]] == list(normalized["menu"])
    assert all(arm["probe_target_head"] == 64 for arm in scan["arms"])
    assert all(set(arm["m2t_by_block"]) == {"2"} for arm in scan["arms"])
    assert mother.snapshot() == before

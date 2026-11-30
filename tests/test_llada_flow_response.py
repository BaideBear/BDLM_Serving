"""CPU contract tests for the Response90 W2 source bridge."""
import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.t2t.serving_slots.response90 import llada_flow_mother as flow
from experiments.t2t.serving_slots.response90.block_tape import BlockReplay, BlockTape
from experiments.t2t.serving_slots.response90.llada_probe_round import _plan


@pytest.fixture
def state(monkeypatch):
    def copy_bank(model, legacy, capacity):
        bank = SimpleNamespace(buffers=[(k.clone(), v.clone()) for k, v in legacy])
        return SimpleNamespace(bank=bank), bank

    monkeypatch.setattr(flow, "_bank_with_prefix", copy_bank)
    kv = torch.arange(2 * 2 * 128, dtype=torch.float32).reshape(2, 2, 1, 1, 128, 1)

    def make(*, tail=False, end=96, paid=64, finished=()):
        before = [7]*32 + [0]*96
        ids = before.copy()
        ids[34] = 8
        return flow._bridge(None, ids, kv, origin=32, end=end, head=32, tail=tail,
                            paid_ids=dict(enumerate(before[:paid])), mask=0, eos=99,
                            source_finished=finished)

    return make, kv


def test_source_kv_bytes_are_copied_and_ghost_slot_does_not_become_resident(state):
    make, bank = state
    req = make(tail=True)
    k, v = req.backend.bank.buffers[1]
    assert torch.equal(k, bank[1, 0, :, :, :64])
    assert torch.equal(v, bank[1, 1, :, :, :64])
    k.zero_()
    assert bank[1, 0, :, :, :64].count_nonzero() > 0
    assert req.initialized == set(range(64))
    assert req.dirty == {34}
    menu, why, post = flow._menu(req, None)
    assert menu == [4, 8, 16, 32, 64] and why == "2b_resident"
    assert post["head"]["D"] == 1
    assert post["successor"]["U"] == 32 and post["successor"]["D"] == 0


def test_gate_is_bound_to_its_own_head(state):
    make, _ = state
    req = make()
    assert flow._menu(req, dict(block_start=0, fired=True))[0] == [4, 8, 16, 32]
    assert flow._menu(req, dict(block_start=32, fired=False))[0] == [4, 8, 16, 32]
    assert flow._menu(req, dict(block_start=32, fired=True))[0] == [4, 8, 16, 32, 64]


def test_block_tape_keeps_prompt_prefix_and_skips_padding():
    tape, replay = BlockTape(0), BlockReplay(0)
    ids = list(range(1, 97))
    args = dict(origin=37, end=71, head=32, dirty={40}, initialized=set(range(64)))
    packets = flow._capture_blocks(tape, ids, tail=False, **args)
    assert packets.keys() == {"head"}
    start, tokens, flags = replay.read(packets["head"])
    assert start == 32 and tokens == tuple(ids[32:64])
    assert flags == (None, 1 << 8, (1 << 32) - (1 << 5), (1 << 32) - 1)
    packets = flow._capture_blocks(tape, ids, tail=True, **args)
    assert packets["head"] == "="
    assert replay.read(packets["head"]) == (start, tokens, flags)
    assert replay.read(packets["tail"], "tail") == (64, tuple(ids[64:71]), (None, 0, 127, 0))


def test_joint_clips_cap_and_never_samples_locally_finished_tail(state):
    make, _ = state
    req = make(tail=True, end=76, paid=76, finished=(64,))
    req.allow_joint = True
    req.q = 64
    req._call = lambda rows, sampled, phase, **kw: (rows, sampled, phase, kw)
    rows, sampled, phase, info = req._step(64)
    assert rows == tuple(range(32, 76)) and len(rows) == 44
    assert max(sampled) < 64 and info["tail_rows"] == tuple(range(64, 76))
    assert phase == "dense_joint" and req.resampled_blocks == {64}


def test_packed_scan_audit_rejects_writes_into_parked_successor(state):
    make, _ = state
    req = make(tail=True)
    arms = [dict(offer=4, Q=1, F=1, group_id=0, actual_rows=[64], sampled_rows=[64],
                 updates=[(64, 0, 1)])]
    group = dict(group_id=0, lanes=[4], lane_widths=[1], physical_F=1,
                 useful_rows=1, physical_rows=1, padding_rows=0)
    with pytest.raises(RuntimeError, match="parked successor"):
        flow._audit_scan(req, [4], arms, group)


def test_mask_free_anchor_has_a_paid_head_recheck(state):
    make, _ = state
    req = make(tail=True)
    req.ids[32:64] = [7]*32
    req.dirty = {62, 64}
    req.q = 4
    req._call = lambda rows, sampled, phase, **kw: (rows, sampled, phase)
    assert req._step(4) == ((32, 33, 34, 62), (32, 33, 34, 62), "refresh")


def test_hash_gate_rejects_changed_upstream():
    with pytest.raises(RuntimeError, match="not the archived"):
        flow._instrument(b"def incompatible(): pass", None, None)


@pytest.fixture
def pinned_source(monkeypatch):
    if os.environ.get("FLOWBLOCK_TEST_SOURCE"):
        root = Path(os.environ["FLOWBLOCK_TEST_SOURCE"])
        monkeypatch.setattr(flow.control, "control_directory", lambda name: root)
    else:
        try:
            root = flow.control.control_directory("FlowBlock")
        except FileNotFoundError:
            pytest.skip("locked FlowBlock submodule not initialized")
    return root/"flowblock_packed.py"


def test_pinned_ast_callbacks_are_inside_original_loop(pinned_source):
    from inspect import unwrap
    from dis import get_instructions

    name = "flowblock_joint_generate_packed"
    src = flow.control.extract(pinned_source, [name], dict(torch=torch))
    original = getattr(src, name)
    bound = flow._instrument(pinned_source.read_bytes(), original, SimpleNamespace())
    ops = [s.argval for s in get_instructions(unwrap(bound)) if s.opname in
           ("LOAD_ATTR", "LOAD_METHOD", "LOAD_FAST")]
    assert ops.index("_response_before") < ops.index("_packed_kv_writeback")
    assert ops.index("_packed_kv_writeback") < ops.index("_response_after")


def test_pinned_w2_cpu_observation_preserves_output_and_billing(pinned_source, state, monkeypatch):
    from bdlm_serving.runtime.batch import DirectModelFacade

    class Deterministic:
        device = torch.device("cpu")
        model = SimpleNamespace(layers=[None],
                                word_embeddings=lambda t: t.float().unsqueeze(-1))

        def __call__(self, input_ids=None, *, inputs_embeds=None, position_ids,
                     past_key_values, **kwargs):
            pos = position_ids.float()[:, None, :, None]
            past_key_values.update(pos, -pos, 0)
            ids = torch.where(position_ids >= 80, 9, 7)
            logits = torch.nn.functional.one_hot(ids, 10).float()
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

        def _sample_with_temperature_topk_topp(self, logits, **kwargs):
            return logits.argmax(-1), logits.max(-1).values

    model = Deterministic()
    prompt = [1]*37
    ids = torch.tensor([prompt])

    def writer():
        facade = DirectModelFacade(SimpleNamespace(model=model, kind="llada21"), "cpu", 41)
        return facade, flow.control.FlowBlockControl(facade, 2, 0, 9, flow.PROFILE)

    _, stock = writer()
    ref, ref_bill, ref_extra = stock.run(ids, flow.CAP)
    facade, observed = writer()
    receipt = []
    order = []

    class MeasuredTape(BlockTape):
        def capture(self, start, ids, **kwargs):
            order.append(("capture", kwargs["role"]))
            return super().capture(start, ids, **kwargs)

    def scan(req, menu, special):
        order.append(("scan", tuple(menu)))
        arms = []
        for q in menu:
            fork = copy(req)
            fork.q = q
            rows = list(_plan(fork, refresh=False)["rows"])
            arms.append(dict(offer=q, Q=len(rows), actual_rows=rows, sampled_rows=[],
                             updates=[], F=1, group_id=0,
                             phase="dense_joint" if q == 64 else "ordinary"))
        widths = [arm["Q"] for arm in arms]
        physical = max(widths)*len(menu)
        return arms, dict(group_id=0, lanes=menu, lane_widths=widths, physical_F=1,
                          useful_rows=sum(widths), physical_rows=physical,
                          padding_rows=physical-sum(widths))

    obs = flow._Observer(observed, facade, model, dict(index=0), prompt,
                         lambda kind, **kw: receipt.append(kw), {0, 9}, 0, 9,
                         tape=MeasuredTape(0))
    monkeypatch.setattr(flow, "scan_menu", scan)
    observed.generate = flow._instrument(pinned_source.read_bytes(), observed.generate, observed.owner)
    check, bill, extra = observed.run(ids, flow.CAP)
    assert torch.equal(check, ref)
    assert bill[1:] == ref_bill[1:] and extra["official_metrics"] == ref_extra["official_metrics"]
    assert obs.decisions == len(receipt) == len(bill)-1
    assert receipt[0]["menu"] == [4, 8, 16, 32, 64]
    assert receipt[0]["state"]["successor"]["U"] == 32
    replay = BlockReplay(0)
    expected_order = []
    for row in receipt[:-1]:
        packets = row["block_tape"]
        assert ("tail" in packets) == row["state"]["succ_resident"]
        expected_order.extend(("capture", role) for role in packets)
        expected_order.append(("scan", tuple(row["menu"])))
        group, = row["shared_physical_calls"]
        assert group["physical_F"] == 1 and group["lanes"] == row["menu"]
        assert group["lane_widths"] == [arm["Q"] for arm in row["scan"]]
        for role, packet in packets.items():
            start, tokens, (accepted, dirty, eligible, initialized) = replay.read(packet, role)
            st = row["state"]["head" if role == "head" else "successor"]
            assert start == st["start"] and accepted is None
            assert eligible.bit_count() == st["size"]
            assert (dirty & eligible).bit_count() == st["D"]
            assert (eligible & ~initialized).bit_count() == st["U"]
            assert sum(t == 0 for i, t in enumerate(tokens) if eligible & (1 << i)) == st["M"]
    assert order == expected_order
    first = BlockReplay(0)
    assert first.read(receipt[0]["block_tape"]["head"])[:2] == (32, (1,)*5 + (7,)*27)
    assert first.read(receipt[0]["block_tape"]["tail"], "tail") == (64, (0,)*32,
                                                                   (None, 0, (1 << 32)-1, 0))
    assert any(row.get("state", {}).get("head", {}).get("start") == 64 and row["gate"] is None
               for row in receipt)
    assert receipt[-1]["terminal"] and not receipt[-1]["scan"] and "block_tape" not in receipt[-1]
    assert "shared_physical_calls" not in receipt[-1]
    assert all(row["mother"]["F"] == 1 and row["mother"]["Q"] == 64 for row in receipt)

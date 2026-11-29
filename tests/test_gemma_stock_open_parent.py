"""CPU wiring tests, not a Gemma inference qualification."""
from hashlib import sha256
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from bdlm_serving.evaluation import scoring
from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.ordered_p import gemma_q32_mother as mother
from experiments.t2t.serving_slots.ordered_p import gemma_stock_open_parent as parent
from experiments.t2t.serving_slots.ordered_p import gemma_stock_open_parent_a2_verify as gate
from experiments.t2t.serving_slots.ordered_p import gemma_stock_open_parent_zero_factor as factor


def archived_arm():
    # SHA of the function text in the sealed grid/run.py, including its final LF.
    source = inspect.getsource(parent.native.arm)
    boundary = "            yield req, notes, steps, positions, tops, enc, physical, project\n"
    assert source.count(boundary) == 1
    original = source.replace(boundary, "")
    assert sha256(original.encode()).hexdigest() == "1bdc09493ceaf2a804b4fcd459318ee0411b95b4e05f214f15d9fefc61358cfd"
    namespace = vars(parent.native).copy()
    exec(compile(original, "<sealed Q32 run.arm>", "exec"), namespace)
    return namespace["arm"]


def test_archived_sources():
    assert not inspect.isgeneratorfunction(archived_arm())
    assert parent.native.EOS == {1, 50, 106} and parent.native.install is factor.install
    assert sha256(Path(factor.__file__).read_bytes()).hexdigest() == "c508aeedb567957ebfdcaa4a68b2fe54ebf16f0eaaf1418b9e4d3686d8d8a1cd"


class Surface(torch.nn.Module):
    def forward(self, *args, **kwargs):
        pass


class Model(torch.nn.Module):
    """Exercise the production prefill/decoder/85 projection/argmax hooks on CPU."""
    def __init__(self):
        super().__init__()
        self.model = NS(encoder=Surface(), decoder=Surface())
        self.model.decoder.layers = [
            NS(self_attn=NS(q_proj=Surface(), k_proj=Surface(), v_proj=Surface() if j < 25 else None))
            for j in range(30)]
        self.ticks = 0
        self.blocks = 1

    def forward(self, positions, ids):
        self.ticks += 1
        pos = torch.tensor([positions])
        self.model.decoder(decoder_position_ids=pos, decoder_input_ids=pos)
        for layer in self.model.decoder.layers:
            for site in vars(layer.self_attn).values():
                if site is not None:
                    site(pos.unsqueeze(-1))
        return NS(logits=torch.nn.functional.one_hot(torch.tensor([ids]), num_classes=12))


class Request:
    """Script model behavior only. The archived arm owns hooks, seeding and accounting."""
    def __init__(self, model, data, *, seed, q, early):
        assert torch.initial_seed() == seed and torch.is_inference_mode_enabled() and early and q == 32
        self.early, self.fixed_q, self.fuse_first_verify = early, q, True
        self.reuse_paid_masks, self.ablation, self.prefix_order, self.top_gate = False, "00", "right", "off"
        self.rebuild, self.tail, self.stop_observer = False, None, None
        self.status, self.tokens, self.law = "ready", [], Law(1, 8)
        self.rows = NS(dirty=set())
        self.head = NS(ordinal=0, rows=self.rows, can_sample=True, sampler=NS())
        self.tick = self.cursor = 0
        self.origin = data["input_ids"].shape[-1]
        self.model = model
        model.model.encoder(input_ids=data["input_ids"], position_ids=torch.arange(self.origin)[None, :])

    def step(self):
        assert self.law == self.rows.law == Law(1, 4)
        route = "drain" if self.tick == 0 else ("verify" if self.cursor else "verify_paid")
        start = self.origin + 256*self.head.ordinal + self.cursor
        width = 1 if route == "drain" else 32
        # Drive the real disabled factor, which delegates to this request's _apply.
        return self._apply([self.head], list(range(start, start+width)), [], [], [], 32, route)

    def _apply(self, states, pos, sample, prefix, cold, offer, route):
        ordinal, start = self.head.ordinal, self.cursor
        width = len(pos)
        verify = route != "drain"
        eos = verify and ordinal == self.model.blocks-1
        ids = [9]*width
        if eos:
            ids[2] = 1
        self.model(pos, ids)
        self.cursor += width if verify else 0
        encoded = self.cursor == 256 and not eos
        if encoded:
            self.tokens.extend([9]*256)
            base = self.origin + ordinal*256
            self.model.model.encoder(input_ids=torch.tensor([[9]*256]), position_ids=torch.arange(base, base+256)[None, :])
            self.head.ordinal += 1
            self.cursor = 0
        elif eos:
            self.tokens.extend(ids[:3])
            self.status = "done"
        part = dict(phase="verify" if verify else "drain", ordinal=ordinal, rows=list(range(start, start+width)),
                    admitted=[], revoked=[], input_changed=[], age_before=0, age_after=0)
        event = dict(tick=self.tick, offer=offer, ordinal=ordinal, route=route, positions=pos, q=width,
                     parts=[part], opened=None, promoted=None, sampled_absolute=[], written_absolute=[],
                     dirty_before_absolute=[], dirty_after_absolute=[], encoded=encoded, decoder_F=1,
                     decoder_Q=width, encoder_F=int(encoded), encoder_Q=256*int(encoded))
        if eos:
            event["verified_eos_end"] = 3
        self.tick += 1
        return event


@pytest.fixture
def case(monkeypatch):
    # No Transformers model, weights, GPU, generated tasks or network.
    slots = "experiments.t2t.serving_slots."
    monkeypatch.setitem(sys.modules, slots+"gemma_verified_eos", NS(VerifiedEOSRequest=Request, verified_end=None))
    monkeypatch.setitem(sys.modules, slots+"gemma_fixed_dual", NS(FixedFamilyRequest=None))
    monkeypatch.setattr(scoring, "score", lambda text, task: {"correct": True})
    model = Model()
    data = dict(input_ids=torch.tensor([[5, 6]]), attention_mask=torch.tensor([[1, 1]]))
    task = dict(index=0, seed=17000, dataset="fixture", task_id="fixture/0")
    proc = NS(tokenizer=NS(decode=lambda *a, **kw: "fixture", all_special_ids=[1]))
    return model, data, task, proc


@pytest.mark.parametrize("blocks", [1, 2])
def test_complete_s_matches_uninterrupted_arm_and_cpu_auditor(case, blocks):
    model, data, task, proc = case
    model.blocks = blocks
    expected_out, expected_trace = archived_arm()(model, data, task, 32, 4, False, proc, num=1)
    measured = parent.run_stock_s(*case, gpu_uuid="test-device")
    out, trace = measured["out"], measured["trace"]
    assert model.ticks == 2*out["decoder_F"]
    assert (out, trace) == (parent._wire(expected_out), parent._wire(expected_trace))
    assert out["route_F"]["drain"] == 1 and out["route_F"]["verify_paid"] == blocks
    assert out["encoder_F"] == blocks-1 and trace["steps"][-1]["verified_eos_end"] == 3
    assert len(trace["encoder"]) == blocks and out["F"] == out["decoder_F"] + blocks-1
    mother.check_tapes(out, trace)
    compared = mother.compare(dict(identity=task, gpu="test-device", out=parent._wire(expected_out),
                                   trace=parent._wire(expected_trace)), measured)
    assert compared["recorded_trajectory_equal"] and not compared["formal_authorized"]


def test_handoff_is_the_live_request_and_does_not_pay_an_extra_tick(case):
    model, *_ = case
    with parent.stock_prefix(*case) as prefix:
        req = prefix.request
        with pytest.raises(RuntimeError, match="after a stock tick"):
            prefix.handoff()
        assert prefix.step()["route"] == "drain"
        live, trace = prefix.handoff()
        assert live is req and req.status == "ready" and req.tick == model.ticks == 1
        assert trace["physical"] == [("encoder", 2), ("decoder", 1)]
        assert not model._forward_hooks and not model.model.decoder._forward_pre_hooks
        assert not torch.is_inference_mode_enabled()
        with pytest.raises(RuntimeError, match="incomplete"):
            prefix.result()
        with pytest.raises(RuntimeError, match="no longer live"):
            prefix.step()
    assert trace["steps"] is not prefix.trace["steps"]


def test_native_terminal_cannot_be_handed_off_or_billed_twice(case):
    with parent.stock_prefix(*case) as prefix:
        prefix.step()
        assert prefix.step()["route"] == "verify_paid" and prefix.complete
        with pytest.raises(RuntimeError, match="live boundary"):
            prefix.handoff()
        with pytest.raises(RuntimeError, match="no longer live"):
            prefix.step()
        assert prefix.result()[0]["output_ids"] == [9, 9, 1]


def test_model_failure_is_not_a_terminal_receipt(case, monkeypatch):
    def fail(*args):
        raise RuntimeError("test forward failure")
    model, *_ = case
    with parent.stock_prefix(*case) as prefix:
        monkeypatch.setattr(model, "forward", fail)
        with pytest.raises(RuntimeError, match="test forward failure"):
            prefix.step()
        assert not model._forward_hooks and not model.model.decoder._forward_pre_hooks
        with pytest.raises(RuntimeError, match="incomplete"):
            prefix.result()


def visibility_fixture():
    delta = dict(repeat={"head": 0., "tail": 0.}, A={"head": 1., "tail": 1.}, C={"head": 0., "tail": 1.})
    return dict(logits_max_delta=delta, max_delta_by_layer={
        test: {side: [value]*30 for side, value in data.items()} for test, data in delta.items()})


def test_one_layer_leak_rejects_even_with_equal_logits():
    c = visibility_fixture()
    assert all(gate.visibility(c).values())
    c["max_delta_by_layer"]["C"]["head"][11] = 1e-20
    flags = gate.visibility(c)
    assert [k for k, ok in flags.items() if not ok] == ["C_to_head_invariant"]


@pytest.mark.parametrize("edit", ["missing_layer", "nonfinite", "no_repeat"])
def test_incomplete_or_invalid_replay_is_not_evidence(edit):
    c = visibility_fixture()
    if edit == "missing_layer":
        c["max_delta_by_layer"]["A"]["tail"].pop()
    elif edit == "nonfinite":
        c["logits_max_delta"]["C"]["head"] = float("nan")
    else:
        del c["logits_max_delta"]["repeat"]
    with pytest.raises(ValueError):
        gate.visibility(c)


def test_prefix_digest_includes_prefill_and_only_encodes_already_paid(case):
    model = case[0]
    model.blocks = 2
    with parent.stock_prefix(*case) as prefix:
        prefix.step()
        view = parent._wire(prefix.trace)
        while not prefix.complete:
            prefix.step()
        full = parent._wire(prefix.trace)
    assert gate.prefix_digest(full, 1) == gate.prefix_digest(view, 1)
    full["physical_argmax"][0][0] += 1
    assert gate.prefix_digest(full, 1) != gate.prefix_digest(view, 1)

"""Data/contract tests only: no torch import, model inference or GPU access."""
import sys
from types import SimpleNamespace

import pytest

from experiments.t2t import serving_slots
from experiments.t2t.serving_slots.ordered_p import q128_parent_gate as gate


def row(i):
    return dict(i=i, seed=17000 + i, p=[1, 4], q=128, close=False, input_sha256="prompt",
                correct=True, N=2, F=3, decoder_F=2, encoder_F=1, decoder_Q=3,
                optional_prefix_Q=0, ids=[11, 12], projections=[[1, 2], [3]],
                tape=["tick0", "tick1"], encoder=[[[42], [0]], [[11], [1]]])


@pytest.fixture
def reference(monkeypatch):
    ref = {"rows": {str(i): dict(fields=gate.field_hashes(row(i)), source_sha256=f"sha-{i}")
                    for i in gate.PANEL}}
    monkeypatch.setattr(gate, "REFERENCE_SHA", gate.seal.digest(gate.seal.encoded(ref)))
    return ref


@pytest.mark.parametrize(("field", "change"), [
    ("encoder", [[[42], [0]], [[11], [2]]]),  # Equal E, different physical positions.
    ("encoder", [[[42], [0]], [[13], [1]]]),  # Equal E and positions, different encoder IDs.
    ("projections", [[1, 3], [2]]),          # Equal decoder F/Q, different ordered positions.
    ("ids", [12, 11]),
    ("tape", ["tick1", "tick0"]),
    ("seed", -1),
    ("input_sha256", "another-prompt"),
])
def test_exact_parity_blocks_l_on_last_case(reference, field, change):
    reports = []
    l_calls = []

    def s(i):
        return dict(row(i), **{field: change}) if i == 89 else row(i)

    with pytest.raises(ValueError, match=f"S parity failed at 89: {field}"):
        gate.qualify(reference, s, run_l=lambda: l_calls.append(1), report=reports.append)
    assert not l_calls
    assert reports[-1]["differing_fields"] == [field]
    assert not any(r["kind"] == "s-gate" for r in reports)


def test_l_requires_fresh_full_panel(reference):
    seen = []
    reports = []

    def s(i):
        seen.append(i)
        return row(i)

    with pytest.raises(ValueError, match="complete S panel"):
        gate.qualify(reference, s, indices=[0], run_l=lambda: None)
    assert not seen
    gate.qualify(reference, s, indices=[0], report=reports.append)
    assert reports[-1] == dict(kind="s-gate", status="pass", cases=1, full90=False)
    seen.clear()
    assert gate.qualify(reference, s, run_l=lambda: tuple(seen)) == gate.PANEL


def test_unsealed_reference_fails_before_s(reference):
    reference["rows"]["89"]["source_sha256"] = "tampered"
    with pytest.raises(ValueError, match="Unsealed"):
        gate.qualify(reference, lambda i: pytest.fail("S ran"), indices=[0])


def test_cpu_model_rejected_before_import():
    with pytest.raises(ValueError, match="cuda:0"):
        gate.stock(SimpleNamespace(device="cpu"), None, None, None)


def test_stock_uses_strong_loader_but_installs_disabled_factor(monkeypatch):
    law = SimpleNamespace(num=1, den=4)
    req = SimpleNamespace(prefix_order="right", shared_ordinary=False, law=law)
    notes = [dict(tick=0, prior_positions=[1, 2])]
    trace = dict(positions=[[1, 2], [3]], encoder=[([42], [0]), ([11], [1])],
                 steps=[dict(route="drain"), dict(route="verify")], notes=notes)
    expected = row(0)
    out = dict(output_ids=expected["ids"], tape=expected["tape"], input_sha256=expected["input_sha256"],
               **{k: expected[k] for k in gate.BILL})
    block = SimpleNamespace(start=0, size=256, resident=set(), dirty=set())
    calls = []

    def disabled(r, enabled, fingerprints, torch, *, dose):
        calls.append((r is req and r.shared_ordinary, enabled, fingerprints is notes, dose))

    def arm(model, data, task, q, den, enabled, proc, *, num):
        assert (q, num, den, enabled) == (128, 1, 4, True)
        strong.install(req, True, notes, None, dose=(1, 4))
        ordinary.ordinary_call(None, None, [block], frontier_width=0, law=law)
        return out, trace

    def verify(actual, normalized, q):
        assert actual is out and q == 128 and normalized["notes"] == []
        assert normalized["encoder"] == expected["encoder"]
        calls.append("verified")

    def unpatched(*args, **kwargs):
        pytest.fail("unpatched historical installer")

    ordinary = SimpleNamespace(ordinary_call=lambda *args, **kwargs: SimpleNamespace(
        rows=[0, 1], full=False, paid_dirty=[], optional_prefix=[]))
    strong = SimpleNamespace(run_arm=arm, verify_arm=verify, install=unpatched)
    monkeypatch.setitem(sys.modules, "strong128", strong)
    monkeypatch.setitem(sys.modules, "zero_factor128", SimpleNamespace(install=disabled))
    monkeypatch.setattr(serving_slots, "gemma_ordinary", ordinary, raising=False)
    actual = gate.stock(SimpleNamespace(device="cuda:0"), None, dict(index=0, seed=17000), None)
    assert calls == [(True, False, True, (1, 4)), "verified"]
    assert gate.field_hashes(actual) == gate.field_hashes(expected)
    assert strong.install is unpatched

from hashlib import sha256
import json

import pytest

from tools import response90_llada_switch as summary
from tools import response90_summary


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()


class FixturePolicy:
    """Replay double: blind uses a test salt, not the producer's hash contract."""

    def __init__(self, mode, seed):
        self.mode, self.seed = mode, seed
        self.pair = 0
        self.pending = None

    def offer(self, m, d, eos_pending):
        if self.mode.startswith("fixed"):
            return int(self.mode[5:])
        if m or eos_pending:
            return 32
        if self.pending is not None:
            q, self.pending = self.pending, None
            return q
        if self.mode == "debt":
            low = 0 < d < 16
        else:
            low = sha256(f"fixture-blind:{self.seed}:{self.pair}".encode()).digest()[0] < 128
        self.pair += 1
        q = 16 if low else 32
        self.pending = 48 - q
        return q


@pytest.fixture
def policy_module(monkeypatch):
    monkeypatch.setattr(summary, "SwitchPolicy", FixturePolicy)
    return summary


def test_policy_uses_producer_constructor(policy_module):
    seen = []

    class ProducerPolicy:
        def __init__(self, name, seed):
            seen.append((name, seed))

        def offer(self, m, d, eos):
            seen.append((m, d, eos))
            return 16

    policy_module.SwitchPolicy = ProducerPolicy
    assert summary.policy("blind", 321).offer(0, 7, False) == 16
    assert seen == [("blind", 321), (0, 7, False)]


def test_producer_policy_contract_when_available():
    try:
        debt = summary.policy("debt", 321)
    except ModuleNotFoundError as exc:
        if exc.name != "llada_switch_policy":
            raise
        pytest.skip("producer policy is not in this checkout")
    # A pending second eligible round survives both excluded state types.
    states = [(0, 1, False), (3, 1, False), (0, 2, True), (0, 15, False),
              (0, 16, False), (0, 0, False), (0, 0, False), (0, 32, False)]
    assert [debt.offer(*state) for state in states] == [16, 32, 32, 32, 32, 16, 32, 16]
    for arm, q in (("fixed16", 16), ("fixed32", 32)):
        fixed = summary.policy(arm, 321)
        assert [fixed.offer(*state) for state in states] == [q] * len(states)

    first, second = (summary.policy("blind", 321) for _ in range(2))
    offers = [first.offer(*state) for state in states]
    assert offers == [second.offer(m, 32 - d, eos) for m, d, eos in states]
    assert offers[1:3] == [32, 32]
    assert [offers[a] + offers[b] for a, b in ((0, 3), (4, 5), (6, 7))] == [48] * 3


def make_arm(i, name, seed):
    n = 3 if (i, name) == (0, "debt") else 4 if (i, name) == (1, "blind") else 2
    if i == 89 and name == "fixed32":
        ids, n, reason = [877] * 512, 512, "cap"
        states = [(1, 0, False)] * 16
        deliveries = [32] * 16
    else:
        ids = [71501] * n + [99]
        if (i, name) == (2, "debt"):
            ids[0] = 71502
        reason = "eos"
        states = [(1, 0, False), (0, 7, False), (0, 8, True), (0, 2, False), (0, 0, False)]
        deliveries = [0] * 4 + [n]
    replay = FixturePolicy(name, seed)
    steps = [[m, d, eos, replay.offer(m, d, eos), 8, dn]
             for (m, d, eos), dn in zip(states, deliveries)]
    work = sum(s[4] for s in steps)
    score = i != 0 if name != "debt" else i != 1
    return dict(steps=steps, N=n, F=len(steps), Q=work, score=score,
                ids_sha=digest(ids), reason=reason, output_ids=ids, special=[99, 98], eos_id=99)


def save(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


@pytest.fixture
def shards(tmp_path, policy_module):
    panel, _, sample_sha, _ = response90_summary.membership()
    roots = [tmp_path / "h0", tmp_path / "h4"]
    for parity, root in enumerate(roots):
        root.mkdir()
        gpu = 4 * parity
        indices = list(range(parity, 90, 2))
        save(root / "manifest.json", dict(schema=summary.RAW_SCHEMA, complete=True, gpu=gpu,
                                         tasks=indices, source=digest("revision"), samples=sample_sha,
                                         checkpoint="llada21", cap=512, uuid=summary.UUID[gpu]))
        for i in indices:
            _, ds, task_id, seed = panel[i]
            order = list(summary.ARMS[i % 4:] + summary.ARMS[:i % 4])
            save(root / f"pair-{i:02d}.json", dict(
                index=i, dataset=ds, task_id=task_id, seed=seed, gpu=gpu,
                prompt_sha=digest([101, i]), order=order,
                arms={name: make_arm(i, name, seed) for name in order},
            ))
    return roots


def test_complete_panel_summary_and_local_cli(shards, capsys):
    result = summary.run(shards)
    assert summary.main([str(p) for p in reversed(shards)]) == 0
    assert json.loads(capsys.readouterr().out) == result
    old, new, full = (result["sections"][k] for k in ("original30", "new60", "full90"))
    assert [s["arms"]["debt"]["questions"] for s in (old, new, full)] == [30, 60, 90]
    debt = old["arms"]["debt"]
    assert debt["accuracy"] == 29 / 30
    assert debt["macro_TPF"] == pytest.approx(61 / 150)
    assert (debt["N"], debt["F"], debt["Q"], debt["nominal_Q"]) == (61, 150, 1200, 4320)
    assert debt["TE"] == 61 / 1200
    assert debt["Q_per_N"] == 1200 / 61
    assert debt["nominal_mix"] == dict(q16=30, q32=120, share16=1 / 5)
    assert debt["eligible_nominal_mix"] == dict(q16=30, q32=60, share16=1 / 3)
    assert new["arms"]["fixed32"]["terminal"] == {"eos": 59, "cap": 1}
    assert new["arms"]["fixed32"]["macro_TPF"] == pytest.approx((59 * (2 / 5) + 32) / 60)
    delta = old["comparisons"]["debt_vs_blind"]
    assert delta["identical_output_ids"] == 27
    assert delta["paired_TPF"] == dict(higher=1, equal=28, lower=1)
    assert delta["score_flips"] == dict(gains=1, losses=1, gain_indices=[0], loss_indices=[1])
    assert delta["same_price"]["pooled_Q"] and delta["same_price"]["pooled_Q_per_N"]
    assert new["comparisons"]["debt_vs_blind"]["identical_output_ids"] == 60
    assert full["comparisons"]["debt_vs_blind"]["paired_TPF"] == dict(higher=1, equal=88, lower=1)
    assert "71501" not in json.dumps(result)


@pytest.mark.parametrize("debt,blind,q_same,rate_same", [
    ((95, 100), (100, 100), True, True),
    ((105, 100), (100, 100), True, True),
    ((106, 106), (100, 100), False, True),
    ((100, 94), (100, 100), True, False),
    ((100, 0), (100, 100), True, None),
])
def test_same_price_independent_and_inclusive(debt, blind, q_same, rate_same):
    result = summary.same_price(dict(zip(("Q", "N"), debt)), dict(zip(("Q", "N"), blind)))
    assert result["pooled_Q"] is q_same
    assert result["pooled_Q_per_N"] is rate_same


@pytest.mark.parametrize("updates,error", [
    ({"complete": 1}, "incomplete shard"),
    ({"gpu": 4}, "H0-even / H4-odd"),
    ({"cap": 1024}, "generation cap"),
    ({"tasks": [0, 0]}, "duplicate task"),
    ({"tasks": [0, 1]}, "H0-even / H4-odd"),
    ({"source": digest("different")}, "provenance mismatch"),
    ({"uuid": summary.UUID[4]}, "wrong physical GPU UUID"),
    ({"samples": "0" * 64}, "unregistered samples"),
])
def test_invalid_manifest(shards, updates, error):
    path = shards[0] / "manifest.json"
    save(path, {**json.loads(path.read_text()), **updates})
    with pytest.raises(ValueError, match=error):
        summary.run(shards)


@pytest.mark.parametrize("change", ["missing", "extra", "duplicate-root"])
def test_invalid_inventory(shards, change):
    if change == "missing":
        (shards[0] / "pair-00.json").unlink()
    elif change == "extra":
        save(shards[0] / "pair-01.json", {})
    else:
        shards[1] = shards[0]
    with pytest.raises(ValueError, match="pair receipts|distinct raw roots"):
        summary.run(shards)


@pytest.mark.parametrize("updates,error", [
    ({"seed": 0}, "wrong frozen task"),
    ({"task_id": "other"}, "wrong frozen task"),
    ({"gpu": False}, "wrong frozen task"),
    ({"prompt_sha": digest([101, 2])}, "duplicate prompt_sha"),
    ({"prompt_sha": "not-a-digest"}, "invalid or duplicate prompt_sha"),
    ({"order": ["fixed16"] * 4}, "order must contain each arm"),
    ({"arms": {}}, "wrong arm inventory"),
])
def test_invalid_pair(shards, updates, error):
    path = shards[0] / "pair-00.json"
    save(path, {**json.loads(path.read_text()), **updates})
    with pytest.raises(ValueError, match=error):
        summary.run(shards)


@pytest.mark.parametrize("slot,value,error", [
    (0, False, "invalid head state"),
    (1, 33, "invalid head state"),
    (2, 0, "invalid head state"),
    (3, 64, "invalid nominal offer"),
    (3, 32, "policy replay offer mismatch"),
    (4, 17, "actual_q outside"),
    (5, 1, r"N != sum\(dN\)"),
])
def test_invalid_step(shards, slot, value, error):
    path = shards[0] / "pair-00.json"
    row = json.loads(path.read_text())
    row["arms"]["debt"]["steps"][1][slot] = value
    save(path, row)
    with pytest.raises(ValueError, match=error):
        summary.run(shards)


@pytest.mark.parametrize("updates,error", [
    ({"F": 7}, "number of steps"),
    ({"Q": 43}, "Q != sum"),
    ({"score": 1}, "score must be boolean"),
    ({"ids_sha": "0" * 64}, "ids_sha mismatch"),
    ({"special": [71501, 99]}, "non-special output length"),
    ({"special": [99, 97]}, "special token IDs drift"),
    ({"reason": "cap"}, "terminal reason"),
    ({"eos_id": 98}, "terminal reason"),
    ({"output_ids": [1, 2, 3], "ids_sha": digest([1, 2, 3])}, "terminal reason"),
])
def test_invalid_arm_fails_closed(shards, capsys, updates, error):
    path = shards[0] / "pair-00.json"
    row = json.loads(path.read_text())
    row["arms"]["debt"].update(updates)
    save(path, row)
    with pytest.raises(SystemExit) as exc:
        summary.main([str(p) for p in shards])
    assert exc.value.code == 1
    output = capsys.readouterr()
    assert not output.out
    assert error in output.err

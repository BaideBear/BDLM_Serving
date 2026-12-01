"""CPU-only tests for the per-tier Q8/Q16 compact seal."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_small_formal as R
from experiments.t2t.serving_slots.ordered_p import llada_paid_eos_small_formal_seal as S

MANIFEST = ROOT / "benchmarks/frozen90/manifest.json"


def _arm(n=3, f=2, q=7):
    return dict(N=n, F=f, Q=q, correct=True, failure=None,
                ids_sha256="id", trace_sha256="tr")


def _stream(tmp_path, lane, tier, half, triggered=False, tasks=None, pay_f=None):
    manifest = json.loads(MANIFEST.read_text())
    tasks = tasks or manifest["samples"]
    indices = R.half_indices(tasks, half)
    files = {"x": "y"}
    reg = dict(kind="registration", protocol=S.PROTOCOL, lane=lane, tier=tier,
               offer=S.TIER_OFFER[tier], half=half, indices=indices,
               cases=len(indices), composition=R.composition(tasks, indices),
               p=[1, 8], thresholds=[.85, .50], cap=2048,
               samples_sha256=manifest["samples_sha256"], files=files,
               source=S.digest(files))
    start = dict(kind="start", lane=lane, gpu=S.A800_DEVICES[lane],
                 scorer="scorer", weights={"w": 1})
    entries, hashes = [reg, start], []
    for i in indices:
        ref = next(t for t in tasks if t["index"] == i)
        if triggered:
            if S.TIER_OFFER[tier] == 8:
                pay_q, base_pay_f = 10, 2
                p = _arm(3, 3, 18)
            else:
                pay_q, base_pay_f = 20, 2
                p = _arm(3, 3, 36)
            s = _arm(3, 5, 20)
            checks = dict(triggered=True, signal_F=1,
                          pay_F=base_pay_f if pay_f is None else pay_f,
                          pay_Q=pay_q, same_ids=True)
        else:
            s = p = _arm()
            checks = dict(triggered=False, signal_F=None, pay_F=0, pay_Q=0, same_ids=True)
        row = dict(index=i, task_id=ref["task_id"], dataset=ref["dataset"],
                   seed=ref["seed"], input_sha256="in", lane=lane, tier=tier,
                   offer=S.TIER_OFFER[tier], half=half, checks=checks, S=s, paid=p)
        h = S.digest(row)
        hashes.append(h)
        entries.append(dict(kind="case", hash=h, **row))
    entries.append(dict(kind="complete", lane=lane, tier=tier,
                        offer=S.TIER_OFFER[tier], half=half, cases=hashes,
                        failures=[], passed=True))
    folder = tmp_path / lane
    folder.mkdir()
    (folder / "exit").write_text("0 0\n")
    (folder / "stdout.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in entries))
    return folder


def test_q8_seal_matches_q4_field_shape(tmp_path):
    tasks = json.loads(MANIFEST.read_text())["samples"]
    _stream(tmp_path, "A0", "Q8", 0, tasks=tasks)
    _stream(tmp_path, "A1", "Q8", 1, tasks=tasks)
    doc = S.seal_tier(tmp_path, "Q8", MANIFEST)
    assert doc["protocol"] == S.PROTOCOL and doc["tier"] == "Q8" and doc["offer"] == 8
    assert doc["samples_sha256"] == json.loads(MANIFEST.read_text())["samples_sha256"]
    for cohort, cases in (("all90", 90), ("original30", 30), ("new60", 60)):
        block = doc[cohort]
        assert block["cases"] == cases
        for arm in ("S", "paid"):
            assert set(block[arm]) == {"correct", "N", "F", "Q", "macro_TPF",
                                       "decoder_TE", "failures"}
        for key in ("same_ids", "tpf_higher", "tpf_tied", "tpf_lower",
                    "S_only", "paid_only", "triggered", "pay_F", "pay_Q"):
            assert key in block
    assert doc["all90"]["same_ids"] == 90 and doc["all90"]["tpf_tied"] == 90
    assert doc["all90"]["paid"]["macro_TPF"] == 1.5
    assert doc["all90"]["paid"]["decoder_TE"] == 3 / 7
    assert set(doc["devices"]) == {"A0", "A1"}
    assert doc["receipts"]["A0"]["exit"] == "0 0"
    assert [r["index"] for r in doc["rows"]] == list(range(90))


def test_q16_triggered_seal(tmp_path):
    tasks = json.loads(MANIFEST.read_text())["samples"]
    _stream(tmp_path, "A2", "Q16", 0, triggered=True, tasks=tasks)
    _stream(tmp_path, "A3", "Q16", 1, triggered=True, tasks=tasks)
    doc = S.seal_tier(tmp_path, "Q16", MANIFEST)
    assert doc["offer"] == 16 and doc["all90"]["triggered"] == 90
    assert doc["all90"]["tpf_higher"] == 90
    assert doc["all90"]["paid"]["F"] == 90 * 3 and doc["all90"]["S"]["F"] == 90 * 5


def test_seal_rejects_bad_exit_hash_and_unpaid_settlement(tmp_path):
    tasks = json.loads(MANIFEST.read_text())["samples"]
    _stream(tmp_path, "A0", "Q8", 0, tasks=tasks)
    folder = _stream(tmp_path, "A1", "Q8", 1, tasks=tasks)
    (folder / "exit").write_text("1 0\n")
    with pytest.raises(RuntimeError, match="exit"):
        S.seal_tier(tmp_path, "Q8", MANIFEST)

    tmp2 = tmp_path / "corrupt"
    tmp2.mkdir()
    _stream(tmp2, "A0", "Q8", 0, tasks=tasks)
    folder = _stream(tmp2, "A1", "Q8", 1, tasks=tasks)
    lines = (folder / "stdout.jsonl").read_text().splitlines()
    row = json.loads(lines[2])
    row["S"]["N"] = 99  # content changes, recorded hash does not
    lines[2] = json.dumps(row)
    (folder / "stdout.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(RuntimeError, match="case hash"):
        S.seal_tier(tmp2, "Q8", MANIFEST)

    tmp3 = tmp_path / "unpaid"
    tmp3.mkdir()
    _stream(tmp3, "A2", "Q16", 0, triggered=True, tasks=tasks, pay_f=1)
    _stream(tmp3, "A3", "Q16", 1, triggered=True, tasks=tasks)
    with pytest.raises(RuntimeError, match="unpaid signal"):
        S.seal_tier(tmp3, "Q16", MANIFEST)

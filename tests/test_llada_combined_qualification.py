"""Contract tests only. Scripted projections cannot qualify a GPU or a tier."""
import copy
import json
import subprocess

import pytest

from experiments.t2t.serving_slots.ordered_p import llada_combined_qualify as v
from experiments.t2t.serving_slots.ordered_p import llada_combined_reduce as red
from experiments.t2t.serving_slots.ordered_p.llada_open32 import Law
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import FixedRequest


def event(rows, sampled, phase, q, i, dirty, edits, *, cold, dirty_after):
    head = [r for r in rows if r < 64]
    tail = [r for r in rows if r >= 64]
    n = len(rows)
    return dict(F_index=i, F=1, q=n, offer=q, lm_head_q=n, phase=phase, rows=rows, sampled=sampled,
                head_start=32, head_rows=head, tail_rows=tail, prefix=[], cold=cold, dirty_before=dirty,
                dirty_paid=sorted(set(rows) & set(dirty)), dirty_after=dirty_after, updates=edits,
                visible_kv=96, masked_kv=[], layer_physical_q=[n]*20, layer_kv_writes=[n]*20,
                expert_extra_calls=19 if head and tail else 0, discarded_debt=[], promoted=[], retired=[])


def report(trace, ids):
    return dict(F=len(trace), Q=sum(e["q"] for e in trace), trace=trace, output_ids=ids, failure=None,
                prefill_F=1, prefill_Q=32, signals=[], OPEN_F=0, OPEN_Q=0, rebuild_F=0, rebuild_Q=0)


def joint_trace():
    full = list(range(32, 96))
    initial = [(32, v.MASK, v.EOS), (65, v.MASK, 5)]
    first = event(full, full, "dense_joint", 64, 1, [], initial, cold=full, dirty_after=[32, 65])
    pay = event([32, 65], [], "paid_eos", 64, 2, [32, 65], [], cold=[], dirty_after=[])
    return [first, pay]


def test_full_and_ragged_joint_same_block_debt():
    x = joint_trace()
    assert v.physical(report(x, [v.EOS]), 32, 64, wb=True)["paid_eos_Q"] == 2
    ragged = copy.deepcopy(x[:1])
    e = ragged[0]
    for k in ("rows", "head_rows", "sampled", "cold"):
        e[k] = e[k][3:]
    e.update(updates=[], dirty_after=[], q=61, lm_head_q=61, layer_physical_q=[61]*20, layer_kv_writes=[61]*20)
    assert v.physical(dict(report(ragged, []), prefill_Q=35), 35, 64, wb=True)["dense_joint_Q"] == 61


@pytest.mark.parametrize("key,value", [
    ("rows", [32]), ("dirty_after", [65]), ("sampled", [32]), ("updates", [(65, 5, 4)]),
    ("layer_kv_writes", [1]*20), ("masked_kv", [65]), ("expert_extra_calls", 0),
])
def test_reject_false_physical_or_eos_bill(key, value):
    x = joint_trace()
    x[-1][key] = value
    with pytest.raises(ValueError):
        v.physical(report(x, [v.EOS]), 32, 64, wb=True)


def test_eos_comparison_checks_intervention_and_identical_prefix():
    x = joint_trace()
    fixed = report([x[0], dict(x[1], phase="ordinary")], [7])
    c = dict(report(x, [v.EOS]), eos_signal_F=1, eos_stop=33, eos_settle_F=1, eos_settle_Q=2)
    assert not v.eos_pair(fixed, c, 32, 64)["same_ids"]
    bad = copy.deepcopy(c)
    bad["trace"][0]["cold"] = []
    with pytest.raises(ValueError, match="pre-EOS"):
        v.eos_pair(fixed, bad, 32, 64)
    natural = report(x[:1], [v.EOS])
    untouched = dict(natural, eos_signal_F=None, eos_stop=None, eos_settle_F=0, eos_settle_Q=0)
    assert not v.eos_pair(natural, untouched, 32, 64)["triggered"]


@pytest.mark.parametrize("edit", [False, True])
def test_writeback_exposure_is_not_an_edit(edit):
    head, tail = list(range(32, 64)), list(range(64, 96))
    rows = head+tail
    first = event(rows, rows, "dense_joint", 64, 1, [], [(r, v.MASK, 1) for r in tail],
                  cold=rows, dirty_after=tail)
    writes = [(65, 1, 2)] if edit else []
    second = event(rows, rows, "dense_joint", 64, 2, tail, writes, cold=[], dirty_after=[65] if edit else [])
    counts = v.physical(report([first, second], []), 32, 64, wb=True)
    assert counts["wb_sample_rows"] == 32 and counts["wb_edits"] == int(edit)
    with pytest.raises(ValueError, match="joint sampler"):
        v.physical(report([first, second], []), 32, 64, wb=False)
    if edit:
        second["dirty_after"] = []
        with pytest.raises(ValueError, match="unpaid edit"):
            v.physical(report([first, second], []), 32, 64, wb=True)


def test_sparse_planner_is_checked_not_only_width():
    class Backend:
        def project(self, rows, ids, keys, end):
            n = len(rows)
            return dict(F=1, q=n, visible_kv=end, layer_physical_q=[n]*20, layer_kv_writes=[n]*20,
                        lm_head_q=n, expert_extra_calls=0), None

        def sample(self, logits, rows, sampled, old, mask):
            return {sampled[0]: v.EOS}
    req = FixedRequest(Backend(), [1]*32, cap=v.CAP, offer=8, mask_id=v.MASK, eos_ids=[v.EOS], law=Law(1, 8))
    req.step()
    r = report(req.records, [])
    v.physical(r, 32, 8, wb=False)
    r["trace"][0]["sampled"] = list(reversed(r["trace"][0]["sampled"]))
    with pytest.raises(ValueError, match="ordered ordinary"):
        v.physical(r, 32, 8, wb=False)


def test_registration_small_source_and_receipts(tmp_path):
    plan = [item for lane in v.GPUS for item in v.plan(lane)]
    for q in (32, 64):
        assert sorted(i for n, i in plan if n == q) == list(range(90))
    for lane in v.GPUS:
        for q, i in v.SMALL[lane]:
            old = red.historical(q)
            assert len(old["rows"]) == 90 and old["rows"][i]["lane"] == lane
    with pytest.raises(ValueError, match="missing/duplicate"):
        red.summarize_tier([dict(index=0)]*90, 64)
    (tmp_path/"A0").mkdir()
    (tmp_path/"A0"/"exit").write_text("255 0 0")
    with pytest.raises(ValueError, match="relay"):
        red.read_lane(tmp_path, "A0", {}, "")
    for lane in ("H0", "H4", "A4"):
        with pytest.raises(ValueError):
            v.plan(lane)
        command = ["bash", str(red.ROOT/"experiments/t2t/serving_slots/ordered_p/llada_combined_a.sh"),
                   "worker", "/dev/shm/llada-combined.Example", lane]
        assert subprocess.run(command).returncode != 0


def test_handoff_requires_completed_digest_chain(tmp_path):
    from experiments.t2t.serving_slots.ordered_p import llada_combined_handoff as gate
    lane, uuid = "A2", v.GPUS["A2"]
    plan = [(q, i) for i in range(45) for q in (16, 8, 4)]
    reg = dict(kind="registration", protocol="llada-fixed-small-eos-release90-v1", lane=lane,
               uuid=uuid, runner="f622dd56a64a8e885156c5add20af5b043af5a39b861bf48560879e8a4582b96",
               candidate="a8c0fd368ee589115163295f7130679aa86e26ef30b1b487656d94af87bd54a8",
               plan=plan, skip=[])
    records = [reg, dict(kind="start", uuid=uuid)]
    for q, i in plan:
        row = dict(q=q, index=i, lane=lane, uuid=uuid)
        records.append(dict(kind="case", row=row, sha256=gate.digest(row)))
    p = tmp_path/"A2.try1.log"
    def write():
        p.write_text("".join(json.dumps(r)+"\n" for r in records))
    write()
    assert not gate.check(tmp_path, lane, uuid)
    records.append(dict(kind="complete", lane=lane, cases=[r["sha256"] for r in records[2:]]))
    write()
    assert gate.check(tmp_path, lane, uuid)
    records[-1]["cases"].pop()
    write()
    with pytest.raises(ValueError, match="incomplete small"):
        gate.check(tmp_path, lane, uuid)


def test_cap_negative_cannot_count_eos(monkeypatch):
    from experiments.t2t.serving_slots.ordered_p import llada_combined_eos_witness as w, llada_joint_factor as f
    # The independent no-EOS-control geometry verifier has separate tests; exercise the terminal type gate.
    monkeypatch.setattr(f, "audit", lambda *a, **k: None)
    base = dict(trace=[{"dirty_after":[]}], output_ids=[1]*64, F=1, Q=64, failure=None,
                joint_F=1, eos_signal_F=None, eos_stop=None, eos_settle_F=0, eos_settle_Q=0)
    assert w.cap_checks({"wb":base, "combined":base})["delivered"] == 64
    base["output_ids"][-1] = v.EOS
    with pytest.raises(ValueError, match="no-EOS cap"):
        w.cap_checks({"wb":base, "combined":base})


@pytest.mark.parametrize("lane", ["A0", "A1"])
def test_revoked_launches_rejected_before_network(lane, tmp_path, monkeypatch):
    import os
    path = tmp_path/"ssh"
    path.write_text("#!/bin/sh\nexit 23\n")
    path.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path)+":"+os.environ["PATH"])
    script = str(red.ROOT/"experiments/t2t/serving_slots/ordered_p/llada_combined_a.sh")
    stage = "/dev/shm/llada-combined.Example"
    arc = "/data1/project_data/gx-erqw-20261123/results/ordered-mask-right-prefix-1130-v1/llada-combined.Example"
    for args in (["relay",stage,arc,lane], ["relay-cap",stage,arc,lane], ["worker",stage,lane],
                 ["cap-worker",stage,lane], ["preflight",stage,lane]):
        assert subprocess.run(["bash",script,*args]).returncode == 64

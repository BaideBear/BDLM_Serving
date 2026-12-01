"""CPU-only tests for the sealed Q64 successor-write inventory.

No model, checkpoint, tokenizer, scorer or GPU.  Synthetic receipts use the
same field names as ``llada_joint_fallback.py`` and the sealed H0/H4 lanes.
"""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from experiments.t2t.serving_slots.ordered_p import llada_successor_writes as audit


MASK = audit.MASK


def cross_tab_case():
    """One cold and one resident first-write path in every outcome bucket."""
    rows = list(range(4, 14))
    trace = [
        dict(F=1, phase="dense_joint", rows=rows, head_rows=[4, 5, 13],
             tail_rows=list(range(6, 13)), cold=rows, sampled=rows,
             updates=[[4, MASK, 10], [5, MASK, 11], [6, MASK, 12],
                      [7, MASK, 20], [8, MASK, 30], [9, MASK, 40],
                      [10, MASK, 50], [11, MASK, 60]]),
        dict(F=2, phase="dense_joint", rows=rows, head_rows=[4, 5, 13],
             tail_rows=list(range(6, 13)), cold=[], sampled=[13, 12],
             updates=[[12, MASK, 70]]),
        dict(F=3, phase="dense_joint", rows=rows, head_rows=[4, 5, 13],
             tail_rows=list(range(6, 13)), cold=[], sampled=[13, 7, 8, 10, 11],
             updates=[[7, 20, 13], [8, 30, 31], [10, 50, 51], [11, 60, 61]]),
        dict(F=4, phase="dense_joint", rows=rows, head_rows=[4, 5, 13],
             tail_rows=list(range(6, 13)), cold=[], sampled=[13, 8, 11],
             updates=[[8, 31, 30], [11, 61, 60]]),
    ]
    return dict(origin=4, output_ids=[10, 11, 12, 13, 30], trace=trace)


def valid_case():
    """A strict-checkable one-block receipt with no successor write."""
    rows = list(range(58, 96))
    trace = [dict(F=1, q=len(rows), phase="dense_joint", rows=rows,
                  head_rows=list(range(58, 64)), tail_rows=list(range(64, 96)),
                  head_start=32, cold=rows, sampled=[58, 59], dirty_paid=[],
                  masked_kv=[], layer_kv_writes=[len(rows)] * 20,
                  updates=[[58, MASK, 10], [59, MASK, 11]])]
    return dict(index=0, dataset="gsm8k", task_id="gsm8k/0", seed=17000,
                origin=58, input_sha256="a" * 64, output_ids=[10, 11],
                F=1, Q=len(rows), prefill_Q=58, prefill_F=1, signals=[],
                failure=None, trace=trace, N=2, correct=True,
                score={"correct": True})


def observe(case, proposal=None):
    event = case["trace"][0]
    return [dict(head=event["head_start"], rows=event["rows"],
                 sampled=event["sampled"], native_digest="b" * 64,
                 proposal=proposal)]


def test_inventory_splits_cold_resident_and_outcomes():
    found = audit.inventory(cross_tab_case())
    summary = audit.stats(found)
    assert summary["first_writes"] == 7
    assert summary["cold"]["first_writes"] == 6
    assert summary["cold"]["delivered"] == {
        "unchanged": 1, "changed_final": 1, "changed_back": 1, "total": 3}
    assert summary["cold"]["not_delivered"] == {
        "unchanged": 1, "changed_final": 1, "changed_back": 1, "total": 3}
    assert summary["resident"]["first_writes"] == 1
    assert summary["resident"]["delivered"] == {
        "unchanged": 0, "changed_final": 0, "changed_back": 0, "total": 0}
    assert summary["resident"]["not_delivered"] == {
        "unchanged": 1, "changed_final": 0, "changed_back": 0, "total": 1}


def test_strict_inventory_accepts_the_valid_receipt():
    case = valid_case()
    found = audit.inventory(case, observe=observe(case), strict=True)
    assert audit.stats(found)["first_writes"] == 0
    assert found["observe_calls"] == 1
    assert found["proposal_calls"] == 0


@pytest.mark.parametrize("mutate", [
    lambda c: c["trace"][0].update(cold=[58]),
    lambda c: c.update(Q=37),
    lambda c: c["trace"][0].update(tail_rows=list(range(65, 97))),
    lambda c: c["trace"][0]["updates"][0].__setitem__(1, 1),
    lambda c: c.update(output_ids=[10, 12]),
])
def test_strict_inventory_rejects_broken_receipts(mutate):
    case = valid_case()
    mutate(case)
    with pytest.raises(ValueError):
        audit.inventory(case, strict=True)


def test_natural_tail_write_is_recorded_when_no_proposal_was_suppressed():
    case = valid_case()
    case["trace"][0]["updates"].append([64, MASK, 99])
    found = audit.inventory(case, observe=observe(case), strict=True)
    summary = audit.stats(found)
    assert summary["first_writes"] == 1
    assert summary["cold"]["not_delivered"]["unchanged"] == 1
    assert found["tail_m2t"] == 1


def test_treatment_arm_must_not_write_a_suppressed_proposal():
    case = valid_case()
    case["trace"][0]["updates"].append([64, MASK, 99])
    with pytest.raises(ValueError):
        audit.inventory(case, observe=observe(case, [64, 99, 0.90]), strict=True)


def build_fixture(root):
    """Write four synthetic cases, two per lane, with a matching seal."""
    root = Path(root)
    n, split = 4, 2
    indices = {
        "H0": list(range(0, n, 2)),
        "H4": list(range(1, n, 2)),
    }
    references = []
    for index in range(n):
        case = valid_case()
        case.update(index=index, task_id=f"gsm8k/{index}", seed=17000 + index)
        arm = {"case": deepcopy(case), "observe": observe(case)}
        pair = dict(index=index, first_fork=None,
                    stock=deepcopy(arm), single=deepcopy(arm))
        references.append(pair)

    regs = {}
    for lane in audit.LANES:
        (root / lane).mkdir(parents=True, exist_ok=True)
        files = {}
        for index in indices[lane]:
            raw = json.dumps(references[index], sort_keys=True).encode()
            name = f"{index:02d}.json"
            (root / lane / name).write_bytes(raw)
            files[name] = sha256(raw).hexdigest()
        (root / lane / "complete.json").write_bytes(
            json.dumps({"files": files}, sort_keys=True).encode())
        registration = {
            "stack": {
                "protocol": audit.STACK_PROTOCOL,
                "gpu": f"GPU-{lane}",
                "q": audit.Q,
                "p": list(audit.P),
                "m2t": audit.THRESHOLDS[0],
                "t2t": audit.THRESHOLDS[1],
                "batch": 1,
            },
            "indices": indices[lane],
            "sources": audit.SOURCE_SHA,
            "samples": audit.SAMPLES_SHA,
            "gate": {
                "status": "pass",
                "physical_F": 1,
                "physical_Q": audit.Q,
                "projection_layers": 20,
                **{key: True for key in audit.GATE_TRUE},
            },
            "protocol": audit.PROTOCOL,
        }
        raw = json.dumps(registration, sort_keys=True).encode()
        (root / lane / "registration.json").write_bytes(raw)
        regs[lane] = sha256(raw).hexdigest()

    cases = []
    for pair in references:
        summary = {"correct": True, "N": 2, "F": 1, "Q": 38, "failure": None}
        cases.append({
            "index": pair["index"],
            "dataset": "gsm8k",
            "task_id": f"gsm8k/{pair['index']}",
            "seed": 17000 + pair["index"],
            "first_fork": None,
            "stock": deepcopy(summary),
            "single": deepcopy(summary),
        })
    seal = {
        "protocol": audit.PROTOCOL,
        "q": audit.Q,
        "p": list(audit.P),
        "thresholds": list(audit.THRESHOLDS),
        "samples_sha256": audit.SAMPLES_SHA,
        "source_sha256": audit.SOURCE_SHA,
        "registration_sha256": regs,
        "full90": {"n": n},
        "original30": {"n": split},
        "new60": {"n": n - split},
        "cases": cases,
    }
    raw = json.dumps(seal, sort_keys=True).encode()
    (root / "paired-sealed.json").write_bytes(raw)
    return root, sha256(raw).hexdigest()


def test_collect_checks_seal_and_shards(tmp_path):
    root, sealed = build_fixture(tmp_path)
    result = audit.collect(root, expected_parent=sealed, expected_n=4, split=2)
    assert result["validation"]["sealed_cases"] == 4
    assert result["validation"]["lanes"]["H0"]["cases"] == 2
    assert result["validation"]["lanes"]["H4"]["cases"] == 2
    assert result["all90"]["cases"] == 4
    assert result["original30"]["cases"] == 2
    assert result["new60"]["cases"] == 2
    assert result["all90"]["first_writes"] == 0
    assert result["validation"]["observations"]["observe_calls"] == 4


def test_collect_rejects_a_changed_sealed_digest(tmp_path):
    root, _ = build_fixture(tmp_path)
    with pytest.raises(ValueError):
        audit.collect(root, expected_parent="0" * 64, expected_n=4, split=2)


def test_collect_rejects_a_missing_shard_file(tmp_path):
    root, sealed = build_fixture(tmp_path)
    path = root / "H4" / "complete.json"
    complete = json.loads(path.read_bytes())
    del complete["files"]["01.json"]
    path.write_bytes(json.dumps(complete, sort_keys=True).encode())
    with pytest.raises(ValueError):
        audit.collect(root, expected_parent=sealed, expected_n=4, split=2)


def test_collect_rejects_a_case_in_the_wrong_shard(tmp_path):
    root, sealed = build_fixture(tmp_path)
    shutil.copyfile(root / "H0" / "00.json", root / "H4" / "01.json")
    path = root / "H4" / "complete.json"
    complete = json.loads(path.read_bytes())
    complete["files"]["01.json"] = sha256((root / "H4" / "01.json").read_bytes()).hexdigest()
    path.write_bytes(json.dumps(complete, sort_keys=True).encode())
    with pytest.raises(ValueError):
        audit.collect(root, expected_parent=sealed, expected_n=4, split=2)


def test_collect_rejects_a_changed_registration(tmp_path):
    root, sealed = build_fixture(tmp_path)
    path = root / "H0" / "registration.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        audit.collect(root, expected_parent=sealed, expected_n=4, split=2)


def test_collect_rejects_a_changed_case_cost(tmp_path):
    root, sealed = build_fixture(tmp_path)
    path = root / "H0" / "00.json"
    case = json.loads(path.read_bytes())
    case["single"]["case"]["N"] = 3
    raw = json.dumps(case, sort_keys=True).encode()
    path.write_bytes(raw)
    complete_path = root / "H0" / "complete.json"
    complete = json.loads(complete_path.read_bytes())
    complete["files"]["00.json"] = sha256(raw).hexdigest()
    complete_path.write_bytes(json.dumps(complete, sort_keys=True).encode())
    with pytest.raises(ValueError):
        audit.collect(root, expected_parent=sealed, expected_n=4, split=2)

import json

import pytest

from bdlm_serving.runtime.mixedq_timedb import TimeDB, build_timedb, fingerprint
from tools.mixedq_timedb_profile import COUNTS, classify, fixed_inputs, read_fixed_inputs, shape_manifest


CONFIG = {"model": "llada21", "backend": "flashinfer_fa2"}
KEY = fingerprint(CONFIG)


def record(case_id, n, q, elapsed, *, repeat=0, split="train", warmup=False):
    return dict(config_hash=KEY, case_id=case_id, n_executed=n, phase="head", context="prompt32",
                physical_f=1, q_offers=[q]*n, actual_q=[q]*n, S=n*q, S_phys=n*q, S_nom=n*q,
                repeat_id=repeat, state_ids=[f"{split}-{i}" for i in range(n)], transition_sha256="fixed",
                T_iter_ms=elapsed+2, T_fwd_ms=elapsed, semantic_check="pass", status="measured",
                split=split, warmup=warmup, service_eligible=True, encoder_calls=0, admission_count=0)


def query(db, n, total, **options):
    kwargs = dict(config_hash=KEY, context="prompt32", phase="head") | options
    return db.lookup(n, total, **kwargs)


def test_cases_are_weighted_equally_and_holdout_and_warmup_are_excluded():
    rows = [record("a", 2, 4, 20, repeat=i) for i in range(12)]
    rows += [record("b", 2, 4, 40), record("b", 2, 4, 400, repeat=1, warmup=True),
             record("test", 2, 4, 200, split="holdout")]
    table = build_timedb(CONFIG, rows, min_repeats=1)
    assert table["cells"][0]["fwd"]["count"] == 13
    db = TimeDB(table)
    assert query(db, 2, 8)["fwd"]["p50_ms"] == 30
    assert query(db, 2, 8)["iter"]["p50_ms"] == 32
    assert query(db, 2, 8, online=True)["reason"] == "independent_service_validation_pending"
    assert query(db, 2, 8, config_hash="wrong")["reason"] == "configuration_mismatch"


def test_lookup_refuses_extrapolation_and_crossing_a_failed_cell():
    rows = [record("a", 2, 8, 25), record("b", 2, 16, 35),
            record("c", 4, 4, 40), record("d", 4, 8, 48)]
    db = TimeDB(build_timedb(CONFIG, rows, min_repeats=1))
    predicted = query(db, 3, 24)
    assert predicted["status"] == "interpolated"
    assert predicted["fwd"]["p50_ms"] == 37
    assert predicted["matched_cells"] == [(2,16), (2,32), (4,16), (4,32)]
    assert query(db, 3, 33)["status"] == "unsupported"
    rows.append(dict(config_hash=KEY, case_id="failed", split="train", target_n=2, target_S=24,
                     phase="head", context="prompt32", status="oom", reason="capacity"))
    db = TimeDB(build_timedb(CONFIG, rows, min_repeats=1))
    assert query(db, 2, 24)["reason"] == "known_failure"
    assert query(db, 3, 24)["reason"] == "missing_bracket_or_known_failure"


def test_measurement_must_have_one_physical_wave_and_equal_real_projection():
    row = record("a", 2, 4, 20)
    with pytest.raises(ValueError, match="unreconciled"):
        build_timedb(CONFIG, [dict(row, S_phys=9)], min_repeats=1)
    with pytest.raises(ValueError, match="unreconciled"):
        build_timedb(CONFIG, [dict(row, physical_f=2)], min_repeats=1)


def test_a_real_tail_with_head_writeback_has_a_distinct_cost_table():
    assert classify({"drain"}, 0, False, False) == "special"
    assert classify({"drain"}, 0, False, True) == "joint_writeback"
    assert classify({"drain", "verify"}, 0, False, True) == "special"
    rows = [record("a", 2, 8, 20), dict(record("b", 2, 8, 40), phase="joint_writeback"),
            dict(record("c", 2, 8, 100), phase="special")]
    table = build_timedb(CONFIG, rows, min_repeats=1)
    db = TimeDB(table)
    assert query(db, 2, 16)["fwd"]["p50_ms"] == 20
    assert query(db, 2, 16, phase="joint_writeback")["fwd"]["p50_ms"] == 40
    assert query(db, 2, 16, phase="special")["status"] == "unsupported"
    assert table["excluded_phase_repeats"] == {"special": 1}


def test_case_with_a_real_failure_cannot_enter_the_table_from_its_earlier_repeats():
    good = dict(record("a", 2, 8, 20), phase="joint_writeback")
    failure = dict(config_hash=KEY, case_id="a", split="train", target_n=2, target_S=32,
                   phase="joint", context="prompt32", status="discontinuity",
                   observed_phase="joint_writeback", observed_S=16, reason="one slow joint wave")
    table = build_timedb(CONFIG, [good, failure], min_repeats=1)
    assert table["cells"] == []
    assert table["failures"][0]["observed_S"] == 16


def test_registered_input_manifest_preserves_exact_tokens_and_rejects_changed_content(tmp_path):
    class Tokenizer:
        bos_token_id = 10
        all_special_ids = (10, 2048)

        def get_added_vocab(self):
            return {"special": 2049}

        def get_vocab(self):
            return {f"token{i}": i for i in range(1024, 2200)}

    tokenizer = Tokenizer()
    pools = fixed_inputs(tokenizer, "gemma", 123)
    all_prompts = pools["train"] + pools["holdout"]
    assert len({r["prompt_sha256"] for r in all_prompts}) == 64
    assert all(len(r["token_ids"]) == 32 and r["token_ids"][0] == 10
               and {2048, 2049}.isdisjoint(r["token_ids"]) for r in all_prompts)
    path = tmp_path / "input_manifest.jsonl"
    cases = shape_manifest("gemma", "grid", 123)
    path.write_text("".join(json.dumps(row)+"\n" for row in all_prompts))
    assert read_fixed_inputs(path, cases) == pools
    all_prompts[0]["token_ids"][-1] = 10000
    path.write_text("".join(json.dumps(row)+"\n" for row in all_prompts))
    with pytest.raises(ValueError, match="invalid or duplicate"):
        read_fixed_inputs(path, cases)


@pytest.mark.parametrize("model, targets", [("llada21", 45), ("gemma", 35)])
def test_grid_has_all_uniform_cells_and_independent_same_total_compositions(model, targets):
    rows = shape_manifest(model, "grid", 123)
    anchors = {(r["target_n"],r["target_S"]) for r in rows if r["stage"] == "A"}
    assert len(anchors) == targets
    assert max(n for n, _ in anchors) == max(COUNTS[model])
    for row in (r for r in rows if r["stage"]=="C" and r["split"]=="holdout"):
        assert (row["target_n"],row["target_S"]) in anchors
        assert any(r["stage"]=="C" and r["split"]=="train"
                   and (r["target_n"],r["target_S"]) == (row["target_n"],row["target_S"])
                   and sorted(r["q_offers"]) != sorted(row["q_offers"]) for r in rows)

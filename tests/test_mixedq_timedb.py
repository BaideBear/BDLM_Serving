import json
from contextlib import ExitStack
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from bdlm_serving.runtime.mixedq_timedb import TimeDB, build_timedb, fingerprint
from tools.mixedq_timedb_profile import COUNTS, classify, fixed_inputs, read_fixed_inputs, shape_manifest, spread_counts
from tools.mixedq_timedb_profile import profile_group
from tools.mixedq_timedb_spread import DRAIN, TAIL, Quote, quotas, select_cases
from tools.mixedq_timedb import load_campaign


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


def test_lookup_extrapolates_outside_the_measured_range_and_refuses_crossing_a_failed_cell():
    rows = [record("a", 2, 8, 25), record("b", 2, 16, 35),
            record("c", 4, 4, 40), record("d", 4, 8, 48)]
    db = TimeDB(build_timedb(CONFIG, rows, min_repeats=1))
    predicted = query(db, 3, 24)
    assert predicted["status"] == "interpolated"
    assert predicted["fwd"]["p50_ms"] == 37
    assert predicted["matched_cells"] == [(2,16), (2,32), (4,16), (4,32)]
    beyond = query(db, 3, 33)
    assert beyond["status"] == "extrapolated"
    assert beyond["fwd"]["p50_ms"] > query(db, 3, 32)["fwd"]["p50_ms"]
    below = query(db, 3, 8)
    assert below["status"] == "extrapolated"
    assert 0 < below["fwd"]["p50_ms"] < query(db, 3, 16)["fwd"]["p50_ms"]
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


def test_closing_is_only_calibrated_with_an_explicit_replay_table():
    cfg = dict(CONFIG, calibration="live_fifo_phase_replay")
    row = dict(record("closing", 2, 8, 20), config_hash=fingerprint(cfg),
               context="live_fifo", phase="closing", service_eligible=False)
    ordinary = build_timedb(cfg, [row], min_repeats=1)
    assert ordinary["excluded_phase_repeats"] == {"closing": 1}
    closing = TimeDB(build_timedb(cfg, [row], min_repeats=1, phases={"closing"}))
    kwargs = dict(config_hash=closing.config_hash, context="live_fifo", phase="closing")
    assert closing.lookup(2, 16, **kwargs)["iter"]["p50_ms"] == 22
    extended = closing.lookup(2, 17, **kwargs)
    assert extended["status"] == "extrapolated"
    assert extended["iter"]["p50_ms"] == pytest.approx(22*17/16)
    assert closing.lookup(2, 16, online=True, **kwargs)["status"] == "unsupported"


def test_fifo_pilot_uses_the_new_table_only_for_closing():
    from bdlm_serving.runtime.mixedq_prefix_cost import ClosingPrefixCost
    from tools.mixedq_scheduler32 import BudgetPolicy, CLOSING, TAIL

    old = TimeDB(build_timedb(CONFIG, [record("head", 2, 8, 20),
                                     dict(record("joint", 2, 8, 30), phase="joint")], min_repeats=1))
    row = dict(record("close", 2, 8, 40), context="live_fifo", phase="closing")
    new = TimeDB(build_timedb(CONFIG, [row], min_repeats=1, phases={"closing"}))
    policy = BudgetPolicy(None, old, new)
    policy.n = 2
    assert policy.lookup(16, 0)["time_ms"] == 22
    assert policy.lookup(16, TAIL)["time_ms"] == 32
    assert policy.lookup(16, CLOSING | TAIL)["time_ms"] == 42
    assert policy.lookup(17, CLOSING)["time_ms"] == pytest.approx(22*17/16)
    model = dict(timedb_sha256="closing-table", feature="sum_committed_prefix_rows", n=2,
                 coefficient_ms_per_row=.02, trained_prefix_bounds=[100, 200],
                 anchors=[dict(S=16, prefix_rows=150)])
    policy.prefix_cost = ClosingPrefixCost(model, timedb_sha256="closing-table")
    policy.prefix_rows = 175
    assert policy.lookup(16, CLOSING)["time_ms"] == 42.5
    policy.prefix_rows = 300
    assert policy.lookup(16, CLOSING)["time_ms"] == 43
    assert policy.lookup(16, CLOSING)["prefix_clipped"]
    assert policy.lookup(16, TAIL)["time_ms"] == 32
    assert policy.lookup(17, CLOSING)["time_ms"] == pytest.approx(22*17/16)


@pytest.mark.parametrize("rows_only", [False, True])
def test_fifo_fixed_block_control_does_not_take_a_legal_optional_second_block(monkeypatch, rows_only):
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from tools import mixedq_scheduler32 as scheduler

    monkeypatch.setattr(scheduler, "successor_offer", lambda state: state.successor)
    head = SimpleNamespace(size=32, masks={0}, resident=set(range(32)), dirty={1})
    offered = []

    def select(offer):
        offered.append(offer)
        if offer == 32 and state.successor == "eos_debt":
            raise InvalidBudgetVector("required two-block payment")
        return SimpleNamespace(revision=3, rows=range(offer), phase="paid_eos", sampled=())

    state = SimpleNamespace(spec=SimpleNamespace(request_id="r"), head=0, spawn_fired=True,
                            ctrl=SimpleNamespace(block=lambda _: head), successor="resident", dirty={40})
    setattr(state, "quote_budget" if rows_only else "select", select)
    policy = scheduler.FixedBlockPolicy(SimpleNamespace(config={"runtime_row_limit": 64}), rows_only=rows_only)
    ready = [SimpleNamespace(state=state)]
    traces, cost = policy.choose(ready)
    assert offered == [32]
    assert traces[0]["offer"] == 32 and traces[0]["k"] == 1
    assert cost["predicted_iter"] is None and cost["fallback_reason"] is None
    state.successor = "eos_debt"
    traces, _ = policy.choose(ready)
    assert offered == [32, 32, 64]
    assert traces[0]["quoted_rows"] == 64


def test_case_with_a_real_failure_cannot_enter_the_table_from_its_earlier_repeats():
    good = dict(record("a", 2, 8, 20), phase="joint_writeback")
    failure = dict(config_hash=KEY, case_id="a", split="train", target_n=2, target_S=32,
                   phase="joint", context="prompt32", status="discontinuity",
                   observed_phase="joint_writeback", observed_S=16, reason="one slow joint wave")
    table = build_timedb(CONFIG, [good, failure], min_repeats=1)
    assert table["cells"] == []
    assert table["failures"][0]["observed_S"] == 16


@pytest.mark.parametrize("measured_ms,stops", [((9000, 500, 9000), False), ((9000, 9000), True)])
@pytest.mark.skipif(sys.version_info < (3, 10), reason="the profiler uses zip(strict=True)")
def test_only_consecutive_measured_slow_waves_stop_higher_q(measured_ms, stops):
    pytest.importorskip("torch")
    args = SimpleNamespace(model="gemma", out=Path("test"), seed=1, prompt_length=256,
                           profile_row_limit=8192, settle_gemma_head=True, warmup=1,
                           repeats=len(measured_ms), profile_detail=False, high_load_abort_ms=8000)
    cases = [dict(case_id=str(q), split="train", target_n=16, target_S=q*16,
                  q_offers=[q]*16, quoted_S=q*16, target_phase="head") for q in (256, 512)]
    prompts = {"train": [{"prompt_sha256": f"prompt-{i}"} for i in range(16)]}
    times = iter((90000, *measured_ms, *([500]*(args.warmup+args.repeats))))

    def execute(offers):
        return dict(actual_q=offers, S_phys=sum(offers), phase="head", forward_cuda_ms=50,
                    iteration_wall_ms=next(times))

    output = StringIO()
    with ExitStack() as resources:
        profile_group(args, cases, prompts, "test", None, output, resources, execute, {})
    rows = [json.loads(line) for line in output.getvalue().splitlines()]
    assert rows[0]["warmup"] and rows[0]["T_iter_ms"] == 90000
    if stops:
        assert [r["status"] for r in rows][-2:] == ["discontinuity", "boundary_skip"]
    else:
        assert len(rows) == 2*(args.warmup+args.repeats)
        assert {r["status"] for r in rows} == {"measured"}


def test_chunked_gemma_conditioning_preserves_native_bf16_soft_embeddings():
    torch = pytest.importorskip("torch")
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaConditioningRows, _chunked_conditioning

    rng = torch.Generator().manual_seed(20261204)
    embedding = SimpleNamespace(weight=torch.randn(257, 80, generator=rng).bfloat16(),
                                embed_scale=torch.tensor(80**0.5))
    scores = torch.randn(37, 257, generator=rng).bfloat16()
    expected = (scores[None].softmax(dim=-1, dtype=torch.float32).bfloat16() @ embedding.weight
                * embedding.embed_scale.bfloat16())
    assert torch.equal(_chunked_conditioning(scores, embedding, rows=8), expected)
    cold = set(range(16, 24)) | {0, 4, 36}
    borrowed = GemmaConditioningRows(tuple(None if i in cold else scores[i] for i in range(len(scores))))
    expected[:, sorted(cold)] = 0
    assert torch.equal(_chunked_conditioning(borrowed, embedding, rows=8), expected)


@pytest.mark.parametrize("length", [32, 256])
def test_registered_input_manifest_preserves_exact_tokens_and_rejects_changed_content(tmp_path, length):
    class Tokenizer:
        bos_token_id = 10
        all_special_ids = (10, 2048)

        def get_added_vocab(self):
            return {"special": 2049}

        def get_vocab(self):
            return {f"token{i}": i for i in range(1024, 2200)}

    tokenizer = Tokenizer()
    pools = fixed_inputs(tokenizer, "gemma", 123, length)
    all_prompts = pools["train"] + pools["holdout"]
    assert len({r["prompt_sha256"] for r in all_prompts}) == 64
    assert all(len(r["token_ids"]) == length and r["token_ids"][0] == 10
               and {2048, 2049}.isdisjoint(r["token_ids"]) for r in all_prompts)
    path = tmp_path / "input_manifest.jsonl"
    cases = shape_manifest("gemma", "grid", 123)
    path.write_text("".join(json.dumps(row)+"\n" for row in all_prompts))
    assert read_fixed_inputs(path, cases, length) == pools
    all_prompts[0]["token_ids"][-1] = 10000
    path.write_text("".join(json.dumps(row)+"\n" for row in all_prompts))
    with pytest.raises(ValueError, match="invalid or duplicate"):
        read_fixed_inputs(path, cases, length)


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


def test_spread_quotas_use_the_global_ceiling_and_cover_each_batch():
    for counts in COUNTS.values():
        allocation = quotas(counts, 100, (4, 8, 16, 32, 64))
        assert tuple(allocation) == counts
        assert sum(allocation.values()) == 100
        assert allocation[1] == 5
        assert all(0 < budget <= 30 for budget in allocation.values())


def test_spread_preserves_actual_coordinates_with_clips_and_a_nominal_limit():
    tiers = (4, 8, 16, 32, 64)
    first = [Quote(4, 4), Quote(8, 7, DRAIN), Quote(16, 8), Quote(64, 40, TAIL)]
    second = [Quote(4, 4), Quote(8, 8), Quote(16, 16), Quote(64, 40, TAIL)]
    cases, counts = select_cases([first, second], tiers, 72, 30)
    by_key = {(r["quoted_S"], r["target_phase"]): r for r in cases}
    assert len(by_key) == len(cases) == sum(counts.values())
    assert by_key[8, "head"]["q_offers"] == [4, 4]
    assert (15, "special") not in by_key
    assert by_key[47, "joint_writeback"]["quoted_q"] == [7, 40]
    assert all(r["target_S"] <= 72 and sum(r["quoted_q"]) == r["quoted_S"] for r in cases)


def test_spread_keeps_window_endpoints_and_distributes_remaining_points():
    tiers = (4, 8, 16, 32, 64)
    quotes = [[Quote(q, q, TAIL if q == tiers[-1] else 0) for q in tiers]]*8
    cases, eligible = select_cases(quotes, tiers, 512, 20)
    coordinates = {(r["quoted_S"], r["target_phase"]) for r in cases}
    assert len(coordinates) == 20 < sum(eligible.values())
    assert {(32, "head"), (256, "head"), (92, "joint"), (512, "joint")} <= coordinates
    assert (128, "head") in coordinates


def test_continuation_counts_prior_attempts_and_avoids_failed_region():
    tiers = (4, 8, 16, 32, 64)
    quotes = [[Quote(q, q, TAIL if q == tiers[-1] else 0) for q in tiers]]*16
    prior, _ = select_cases(quotes, tiers, 1024, 12)
    extra, _ = select_cases(quotes, tiers, 1024, 200, previous=prior, blocked={"joint": 640})
    all_coordinates = {(r["quoted_S"], r["target_phase"]) for r in prior+extra}
    assert len(all_coordinates) == len(prior)+len(extra) == 200
    assert all(r["quoted_S"] < 640 for r in extra if r["target_phase"] == "joint")
    changed = dict(prior[0], quoted_q=[0]*16)
    with pytest.raises(ValueError, match="same decoder plan"):
        select_cases(quotes, tiers, 1024, 200, previous=[changed])


def test_llada_spread_supports_registered_midpoint_batches():
    expanded = (*COUNTS["llada21"], 12, 24, 48, 96, 192)
    counts = spread_counts("llada21", expanded)
    assert counts == (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
    with pytest.raises(ValueError, match="outside the registered grid"):
        spread_counts("llada21", [257])


def test_campaign_validates_and_combines_sealed_attempts_without_recasing_the_raw_file(tmp_path):
    def write_run(name, q, prior=None):
        run = tmp_path / name / "profile"
        run.mkdir(parents=True)
        source = ("1"*64+"  bdlm_serving/runtime/model.py\n"
                  + str(q%10)*64+"  tools/mixedq_timedb_profile.py\n").encode()
        (run.parent/"code.sha256").write_bytes(source)
        config = dict(CONFIG, prompt_length=1, project_sources=sha256(source).hexdigest())
        key = fingerprint(config)
        env = dict(config=config, config_hash=key, ambient="test", seed=1, warmup=0, repeats=1,
                   profile_row_limit=128, high_load_abort_ms=0, suite="spread",
                   per_batch_case_limit=200, prior_profile=str(prior) if prior else None)
        (run/"environment.json").write_text(json.dumps(env))
        (run/"terminal.json").write_text(json.dumps(dict(status="complete", config_hash=key)))
        ids = [101]
        prompt = fingerprint(ids)
        (run/"input_manifest.jsonl").write_text(json.dumps(dict(prompt_sha256=prompt, split="train",token_ids=ids))+"\n")
        case = dict(case_id="S-000", stage="spread", split="train", target_n=1, target_S=q,
                    target_phase="head", q_offers=[q], quoted_S=q, quoted_q=[q], quoted_tail=False)
        (run/"shape_manifest.jsonl").write_text(json.dumps(case)+"\n")
        raw = dict(record("S-000",1,q,20), config_hash=key, target_n=1, target_S=q, state_ids=[prompt+":1"])
        (run/"raw_iterations.jsonl").write_text(json.dumps(raw)+"\n")
        return run

    initial = write_run("initial", 4)
    added = write_run("added", 8, prior=initial)
    saved = (initial/"raw_iterations.jsonl").read_bytes()
    env, shapes, rows, sources = load_campaign(added)
    assert [r["case_id"] for r in shapes] == ["prior-S-000", "S-000"]
    assert [r["S"] for r in rows] == [4, 8]
    assert all(r["config_hash"] == env["config_hash"] for r in rows)
    assert sources[0]["raw_sha256"] == sha256(saved).hexdigest()
    assert (initial/"raw_iterations.jsonl").read_bytes() == saved

    duplicate = write_run("duplicate", 4, prior=initial)
    with pytest.raises(ValueError, match="repeats a coordinate"):
        load_campaign(duplicate)

    (initial/"terminal.json").unlink()
    (tmp_path/"initial.outer.exit").write_text("130\n")
    (tmp_path/"initial.guard.log").write_text("restored holder 10\n")
    shape_file = initial/"shape_manifest.jsonl"
    missed = dict(json.loads(shape_file.read_text()), case_id="S-001", target_S=16, quoted_S=16,
                  quoted_q=[16], q_offers=[16])
    shape_file.write_text(shape_file.read_text()+json.dumps(missed)+"\n")
    (initial/"raw_iterations.jsonl").write_bytes(saved+b'{"case_id":')
    _, shapes, rows, sources = load_campaign(added)
    assert [r["case_id"] for r in shapes] == ["prior-S-000", "S-000"]
    assert [r["S"] for r in rows] == [4, 8]
    assert sources[0]["status"] == "interrupted"


def test_boundary_anchor_uses_the_nearest_reachable_integer_total():
    from tools.mixedq_llada_timedb_replay import boundary_vector

    requests = [
        dict(offer=4, alternatives=[(4, 3), (16, 7)]),
        dict(offer=4, alternatives=[(4, 2), (8, 6)]),
    ]
    assert boundary_vector(requests, target=8, limit=10) == (4, 8)
    with pytest.raises(ValueError, match="no legal closing anchor"):
        boundary_vector(requests, target=10, limit=12)


def test_table_choice_regret_uses_measured_time_on_the_same_supported_offers():
    from tools.mixedq_llada_timedb_replay import compare_measured_choices

    def lookup(times):
        return SimpleNamespace(config_hash="test", lookup=lambda _n, rows, **_: {"iter": {"p50_ms": times[rows]}})

    base = dict(n=1, round=7, split="holdout", prospective_phase="closing")
    cases = [
        dict(base, case_id="small", S=4, offers=[4], actual_q=[4], iter_p50_ms=2),
        dict(base, case_id="large", S=8, offers=[8], actual_q=[8], iter_p50_ms=8),
    ]
    requests = {1: {7: [{"alternatives": [(4, 4, 1., "closing"), (8, 8, 2., "closing")]}]}}
    report, = compare_measured_choices(cases, requests, lookup({4: 6, 8: 1}), lookup({4: 2, 8: 8}))
    assert report["common_cases"] == 2
    assert report["prior"]["chosen"] == "large" and report["prior"]["regret_pct"] == 50.
    assert report["updated"]["chosen"] == report["oracle"]["chosen"] == "small"


def test_reward_only_when_funded_head_retirement_differs_between_legal_choices():
    from tools.mixedq_scheduler32 import distinct_head_settlements

    head = SimpleNamespace(start=0, size=8, masks=set(), dirty={0, 1, 2, 3, 4}, resident=set(range(8)))
    partial = SimpleNamespace(rows=(0, 1, 2, 3), sampled=())
    full = SimpleNamespace(rows=tuple(range(8)), sampled=())
    tail_only_sampling = SimpleNamespace(rows=tuple(range(9)), sampled=(8,))
    head_resample = SimpleNamespace(rows=tuple(range(9)), sampled=(0, 8))

    assert distinct_head_settlements(head, 8, {4: partial, 8: full, 64: tail_only_sampling}) == {8, 64}
    assert distinct_head_settlements(head, 8, {8: full, 64: head_resample}) == {8}
    assert not distinct_head_settlements(head, 8, {8: full, 64: tail_only_sampling})
    head.masks = {6}
    assert not distinct_head_settlements(head, 8, {4: partial, 8: full})


def test_shared_target_reports_the_legal_floor_when_fallback_reduces_rows(monkeypatch):
    from tools import mixedq_scheduler32 as scheduler

    monkeypatch.setattr(scheduler, "successor_offer", lambda _state: None)
    db = SimpleNamespace(config={"runtime_row_limit": 128}, config_hash="test",
                         lookup=lambda *_args, **_kw: {"status": "unsupported", "matched_cells": []})
    atlas = SimpleNamespace(estimate=lambda *_args: {"m2t": 1.})
    block = SimpleNamespace(masks={0}, dirty=set(), resident=set(range(32)), size=32)

    def request(rid):
        def quote(q):
            return SimpleNamespace(rows=tuple(range(q)), sampled=(0,), phase="normal", revision=0)

        return SimpleNamespace(state=SimpleNamespace(spec=SimpleNamespace(request_id=rid), head=0,
                               ctrl=SimpleNamespace(block=lambda _start: block, eos_stop=None, version=0), spawn_fired=False,
                               quote_budget=quote))

    policy = scheduler.BudgetPolicy(atlas, db, rows_only=True, row_target=2)
    chosen, receipt = policy.choose([request("a"), request("b")])
    assert [r["offer"] for r in chosen] == [4, 4]
    assert receipt["legal_row_floor"] == 8
    assert receipt["soft_row_overrun"] == 6
    assert receipt["fallback_reason"] == "no_supported_runtime_use_minimum_legal_rows"

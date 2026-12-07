from __future__ import annotations

from release.sdar_gsm.workload import BATCHES, build_queue, load_workload

from conftest import write_workload


def test_registered_queue_module_matches_formal_table(tmp_path, tokenizer):
    import release.benchmark_queue as queue

    assert {batch: queue.measurement_count(1319, batch) for batch in BATCHES} == {
        16: 1328, 32: 1344, 64: 1344, 128: 1408, 256: 1536,
    }


def test_formal_queue_counts_are_read_not_replaced(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 1319))
    expected = {16: 1328, 32: 1344, 64: 1344, 128: 1408, 256: 1536}
    for batch in BATCHES:
        plan = build_queue(workload, tokenizer, batch=batch)
        assert plan.count == expected[batch]
        assert plan.count != 2048
        assert len(plan.measurement) == expected[batch]
        assert sum(item.first_pass for item in plan.measurement) == 1319
        assert [item.ordinal for item in plan.measurement[:1319]] == list(range(1319))
        assert plan.measurement[1319].queue_index == 0
        assert plan.measurement[1319].first_pass is False


def test_seed_bridge_uses_sample_seed_for_duplicates(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 1319))
    plan = build_queue(workload, tokenizer, batch=16)
    assert plan.measurement[0].seed == workload.samples[0].seed
    assert plan.measurement[1319].seed == workload.samples[0].seed
    assert plan.measurement[1319].task_id == workload.samples[0].task_id


def test_template_prefix_is_measured_not_truncated(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 1319, long_prompt=True))
    plan = build_queue(workload, tokenizer, batch=16)
    assert plan.max_templated_prompt_tokens > plan.max_raw_prompt_tokens
    assert plan.max_prefix_tokens > 0
    assert all(item.templated_prompt_tokens == len(item.input_ids)
               for item in plan.measurement)


def test_warmup_is_256_and_disjoint_from_measurement(tmp_path, tokenizer, fake_queue_module):
    workload = load_workload(write_workload(tmp_path / "gsm.json", 1319))
    plan = build_queue(workload, tokenizer, batch=16)
    assert len(plan.warmup) == 256
    assert not ({item.rid for item in plan.warmup}
                & {item.rid for item in plan.measurement})

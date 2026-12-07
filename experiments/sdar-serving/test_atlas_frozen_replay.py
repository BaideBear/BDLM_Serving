"""FrozenAtlasRequest-v1 archive tests; no model, CUDA or checkpoint load."""
from hashlib import sha256
from importlib import import_module
import json

import pytest

exporter = import_module("experiments.sdar-serving.atlas_export")
replay = import_module("experiments.sdar-serving.atlas_replay")

B = 32
CAP = 512
MASK = 151669
EOS = 7
V1 = exporter.FROZEN_V1


def digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def canvas(origin):
    end = origin + CAP
    physical = (end + B - 1) // B * B
    return [1] * origin + [MASK] * (physical - origin), end


def event(rows, offer, *, head=0, sampled=(), updates=(), done=False, **over):
    value = dict(
        offer=offer, rows=list(rows), Q=len(rows), F=1, head_before=head,
        head_after=head, lm_head_rows=len(rows),
        layer_query_rows=[len(rows)], layer_kv_writes=[len(rows)],
        sampled_rows=list(sampled), updates=[list(u) for u in updates],
        M2T=len(updates), M2T_in_cap=len(updates), padding_M2T=0, T2T=0,
        dN=0, delivered_ids=[], retired=[], done=done, phase="validation",
        gate=None,
    )
    value.update(over)
    return value


def snapshot(ids, *, head, initialized, dirty, opened=(), menu=(4, 8, 16, 32)):
    origin, end = 31, 31 + CAP
    eligible = list(range(max(origin, head), min(head + B, end)))
    return dict(
        head=head, origin=origin, end=end, physical_end=len(ids),
        M=sum(ids[i] == MASK for i in eligible), U=len(set(eligible) - set(initialized)),
        D=len(set(eligible) & set(dirty)), valid=len(eligible),
        prompt_uninitialized=0,
        mask_rows=[i for i in range(head, head + B) if ids[i] == MASK],
        dirty=sorted(dirty), initialized=sorted(initialized), opened=list(opened),
        ids_sha256=digest(ids), menu=list(menu),
    )


def check(value, ids, *, policy=V1, head=0, origin=31, end=31 + CAP,
          dirty=(), initialized=(), menu=()):
    replay.audit_rows(
        value, policy=policy, ids=ids, head=head, origin=origin, end=end,
        mask_id=MASK, eos_ids={EOS}, dirty=dirty, initialized=initialized,
        menu=menu,
    )


def test_policy_marker_is_explicit_and_version_bounded():
    assert exporter.event_policy({}, "probe") == exporter.LEGACY
    assert exporter.event_policy(
        {"probe_policy": "FrozenAtlasRequest"}, "probe") == V1
    assert exporter.event_policy(
        {"request_policy": V1}, "mother") == V1
    assert exporter.event_policy(
        {"probe_policy": "FrozenAtlasRequest", "probe_policy_version": 1},
        "probe") == V1
    with pytest.raises(ValueError, match="version must be 1"):
        exporter.event_policy(
            {"probe_policy": "FrozenAtlasRequest", "probe_policy_version": 2},
            "probe")
    with pytest.raises(ValueError, match="unknown probe policy"):
        exporter.event_policy({"probe_policy": "other"}, "probe")


def test_probe_and_mother_policy_are_separate():
    record = {"probe_policy": "FrozenAtlasRequest",
              "mother_policy": "AtlasRequest"}
    assert exporter.event_policy(record, "probe") == V1
    assert exporter.event_policy(record, "mother") == exporter.LEGACY


def test_ragged_q32_uses_clipped_frozen_span():
    ids, end = canvas(5)
    value = event(range(5, 32), 32, sampled=range(5, 32))
    check(value, ids, origin=5, end=end)
    with pytest.raises(ValueError, match="physical budget window"):
        check(value, ids, policy=exporter.LEGACY, origin=5, end=end)


def test_ragged_q64_requires_both_clipped_spans_and_legal_menu():
    ids, end = canvas(5)
    value = event(range(5, 64), 64, sampled=range(5, 64))
    check(value, ids, origin=5, end=end, menu=(4, 8, 16, 32, 64))
    broken = event(list(range(5, 63)), 64, sampled=range(5, 63))
    with pytest.raises(ValueError, match="v1 plan"):
        check(broken, ids, origin=5, end=end, menu=(4, 8, 16, 32, 64))
    with pytest.raises(ValueError, match="Q64 is not legal"):
        check(value, ids, origin=5, end=end, menu=(4, 8, 16, 32))


def test_dirty_sparse_rows_stay_inside_the_clipped_span():
    ids, end = canvas(5)
    value = event(range(5, 13), 8, sampled=range(5, 13))
    check(value, ids, origin=5, end=end)
    with pytest.raises(ValueError, match="v1 plan"):
        check(event([5, 6, 7, 8, 9, 10, 11, 32], 8), ids, origin=5, end=end)
    with pytest.raises(ValueError, match="sampled row outside projection"):
        check(event([5, 6, 7, 8], 8, sampled=[5, 32]), ids, origin=5, end=end)


def test_dirty_rows_are_paid_first_and_not_sampled():
    ids, end = canvas(5)
    ids[5], ids[7] = 9, 9
    check(event([5, 6, 7, 8], 4, sampled=[6, 8]), ids, origin=5, end=end,
          dirty={5, 7}, initialized=range(5, 32))
    with pytest.raises(ValueError, match="v1 plan"):
        check(event([6, 7, 8, 9], 4, sampled=[6, 8]), ids, origin=5, end=end,
              dirty={5, 7}, initialized=range(5, 32))


def test_paid_eos_q_is_first_debt_rows_not_the_offer():
    ids, end = canvas(31)
    ids[31] = EOS
    debt = [34, 40, 45]
    check(event(debt, 8), ids, origin=31, end=end, dirty=debt,
          menu=(4, 8, 16, 32))
    check(event(debt, 4), ids, origin=31, end=end, dirty=debt,
          menu=(4, 8, 16, 32))
    with pytest.raises(ValueError, match="first debt rows"):
        check(event([40, 45], 8), ids, origin=31, end=end, dirty=debt,
              menu=(4, 8, 16, 32))
    with pytest.raises(ValueError, match="cannot offer Q64"):
        check(event(debt, 64), ids, origin=31, end=end, dirty=debt,
              menu=(4, 8, 16, 32, 64))
    with pytest.raises(ValueError, match="cannot sample or write"):
        check(event(debt, 8, updates=[[34, MASK, 9]]), ids, origin=31,
              end=end, dirty=debt, menu=(4, 8, 16, 32))


def write_paid_eos_trace(directory, path, *, tamper=False):
    origin = 31
    ids, _ = canvas(origin)
    prompt = ids[:origin]
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=11, input_sha256=digest(prompt))
    before = snapshot(ids, head=0, initialized=range(origin), dirty=[])
    first = event([31], 32, sampled=[31], updates=[[31, MASK, EOS]],
                  phase="denoise")
    ids = list(ids)
    ids[31] = EOS
    after = snapshot(ids, head=0, initialized=range(32), dirty=[31])
    arms = [event([31], q, done=True) for q in (4, 8, 16, 32)]
    for arm in arms:
        arm["after_ids_sha256"] = digest(ids)
    if tamper:
        arms[0]["rows"] = [30]
        arms[0]["Q"] = 1
    mother = event([31], 32, done=True)
    records = [
        dict(kind="start", path=path, request_policy=V1, **entry),
        dict(kind="bootstrap_mother", path=path, request_policy=V1,
             variant="frozen_v1", state=before, scan=[], mother=first),
        dict(kind="decision", path=path, request_policy=V1,
             variant="frozen_v1", state=after, scan=arms, mother=mother),
        dict(kind="summary", path=path, status="complete", output_ids=[EOS],
             F=2, Q=2, M2T=1, M2T_in_cap=1, padding_M2T=0,
             probe_F=4, probe_Q=4),
    ]
    trace = directory / f"000-{path}.jsonl"
    trace.write_text("".join(json.dumps(r) + "\n" for r in records))
    return trace, entry, prompt


def test_paid_eos_replay_reads_actual_debt_rows(tmp_path):
    trace, entry, prompt = write_paid_eos_trace(tmp_path, "uniform")
    result = replay.replay(trace, "uniform", entry, prompt, MASK, [EOS])
    assert result["stop"] == "eos" and result["mother_M2T"] == 1
    assert result["probe_M2T"] == 0 and result["probe_F"] == 4

    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    tampered, entry, prompt = write_paid_eos_trace(
        tampered_dir, "uniform", tamper=True)
    with pytest.raises(ValueError, match="first debt rows"):
        replay.replay(tampered, "uniform", entry, prompt, MASK, [EOS])


def test_native_uniform_smoke_cannot_be_exported_as_full(tmp_path, monkeypatch):
    shard = tmp_path / "shard"
    shard.mkdir()
    entries = [dict(index=i, dataset="fixture", cohort="frozen90",
                    task_id=str(i), seed=100 + i, input_sha256=str(i))
               for i in range(180)]
    inputs = dict(
        ordered_ids_sha256="input", config_sha256="config",
        entries=entries,
    )
    entries_sha = sha256(json.dumps(
        entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(exporter, "INPUT_SHA", "input")
    monkeypatch.setattr(exporter, "CONFIG_SHA", "config")
    monkeypatch.setattr(exporter, "ENTRIES_SHA", entries_sha)
    for path in ("native", "uniform"):
        trace, entry, _ = write_paid_eos_trace(tmp_path, path)
        trace.replace(shard / f"000-{path}.jsonl")
        entries[0].update({k: entry[k] for k in
                           ("index", "dataset", "cohort", "task_id", "seed",
                            "input_sha256")})
    # Recompute after the first entry was aligned with the trace.
    entries_sha = sha256(json.dumps(
        entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(exporter, "ENTRIES_SHA", entries_sha)
    manifest = dict(
        schema="sdar-atlas-sampler-v1", status="complete",
        gpu_executed=True, cap=CAP, menu=list(exporter.MENU),
        conditional_budget=64, inputs=inputs,
        protocol=dict(eos_ids=[EOS], mask_id=MASK), code_sha256={"x": "y"},
        requested_indices=[0], requested_paths=["native", "uniform"],
        paths=["native", "uniform"], completed_trajectories=[
            [0, "native"], [0, "uniform"]],
    )
    (shard / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="need 540|partial"):
        exporter.export([shard], tmp_path / "full.json")

    manifest["full_atlas_coverage"] = False
    (shard / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="need 540"):
        exporter.export([shard], tmp_path / "partial.json")

    manifest["full_atlas_coverage"] = True
    (shard / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="full flag on a partial shard"):
        exporter.export([shard], tmp_path / "full2.json")


def _probe_trace(tmp_path, *, normalized=True, wrong_arm_head=False,
                 clean_native=False):
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=1, input_sha256="prompt")
    state = dict(head=0, origin=5, end=517, physical_end=608,
                 M=1, U=1, D=0, valid=1, prompt_uninitialized=0,
                 mask_rows=[32], dirty=[], initialized=[], opened=[],
                 ids_sha256="canvas", menu=[4, 8, 16, 32], done=False)
    if clean_native:
        state.update(M=0, U=0, D=0)
    normalized_state = dict(state, head=32, M=0, U=0, D=0)
    arms = [event([32], q, sampled=(), updates=()) for q in (4, 8, 16, 32)]
    for arm in arms:
        arm.update(head_before=32, probe_target_head=32)
    if wrong_arm_head:
        arms[0]["head_before"] = 0
    boot = event([32], 32, updates=[[32, MASK, 9]])
    boot.update(head_before=0, done=False)
    mother = event([32], 32, done=True)
    record = dict(kind="decision", path="native", request_policy=V1,
                  state=state, scan=arms, mother=mother)
    if normalized:
        record["normalized_probe_state"] = normalized_state
    records = [
        dict(kind="start", path="native", request_policy=V1, **entry),
        dict(kind="bootstrap_mother", path="native", request_policy=V1,
             state=state, scan=[], mother=dict(boot, done=False)),
        record,
        dict(kind="summary", path="native", status="complete", output_ids=[EOS],
             F=2, Q=2, M2T=1, M2T_in_cap=1, padding_M2T=0,
             probe_F=4, probe_Q=4),
    ]
    file = tmp_path / "probe.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in records))
    return file, entry


def test_normalized_probe_state_anchors_arms_to_retired_real_head(tmp_path):
    file, entry = _probe_trace(tmp_path)
    row, _ = exporter.compact(file, entry, "native", [EOS])
    assert row[-1][-1][1] == 32


def test_sglang_bootstrap_requires_matching_request_without_start_record(tmp_path):
    file, entry = _probe_trace(tmp_path)
    rows = [json.loads(line) for line in file.read_text().splitlines()][1:]
    rows[0]["mother"].update(model_runner="SGLang", request_id="sdar-atlas-000")
    entry["length"] = rows[0]["state"]["origin"]
    file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    exporter.compact(file, entry, "native", [EOS], sglang_bootstrap=True)
    with pytest.raises(ValueError, match="unexpected record"):
        exporter.compact(file, entry, "native", [EOS])
    with pytest.raises(ValueError, match="registered request"):
        exporter.compact(file, dict(entry, index=1), "native", [EOS], sglang_bootstrap=True)


def test_normalized_probe_state_rejects_arm_from_the_old_head(tmp_path):
    file, entry = _probe_trace(tmp_path, wrong_arm_head=True)
    with pytest.raises(ValueError, match="different head block"):
        exporter.compact(file, entry, "native", [EOS])


def test_clean_native_head_without_normalization_is_rejected(tmp_path):
    file, entry = _probe_trace(tmp_path, normalized=False, clean_native=True)
    with pytest.raises(ValueError, match="normalized_probe_state"):
        exporter.compact(file, entry, "native", [EOS])


def test_free_retire_record_is_mother_only_and_emits_no_probe_state(tmp_path):
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=1, input_sha256="prompt")
    state = dict(head=0, origin=5, end=517, physical_end=608,
                 M=1, U=1, D=0, valid=1, prompt_uninitialized=0,
                 mask_rows=[32], dirty=[], initialized=[], opened=[],
                 ids_sha256="canvas", menu=[4, 8, 16, 32], done=False)
    records = [
        dict(kind="start", path="native", request_policy=V1, **entry),
        dict(kind="bootstrap_mother", path="native", request_policy=V1,
             state=state, scan=[], mother=event([32], 32, done=False)),
        dict(kind="native_mother_after_frozen_free_retire", path="native",
             request_policy=V1, state=state, scan=[],
             normalized_probe_state=dict(state, head=32),
             mother=event([32], 32, done=True)),
        dict(kind="summary", path="native", status="complete", output_ids=[EOS],
             F=2, Q=2, M2T=0, M2T_in_cap=0, padding_M2T=0,
             probe_F=0, probe_Q=0),
    ]
    file = tmp_path / "retire.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in records))
    row, _ = exporter.compact(file, entry, "native", [EOS])
    assert row[-1] == []


def test_repeated_sampling_is_grouped_by_affected_probe_state(tmp_path):
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=1, input_sha256="prompt")
    state = dict(head=0, origin=5, end=517, physical_end=608,
                 M=1, U=1, D=0, valid=1, prompt_uninitialized=0,
                 mask_rows=[32], dirty=[], initialized=[], opened=[],
                 ids_sha256="canvas", menu=[4, 8, 16, 32], done=False)
    source = dict(state, head=32, M=0, U=0, D=0)
    arms = [event([32], q, sampled=(), updates=()) for q in (4, 8, 16, 32)]
    for arm in arms:
        arm.update(head_before=32, probe_target_head=32)
    decision = dict(kind="decision", path="native", request_policy=V1,
                    state=state, normalized_probe_state=source, scan=arms,
                    mother=event([32], 32, done=False))
    records = [
        dict(kind="start", path="native", request_policy=V1, **entry),
        dict(kind="bootstrap_mother", path="native", request_policy=V1,
             state=state, scan=[], mother=event([32], 32, done=False)),
        decision, decision,
        dict(kind="native_mother_after_frozen_free_retire", path="native",
             request_policy=V1, state=state, scan=[], normalized_probe_state=source,
             mother=event([32], 32, done=True)),
        dict(kind="summary", path="native", status="complete", output_ids=[EOS],
             F=4, Q=4, M2T=0, M2T_in_cap=0, padding_M2T=0,
             probe_F=8, probe_Q=8),
    ]
    file = tmp_path / "repeat.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in records))
    row, _ = exporter.compact(file, entry, "native", [EOS])
    assert len(row[-1]) == 1
    assert row[-1][0][1] == 32


def test_mother_only_flow2_shard_exports_without_probe_states(tmp_path):
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=1, input_sha256="prompt")
    records = [
        dict(kind="start", path="flow2", **entry),
        dict(kind="source", path="flow2", initial_ids=[1, 2, 3]),
        dict(kind="decision", path="flow2", variant="stock_w2_sdar",
             terminal=False, state=dict(head=64), scan=[],
             scan_policy="mother_only", estimator_eligible=False,
             mother=dict(F=1, Q=64, head_after=64, done=False,
                         M2T=10, M2T_in_cap=10, padding_M2T=0)),
        dict(kind="decision", path="flow2", variant="stock_w2_sdar",
             terminal=True, state=None, scan=[],
             scan_policy="mother_only", estimator_eligible=False,
             mother=dict(F=1, Q=64, head_after=64, done=True,
                         M2T=0, M2T_in_cap=0, padding_M2T=0)),
        dict(kind="summary", path="flow2", status="complete", output_ids=[EOS],
             F=2, Q=128, M2T=10, M2T_in_cap=10, padding_M2T=0,
             probe_F=0, probe_Q=0),
    ]
    file = tmp_path / "w2.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in records))
    row, _ = exporter.compact(file, entry, "flow2", [EOS])
    assert row[-1] == []


def test_flow2_side_probe_arms_use_post_mother_state(tmp_path):
    entry = dict(index=0, dataset="fixture", cohort="frozen90", task_id="0",
                 seed=1, input_sha256="prompt")
    state = dict(head=64, origin=5, end=517, physical_end=608,
                 M=32, U=32, D=0, valid=32, prompt_uninitialized=0,
                 mask_rows=[], dirty=[], initialized=[], opened=[],
                 ids_sha256="canvas", menu=[4, 8, 16, 32], done=False)
    arms = [event([64], q, sampled=(), updates=()) for q in (4, 8, 16, 32)]
    for arm in arms:
        arm.update(head_before=64, probe_target_head=64)
    records = [
        dict(kind="start", path="flow2", **entry),
        dict(kind="source", path="flow2", initial_ids=[1, 2, 3]),
        dict(kind="decision", path="flow2", variant="stock_w2_sdar",
             terminal=False, state=state, scan=arms,
             scan_policy="side_probes", estimator_eligible=True,
             mother=dict(F=1, Q=64, head_after=64, done=False,
                         M2T=0, M2T_in_cap=0, padding_M2T=0)),
        dict(kind="decision", path="flow2", variant="stock_w2_sdar",
             terminal=True, state=None, scan=[],
             scan_policy="mother_only", estimator_eligible=False,
             mother=dict(F=1, Q=64, head_after=64, done=True,
                         M2T=0, M2T_in_cap=0, padding_M2T=0)),
        dict(kind="summary", path="flow2", status="complete", output_ids=[EOS],
             F=2, Q=128, M2T=0, M2T_in_cap=0, padding_M2T=0,
             probe_F=4, probe_Q=4),
    ]
    file = tmp_path / "w2-probe.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in records))
    row, _ = exporter.compact(file, entry, "flow2", [EOS])
    assert len(row[-1]) == 1 and row[-1][0][1] == 64

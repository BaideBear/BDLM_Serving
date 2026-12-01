import json

import pytest

from tools import response90_summary as s
from experiments.t2t.serving_slots.response90.block_tape import BlockTape


def registration(tmp_path):
    panel, old, sample_sha, _ = s.membership()
    path = tmp_path/"registration.json"
    path.write_text(json.dumps(dict(protocol=s.PROTOCOL, samples_sha256=sample_sha,
                                    models={m: dict(max_new_tokens=cap, paths=s.PATHS, expected_paths=270)
                                            for m, cap in s.CAPS.items()})))
    return path, panel, old


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


def llada_rows(task, *, eos=True):
    i, ds, name, seed = task
    header = dict(kind="start", cap=512, index=i, dataset=ds, task_id=name, seed=seed,
                  path="native", prompt_rows=36, mask_id=0, tape_source="block_tape")
    tape = BlockTape(0).capture(32, [92]*4+[0]*28, eligible=[False]*4+[True]*28,
                                initialized=[False]*32)
    menu = [4, 8, 16, 32]
    group = dict(group_id=0, lanes=menu, lane_widths=[2]*4, qpad=2, physical_F=1,
                 useful_rows=8, physical_rows=8, padding_rows=0)
    arms = [dict(offer=q, F=1, Q=2, group_id=0, rows=2, selected_rows=[36, 37],
                 m2t=1, t2t=0, dN=0, updates=[[36, 0, 778899]]) for q in menu]
    anchor = dict(kind="decision", decision=0, path="native", index=i, q64_admitted=False,
                  menu=menu, scan=arms, state=dict(head=32, M=28, U=28, D=0),
                  block_tape={"head": tape}, mother=dict(F=1, Q=32),
                  shared_physical_calls=[group])
    stop = dict(kind="decision", decision=1, index=i, path="native",
                terminal=True, menu=[], scan=[], mother=dict(F=1, Q=32))
    end = dict(kind="end", done=True, decisions=2, index=i, path="native", F=2, Q=64, N=20,
               eos=eos, gen_len=21 if eos else 512, output_sha256="a"*64,
               score=dict(correct=eos, detail="PRIVATE-ANSWER"))
    return [header, anchor, stop, end]


def test_frozen_membership_and_streamed_llada(tmp_path):
    reg, panel, old = registration(tmp_path)
    before = next(task for task in panel.values() if task in old)
    after = next(task for task in panel.values() if task not in old)
    root = tmp_path/"formal"
    jsonl(root/"native"/f"{before[0]:02d}.jsonl", llada_rows(before))
    jsonl(root/"native"/f"{after[0]:02d}.jsonl", llada_rows(after, eos=False))
    report = s.summarize(reg, {"llada21": [root]})
    cohorts = report["models"]["llada21"]["paths"]["native"]
    a, b = cohorts["original30"], cohorts["full90"]
    assert (a["coverage"]["complete"], b["coverage"]["complete"]) == (1, 2)
    assert (b["states"], b["arms"], b["decoder_batch_work"]["physical_f"]) == (2, 8, 2)
    assert b["decoder_batch_work"]["paid_rows"] == b["decoder_batch_work"]["useful_rows"] == 16
    q4 = b["by_q"]["4"]["metrics"]
    assert q4["dN"] == dict(total=0, measured_arms=2, missing_arms=0)
    assert q4["encoder_q"] == dict(total=None, measured_arms=0, missing_arms=2)
    assert b["output"]["cap"]["paths"] == b["output"]["eos"]["paths"] == 1
    assert b["compact_tape"]["head_frames"] == 2
    assert s.summarize(reg, {"llada21": [root]}) == report
    summary = json.dumps(report)
    assert "PRIVATE-ANSWER" not in summary and "778899" not in summary and before[2] not in summary
    digest = report.pop("summary_sha256")
    assert s.seal(report) == digest
    extra = s.summarize(reg, {"llada21": [root]}, state_support=True)
    cohorts = extra["models"]["llada21"]["paths"]["native"]
    support = cohorts["full90"]["state_support"]
    assert support["anchors"] == 2 and support["observed_cells"] == 1
    assert support["cells"][0]["questions"] == 2
    assert support["cells"][0]["head"] == (True, 3, 3, 0)
    assert cohorts["original30"]["state_support"]["cells_from_one_question"] == 1


def test_no_partial_or_duplicate_results_in_totals(tmp_path):
    reg, panel, _ = registration(tmp_path)
    root, other = tmp_path/"formal", tmp_path/"other"
    jsonl(root/"native/00.jsonl", llada_rows(panel[0]))
    jsonl(other/"native/00.jsonl", llada_rows(panel[0]))
    jsonl(root/"native/01.jsonl", llada_rows(panel[1])[:-1])
    qualification = llada_rows(panel[2])
    qualification[0]["link_test"] = True
    jsonl(root/"native/02.jsonl", qualification)
    results = s.summarize(reg, {"llada21": [root, other]})["models"]["llada21"]["paths"]["native"]["full90"]
    assert results["coverage"] == dict(complete=0, missing=87, unfinished=1,
                                       unsupported=0, rejected=1, duplicate=1)
    assert results["states"] == 0 and results["decoder_batch_work"] is None
    assert results["mother_request_metrics"]["request_mean_tpf"] is None


def test_request_mean_does_not_pool_long_and_short_requests(tmp_path):
    reg, panel, _ = registration(tmp_path)
    root = tmp_path/"formal"
    for i, f, n in [(0, 2, 20), (1, 4, 0)]:
        data = llada_rows(panel[i])
        data[2]["mother"]["F"] = f-1
        data[3].update(F=f, N=n, wall_s=1.25+i)
        jsonl(root/"native"/f"{i:02d}.jsonl", data)
    report = s.summarize(reg, {"llada21": [root]})
    out = report["models"]["llada21"]["paths"]["native"]["full90"]["mother_request_metrics"]
    assert out == dict(completed=2, correct=2, generation_f=6, non_special_tokens=20,
                       request_mean_tpf=5.0, pooled_tpf=20/6, timed_paths=2, sum_recorded_path_wall_s=3.5)


def test_gemma_lane_aliases_count_one_group_and_fail_closed_on_conflict():
    call = dict(group_id=0, batch=2, qpad=64, widths=[32, 64], paid_rows=128,
                used_rows=96, padding_rows=32)
    arms = {32: dict(physical_calls=[dict(call, lane_used_rows=32)]),
            64: dict(physical_calls=[dict(call, lane_used_rows=64)])}
    assert s.read_groups("gemma", {"shared_physical_calls": [call]}, arms) == dict(
        physical_f=1, paid_rows=128, useful_rows=96, padding_rows=32)
    arms[64]["physical_calls"][0]["paid_rows"] += 1
    with pytest.raises(s.ReceiptError, match="conflicting_shared_group"):
        s.read_groups("gemma", {"shared_physical_calls": [call]}, arms)


def test_invalidated_gemma_shard_is_not_read(tmp_path):
    reg, _, _ = registration(tmp_path)
    root = tmp_path/"gemma"
    root.mkdir()
    (root/"INVALIDATED.json").write_text("{}")
    (root/"manifest.json").write_text("should not be parsed")
    result = s.summarize(reg, {"gemma": [root]})["models"]["gemma"]
    assert result["root_exclusions"] == {"invalidated_root": 1}
    assert result["included_paths"] == 0


def test_superseded_llada_path_is_not_a_duplicate_of_rerun(tmp_path):
    reg, panel, _ = registration(tmp_path)
    old, new = tmp_path/"old", tmp_path/"new"
    for root in (old, new):
        jsonl(root/"native/00.jsonl", llada_rows(panel[0]))
    (old/"native/INVALIDATED.json").write_text("{}")
    report = s.summarize(reg, {"llada21": [old, new]})["models"]["llada21"]
    assert report["included_paths"] == 1
    assert report["root_exclusions"] == {"invalidated_llada_path": 1}


def test_final_gate_requires_real_replacements_and_closed_gemma_shards():
    group = dict(skipped_decision_rows=0, by_q={"32": s.arm_totals(s.Counter())})
    paths = {p: {"full90": group} for p in s.PATHS}
    r = dict(full_structural_coverage=True, root_exclusions={"invalidated_llada_path": 2}, paths=paths)
    assert s.complete_for("llada21", r)
    assert not s.complete_for("llada21", dict(r, full_structural_coverage=False))
    assert not s.complete_for("llada21", dict(r, root_exclusions={"missing_root": 1}))
    g = dict(r, root_exclusions={}, registered_shards=3, declared_closed_shards=3,
             shard_assignments=270)
    assert s.complete_for("gemma", g)
    assert not s.complete_for("gemma", dict(g, declared_closed_shards=2))
    group["by_q"]["32"]["metrics"]["encoder_f"]["missing_arms"] = 1
    assert s.complete_for("llada21", r) and not s.complete_for("gemma", g)
    group["by_q"]["32"]["metrics"]["dN"]["missing_arms"] = 1
    assert not s.complete_for("llada21", r)
    group["by_q"]["32"]["metrics"]["dN"]["missing_arms"] = 0
    group["skipped_decision_rows"] = 1
    assert not s.complete_for("llada21", r)


def test_pair_excludes_closed_states_from_the_small_arm(tmp_path):
    reg, panel, _ = registration(tmp_path)
    root = tmp_path/"formal"
    for i in (0, 1):
        data = llada_rows(panel[i])
        row = data[1]
        if i == 1:
            row.update(menu=row["menu"]+[64], q64_admitted=True,
                       gate=dict(block_start=32, fired=True, complete=True, den=28, seen=28, num=28))
            selected = list(range(36, 96))
            row["scan"].append(dict(offer=64, F=1, Q=60, rows=60, group_id=0, phase="dense_joint",
                                    selected_rows=selected, actual_rows=selected, KV_written_rows=selected,
                                    dN=0, m2t=0, t2t=0, updates=[]))
            row["shared_physical_calls"][0].update(lanes=row["menu"], lane_widths=[2]*4+[60],
                qpad=60, useful_rows=68, physical_rows=300, padding_rows=232)
        jsonl(root/"native"/f"{i:02d}.jsonl", data)
    summary = s.summarize(reg, {"llada21": [root]})["models"]["llada21"]["paths"]["native"]["full90"]
    paired = summary["same_state_b_vs_2b"]
    assert summary["by_q"]["32"]["states"] == 2
    assert paired["anchors"] == paired["questions"] == paired["by_q"]["32"]["states"] == 1
    assert paired["by_q"]["32"]["metrics"]["decoder_q"]["total"] == 2
    assert paired["by_q"]["64"]["metrics"]["decoder_q"]["total"] == 60
    assert paired["two_b_delivery_vs_b"] == dict(more=0, equal=1, less=0, both_zero=1, missing=0)


def test_uncertified_uniform_header_is_not_formal(tmp_path):
    reg, panel, _ = registration(tmp_path)
    root = tmp_path/"uncertified"
    data = llada_rows(panel[0])
    for row in data:
        row["path"] = "uniform"
    jsonl(root/"uniform/00.jsonl", data)
    group = s.summarize(reg, {"llada21":[root]})["models"]["llada21"]["paths"]["uniform"]["full90"]
    assert group["coverage"]["unsupported"] == 1
    assert group["exclusions"] == {"uncertified_uniform_gate_policy": 1}


@pytest.mark.parametrize("model,expected", [
    ("gemma", [256, 256, 32, 128, 64, 32, 256, 256, 64]),
    ("llada21", [16, 8, 32, 8, 16, 8, 16, 8, 16])])
def test_recorded_random_actions_are_not_just_members_of_menu(model, expected):
    stream = s.uniform_offers(model, 17000)
    assert [next(stream) for _ in expected] == expected
    q = expected[0]
    other = s.BASE[model][0]
    row = (dict(mother_offer=q, mother_bill=dict(decoder_f=2, decoder_q=2*q))
           if model == "gemma" else dict(offer=q, mother=dict(offer=q, F=2, Q=2*q)))
    assert s.check_uniform_offer(model, row, q) == (2, 2*q)
    with pytest.raises(s.ReceiptError, match="seed_mismatch"):
        s.check_uniform_offer(model, row, other)
    if model == "gemma":
        row["mother_bill"]["decoder_q"] += 1
    else:
        row["mother"]["offer"] = other
        with pytest.raises(s.ReceiptError, match="inner_offer"):
            s.check_uniform_offer(model, row, q)
        row["mother"].update(offer=q, Q=2*q+1)
    with pytest.raises(s.ReceiptError, match="exceeds_offer"):
        s.check_uniform_offer(model, row, q)


def test_terminal_only_gemma_reconciles_work_but_does_not_observe_random_budget(tmp_path):
    _, panel, _ = registration(tmp_path)
    task = panel[0]
    i, ds, name, seed = task
    q = next(s.uniform_offers("gemma", seed))
    h = dict(kind="header", task=dict(index=i, dataset=ds, task_id=name, seed=seed),
             path="uniform", identity={}, mask_id=0, cap=1024)
    bill = dict(decoder_f=1, decoder_q=q, encoder_f=0, encoder_q=0, m2t=0, t2t=0)
    t = dict(kind="terminal", path="uniform", terminal=True, reason="eos", decisions=0,
             output_ids=[1], output_ids_sha256=s.gemma_audit.digest([1]), final_non_special=0,
             score=False, mother_bill=bill)
    f = tmp_path/"file.jsonl"
    jsonl(f, [h, t])
    r = s.profile("gemma", "uniform", f, task, {})
    offers = s.fold([("complete", None, r)], "gemma", 1)["uniform_mother_offers"]
    assert sum(offers["observed"].values()) == 0
    assert offers["unrecorded_terminal_offers"] == offers["decoder_f_on_unrecorded_terminal"] == 1
    assert offers["decoder_q_on_unrecorded_terminal"] == q
    bill["decoder_q"] += 1
    jsonl(f, [h, t])
    with pytest.raises(s.ReceiptError, match="terminal_work"):
        s.profile("gemma", "uniform", f, task, {})


def test_support_counts_one_head_tail_state_per_anchor_and_question():
    b = dict(start=0, valid=256, M=64, U=192, D=64)
    t = dict(start=256, valid=256, M=256, U=256, D=0)
    row = dict(offers=[32,64,128,256,512], state=dict(head=b, tail=t))
    k = s.support.cell("gemma", row, None, 1024)
    assert k == ("resident", (False,1,2,1), (False,4,4,0))
    row["offers"].pop()
    parked = s.support.cell("gemma", row, None, 1024)
    result = s.support.fold([{k: 10, parked: 1}, {k: 2}])
    assert result["anchors"] == 13 and result["cells_from_one_question"] == 1
    x = next(c for c in result["cells"] if c["mode"] == "resident")
    assert x["anchors"] == 12 and x["questions"] == 2 and x["max_anchors_from_one_question"] == 10


def test_gemma_registered_path_measured_zero_is_not_missing(tmp_path):
    reg, panel, _ = registration(tmp_path)
    root = tmp_path/"gemma-shard"
    i, ds, name, seed = panel[0]
    task = dict(index=i, dataset=ds, task_id=name, seed=seed)
    identity = dict(samples_sha256=s.membership()[2], model="diffusiongemma", paths=["native"])
    root.mkdir()
    (root/"manifest.json").write_text(json.dumps(dict(
        cap=1024, tasks=[task], paths=["native"], complete=True, identity=identity)))
    path = root/"paths/task-000-native.jsonl"
    header = dict(kind="header", task=task, identity=identity, cap=1024, path="native", mask_id=0)
    state = dict(terminal=False, settled=True, open_legal=False, tail_usable=False, tail=None,
                 head=dict(start=17, valid=256, M=256, D=0, U=256))
    packet = BlockTape(0).capture(17, [123]*256, accepted=[False]*256,
                                  dirty=[False]*256, eligible=[True]*256, initialized=[False]*256)
    work = dict(decoder_f=1, decoder_q=1, encoder_f=0, encoder_q=0, m2t=0, t2t=0)
    menu = list(s.BASE["gemma"])
    group = dict(group_id=0, lanes=menu, batch=4, widths=[1]*4,
                 qpad=1, paid_rows=4, used_rows=4, padding_rows=0)
    arms = {str(q): dict(status="discarded_after_one_decision", no_suffix=True,
                         work=work, events=[dict(
                             decoder_F=1, decoder_Q=1, q=1, offer=q, positions=[17])],
                         details=[dict(parts=[])], physical_calls=[dict(group, lane_used_rows=1)])
            for q in menu}
    row = dict(kind="decision", index=0, state=state, offers=menu, arms=arms, mother_unchanged=True,
               mother_bill=work, block_tape=dict(head=packet), shared_physical_calls=[group])
    footer = dict(kind="terminal", terminal=True, reason="eos", decisions=1, path="native",
                  output_ids=[87, 9], final_non_special=1, score=True, mother_bill=work,
                  output_ids_sha256=s.gemma_audit.digest([87, 9]))
    jsonl(path, [header, row, footer])
    report = s.summarize(reg, {"gemma": [root]})
    counts = report["models"]["gemma"]["paths"]["native"]["full90"]
    assert counts["coverage"]["complete"] == 1
    assert counts["decoder_batch_work"] == dict(physical_f=1, paid_rows=4, useful_rows=4, padding_rows=0)
    m = counts["by_q"]["32"]["metrics"]
    assert m["dN"]["total"] is None and m["encoder_q"]["total"] == 0
    assert counts["mother_request_metrics"]["timed_paths"] == 0
    assert counts["mother_request_metrics"]["sum_recorded_path_wall_s"] is None
    footer["mother_bill"] = dict(work, encoder_f=1, encoder_q=256)
    jsonl(path, [header, row, footer])
    bill = s.summarize(reg, {"gemma":[root]})["models"]["gemma"]["paths"]["native"]["full90"]
    assert bill["mother_request_metrics"]["generation_f"] == 2
    assert bill["mother_request_metrics"]["request_mean_tpf"] == .5

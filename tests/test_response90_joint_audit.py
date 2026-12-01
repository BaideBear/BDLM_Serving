from experiments.t2t.serving_slots.response90.llada_joint_audit import issues
from tools.response90_joint_census import delivery_event


def test_paired_delivery_distinguishes_head_edits_from_tail_progress():
    base = dict(offer=32, F=1, Q=1, dN=32, phase="ordinary", retired=[32],
                sampled_rows=[], dirty_paid=[37], updates=[])
    joint_arm = dict(base, offer=64, Q=64, dN=0, phase="dense_joint", retired=[],
                     sampled_rows=[37, 64], updates=[[37, 123456, 234567], [64, 0, 345678]])
    row = dict(index=17, decision=1, state=dict(head=dict(start=32, M=0, D=1),
               succ_resident=False), scan=[base, joint_arm])
    case = delivery_event(row, 0)
    assert case["b"]["head_retired"] and not case["two_b"]["head_retired"]
    assert case["two_b"]["head_t2t_on_paid_dirty"] == case["two_b"]["tail_m2t"] == 1
    assert case["two_b"]["head_sampled"] == 1 and "123456" not in str(case)
    joint_arm.update(dN=32)
    assert delivery_event(row, 0) is None


def joint(*, head=32, start=36, stop=96, path="native", resident=False):
    positions = list(range(start, stop))
    arm = dict(offer=64, Q=len(positions), phase="dense_joint", selected_rows=positions,
               actual_rows=positions, KV_written_rows=positions)
    return dict(path=path, state=dict(head=head, M=0, succ_resident=resident),
                gate=dict(block_start=head, den=2, num=2, seen=2, complete=True, fired=True),
                mother=dict(F=1), scan=[arm], menu=[4, 8, 16, 32, 64])


def test_joint_clips_prompt_rows_and_short_resident_tail():
    assert not issues(joint(), 36, 512)
    assert not issues(joint(head=512, start=512, stop=548, path="flow2", resident=True), 36, 512)


def test_emitted_offer_or_nominal_width_cannot_replace_real_rows():
    row = joint()
    row["scan"][0]["actual_rows"] = list(range(36, 64))
    assert "llada_q64_not_two_physical_blocks" in issues(row, 36, 512)
    row = joint()
    row["scan"][0]["phase"] = "refresh"
    assert "llada_q64_not_dense_joint" in issues(row, 36, 512)


def test_newly_resolved_head_may_open_but_stale_signal_may_not():
    assert not issues(joint(), 36, 512, previous=(32, 2))
    assert "llada_stale_native_gate_after_empty_mask" in issues(joint(), 36, 512, previous=(32, 0))
    row = joint()
    row["gate"]["num"] = 1
    assert "llada_unwitnessed_cold_q64" in issues(row, 36, 512)


def test_resident_must_have_joint_arm_even_without_fresh_gate():
    row = joint(path="flow2", resident=True)
    row["gate"] = None
    assert not issues(row, 36, 512)
    row.update(menu=[4, 8, 16, 32], scan=[])
    assert "llada_missing_resident_q64" in issues(row, 36, 512)


def test_clipped_native_physical_gate_never_admits_q64():
    row = joint(head=608)
    row.update(menu=[4, 8, 16, 32], scan=[])
    row["state"]["valid"] = 2
    row["gate"].update(source="mother", num=1, den=1, seen=1)
    row["mother"]["phase"] = "denoise"
    assert not issues(row, 98, 512, previous=(608, 0))
    row["gate"].update(num=31, den=31, seen=31)
    assert "llada_stale_native_gate_after_empty_mask" in issues(row, 98, 512, (608, 0))
    row["gate"].update(num=1, den=1, seen=1)
    row["menu"].append(64)
    assert "llada_stale_native_gate_after_empty_mask" in issues(row, 98, 512, (608, 0))


def test_native_post_edit_joint_samples_head_and_registers_promotion():
    row = joint()
    row["action"] = "refresh"
    arm = row["scan"][0]
    arm.update(sampled_rows=arm["actual_rows"], updates=[], retired=[32], promoted=[64])
    assert not issues(row, 36, 512, previous=(32, 1))
    arm["promoted"] = []
    assert "llada_native_q64_missing_successor_settlement" in issues(row, 36, 512)
    arm.update(promoted=[64], updates=[[36, 17, 18]])
    assert "llada_native_q64_retired_dirty_head" in issues(row, 36, 512)
    arm.update(retired=[], promoted=[], sampled_rows=list(range(64, 96)))
    assert "llada_native_q64_not_paid_post_edit" in issues(row, 36, 512)

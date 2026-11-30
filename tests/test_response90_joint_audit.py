from experiments.t2t.serving_slots.response90.llada_joint_audit import issues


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

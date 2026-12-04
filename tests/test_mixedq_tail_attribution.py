from types import SimpleNamespace

from tools.mixedq_tail_attribution import TailDelivery


def test_tail_credit_tracks_edit_reversal_eos_and_window_censoring():
    mask, eos = 98, 99
    ledger = TailDelivery(32, {eos})
    state = SimpleNamespace(origin=1, head=0, tokens=[], mask_id=mask, eos_ids={eos}, done=False,
                            ids={37: 7}, dirty={37}, ctrl=SimpleNamespace(eos_stop=None),
                            spec=SimpleNamespace(request_id="first", max_new_tokens=100))

    def wave(round_id, old, start, tail, updates, *, owner=state, phase="dense_joint"):
        owner.last_event = dict(head_start=start, tail_rows=tail, updates=updates, phase=phase)
        ledger.record(round_id, owner, old, dict(rid=owner.spec.request_id, M=0, tail_q=len(tail),
                    offer=64 if tail else 32, block_start=start, actual_rows=len(tail)+1,
                    m2t=sum(before == mask and after != mask for _, before, after in updates),
                    committed=sum(t != eos for t in owner.tokens[old:]), successor_offer="resident"))

    wave(-1, 0, 0, [32], [(32, mask, 11)])
    state.tokens = [2]*31
    wave(0, 0, 0, [33, 34, 35, 36],
         [(33, mask, 3), (34, mask, eos), (35, mask, 5), (36, mask, 6)])
    state.tokens += [11, 4, eos]
    state.done, state.stop_reason = True, "eos"
    wave(1, 31, 32, [], [(33, 3, 4), (36, 6, mask)], phase="ordinary")

    waiting = SimpleNamespace(**vars(state))
    waiting.done, waiting.head, waiting.tokens = False, 0, []
    waiting.spec = SimpleNamespace(request_id="second", max_new_tokens=100)
    wave(31, 0, 0, [37], [(37, mask, 7)], owner=waiting)
    report = ledger.finish([SimpleNamespace(state=waiting)])
    measured, warmup = report["partitions"]
    assert warmup["delivered_regular_during_measured"] == 1
    measured_expected = dict(drafted=5, delivered_regular=1, delivered_regular_same_token=0,
                             delivered_regular_edited_later=1, delivered_special=1, delivered_eos=1,
                             discarded_eos=1, withdrawn_to_mask=1, pending=1, pending_in_tail=1,
                             pending_dirty=1)
    assert {k: measured[k] for k in measured_expected} == measured_expected
    assert report["measured_regular_delivery_lag"] == {1: 1}

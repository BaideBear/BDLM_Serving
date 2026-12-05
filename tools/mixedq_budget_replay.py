"""Isolated decoder replays for the same-state price/DP experiment."""

from copy import copy, deepcopy

from bdlm_serving.runtime.mixedq_budget_input import OrderedBudgetVector
from bdlm_serving.runtime.mixedq_timedb import fingerprint


def wave_outcome(ready, inputs, bills, special):
    rows = []
    for live, old, bill in zip(ready, inputs, bills, strict=True):
        state = live.state
        event = state.last_event
        m2t = sum(before == state.mask_id and after != state.mask_id
                  for _, before, after in event["updates"])
        committed = sum(token not in special for token in state.tokens[old:])
        rows.append((bill["actual_q"], m2t, committed,
                     fingerprint((event, state.spawn_fired, state.tokens, state.stop_reason,
                                  bill["budget_state"]["writes"]))))
    return dict(actual_Q=sum(row[0] for row in rows), M2T=sum(row[1] for row in rows),
                committed=sum(row[2] for row in rows), transition_sha256=fingerprint(rows))


def replay_decoder_wave(driver, ready, offers, expected_rows, timer, special, validator):
    """Use the real decoder, with disposable host state and transactional device state."""
    import torch

    allocator = driver.allocator
    # This transaction uses the flat LLaDA allocator, not the Gemma or SWA allocator.
    if type(allocator).__name__ != "TokenToKVPoolAllocator" or not allocator.is_not_in_free_group:
        raise RuntimeError("budget replay requires an ungrouped flat KV allocator")
    peers = []
    for live in ready:
        peer = copy(live)
        peer.srt_req = copy(live.srt_req)
        # The packed paid-head cache contains an immutable native capsule.
        paid_head = live.state._paid_head
        peer.state = deepcopy(live.state, {id(paid_head): paid_head} if paid_head is not None else {})
        peer.allocations = live.allocations.copy()
        peer.slots = live.slots.copy()
        peer.kv_ids = live.kv_ids.copy()
        peer.committed_residents = live.committed_residents.copy()
        peer.active_residents = live.active_residents.copy()
        peer.write_slots = live.write_slots.copy()
        peers.append(peer)
    shadow = copy(driver)
    shadow.live = peers
    shadow.report = dict(decoder_waves=[], requests={p.state.spec.request_id: {} for p in peers})
    shadow.decoder_timing = timer
    shadow.batch_kv_reclaims = True
    # Release is queue bookkeeping, excluded by design from both isolated measurements.
    shadow.release_wave = lambda finished: None
    inputs = [len(peer.state.tokens) for peer in peers]
    grants = tuple((p.state.spec.request_id, p.state.ctrl.version, q)
                   for p, q in zip(peers, offers, strict=True))
    vector = OrderedBudgetVector(shadow.decoder_wave, grants)
    allocator_before = allocator.backup_state()
    capacity_before = driver.available()
    table = driver.requests.req_to_token
    originals = []
    snapshots = []
    slots = None
    try:
        # Materialize once to find the exact write set; decode rematerializes inside its timer.
        plan_peers = [copy(peer) for peer in peers]
        for peer, live in zip(plan_peers, peers, strict=True):
            state = live.state
            paid_head = state._paid_head
            peer.state = deepcopy(state, {id(paid_head): paid_head} if paid_head is not None else {})
        calls = [p.state.select(q, reuse_prefix=driver.reuse_projection_prefix,
                                direct_rows=driver.direct_projection_rows)
                 for p, q in zip(plan_peers, offers, strict=True)]
        if [len(c.rows) for c in calls] != list(expected_rows):
            raise RuntimeError("counterfactual plan disagrees with the legal quote")
        for peer, call in zip(peers, calls, strict=True):
            if (start := len(peer.slots)) < call.end:
                entry = (peer.row, slice(start, call.end))
                originals.append((entry, table[entry].clone()))
        shadow.reserve_wave([(p, c.rows, c.end, c.end-len(c.rows))
                             for p, c in zip(peers, calls, strict=True)])
        writes = [p.slots[pos] for p, c in zip(peers, calls, strict=True) for pos in c.rows]
        if len(writes) != len(set(writes)):
            raise RuntimeError("counterfactual writes alias another request")
        slots = torch.tensor(writes, dtype=torch.long, device=driver.runner.device)
        snapshots = [(kv, kv.index_select(0, slots)) for layer in range(driver.layers)
                     for kv in driver.runner.token_to_kv_pool.get_kv_buffer(layer)]
        timer.stream.synchronize()
        with torch.random.fork_rng(devices=[timer.stream.device.index]):
            timer.begin()
            bills = shadow.decode(one_wave=True, ordered_budget_source=lambda: vector, eligible=peers,
                                  ordered_budget_validator=validator)
            clock = timer.finish()
        if [b["actual_q"] for b in bills] != list(expected_rows) or [
            slot for b in bills for slot in b["budget_state"]["writes"]
        ] != writes:
            raise RuntimeError("counterfactual execution disagrees with its snapshotted write set")
        return wave_outcome(peers, inputs, bills, special) | {
            key: clock[key] for key in ("forward_cuda_ms", "iteration_wall_ms")}
    finally:
        for kv, snapshot in snapshots:
            kv.index_copy_(0, slots, snapshot)
        for entry, old in originals:
            table[entry].copy_(old)
        allocator.restore_state(allocator_before)
        timer.stream.synchronize()
        if driver.available() != capacity_before:
            raise RuntimeError("budget replay changed allocator availability")

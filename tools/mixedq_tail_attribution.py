"""Diagnostic position accounting over one continuous LLaDA decoder window."""

from collections import Counter
from dataclasses import dataclass


@dataclass
class Draft:
    born: int
    initial_id: int
    current_id: int
    head_mask_band: str
    successor: str
    edited: bool = False


class TailDelivery:
    def __init__(self, block_size, special):
        self.block_size = block_size
        self.special = special
        self.pending = {}
        self.partitions = {}
        self.waves = {}
        self.delivery_lag = Counter()

    @staticmethod
    def _cohort(round_id):
        return "warmup" if round_id < 0 else "measured"

    def _counts(self, draft):
        return self.partitions.setdefault((self._cohort(draft.born), draft.head_mask_band, draft.successor), Counter())

    def record(self, round_id, state, old_output, quote):
        """Consume the paid real transition, including same-wave EOS settlement."""
        event = state.last_event
        rid = quote["rid"]
        head_masks = quote["M"]
        band = "0" if not head_masks else "1-8" if head_masks <= self.block_size//4 else ">8"
        tail_rows = set(event["tail_rows"])
        tail_start = event["head_start"]+self.block_size
        if (event["head_start"] != quote["block_start"] or len(tail_rows) != quote["tail_q"]
                or (tail_rows and quote["offer"] != 2*self.block_size)
                or any(not max(state.origin, tail_start) <= p < min(tail_start+self.block_size,
                                                                    state.origin+state.spec.max_new_tokens)
                       for p in tail_rows)):
            raise RuntimeError("tail attribution has inconsistent physical rows")
        successor = quote["successor_offer"] if tail_rows else "no_tail"
        counts = self.waves.setdefault((self._cohort(round_id), band, successor), Counter())
        counts["physical_q"] += quote["actual_rows"]
        counts["m2t"] += quote["m2t"]
        counts["delivered"] += quote["committed"]
        counts["request_rounds"] += 1
        if tail_rows:
            counts["tail_rounds"] += 1
            counts["tail_q"] += len(tail_rows)
            if event["phase"] == "paid_eos":
                counts["tail_eos_debt_q"] += len(tail_rows)
        tracked = self.pending.get(rid, {})
        minted = 0
        for pos, before, after in event["updates"]:
            if pos in tracked:
                draft = tracked[pos]
                if before != draft.current_id:
                    raise RuntimeError("invalid update of a previously decoded tail position")
                if after == state.mask_id:
                    tracked.pop(pos)
                    self._counts(draft)["withdrawn_to_mask"] += 1
                else:
                    draft.current_id = after
                    draft.edited = True
            if pos not in tail_rows:
                continue
            if before == state.mask_id and after != state.mask_id:
                if pos in tracked or event["phase"] != "dense_joint" or successor not in {"spawn", "resident"}:
                    raise RuntimeError("invalid paid successor mask-to-token event")
                draft = Draft(round_id, after, after, band, successor)
                tracked[pos] = draft
                self._counts(draft)["drafted"] += 1
                minted += 1
            elif before != state.mask_id and after != state.mask_id:
                counts["tail_t2t"] += 1
        counts["tail_m2t"] += minted
        if minted > quote["m2t"]:
            raise RuntimeError("attributed tail edits exceed physical mask-to-token transitions")

        for index in range(old_output, len(state.tokens)):
            draft = tracked.pop(state.origin+index, None)
            if draft is None:
                continue
            delivered_id = state.tokens[index]
            if delivered_id != draft.current_id:
                raise RuntimeError("a delivered token disagrees with the last paid edit")
            key = "delivered_special" if delivered_id in self.special else "delivered_regular"
            bucket = self._counts(draft)
            bucket[key] += 1
            bucket["delivered_eos"] += delivered_id in state.eos_ids
            bucket[f"{key}_same_token"] += delivered_id == draft.initial_id
            bucket[f"{key}_edited_later"] += draft.edited
            bucket[f"{key}_during_{self._cohort(round_id)}"] += 1
            if key == "delivered_regular" and draft.born >= 0:
                self.delivery_lag[round_id-draft.born] += 1
        if state.done and tracked:
            if state.stop_reason != "eos":
                raise RuntimeError("a non-EOS completion stranded early tail output")
            for pos, draft in tracked.items():
                if pos < state.origin+len(state.tokens):
                    raise RuntimeError("a discarded tail position lies inside committed output")
                self._counts(draft)["discarded_eos"] += 1
            tracked.clear()
        if tracked and state.ctrl.eos_stop is not None:
            for pos in [pos for pos in tracked if pos >= state.ctrl.eos_stop]:
                self._counts(tracked.pop(pos))["discarded_eos"] += 1
        if tracked:
            self.pending[rid] = tracked
        else:
            self.pending.pop(rid, None)

    def finish(self, active):
        owners = {live.state.spec.request_id: live.state for live in active}
        for rid, positions in self.pending.items():
            state = owners[rid]
            for pos, draft in positions.items():
                if pos < state.origin+len(state.tokens) or state.ids[pos] != draft.current_id:
                    raise RuntimeError("an active tail credit no longer describes pending output")
                bucket = self._counts(draft)
                bucket["pending"] += 1
                bucket["pending_in_head" if pos < state.head+self.block_size else "pending_in_tail"] += 1
                bucket["pending_dirty"] += pos in state.dirty
        for bucket in self.partitions.values():
            total = sum(bucket[k] for k in ("delivered_regular", "delivered_special", "discarded_eos",
                                            "withdrawn_to_mask", "pending"))
            if bucket["drafted"] != total:
                raise RuntimeError("early tail delivery accounting does not conserve positions")
        return dict(partitions=[dict(cohort=c, head_m_before=b, successor=s, **values)
                                for (c, b, s), values in sorted(self.partitions.items())],
                    paid=[dict(cohort=c, head_m_before=b, successor=s, **values)
                          for (c, b, s), values in sorted(self.waves.items())],
                    measured_regular_delivery_lag=dict(sorted(self.delivery_lag.items())))

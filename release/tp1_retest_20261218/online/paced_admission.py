"""Prefill pacing using observed decode-wave cost and stream deadline slack."""

from itertools import islice

from slo_admission import BLOCK_SIZE, DecodeDeadlineAdmission, MS


class PacedAdmission(DecodeDeadlineAdmission):
    def __init__(self, slo_ms, *, active_watermark=None, burst=False):
        super().__init__(slo_ms, policy="tpot-priority", active_watermark=active_watermark)
        self.policy = "slo-pd-burst" if burst else "slo-pd"
        self.cohort_target = 8 if burst else 4
        if burst:
            self.coalesce_ns = min(160, 3 * slo_ms) * MS
        self.prefill_tokens = 8192
        self.decode_ns = 40 * MS
        self.prefill_rate = 20 / MS
        self.last_tokens = 0
        self.decode_slack_ns = None

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        self.last_tokens = 0
        self.decode_slack_ns = None
        if not pending or slots <= 0:
            return 0, "empty" if not pending else "full"
        slots = min(slots, self.active_watermark - len(active_ids))
        if slots <= 0:
            return 0, "decode_slots"

        wait = now_ns - pending[0][1]
        if not active_ids:
            return self.select(pending, prompt_length, min(slots, 16), self.prefill_tokens, "idle")

        last_progress = []
        for rid in active_ids:
            row = ledger[rid]
            tick = row.chunks[-1][0] if row.chunks else row.admitted
            if tick is not None:
                last_progress.append(tick)
        last_progress.sort()
        # A 32-token commit creates a block cadence. Use the approximate P90
        # stream age so a single slow request cannot block all prefill forever.
        age = now_ns - last_progress[len(last_progress)//10] if last_progress else 0
        slack = BLOCK_SIZE * self.slo_ns - age - 2 * self.decode_ns
        self.decode_slack_ns = slack
        aged = wait >= self.max_wait_ns
        if slack <= 0 and not aged:
            return 0, "decode_deadline"
        if (not aged and len(active_ids) >= 12 and len(pending) < self.cohort_target
                and wait < max(self.coalesce_ns, self.decode_ns)):
            return 0, "coalesce"

        # Under backlog the age bound still guarantees one admission. When
        # there is decoder slack, admit a larger cohort in one prefill.
        allowance = max(0, min(slack, 4 * self.slo_ns)) * self.prefill_rate
        if aged:
            allowance = max(allowance, min(4, len(pending)) * prompt_length(pending[0][0]))
        allowance = min(self.prefill_tokens, int(allowance))
        if allowance < prompt_length(pending[0][0]) and not aged:
            return 0, "prefill_cost"
        mode = "aged" if aged else "slack"
        return self.select(pending, prompt_length, min(slots, 16), allowance, mode)

    def select(self, pending, prompt_length, limit, allowance, mode):
        count = 0
        for ordinal, _ in islice(pending, limit):
            tokens = prompt_length(ordinal)
            if count and self.last_tokens + tokens > allowance:
                break
            self.last_tokens += tokens
            count += 1
        return count, mode

    def record(self, mode, opened, wave_ns):
        super().record(mode, opened, wave_ns)
        if not opened and 0 < wave_ns < 4 * self.slo_ns:
            self.decode_ns = .85 * self.decode_ns + .15 * wave_ns
        if opened and self.last_tokens and wave_ns > self.decode_ns + 8 * MS:
            observed = self.last_tokens / (wave_ns - self.decode_ns)
            bounded = min(40 / MS, max(8 / MS, observed))
            self.prefill_rate = .9 * self.prefill_rate + .1 * bounded

    def report(self):
        return {**super().report(), "decode_wave_ema_ms": self.decode_ns / MS,
                "prefill_tokens_per_ms": self.prefill_rate * MS}


class CohortAdmission(PacedAdmission):
    """Amortize long-prefill launches while keeping a decode deadline reserve."""

    def __init__(self, slo_ms, *, active_watermark, drain_backlog=False):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-cohort-drain" if drain_backlog else "slo-pd-cohort"
        self.drain_backlog = drain_backlog
        self.coalesce_ns = min(400, 4 * slo_ms) * MS
        self.decode_by_occupancy = {}
        self.last_occupancy = 0
        self.last_wave_ns = self.decode_ns
        self.prefill_start_ns = 8 * MS

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        self.last_tokens = 0
        size = len(active_ids)
        self.last_occupancy = size
        self.last_wave_ns = self.decode_by_occupancy.get(self.occupancy_band(size), self.decode_ns)
        if not pending or slots <= 0:
            return 0, "empty" if not pending else "full"
        slots = min(slots, self.active_watermark - size, 16)
        if slots <= 0:
            return 0, "decode_slots"
        if not size:
            return self.select(pending, prompt_length, slots, self.prefill_tokens, "idle")

        wait = now_ns - pending[0][1]
        ticks = []
        for rid in active_ids:
            row = ledger[rid]
            tick = row.chunks[-1][0] if row.chunks else row.admitted
            if tick is not None:
                ticks.append(tick)
        ticks.sort()
        age = now_ns - ticks[len(ticks)//10] if ticks else 0
        block_deadline = BLOCK_SIZE * self.slo_ns
        slack = block_deadline - age - 2 * self.last_wave_ns
        aged = wait >= self.max_wait_ns
        pressured = self.drain_backlog and (2 * size >= self.active_watermark or 2 * age >= block_deadline)
        coalesce_ns = min(160 * MS, 3 * self.slo_ns) if pressured else self.coalesce_ns
        # Keep weaker cohorts from causing a sequence of small prefill launches.
        # At the wait limit, guarantee at least one FIFO admission.
        if size >= 12 and not aged and wait < coalesce_ns and len(pending) < self.cohort_target:
            return 0, "coalesce_pressure" if pressured else "coalesce"
        allowance = min(self.prefill_tokens,
                        int(max(0, min(slack, 4 * self.slo_ns) - self.prefill_start_ns) * self.prefill_rate))
        first = prompt_length(pending[0][0])
        if not aged and allowance < first:
            return 0, "decode_deadline" if slack <= 0 else "prefill_cost"
        if aged and self.drain_backlog:
            cohort = sum(prompt_length(ordinal) for ordinal, _ in islice(pending, min(slots, 6)))
            allowance = max(allowance, min(self.prefill_tokens, cohort))
        return self.select(pending, prompt_length, slots, max(first, allowance), "aged" if aged else "slack")

    @staticmethod
    def occupancy_band(size):
        return max(1, size).bit_length()

    def record(self, mode, opened, wave_ns):
        DecodeDeadlineAdmission.record(self, mode, opened, wave_ns)
        if not opened and 0 < wave_ns < 4 * self.slo_ns:
            band = self.occupancy_band(self.last_occupancy)
            self.decode_by_occupancy[band] = .85 * self.last_wave_ns + .15 * wave_ns
            self.decode_ns = .92 * self.decode_ns + .08 * wave_ns
        prefill_ns = wave_ns - self.last_wave_ns - self.prefill_start_ns
        if opened and self.last_tokens and prefill_ns > 4 * MS:
            observed = self.last_tokens / prefill_ns
            bounded = min(60 / MS, max(8 / MS, observed))
            self.prefill_rate = .9 * self.prefill_rate + .1 * bounded

    def report(self):
        return {**super().report(), "coalesce_ms": self.coalesce_ns / MS,
                "cohort_target": self.cohort_target,
                "decode_by_occupancy_ms": {str(k): v / MS for k, v in self.decode_by_occupancy.items()}}


class CostAwareAdmission(PacedAdmission):
    """Extend an incumbent prefill decision only when the cohort can afford to wait."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-cost"
        self.prefill_latency_per_row = MS / 20
        self.prefill_samples = 0
        self.extension_ns = 0

    def observe_prefill(self, rows, elapsed_ns):
        if rows <= 0 or elapsed_ns <= 0:
            return
        latency = min(MS / 5, max(MS / 100, elapsed_ns / rows))
        self.prefill_latency_per_row = .9 * self.prefill_latency_per_row + .1 * latency
        self.prefill_samples += 1

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        count, mode = super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)
        size = len(active_ids)
        if (mode != "slack" or not 0 < count < 4 or len(pending) >= 4 or size < 12
                or 2 * size >= self.active_watermark or slots < 4 or not self.prefill_samples):
            return count, mode
        # A launch with a short prompt rarely repays a longer queue delay.
        prompt_rows = prompt_length(pending[0][0])
        max_wait = min(400 * MS, 4 * self.slo_ns, 8 * prompt_rows * self.prefill_latency_per_row)
        wait = now_ns - pending[0][1]
        if wait + self.decode_ns >= max_wait or self.decode_ns >= self.slo_ns:
            return count, mode
        ticks = []
        for rid in active_ids:
            row = ledger[rid]
            tick = row.chunks[-1][0] if row.chunks else row.admitted
            if tick is not None:
                ticks.append(tick)
        ticks.sort()
        age = now_ns - ticks[len(ticks)//10] if ticks else 0
        if 2 * (age + self.decode_ns) >= BLOCK_SIZE * self.slo_ns:
            return count, mode
        self.last_tokens = 0
        self.extension_ns = max(self.extension_ns, int(max_wait))
        return 0, "cost_coalesce"

    def report(self):
        return {**super().report(), "direct_prefill_samples": self.prefill_samples,
                "direct_prefill_us_per_row": self.prefill_latency_per_row / 1000,
                "largest_cost_coalesce_ms": self.extension_ns / MS}


class BacklogAdmission(PacedAdmission):
    """Keep the incumbent gate and clear overdue queues in larger prefill groups."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-backlog"

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        count, mode = super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)
        if mode != "aged":
            return count, mode
        cohort = min(self.cohort_target, slots, self.active_watermark - len(active_ids))
        if cohort <= count or len(pending) <= count:
            return count, mode
        self.last_tokens = 0
        selected, _ = self.select(pending, prompt_length, cohort, self.prefill_tokens, mode)
        return selected, "aged_cohort" if selected > count else mode


class ReliefAdmission(PacedAdmission):
    """Protect a decode wave near the stream deadline under high occupancy."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-relief"

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        count, mode = super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)
        if (count and len(active_ids) * 4 >= 3 * self.active_watermark
                and self.decode_slack_ns is not None and self.decode_slack_ns <= BLOCK_SIZE * self.slo_ns // 4
                and now_ns - pending[0][1] < 2 * self.max_wait_ns):
            self.last_tokens = 0
            return 0, "decode_relief"
        return count, mode


class OccupancyAdmission(PacedAdmission):
    """Use a decode occupancy target below the hard admission watermark."""

    def __init__(self, slo_ms, *, active_watermark, fraction):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = f"slo-pd-occupancy{fraction}"
        self.target = max(1, active_watermark * fraction // 8)

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        room = self.target - len(active_ids)
        if pending and room <= 0:
            self.last_tokens = 0
            return 0, "occupancy_target"
        return super().limit(now_ns, pending, active_ids, ledger, prompt_length, min(slots, room))

    def report(self):
        return {**super().report(), "decode_occupancy_target": self.target}


class AdaptiveOccupancyAdmission(PacedAdmission):
    """Reserve decode headroom while admission waits are short."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-adaptive-occupancy"
        self.target = max(1, active_watermark * 7 // 8)
        self.relax_after_ns = max(4 * self.slo_ns, 2 * self.coalesce_ns)
        self.relaxed = False
        self.transitions = 0
        self.held = 0
        self.relaxed_decisions = 0

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        if not pending:
            return super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)
        wait = now_ns - pending[0][1]
        relax = wait >= (self.coalesce_ns if self.relaxed else self.relax_after_ns)
        if relax != self.relaxed:
            self.transitions += 1
            self.relaxed = relax
        if relax:
            self.relaxed_decisions += 1
        else:
            slots = min(slots, self.target - len(active_ids))
            if slots <= 0:
                self.held += 1
                self.last_tokens = 0
                self.decode_slack_ns = None
                return 0, "adaptive_occupancy_target"
        return super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)

    def report(self):
        return {**super().report(), "decode_occupancy_target": self.target,
                "relax_after_ms": self.relax_after_ns / MS, "occupancy_transitions": self.transitions,
                "occupancy_held_waves": self.held, "relaxed_decisions": self.relaxed_decisions}


class SlotCohortAdmission(PacedAdmission):
    """At saturation, let recently freed slots form a prefill batch."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-slot-cohort"
        self.waiting_since = None
        self.max_slot_wait_ns = 0

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        count, mode = super().limit(now_ns, pending, active_ids, ledger, prompt_length, slots)
        size = len(active_ids)
        room = min(slots, self.active_watermark - size)
        if size * 4 < 3 * self.active_watermark or len(pending) < 4 or room >= 4 or room <= 0:
            self.waiting_since = None
            return count, mode
        if self.waiting_since is None:
            self.waiting_since = now_ns
        elapsed = now_ns - self.waiting_since
        if elapsed + self.decode_ns <= min(4 * self.slo_ns, 3 * self.decode_ns):
            self.last_tokens = 0
            return 0, "coalesce_slots"
        if count:
            self.max_slot_wait_ns = max(self.max_slot_wait_ns, elapsed)
            self.waiting_since = None
        return count, mode

    def report(self):
        return {**super().report(), "largest_slot_wait_ms": self.max_slot_wait_ns / MS}


class FirstBlockAdmission(PacedAdmission):
    """Give an occasional decoder wave to streams still awaiting their first block."""

    def __init__(self, slo_ms, *, active_watermark):
        super().__init__(slo_ms, active_watermark=active_watermark, burst=True)
        self.policy = "slo-pd-first-block"
        self.full_waves = 3
        self.first_block_waves = 0
        self.first_block_requests = 0

    def decoder_group(self, now_ns, active_ids, ledger):
        size = len(active_ids)
        if size * 4 >= 3 * self.active_watermark and self.full_waves >= 3:
            first, streaming = [], []
            for rid in active_ids:
                row = ledger[rid]
                if row.chunks:
                    streaming.append(row.chunks[-1][0])
                elif row.admitted is not None:
                    first.append((rid, row.admitted))
            if first and streaming and size <= 4 * len(first) <= 3 * size:
                deadline = BLOCK_SIZE * self.slo_ns
                streaming.sort()
                existing_age = now_ns - streaming[len(streaming) // 10]
                first_age = now_ns - min(at for _, at in first)
                if 2 * first_age >= deadline and 4 * (existing_age + self.decode_ns) <= 3 * deadline:
                    self.full_waves = 0
                    self.first_block_waves += 1
                    self.first_block_requests += len(first)
                    return tuple(rid for rid, _ in first)
        self.full_waves = min(3, self.full_waves + 1)
        return None

    def report(self):
        return {**super().report(), "first_block_waves": self.first_block_waves,
                "first_block_requests": self.first_block_requests}


def admission_policy(slo_ms, *, policy, active_watermark):
    if policy == "slo-pd-adaptive-occupancy":
        return AdaptiveOccupancyAdmission(slo_ms, active_watermark=active_watermark)
    if policy == "slo-pd-first-block":
        return FirstBlockAdmission(slo_ms, active_watermark=active_watermark)
    if policy == "slo-pd-slot-cohort":
        return SlotCohortAdmission(slo_ms, active_watermark=active_watermark)
    if policy in ("slo-pd-occupancy6", "slo-pd-occupancy7"):
        return OccupancyAdmission(slo_ms, active_watermark=active_watermark, fraction=int(policy[-1]))
    if policy == "slo-pd-relief":
        return ReliefAdmission(slo_ms, active_watermark=active_watermark)
    if policy == "slo-pd-backlog":
        return BacklogAdmission(slo_ms, active_watermark=active_watermark)
    if policy == "slo-pd-cost":
        return CostAwareAdmission(slo_ms, active_watermark=active_watermark)
    if policy in ("slo-pd-cohort", "slo-pd-cohort-drain"):
        return CohortAdmission(slo_ms, active_watermark=active_watermark,
                               drain_backlog=policy == "slo-pd-cohort-drain")
    if policy in ("slo-pd", "slo-pd-burst"):
        return PacedAdmission(slo_ms, active_watermark=active_watermark, burst=policy == "slo-pd-burst")
    return DecodeDeadlineAdmission(slo_ms, policy=policy, active_watermark=active_watermark)

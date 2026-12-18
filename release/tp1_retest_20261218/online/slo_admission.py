"""Shared SLO-aware prefill admission for block-diffusion decoding."""

from collections import Counter


MS = 1_000_000
BLOCK_SIZE = 32


class DecodeDeadlineAdmission:
    """Group new prefills when busy and defer them when decoding falls behind."""

    def __init__(self, slo_ms, *, policy="decode-deadline", active_watermark=None):
        self.slo_ns = slo_ms * MS
        self.policy = policy
        self.max_wait_ns = min(800, 12 * slo_ms) * MS
        self.coalesce_ns = min(40, slo_ms) * MS
        self.prefill_tokens = 4096
        long = slo_ms == 100
        self.active_watermark = {
            "decode-deadline": None,
            "bounded-deadline": 48 if long else 56,
            "tpot-priority": 32 if long else 36,
            "tpot-tight": 24 if long else 28,
        }[policy]
        if active_watermark is not None:
            if not 1 <= active_watermark <= 256:
                raise ValueError("SLO admission limit must be between 1 and 256")
            self.active_watermark = active_watermark
        self.counts = Counter()
        self.wave_ns = Counter()

    def limit(self, now_ns, pending, active_ids, ledger, prompt_length, slots):
        if not pending or not slots:
            return 0, "empty" if not pending else "full"
        if self.active_watermark is not None:
            slots = min(slots, self.active_watermark - len(active_ids))
            if slots <= 0:
                return 0, "decode_slots"
        oldest_wait = now_ns - pending[0][1]
        if not active_ids:
            mode, request_limit = "idle", 8
        elif oldest_wait >= self.max_wait_ns:
            mode, request_limit = "aged", 2
        elif len(active_ids) < 12:
            mode, request_limit = "light", 4
        else:
            # Real stream chunks commonly commit a 32-token block. Use the
            # block cadence as the unit of the SLO check, including requests
            # whose next block has yet to produce its first visible token.
            overdue = 0
            for rid in active_ids:
                state = ledger[rid]
                last = state.chunks[-1][0] if state.chunks else state.admitted
                if last is not None and now_ns - last >= 3 * BLOCK_SIZE * self.slo_ns // 4:
                    overdue += 1
            if 8 * overdue >= len(active_ids):
                return 0, "decode_deadline"
            if len(pending) == 1 and oldest_wait < self.coalesce_ns:
                return 0, "coalesce"
            mode, request_limit = "slack", 4

        chosen = tokens = 0
        for ordinal, _ in pending:
            if chosen >= min(slots, request_limit):
                break
            length = prompt_length(ordinal)
            if chosen and tokens + length > self.prefill_tokens:
                break
            chosen += 1
            tokens += length
        return chosen, mode

    def record(self, mode, opened, wave_ns):
        self.counts[f"{mode}_waves"] += 1
        self.counts[f"{mode}_prefills"] += opened
        self.wave_ns[mode] += wave_ns

    def report(self):
        return {"policy": self.policy.replace("-", "_"),
                "active_watermark": self.active_watermark, "slo_ms": self.slo_ns / MS,
                "max_wait_ms": self.max_wait_ns / MS, "max_prefill_tokens": self.prefill_tokens,
                "counts": dict(self.counts), "wave_ms": {k: v / MS for k, v in self.wave_ns.items()}}

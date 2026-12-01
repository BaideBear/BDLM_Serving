"""Pre-registered Q16/Q32 placement. One object lives for one request."""
from hashlib import sha256


class SwitchPolicy:
    def __init__(self, name, seed):
        if name not in ("fixed16", "fixed32", "blind", "debt"):
            raise ValueError(name)
        self.name = name
        self.seed = seed
        self.pair = 0
        self.pending = None

    def offer(self, m, d, eos_pending):
        if self.name == "fixed16":
            return 16
        if self.name == "fixed32" or m != 0 or eos_pending:
            return 32
        if self.pending is not None:
            offer, self.pending = self.pending, None
            return offer
        if self.name == "debt":
            low = 0 < d < 16
        else:
            key = f"llada-switch-v1:{self.seed}:{self.pair}".encode("ascii")
            low = sha256(key).digest()[0] < 128
        self.pair += 1
        offer = 16 if low else 32
        self.pending = 48 - offer
        return offer

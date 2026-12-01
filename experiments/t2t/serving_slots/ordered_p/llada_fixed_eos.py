"""Stop sampling once the head's decoded prefix reaches EOS; settle all dirty KV."""
from .llada_fixed_request import OrderedBackend
from .llada_open32 import B, Law
from .llada_v5_2b import FixedRequest, P


class PaidEOSRequest(FixedRequest):
    eos_stop = None
    eos_signal_F = None

    def _finish(self):
        lo = max(self.head, self.origin)
        if (self.dirty or len(self.tokens) != lo - self.origin
                or self.ids[self.eos_stop - 1] not in self.eos_ids
                or self.mask_id in self.ids[lo:self.eos_stop]):
            raise RuntimeError("Unsettled or incomplete EOS prefix")
        self.tokens.extend(self.ids[lo:self.eos_stop])
        self.done = True

    def _retire(self):
        if self.eos_stop is not None:
            # A final KV payment must never retire a suffix or promote a successor.
            return [], [], []
        return super()._retire()

    def _step(self, grant):
        if self.eos_stop is None:
            event = super()._step(grant)
            if self.done:
                return event
            for r in range(max(self.origin, self.head), min(self.head + B, self.end)):
                if self.ids[r] == self.mask_id:
                    break
                if self.ids[r] in self.eos_ids:
                    self.eos_stop, self.eos_signal_F = r + 1, len(self.records)
                    if not self.dirty:
                        self._finish()
                    break
            return event

        if not self.dirty or grant != self.q:
            raise RuntimeError("Invalid EOS settlement grant or debt")
        rows = tuple(sorted(self.dirty)[:grant])
        split = self.head + B
        event = self._call(rows, (), "paid_eos", head_rows=tuple(r for r in rows if r < split),
                           tail_rows=tuple(r for r in rows if r >= split))
        if not self.dirty:
            self._finish()
        return event

    def report(self):
        result = super().report()
        charges = [e for e in self.records if e["phase"] == "paid_eos"]
        paid_q = sum(e["q"] for e in charges)
        result.update(eos_signal_F=self.eos_signal_F, eos_stop=self.eos_stop,
                      eos_settle_F=len(charges), eos_settle_Q=paid_q,
                      joint_Q=sum(e["q"] for e in self.records if e["phase"] == "dense_joint"))
        if (result["Q"] != result["ordinary_Q"] + result["joint_Q"] + paid_q
                or result["F"] != result["ordinary_F"] + result["joint_F"] + len(charges)):
            raise RuntimeError("Final settlement did not reconcile with request bill")
        return result


def open_eos_request(model, prompt, offer, cap, mask_id, eos_ids):
    return PaidEOSRequest(OrderedBackend(model, len(prompt) + cap), prompt, offer=offer,
                          cap=cap, law=Law(*P), mask_id=mask_id, eos_ids=eos_ids)

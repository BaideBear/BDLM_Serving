"""Opt-in LLaDA request sharing prompt prefill, physical projection and commit."""
from .llada_budget_request import LLaDABudgetRequest
from .llada_ordinary_plan import B, LastAcceptance, Profile, select
from .unified_rows import Block


class LLaDAOrdinaryRequest(LLaDABudgetRequest):
    """One request class for all fixed offers; no stock W1/W2 execution."""

    def __init__(self, *args, profile=Profile(), **kwargs):
        self.profile = profile
        self._successor = None
        self._previous_acceptance = None
        super().__init__(*args, switchable=True, **kwargs)

    def _live(self, start, end):
        ids = self.x[0, start:end].tolist()
        span = set(range(start, end))
        masks = frozenset() if self.stopping else {
            start + i for i, token in enumerate(ids) if token == self.mask_id
        }
        return Block(start, end - start, masks, span & self.dirty,
                     span & self.bank.initialized), ids

    def _switch_plan(self, q):
        split = min(self.head + B, self.end)
        head, ids = self._live(max(self.head, self.origin), split)
        tail = None
        if not self.stopping and split < self.end:
            tail, _ = self._live(split, min(split + B, self.end))
        admitted = tail is not None and self._successor == tail.start
        has_eos = bool(set(ids) & self.eos_ids)
        plan, call, opened_now = select(
            q, head, tail, admitted=admitted, generated_eos=has_eos,
            stopping=self.stopping, profile=self.profile, previous=self._previous_acceptance,
            tick=len(self.records), context=self.head // B,
        )
        if opened_now:
            self._successor = tail.start
        elif not admitted:
            self._successor = None
        if q >= B:
            self._switch_evidence = dict(
                head_masks=len(head.masks), opened=admitted or opened_now,
                tail_resident=len(tail.resident) if admitted else 0,
            )
        self._ordinary_receipt = dict(
            rows=list(call.rows), sampled=list(call.sampled), paid_dirty=list(call.paid_dirty),
            optional_prefix=list(call.optional_prefix), full=call.full,
            head_start=head.start, head_size=head.size, head_mask_count=len(head.masks),
            tail_start=tail.start if admitted or opened_now else None,
            tail_size=tail.size if admitted or opened_now else None,
            opened_now=opened_now, generated_eos=has_eos, stopping=self.stopping,
        )
        if self.profile.open_signal == "last_acceptance":
            self._ordinary_head_sampled_masks = head.masks.intersection(call.sampled)
            self._ordinary_receipt.update(
                head_resident=len(head.resident), tail_exists=tail is not None, prior_admitted=admitted,
                head_sampled_masks=sorted(self._ordinary_head_sampled_masks),
                previous_acceptance=(vars(self._previous_acceptance).copy()
                                     if self._previous_acceptance is not None else None),
            )
        # The base uses dense_joint to accept current paid logits on a full
        # sampling call. A pure drain must take the ordinary drain path.
        phase = "dense_joint" if call.full else "sample" if call.sampled else "drain"
        return plan, call.sampled, phase, q

    def _step(self, q):
        receipt = super()._step(q)
        s = self._ordinary_receipt
        if receipt["rows"] != s["rows"] or receipt["sampled"] != s["sampled"]:
            raise RuntimeError("Shared plan differs from the executed ordinary call")
        if self.profile.open_signal == "last_acceptance":
            selected = self._ordinary_head_sampled_masks
            accepted = selected.intersection(receipt["admitted"])
            self._previous_acceptance = LastAcceptance(
                receipt["tick"], s["head_start"], receipt["context_version"], len(selected), len(accepted),
            )
        # The audit stays out of the frozen legacy step schema for direct parity.
        if getattr(self, "_record_ordinary", None) is not None:
            self._record_ordinary.append(s)
        return receipt

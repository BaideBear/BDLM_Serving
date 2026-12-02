"""Fixed-offer Gemma candidate. One sampler/KV lifecycle, from Q32 through Q512."""
from contextlib import nullcontext
from dataclasses import dataclass

from bdlm_serving.methods.t2t.active_coverage import ordinary_call
from bdlm_serving.methods.t2t.budget_family import Law
from bdlm_serving.methods.t2t.unified_rows import Block
from ..gemma_fixed_dual import AblationRequest, B, Canvas, FULL, TIERS
from ..gemma_fullstop import FullHeadStop, HeadTick
from ..gemma_strict_rows import RowPlan
from ..gemma_verified_eos import verified_end
from .gemma_stock_open_parent_experts import mixed_experts


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


@dataclass(frozen=True)
class Close:
    rows: tuple          # physical decoder addresses
    verify: tuple        # contiguous block-local rows to seal on this call
    route: str


def close_call(q, base, count, cursor, dirty):
    """No sampler in this phase; spend spare debt-payment rows on a measured prefix."""
    debt = set(dirty)
    if (type(q) is not int or q not in TIERS or count not in (1, 2)
            or (count == 2 and q != 2*B) or not 0 <= cursor < B
            or any(type(i) is not int or not base <= i < base+B*count for i in debt)
            or (cursor and debt)):
        raise ValueError("Invalid physical span, terminal cursor or unpaid writes")
    if q == 2*B:
        need(cursor == 0, "Unexpected partial verification in a fixed 2B request")
        return Close(tuple(range(base, base+B*count)), tuple(range(B)), "s_full_verify")
    if len(debt) > q:
        return Close(tuple(sorted(debt)[:q]), (), "drain")
    rows, end = set(debt), cursor
    while end < B and (base+end in rows or len(rows) < q):
        rows.add(base+end)
        end += 1
    verify = tuple(range(cursor, end))
    route = ("drain" if not verify else "verify" if not debt else
             "verify_paid" if len(verify) == q else "verify_paid_prefix")
    return Close(tuple(sorted(rows)), verify, route)


class CombinedRequest(AblationRequest):
    def __init__(self, model, data, *, q, seed, cap=2048):
        if type(q) is not int or q not in TIERS or cap not in range(B, 2049, B):
            raise ValueError("Expected a fixed registered offer and whole-canvas cap")
        super().__init__(model, data, q=q, seed=seed, max_new_tokens=cap, law=Law(1, 4),
                         ablation="00", top_gate="off", prefix_order="right", fuse_first_verify=True)
        # The registered single-B stop consumes *processed* full-head scores.
        # The two-canvas and sparse parents did not apply this stop.
        if q == B:
            self._initialize_single_b_stop()

    def _initialize_single_b_stop(self):
        cfg, unused = self.model._prepare_generation_config(None, max_new_tokens=self.max_new_tokens)
        need(not unused and (cfg.stability_threshold, cfg.confidence_threshold) == (1, .005),
             "Unexpected native stopping configuration")
        self.stop_observer = FullHeadStop.from_model(self.model, cfg)
        need(self.stop_observer.criterion is not None, "Missing native stop")
        self.fullstop = self.stop_at_single_b_only = self.stop_at_single_2b = True

    def step(self, q=None):
        if q is not None and (type(q) is not int or q != self.fixed_q):
            raise ValueError("Changing a fixed qualification offer is not allowed")
        return super().step(self.fixed_q)

    def _project(self, states, positions):
        base = self.origin+B*self.ordinal
        ctx = mixed_experts(self, positions, base+B) if len(states) == 2 else nullcontext()
        with ctx as stats:
            logits = super()._project(states, positions)
        if stats is not None:
            need(stats == dict(head_Q=B, tail_Q=B, mixed_layer_calls=30, expert_group_calls=60),
                 "Incomplete two-canvas expert projection")
        return logits

    def _close(self, states, q, base, debt, *, parked_successor=False, verify_minimum=None):
        h = states[0]
        call = close_call(q, base, len(states), self.cursor, debt)
        if not call.verify:
            return self._apply(states, call.rows, set(), (), (), q, call.route)
        need(h.rows.initialized == FULL and not h.can_sample and
             h.sampler.phase == ("closing" if self.cursor else "sample"), "Unready terminal head")
        start = self.cursor
        logits = self._project(states, call.rows)
        event = dict(tick=self.tick, ordinal=h.ordinal, q=len(call.rows), offer=q, route=call.route,
                     positions=list(call.rows), parts=[], decoder_Q=len(call.rows), decoder_F=1,
                     encoded=False, encoder_F=0, encoder_Q=0, discarded=[], promoted=None)
        for c in states:
            rows, s = c.rows, c.sampler
            sbase = self.origin+B*c.ordinal
            local = tuple(p-sbase for p in call.rows if sbase <= p < sbase+B)
            before = sorted(rows.dirty)
            need(rows.dirty.issubset(local) and rows._pending is None, "Unpaid terminal write")
            if rows.dirty or q == 2*B:
                transaction = RowPlan(q, local, (), (), ())
                rows._pending = transaction
                rows.finish(transaction)
            if c is h:
                if not start:
                    s.begin_close()
                # All head verify rows precede any non-overlapping debt rows.
                n = len(call.verify)
                need(call.rows[:n] == tuple(base+i for i in call.verify), "Invalid measured prefix slice")
                s.close_chunk(call.verify, lambda *_: logits[:, :n])
                self.cursor += n
            event["parts"].append(dict(ordinal=c.ordinal, phase="verify" if c is h else "drain",
                                       rows=list(local), sampled=[], prefix=[], dirty_before=before,
                                       dirty_after=sorted(rows.dirty), age_before=s.age, age_after=s.age,
                                       admitted=[], edited=[], revoked=[], input_changed=[]))
        if self.stop_observer is not None:
            self.stop_observer.observe(HeadTick(self.tick, h.ordinal, base, q), phase="verify")
        end = self.cursor
        event["verify_range"] = [start, end]
        if end == B:
            draft = [h.sampler._sealed[i] for i in range(B)]
            eos = verified_end(h.sampler._sealed, 0, end, self.eos)
            tail, bank = self.tail, self.bank
            encoded = self._commit()
            event.update(verified_head_ids=draft, verified_eos_end=eos, encoded=encoded,
                         encoder_F=int(encoded), encoder_Q=B*int(encoded))
            if encoded:
                need(self.bank is not bank and not self.bank.live and
                     self.cache.get_seq_length() == base+B, "Promotion reused a stale encoder epoch")
                if tail is not None:
                    need(self.sampler is tail.sampler and self.rows is tail.rows, "Lost promoted sampler")
                    event["promoted"] = tail.ordinal
            else:
                event["discarded"] = [tail.ordinal] if tail is not None else []
                self.bank = self.tail = None
        elif end >= (q if verify_minimum is None else verify_minimum) and not parked_successor:
            # The fused short prefix is not, by itself, an early-stop opportunity.
            eos = verified_end(h.sampler._sealed, 0, end, self.eos)
            if eos is not None:
                need(not h.rows.dirty and self.tail is None, "Unpaid EOS")
                self.tokens.extend(h.sampler._sealed[i] for i in range(eos))
                self.status = "done"
                self.lane = self.sampler = self.rows = self.bank = None
                event["verified_eos_end"] = eos
        self.tick += 1
        return event

    def _advance(self, q):
        if q != self.fixed_q:
            raise ValueError("Changing a fixed qualification offer is not allowed")
        return self._execute_offer(q)

    def _execute_offer(self, q, *, parked_successor=False, verify_minimum=None):
        h = Canvas(self.ordinal, self.rows, self.sampler)
        need(h.rows.status != "incomplete", "Denoising exhausted before canvas coverage")
        base, epoch_refresh = self.origin+B*self.ordinal, self.rebuild
        admitted = q >= 2*B and self.ordinal+1 < self.max_new_tokens//B and self.tail is None
        if admitted:
            self.tail = self._spawn()
        states = [h] + ([] if self.tail is None or parked_successor else [self.tail])
        if epoch_refresh:
            need(q >= B*len(states) and not self.bank.live and not self.cursor,
                 "First new-epoch projection cannot pay for promotion")
            self.rebuild = False
        blocks = []
        for c in states:
            off = self.origin+B*c.ordinal
            def absolute(rows):
                return frozenset(off+i for i in rows)
            blocks.append(Block(off, B, absolute(FULL-c.rows.accepted),
                                absolute(c.rows.dirty), absolute(c.rows.initialized)))
        debt = sorted(set().union(*(b.dirty for b in blocks)))
        if h.can_sample and h.sampler.phase == "sample":
            call = ordinary_call(q, B, blocks, sampling_open=True, law=self.law, frontier_width=0,
                                 separate_first_visits=True, resample_paid=True)
            cold = tuple(p for p in call.rows if p not in blocks[(p-base)//B].resident)
            sample = {p for p in call.sampled if states[(p-base)//B].can_sample}
            need(call.rows and tuple(debt[:q]) == call.paid_dirty, "Mandatory row mismatch")
            route = ("s_full_sample" if q == 2*B else "dense_single" if call.full else
                     "sparse" if sample else "drain")
            event = self._apply(states, call.rows, sample, call.optional_prefix, cold, q, route)
        else:
            event = self._close(states, q, base, debt, parked_successor=parked_successor,
                                verify_minimum=verify_minimum)
        event.update(dirty_before_absolute=debt,
                     dirty_after_absolute=sorted(self.origin+B*c.ordinal+i for c in states for i in c.rows.dirty),
                     sampled_absolute=[self.origin+B*p["ordinal"]+i for p in event["parts"] for i in p["sampled"]],
                     written_absolute=sorted({self.origin+B*p["ordinal"]+i for p in event["parts"]
                                              for k in ("input_changed","admitted","revoked") for i in p[k]}),
                     joint_admission=admitted, open_F=0, epoch_refresh=epoch_refresh)
        return event


def open_combined_request(model, data, *, q, seed, cap=2048):
    return CombinedRequest(model, data, q=q, seed=seed, cap=cap)

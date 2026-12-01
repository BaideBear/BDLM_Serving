"""Fixed S at 2B: two full physical blocks, one paid decoder call per tick."""
from hashlib import sha256
from inspect import signature

B = 256
Q = 2 * B
CAP = 2048
P = (1, 4)


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def geometry(origin, ordinal, cap):
    need(origin >= 0 and cap in range(B, CAP + 1, B) and 0 <= ordinal < cap // B,
         "Invalid fixed 2B geometry")
    base = origin + B * ordinal
    return tuple(range(base, min(base + Q, origin + cap)))


def terminal(draft, eos):
    need(len(draft) == B, "Only a paid full head draft may be committed")
    return next((i + 1 for i, token in enumerate(draft) if token in eos), None)


def request_class():
    from contextlib import nullcontext

    import torch
    from bdlm_serving.methods.t2t.active_coverage import ordinary_call
    from bdlm_serving.methods.t2t.budget_family import Law
    from bdlm_serving.methods.t2t.unified_rows import Block
    from experiments.t2t.serving_slots.gemma_fixed_dual import AblationRequest, Canvas, FULL
    from experiments.t2t.serving_slots.gemma_strict_rows import RowPlan

    from .gemma_stock_open_parent_experts import mixed_experts
    from .gemma_stock_open_parent_lqual import mask_tape, replay

    def frozen_options(seed, cap):
        return dict(q=Q, seed=seed, max_new_tokens=cap, ablation="00", law=Law(*P),
                    top_gate="off", prefix_order="right", fuse_first_verify=True)

    # The sealed overlay predates continuous_rng. Bind the exact call, not a
    # newer repository signature, before a device is acquired.
    signature(AblationRequest.__init__).bind(None, None, None, **frozen_options(0, CAP))
    signature(AblationRequest._project).bind(None, None, None)
    signature(AblationRequest._apply).bind(None, None, None, None, None, None, Q, "s_full_sample")

    class Q512S(AblationRequest):
        parent_signature = str(signature(AblationRequest.__init__))

        def __init__(self, model, data, *, seed, cap=CAP, diagnostics=None):
            self.diagnostics = diagnostics
            self.expert_tape = []
            self.projection_tape = []
            super().__init__(model, data, **frozen_options(seed, cap))

        def _live(self, states, positions):
            base = self.origin + B * self.ordinal
            cm = mixed_experts(self, positions, base+B) if len(states) == 2 else nullcontext()
            with cm as stats:
                logits = super()._project(states, positions)
            if stats is not None:
                need(stats == dict(head_Q=B, tail_Q=B, mixed_layer_calls=30,
                                   expert_group_calls=60), "Missing physical MoE split")
            return logits, stats

        def _project(self, states, positions):
            sc_counts = [len(c.sampler.sc) for c in states]
            if self.diagnostics is not None and len(states) == 2:
                key = {(0, 0): "cold", (B, 0): "warm_head_cold_tail",
                       (B, B): "warm_both"}.get(tuple(sc_counts))
                if key and key not in self.diagnostics:
                    # Replay the exact incoming state without advancing the sampler.
                    from unittest.mock import patch

                    with patch.object(self, "_project", lambda s, p: self._live(s, p)[0]):
                        self.diagnostics[key] = replay(self, *states, positions)
                    need(self.diagnostics[key]["strict_equal"], f"2B causal replay failed: {key}")
            def conditioning(_module, args):
                (signal,) = args
                need(signal.shape[1] == len(positions), "Physical SC width mismatch")
                for j, n in enumerate(sc_counts):
                    need(n in (0, B) and bool(signal[:, j*B:(j+1)*B].count_nonzero()) == bool(n),
                         "Cold/warm SC signal did not match its own canvas")

            with mask_tape(self, positions) as masks:
                hook = self.model.model.decoder.self_conditioning.pre_norm.register_forward_pre_hook(
                    conditioning)
                try:
                    logits, stats = self._live(states, positions)
                finally:
                    hook.remove()
            need(all(masks.values()), "Decoder block-causal mask mismatch")
            self.expert_tape.append(stats)
            self.projection_tape.append(dict(mask_layers=len(masks), sc_rows=sc_counts))
            return logits

        def _verify_head(self, states, pos):
            head, *successor = states
            need(self.cursor == 0 and head.rows.initialized == FULL and not head.can_sample,
                 "Invalid fixed-S terminal sweep")
            logits = self._project(states, pos)
            parts = []
            for c in states:
                rows, sampler = c.rows, c.sampler
                dirty = sorted(rows.dirty)
                before = sampler.rng.get_state()
                plan = RowPlan(Q, tuple(range(B)), (), (), ())
                rows._pending = plan
                rows.finish(plan)
                if c is head:
                    sampler.begin_close()
                    sampler.close_chunk(tuple(range(B)), lambda *_: logits[:, :B])
                need(torch.equal(before, sampler.rng.get_state()) and sampler.age == rows.age,
                     "Terminal writeback/verification advanced the RNG or denoise clock")
                parts.append(dict(ordinal=c.ordinal, phase="verify" if c is head else "drain",
                                  rows=list(range(B)), sampled=[], dirty_before=dirty, dirty_after=[],
                                  age_before=sampler.age, age_after=sampler.age))
            self.cursor = B
            draft = [head.sampler._sealed[i] for i in range(B)]
            end = terminal(draft, self.eos)
            tail = successor[0] if successor else None
            before_tokens, old_bank = len(self.tokens), self.bank
            encoded = self._commit()
            need(self.tokens[before_tokens:] == draft[:end] and
                 encoded == (end is None and len(self.tokens) < self.max_new_tokens),
                 "Paid EOS and commit disagree")
            if encoded:
                need(tail is not None and self.sampler is tail.sampler and self.rows is tail.rows
                     and self.bank is not old_bank and not self.bank.live
                     and self.cache.get_seq_length() == self.origin+B*self.ordinal,
                     "Encoder promotion must retain sampler, not decoder KV")
            else:
                self.tail = self.bank = None
            self.tick += 1
            return dict(parts=parts, encoded=encoded, promoted=tail.ordinal if encoded else None,
                        discarded=[tail.ordinal] if tail is not None and not encoded else [],
                        verified_eos_end=end, verified_head_ids=draft, written_absolute=[])

        def _advance(self, q):
            need(q == Q, "Fixed 2B only")
            head = Canvas(self.ordinal, self.rows, self.sampler)
            need(self.rows.status != "incomplete", "Head sampler exhausted before coverage")
            base, tick, ordinal = self.origin + B*self.ordinal, self.tick, self.ordinal
            pos = geometry(self.origin, ordinal, self.max_new_tokens)
            # First admission is inseparable from the corresponding full 2B projection.
            admitted = len(pos) == Q and self.tail is None
            if admitted:
                self.tail = self._spawn()
            states = [head] + ([self.tail] if self.tail is not None else [])
            need(len(pos) == B*len(states) and
                 all(c.ordinal == ordinal+j for j, c in enumerate(states)), "Wrong physical spans")
            epoch_refresh = self.rebuild
            if epoch_refresh:
                need(not self.bank.live and self.cursor == 0, "Stale decoder bank on promotion")
                self.rebuild = False  # All promoted rows are paid in today's new-epoch forward.
            debt = sorted(base+B*j+i for j, c in enumerate(states) for i in c.rows.dirty)
            sampled_head_eos = not self._no_accepted_eos(head)
            rng = [c.sampler.rng.initial_seed() for c in states]
            need(rng == [(self.seed+c.ordinal) % (1 << 64) for c in states]
                 and len({id(c.sampler.rng) for c in states}) == len(states), "RNG stream changed")
            sampling = head.can_sample and head.sampler.phase == "sample"
            if sampling:
                blocks = []
                for j, c in enumerate(states):
                    start = base + j*B
                    absolute = lambda rows: frozenset(start+i for i in rows)
                    blocks.append(Block(start, B, absolute(FULL-c.rows.accepted),
                                        absolute(c.rows.dirty), absolute(c.rows.initialized)))
                call = ordinary_call(q, B, blocks, sampling_open=True, law=self.law,
                                     frontier_width=0, separate_first_visits=True, resample_paid=True)
                need(call.full and call.rows == pos and not call.optional_prefix
                     and list(call.paid_dirty) == debt, "Not the full-fit ordinary S decision")
                # Follow the common first-visit rule. A closed successor still pays its rows.
                sample = {i for i in call.sampled if states[(i-base)//B].can_sample}
                need(bool(sample), "Empty ordinary sample")
                cold = tuple(i for i in pos if i not in blocks[(i-base)//B].resident)
                route = "s_full_sample"
                event = self._apply(states, pos, sample, (), cold, q, route)
                event["written_absolute"] = sorted(
                    self.origin+B*p["ordinal"]+i for p in event["parts"]
                    for i in set().union(*(p[k] for k in ("input_changed", "admitted", "revoked"))))
            else:
                route = "s_full_verify"
                event = self._verify_head(states, pos)
            need(self.tick == tick+1, "Not exactly one paid decoder call")
            event.update(tick=tick, ordinal=ordinal, route=route, q=len(pos), offer=q,
                         positions=list(pos), joint_admission=admitted, epoch_refresh=epoch_refresh,
                         open_F=0, rng_seed=rng, sampled_head_eos=sampled_head_eos,
                         dirty_before_absolute=debt,
                         dirty_after_absolute=sorted(self.origin+B*c.ordinal+i for c in states
                                                     for i in c.rows.dirty))
            return event

    return Q512S


def digest(raw):
    return sha256(raw).hexdigest()

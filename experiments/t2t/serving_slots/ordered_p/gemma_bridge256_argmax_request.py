"""Independent Q32 transactions around the unmodified native Q256 step."""
from copy import copy
from threading import current_thread
from unittest.mock import patch

from .gemma_bridge256_argmax import (
    ARMS, B, BRIDGE, OPEN_ROUTE, OPEN_ROWS, REBUILD_ROUTE, STRONG,
    audit_bridge_report, open_event_contract, require, signal_offer,
)
from .gemma_open32 import P, inject_stage


def request_class():
    inject_stage()
    import torch
    from experiments.t2t.serving_slots.gemma_fixed_dual import Canvas, StrictRows, WaveKV
    from experiments.t2t.serving_slots.gemma_native_argmax_request import NativeArgmaxRequest
    from experiments.t2t.serving_slots.gemma_strict_rows import RowPlan
    from experiments.t2t.serving_slots.gemma_strict_sampler import SelectedRowSampler

    local = tuple(range(OPEN_ROWS))

    class ArgmaxOpen32Request(NativeArgmaxRequest):
        def __init__(self, model, data, *, arm, p, seed, max_new_tokens=2048):
            if arm not in ARMS or not isinstance(p, P):
                raise ValueError("Expected registered bridge arm and frozen P")
            super().__init__(model, data, seed=seed, max_new_tokens=max_new_tokens,
                             paid_verify=False)
            self.arm, self.p = arm, p
            self.bridge_pending = self.bridge_tail = self.bridge_rebuild = None
            self.bridge_signals, self.records, self.opened = [], [], set()
            self.bridge_probe = None

        @property
        def cap_blocks(self):
            return self.max_new_tokens // B

        def _head_stamp(self):
            r, s = self.rows, self.sampler
            return dict(sampler_age=s.age, initialized=sorted(r.initialized),
                        accepted=sorted(r.accepted), dirty=sorted(r.dirty))

        def _offer(self, *, advanced):
            # Avoid touching any native S state or RNG.
            if self.arm == "S" or self.status != "ready" or self.bridge_tail is not None:
                return None, None
            rows = self.rows
            unresolved = B - len(rows.accepted)
            if self.arm == "L" and (advanced or not 0 < unresolved <= B // 4):
                return None, None
            if self.arm == "D" and not advanced:
                return None, None
            accepted = self.sampler.ids[0, sorted(rows.accepted)].tolist()
            return signal_offer(
                arm=self.arm, step=self.tick, head=self.ordinal, origin=self.origin,
                unresolved=unresolved, accepted_ids=accepted, eos=self.eos,
                cap_blocks=self.cap_blocks, head_advanced=advanced, opened=self.opened,
                has_clean_snapshot=bool(rows.initialized - rows.dirty),
            )

        def _bridge_project(self, canvas, pos, *, previous=None, dirty=(), perturb=None):
            """Project only Q32; a tail fork reads real previous-step head KV.

            Forked tensors are read-only: appending the next block must force
            WaveKV.begin to allocate new backing storage before any write.
            """
            from experiments.t2t.serving_slots.gemma_unified_audit import projectors

            original = self.bank
            bank = WaveKV(B)
            if previous is not None:
                require(original.live == list(previous) and original.positions == list(previous)
                        and original.base == previous[0] and original.capacity == B,
                        "OPEN requires the last physical Q256 head snapshot")
                require(original.visited == set(range(len(self.model.model.decoder.layers))),
                        "Incomplete prior head KV")
                bank = copy(original)
                bank.buffers = original.buffers.copy()
                bank._written = {layer: set(written) for layer, written in original._written.items()}
                bank.prefix_lengths = original.prefix_lengths.copy()
                require(pos[0] == original.base + original.capacity, "OPEN would alias parent storage")

            layers = {}
            extend = bank.extend
            previous = () if previous is None else previous
            visible = [x for x in previous if x not in dirty]
            require(not previous or visible, "No clean head snapshot to read")

            def guarded(layer, q, k, v, mask=None):
                kk, vv, mm = extend(layer, q, k, v, mask)
                if previous:
                    require(bank.buffers[layer][0] is not original.buffers[layer][0]
                            and bank.buffers[layer][1] is not original.buffers[layer][1],
                            "OPEN wrote into parent storage")
                live = [*previous, *pos]
                require(bank.live == live and mm.dtype == torch.bool
                        and bool(mm[..., -len(live):].all()), "Wrong OPEN/rebuild block visibility")
                mm = mm.clone()
                indices = [i - len(live) for i, p in enumerate(live) if p in dirty]
                mm[..., indices] = False
                want = torch.tensor([p not in dirty for p in live], device=q.device)
                require(torch.equal(mm[..., -len(live):], want.expand_as(mm[..., -len(live):])),
                        "OPEN leaked dirty head KV")
                if perturb is not None:
                    require(perturb in live, "Counterfactual key not present")
                    vv = vv.clone()
                    vv[..., live.index(perturb) - len(live), :] += 8
                layers[layer] = dict(prefix=bank.prefix_lengths[layer], head_visible=len(visible),
                                     head_masked=len(indices), own_visible=OPEN_ROWS)
                return kk, vv, mm

            epoch = self.cache.get_seq_length()
            self.bank = bank
            try:
                with patch.object(bank, "extend", guarded), projectors(self.model) as (sites, seen):
                    logits = self._project([canvas], pos)
            finally:
                self.bank = original
            require(self.cache.get_seq_length() == epoch and seen == [list(pos)] and sites
                    and all(widths == [OPEN_ROWS] for widths in sites.values())
                    and set(layers) == set(range(len(self.model.model.decoder.layers))),
                    "Wrong Q32 projection, layer coverage or encoder epoch")
            evidence = dict(epoch=epoch, visible_head=visible, masked_head=sorted(dirty),
                            layer_visibility=layers,
                            projection_widths={f"{i}.{name}": v for (i, name), v in sites.items()})
            return logits, bank, evidence

        def _bridge_open(self, token):
            tail = token.kind == "tail"
            current, signal = self._offer(advanced=not tail)
            require(current == token and token.after_F == token.parent_version == self.tick
                    and self.bridge_signals[-1] == signal, "OPEN signal expired or changed")
            target, remainder = divmod(token.block_start - self.origin, B)
            require(remainder == 0 and target == self.ordinal + int(tail), "Invalid OPEN target")
            # No _spawn and no use of the head's continuous Generator. D and L
            # use the same private sampler law and seed at a given target.
            native = self.sampler
            s = SelectedRowSampler(cap=B, vocab_size=native.vocab, device=native.ids.device,
                                   embedding_dtype=native.dtype, seed=(self.seed + target) % (1 << 64))
            rows = StrictRows(s.steps, seed=self.seed, ordinal=target)
            canvas = Canvas(target, rows, s)
            pos = tuple(token.block_start + i for i in local)
            before = self._head_stamp()
            previous = tuple(range(token.parent_start, token.block_start)) if tail else None
            dirty = {token.parent_start + i for i in self.rows.dirty} if tail else set()
            native_rng = native.rng.get_state()
            native_ids_version = native.ids.clone()
            if self.bridge_probe is not None:
                self.bridge_probe(self, canvas, pos, previous, dirty)
            logits, bank, evidence = self._bridge_project(canvas, pos, previous=previous, dirty=dirty)
            start_ids = s.ids[0, list(local)]
            change = s.consume(local, logits)
            plan = RowPlan(OPEN_ROWS, local, local, local, ())
            rows._pending = plan
            changed = (start_ids != s.ids[0, list(local)]).tolist()
            rows.finish(plan, accepted_after=s.accepted[0, list(local)].tolist(), input_changed=changed)
            require(self._head_stamp() == before and torch.equal(native_rng, native.rng.get_state())
                    and torch.equal(native_ids_version, native.ids)
                    and self.sampler is native and self.tick == token.after_F and s.rng is not native.rng,
                    "OPEN mutated native head state")
            part = dict(ordinal=target, phase="sample", rows=list(local), sampled=list(local),
                        prefix=[], dirty_before=[], dirty_after=sorted(rows.dirty),
                        age_before=0, age_after=1, admitted=list(change.admitted),
                        edited=list(change.edited), revoked=list(change.revoked),
                        input_changed=[i for i, v in zip(local, changed) if v])
            event = self._extra_event(OPEN_ROUTE, pos, part, evidence)
            event.update(opened=token.block_start, bridge=dict(
                kind=token.kind, token=token.__dict__, target_ordinal=target, parked=tail,
                tail_debt_after=[token.block_start+i for i in sorted(rows.dirty)]))
            for key, value in before.items():
                event[f"head_{key}_before"] = event[f"head_{key}_after"] = value
            open_event_contract(event, target_ordinal=target, origin=self.origin)
            self.opened.add(token.block_start)
            if tail:
                self.bridge_tail = (canvas, token)  # Never retain its old-epoch KV.
            else:
                self._inherit(canvas)
                self.bank = bank  # Actual same-epoch pre-renoise K/V; dense pays D's debt.
            return event

        def _inherit(self, canvas):
            s = self.sampler
            require(self.ordinal == canvas.ordinal and s.age == self.rows.age == 0
                    and not (self.rows.initialized or self.bank.live or self.bank.buffers)
                    and canvas.rows.initialized == set(local) and canvas.sampler.age == 1,
                    "Expected a fresh native canvas at promotion")
            # Upstream already made the genuine continuous initialization draw.
            # Preserve its generator and the 224 cold rows; carry only OPEN32 state.
            s.ids[:, :OPEN_ROWS] = canvas.sampler.ids[:, :OPEN_ROWS]
            s.accepted[:, :OPEN_ROWS] = canvas.sampler.accepted[:, :OPEN_ROWS]
            s.sc.update(canvas.sampler.sc)
            s.age, s.sample_q = canvas.sampler.age, canvas.sampler.sample_q
            self.rows = canvas.rows

        def _extra_event(self, route, pos, part, evidence):
            return dict(tick=self.tick, ordinal=self.ordinal, offer=OPEN_ROWS, q=OPEN_ROWS,
                        route=route, phase=route, positions=list(pos), parts=[part], encoded=False,
                        encoder_F=0, encoder_Q=0, decoder_F=1, decoder_Q=OPEN_ROWS,
                        generation_F=1, physical_generation_Q=OPEN_ROWS, **evidence)

        def _rebuild_open(self):
            token = self.bridge_rebuild
            base = self.origin + B * self.ordinal
            require(token.block_start == base and not self.bank.live and not self.bank.buffers
                    and self.cache.get_seq_length() == base, "Wrong rebuild epoch or old-epoch KV retained")
            rows = self.rows
            dirty, age = sorted(rows.dirty), self.sampler.age
            pos = tuple(base+i for i in local)
            _, bank, evidence = self._bridge_project(Canvas(self.ordinal, rows, self.sampler), pos)
            plan = RowPlan(OPEN_ROWS, local, (), (), ())
            rows._pending = plan
            rows.finish(plan)
            require(not rows.dirty and rows.age == self.sampler.age == age and bank.live == list(pos),
                    "Rebuild did not pay the carried dirty rows")
            self.bank, self.bridge_rebuild = bank, None
            event = self._extra_event(REBUILD_ROUTE, pos, dict(
                ordinal=self.ordinal, phase="rebuild", rows=list(local), sampled=[],
                dirty_before=dirty, dirty_after=[], age_before=age, age_after=age), evidence)
            event["bridge"] = dict(kind="rebuild", target_ordinal=self.ordinal, token=token.__dict__)
            return event

        @torch.inference_mode()
        def bridge_step(self):
            if current_thread() is not self._owner or self.status != "ready":
                raise RuntimeError(f"bridge request is {self.status} or not on its owning lane")
            if self.arm == "S":
                event = super().step(B)
                self.records.append(event)
                return [event]
            try:
                if self.bridge_pending is not None:
                    token, self.bridge_pending = self.bridge_pending, None
                    event = self._bridge_open(token)
                elif self.bridge_rebuild is not None:
                    event = self._rebuild_open()
                else:
                    event = super().step(B)
                    if self.bridge_tail is not None and (event["encoded"] or self.status == "done"):
                        (canvas, token), self.bridge_tail = self.bridge_tail, None
                        if event["encoded"]:
                            self._inherit(canvas)
                            self.bridge_rebuild = token
                            event["bridge"] = dict(promoted_open32=True, target_ordinal=canvas.ordinal)
                        else:
                            event["bridge"] = dict(discarded_open32=True, target_ordinal=canvas.ordinal)
                    if self.bridge_rebuild is None:
                        token, signal = self._offer(advanced=event["encoded"])
                        if token is not None:
                            self.bridge_pending = token
                            self.bridge_signals.append(signal)
                self.records.append(event)
                return [event]
            except BaseException:
                self.status = "failed"
                self.bridge_pending = self.bridge_tail = self.bridge_rebuild = None
                raise

        def bridge_report(self):
            if self.status not in ("done", "failed"):
                raise RuntimeError("unfinished bridge request")
            trace = list(self.records)
            opens = [e for e in trace if e["route"] == OPEN_ROUTE]
            rebuilds = [e for e in trace if e["route"] == REBUILD_ROUTE]
            parents = [e for e in trace if e["route"] == "dense_single"]
            parent_bill = self._bridge_parent_metrics(parents)
            report = dict(kind=BRIDGE, parent_kind=STRONG, arm=self.arm,
                          p=str(self.p), p_sha=self.p.digest(), q=B,
                          status=self.status, output_ids=list(self.tokens),
                          origin=self.origin, cap=self.max_new_tokens, eos=sorted(self.eos),
                          trace=trace, parent_trace=parents, parent_bill=parent_bill,
                          open_F=len(opens), open_Q=OPEN_ROWS*len(opens), debt_F=0, debt_Q=0,
                          rebuild_F=len(rebuilds), rebuild_Q=OPEN_ROWS*len(rebuilds),
                          F=sum(e["generation_F"] for e in trace),
                          Q=sum(e["physical_generation_Q"] for e in trace),
                          max_decoder_Q=max((e["q"] for e in trace), default=0),
                          opened=sorted(self.opened), signals=self.bridge_signals)
            report["failures"] = audit_bridge_report(report, arm=self.arm, p=self.p)
            return report

        def _bridge_parent_metrics(self, parents):
            encoded = sum(bool(e["encoded"]) for e in parents)
            eq = sum(e["encoder_Q"] for e in parents)
            return dict(D=len(parents), D_Q=B*len(parents), E=encoded, E_Q=eq,
                        F=len(parents)+encoded, Q=B*len(parents)+eq, blocks=encoded+1,
                        hits=sum(bool(e["fullstop"]["hit"]) for e in parents),
                        prefill_Q=self.origin, sample_D=len(parents), verify_D=0)

    return ArgmaxOpen32Request

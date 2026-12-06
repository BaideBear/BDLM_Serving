"""Split the sealed LLaDA controller at its projection boundary for SRT batching."""
from copy import copy
from dataclasses import dataclass
from functools import cached_property, lru_cache
from os import environ
from struct import pack, unpack
from time import perf_counter_ns
from typing import NamedTuple

import torch

from bdlm_serving.methods.t2t.active_coverage import OrdinaryCall
from bdlm_serving.methods.t2t.budget_family import ranked_mask_and_prefix, ranked_prefix_count
from experiments.t2t.serving_slots.ordered_p.llada_combined_request import CombinedRequest
from experiments.t2t.serving_slots.ordered_p.llada_fixed_request import select_edits
from experiments.t2t.serving_slots.ordered_p.llada_open32 import B, NONCONVERGENT, Law, Request, ordinary
from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import FixedRequest

from .mixedq_budget_input import InvalidBudgetVector, ReadyBudget
from .mixedq_plan import q_tiers


@dataclass(frozen=True)
class Projection:
    rows: tuple
    sampled: tuple
    phase: str
    inputs: tuple
    keys: frozenset
    end: int
    paid_dirty: tuple
    request_id: str
    revision: int
    requested_q: int

    @cached_property
    def ordered_keys(self):
        return tuple(sorted(self.keys))


@dataclass(frozen=True)
class BudgetQuote:
    rows: tuple
    sampled: tuple
    phase: str
    revision: int


class BudgetUsage(NamedTuple):
    rows: int
    sampled: bool
    tail: bool
    closes_head: bool
    pays_head: bool


class _JointChoice(NamedTuple):
    rows: tuple
    sampled: tuple
    head_rows: tuple
    tail_rows: tuple


class _Planned(Exception):
    pass


_SET_WINDOWS = environ.get("MIXEDQ_SET_WINDOWS") == "1"


@lru_cache(maxsize=256)
def _window_positions(start, end):
    # Only immutable geometry is shared, never a request's resident or dirty KV.
    return frozenset(range(start, end))


def _bounded_visibility(ctrl, rows, prefix):
    if (prefix is None or not rows or rows[0] < ctrl.head
            or not prefix.issubset(ctrl.initialized) or not prefix.isdisjoint(ctrl.dirty)):
        return None
    if rows != tuple(sorted(set(rows))) or rows[-1] >= ctrl.end:
        raise RuntimeError("Invalid physical query set")
    upper = (rows[-1] // B + 1)*B
    if _SET_WINDOWS and upper - ctrl.head <= 2*B:
        active = ctrl.initialized.intersection(_window_positions(ctrl.head, upper))
        active.difference_update(ctrl.dirty)
    else:
        active = {p for p in range(ctrl.head, upper)
                  if p in ctrl.initialized and p not in ctrl.dirty}
    active.update(rows)
    return prefix.union(active), max(active)+1


class _Boundary(Request):
    """After CombinedRequest adds one-shot resamples, before Request projects."""

    def _call(self, rows, sampled, phase, **kw):
        if self.backend is _ROWS_ONLY:
            raise _Planned((rows, tuple(sampled), phase))
        self.backend.sampling = (tuple(sampled), phase)
        if (type(self.backend) is _Payment and self.backend.compact_event
                and self.arm == "S" and type(self.records) is _PaidEventCount
                and kw.get("token") is None):
            # The FIFO collector consumes this transition, not a detailed history.
            # Keep projection, sampler, retirement, and PaidEOS's outer step intact.
            event, logits = self._project(rows, phase)
            edits = (self.backend.sample(logits, rows, sampled, [self.ids[r] for r in sampled], self.mask_id)
                     if sampled else {})
            row_set, sampled_set = set(rows), set(sampled)
            if not sampled_set.issuperset(edits) or not row_set.issuperset(sampled_set):
                raise RuntimeError("Attempted an unmeasured token change")
            updates = [(r, self.ids[r], v) for r, v in sorted(edits.items()) if self.ids[r] != v]
            debt = self.dirty - row_set
            for r, _, value in updates:
                self.ids[r] = value
                debt.add(r)
            self.dirty = debt
            head = self.head
            retired, promoted, _ = self._retire()
            self.stall = 0 if retired else self.stall+1
            self.version += 1
            event.update(F_index=len(self.records)+1, head_start=head, offer=self.q,
                         tail_rows=list(kw.get("tail_rows", ())), updates=updates,
                         retired=retired, promoted=promoted)
            self.records.append(event)
            return event
        return super()._call(rows, sampled, phase, **kw)

    def block(self, start):
        backend = self.backend
        paying = type(backend) is _Payment
        if type(backend) is _Capture or (paying and not backend.used):
            snapshot = backend.prewrite_head
            if snapshot is not None and snapshot[0] == start and snapshot[1] == self.version:
                if paying:
                    backend.reused_prewrite_head = True
                return snapshot[2]
        observe = paying and backend.used and backend.observe_head
        if (observe and backend.paid_block_factory is not None and start == self.head
                and self.eos_stop is None):
            result = backend.paid_block_factory(self, start)
            if result is not None:
                if backend.audit_paid_block and result[0] != super().block(start):
                    raise RuntimeError("Native paid head differs from the frozen controller Block")
                backend.packed_heads_built += 1
                backend.next_head = (start, *result)
                return result[0]
        block = super().block(start)
        if observe:
            backend.next_head = (start, block)
        return block

    def _project(self, rows, phase):
        backend = self.backend
        if type(backend) is _Capture:
            backend.try_prefix(self, rows)
        elif type(backend) is _Payment and backend.prefix is not None:
            visibility = _bounded_visibility(self, rows, backend.prefix)
            if visibility is not None:
                keys, end = visibility
                proof, logits = backend.project(rows, tuple(self.ids[p] for p in rows), keys, end)
                if proof["q"] != len(rows) or proof["F"] != 1 or proof["visible_kv"] != end:
                    raise RuntimeError("Physical query/forward accounting mismatch")
                self.initialized.update(rows)
                backend.reused_prefix = True
                masked = ([] if _SET_WINDOWS and len(keys) == end else
                          [p for p in range(self.head, end) if p not in keys])
                return dict(**proof, phase=phase, rows=list(rows), masked_kv=masked), logits
        return super()._project(rows, phase)


class _Controller(CombinedRequest, _Boundary):
    pass


class _ReuseSelectedChoice(FixedRequest):
    def _step(self, grant):
        # PaidEOSRequest still wraps this method and checks the new EOS prefix.
        payment = self.backend
        if type(payment) is _Payment and payment.selected_choice is not None:
            if grant != self.q or self.pending is not None:
                raise RuntimeError("Unexpected external grant/OPEN")
            if self.stall >= 8*B+2:
                raise RuntimeError(NONCONVERGENT)
            choice = payment.selected_choice
            if type(choice) is _JointChoice:
                if self.q != 2*B or self.head+2*B > self.end or self.eos_in(self.head):
                    raise RuntimeError("Prepared joint projection has lost its authorization")
                return self._call(choice.rows, choice.sampled, "dense_joint",
                                  head_rows=choice.head_rows, tail_rows=choice.tail_rows)
            return self._call(choice.rows, choice.sampled, "ordinary",
                              head_rows=choice.rows, prefix=choice.optional_prefix)
        return super()._step(grant)


class _ReuseChoiceController(CombinedRequest, _ReuseSelectedChoice, _Boundary):
    def _call(self, rows, sampled, phase, **kw):
        backend = self.backend
        if type(backend) is _Capture and backend.prepare_joint and phase == "dense_joint":
            # Capture the input to CombinedRequest's one-shot resampling. The
            # copied controller can preview it, but only payment changes the real ledger.
            backend.selected_choice = None, _JointChoice(rows, sampled, kw["head_rows"], kw["tail_rows"])
        return super()._call(rows, sampled, phase, **kw)


def _ordinary_head_choice(q, head, law):
    dirty = tuple(sorted(head.dirty))
    if q == B and head.masks:
        span = tuple(range(head.start, head.start+head.size))
        return OrdinaryCall(span, span, dirty, (), True)
    paid = dirty[:q]
    room = q-len(paid)
    if not room or not head.masks:
        return OrdinaryCall(paid, (), paid, (), False)
    masks = tuple(sorted(head.masks-head.dirty))
    anchor = min(head.masks)
    prefix = tuple(sorted((p for p in head.resident-head.dirty if p < anchor), reverse=True))
    picked, refresh = ranked_mask_and_prefix(room, B, masks, prefix, True, law)
    sampled = tuple(sorted((*picked, *refresh)))
    rows = tuple(sorted((*paid, *sampled))) if sampled else paid
    return OrdinaryCall(rows, sampled, paid, refresh, False)


class _Capture:
    def __init__(self, prefix=None, profile=None, prefix_prepare_ns=0):
        self.prefix = prefix
        self.profile = profile
        self.reused_prefix = False
        self.direct_rows = False
        self.prewrite_head = None
        self.prepare_joint = False
        self.selected_choice = None
        self.prefix_prepare_ns = prefix_prepare_ns
        self.projection_start_ns = 0

    def try_prefix(self, ctrl, rows, *, direct_rows=False):
        if self.profile is not None:
            self.projection_start_ns = perf_counter_ns()
        visibility = _bounded_visibility(ctrl, rows, self.prefix)
        if visibility is None:
            return
        keys, end = visibility
        self.reused_prefix = True
        self.direct_rows = direct_rows
        self.project(rows, tuple(ctrl.ids[p] for p in rows), keys, end)

    def project(self, rows, inputs, clean, end):
        sampled, phase = self.sampling
        inputs, clean = tuple(inputs), frozenset(clean)
        if self.profile is not None:
            key_ns = perf_counter_ns()-self.projection_start_ns+self.prefix_prepare_ns
            self.profile.append((key_ns, self.reused_prefix, self.direct_rows))
        raise _Planned((rows, sampled, phase, inputs, clean, end))


_ROWS_ONLY = object()
# Torch compares the original scalar against a float32 confidence tensor.
_MASK_THRESHOLD = unpack("=f", pack("=f", .85))[0]


@dataclass(frozen=True)
class _HostScores:
    drafts: list
    confidence: list


class _WaveEdits(NamedTuple):
    scores: _HostScores
    olds: list
    edits: dict
    mask: int


def prepare_wave_edits(selected, scores):
    """Stage host decisions before mutating any request. Project/sample still verify payment."""
    out = []
    for (live, call, _), score in zip(selected, scores, strict=True):
        if not call.sampled:
            out.append(None)
            continue
        if not isinstance(score, _HostScores):
            raise ValueError("batched settlement requires host scores")
        ctrl = live.state.ctrl
        olds = [ctrl.ids[p] for p in call.sampled]
        edits = _select_host_edits(call.sampled, olds, score, ctrl.mask_id)
        out.append(_WaveEdits(score, olds, edits, ctrl.mask_id))
    return out


def _select_host_edits(sampled, old_ids, scores, mask_id):
    owner = next((pos // B for pos, old in zip(sampled, old_ids, strict=True) if old == mask_id), None)
    weak = None
    if owner is not None:
        group = [i for i, (pos, old) in enumerate(zip(sampled, old_ids, strict=True))
                 if old == mask_id and pos // B == owner]
        if not any(scores.confidence[i] > _MASK_THRESHOLD for i in group):
            weak = max(group, key=scores.confidence.__getitem__)
    return {pos: token
            for i, (pos, old, token, conf) in enumerate(zip(sampled, old_ids, scores.drafts,
                                                           scores.confidence, strict=True))
            if token != old and (i == weak or conf > (_MASK_THRESHOLD if old == mask_id else .50))}


def _draft_confidence(scores):
    scores = scores.float()
    draft = scores.argmax(-1, keepdim=True)
    return draft, scores.softmax(-1).gather(-1, draft)


def sampled_decoder_rows(calls, qo_indptr):
    return tuple(start+call.rows.index(p) for call, start in zip(calls, qo_indptr[:-1], strict=True)
                 for p in call.sampled)


def _joint_transfers(drafts, confidence, old, pos, owner, mask, count):
    """Ragged equivalent of SGLang JointThreshold, with our owner/tie semantics."""
    is_mask = old == mask
    block = pos // B
    sentinel = torch.iinfo(torch.long).max
    first = torch.full((count,), sentinel, device=pos.device)
    first.scatter_reduce_(0, owner, torch.where(is_mask, block, sentinel), reduce="amin")
    eligible = is_mask & (block == first[owner])
    best = confidence.new_full((count,), -float("inf"))
    best.scatter_reduce_(0, owner, torch.where(eligible, confidence, -float("inf")), reduce="amax")
    weak = eligible & (confidence == best[owner]) & (confidence <= _MASK_THRESHOLD)
    rank = torch.arange(old.numel(), device=old.device)
    fallback = torch.full_like(first, sentinel)
    fallback.scatter_reduce_(0, owner, torch.where(weak, rank, sentinel), reduce="amin")
    transfer = torch.where(is_mask, confidence > _MASK_THRESHOLD, confidence > .50) | (rank == fallback[owner])
    return torch.where(transfer, drafts, old)


def _device_wave_edits(drafts, confidence, calls, states):
    # Only sampled rows go through LM postprocessing, including for a 2B call.
    host = []
    parts = []
    for i, (call, state) in enumerate(zip(calls, states, strict=True)):
        olds = [state.ctrl.ids[p] for p in call.sampled]
        parts.append(olds)
        host.extend((o, p, i, state.mask_id) for o, p in zip(olds, call.sampled))
    old, pos, owner, mask = torch.tensor(host, dtype=torch.long, device=drafts.device).T
    updates = _joint_transfers(drafts.flatten(), confidence.flatten(), old, pos, owner, mask, len(calls))
    # One return transfer; keep gate confidence bitwise FP32 (including >= .50).
    packet = torch.stack((updates.int(), confidence.flatten().view(torch.int32))).cpu()
    ids = packet[0].tolist()
    conf = packet[1].view(torch.float32).tolist()
    start, out = 0, []
    for c, state, olds in zip(calls, states, parts, strict=True):
        end = start + len(olds)
        edits = {p: v for p, o, v in zip(c.sampled, olds, ids[start:end]) if o != v}
        out.append(_WaveEdits(_HostScores([], conf[start:end]), olds, edits, state.mask_id) if olds else None)
        start = end
    return out


def collect_sampled_scores(logits, calls, qo_indptr, *, host_edit_selection=False, packed_logits=False,
                           device_edit_states=None, carry_context=None, shared=None):
    """Stage the sampled rows' FP32 confidence and top token once per decoder wave."""
    if packed_logits:
        if logits.shape[0] != (shared[0].offsets[-1] if shared else sum(len(call.sampled) for call in calls)):
            raise ValueError("packed logits must have one row for each requested sample")
        if not logits.shape[0]:
            return (None,) * len(calls)
        pieces = logits.split(128)
    else:
        rows = shared[0].indices if shared else sampled_decoder_rows(calls, qo_indptr)
        if not rows:
            return (None,) * len(calls)
        selected_rows = shared[2] if shared else torch.tensor(rows, device=logits.device, dtype=torch.long)
        pieces = (logits.index_select(0, indices) for indices in selected_rows.split(128))
    # Bound the temporary full-vocabulary FP32 tensors independently of physical batch size.
    drafts, confidences = zip(*(_draft_confidence(piece) for piece in pieces))
    drafts = torch.cat(drafts)
    confidences = torch.cat(confidences)
    if carry_context is not None:
        from .mixedq_gpu_inputs import settle
        if packed_logits:
            selected_rows = carry_context[-1]
        return settle(drafts, confidences, calls, selected_rows, carry_context[:-1], shared=shared)
    if device_edit_states is not None:
        return _device_wave_edits(drafts, confidences, calls, device_edit_states)
    drafts = drafts.cpu()
    confidences = confidences.cpu()
    if host_edit_selection:
        drafts = drafts.flatten().tolist()
        confidences = confidences.flatten().tolist()
    scores = []
    start = 0
    for call in calls:
        end = start + len(call.sampled)
        result = None
        if end > start:
            pair = drafts[start:end], confidences[start:end]
            result = _HostScores(*pair) if host_edit_selection else pair
        scores.append(result)
        start = end
    return scores


class _Payment:
    def __init__(self, call, logits, *, prefill=False, gate_rows=(), sampled_scores=None, prefix=None,
                 observe_head=False, prewrite_head=None, selected_choice=None, paid_block_factory=None,
                 audit_paid_block=False):
        self.call, self.logits = call, logits
        self.sampling = ((), "prefill") if prefill else None
        self.used = False
        self.compact_event = False
        self.gate_rows = gate_rows
        self.spawn_fired = None
        self.sampled_scores = sampled_scores
        self.prefix = prefix
        self.reused_prefix = False
        self.observe_head = observe_head
        self.next_head = None
        self.paid_block_factory = paid_block_factory
        self.packed_heads_built = 0
        self.audit_paid_block = audit_paid_block
        self.prewrite_head = prewrite_head
        self.selected_choice = selected_choice
        self.reused_prewrite_head = False

    def project(self, rows, inputs, clean, end):
        c = self.call
        if (self.used or c.rows != rows or c.inputs != tuple(inputs) or c.keys != clean
                or c.end != end or self.sampling != (c.sampled, c.phase)):
            raise RuntimeError("Paid projection differs from the frozen controller")
        self.used = True
        return dict(F=1, q=len(rows), visible_kv=end), self.logits

    def sample(self, logits, rows, sampled, old_ids, mask_id):
        if not self.used or logits is not self.logits:
            raise RuntimeError("Sampler received unpaid logits")
        staged = self.sampled_scores if type(self.sampled_scores) is _WaveEdits else None
        scores = staged.scores if staged is not None else self.sampled_scores
        host_scores = isinstance(scores, _HostScores)
        if scores is None:
            token, conf = _draft_confidence(logits[[rows.index(p) for p in sampled]])
        elif tuple(sampled) != self.call.sampled:
            raise RuntimeError("Paid sampler rows differ from the frozen controller")
        elif host_scores:
            conf = scores.confidence
        else:
            token, conf = self.sampled_scores
        if self.gate_rows:
            observed = [sampled.index(p) for p in self.gate_rows]
            accepted = (sum(conf[i] >= .50 for i in observed) if host_scores
                        else int((conf[observed] >= .50).sum().item()))
            self.spawn_fired = 5*accepted >= 4*len(observed)
        if staged is not None:
            if staged.olds != old_ids or staged.mask != mask_id:
                raise RuntimeError("staged edits no longer match the paid token inputs")
            return staged.edits
        if host_scores:
            return _select_host_edits(sampled, old_ids, self.sampled_scores, mask_id)
        return select_edits(sampled, old_ids, token.T, conf.T, mask_id)


class _PaidEventCount:
    """Keep the controller's event index for windows that export a separate wave trace."""

    __slots__ = ("count",)

    def __init__(self):
        self.count = 0

    def __len__(self):
        return self.count

    def append(self, event):
        self.count += 1


class FrozenState:
    def __init__(self, spec, mask_id, eos_ids, vocab_size, *, observe_spawn=False, observe_planning_head=False,
                 reuse_prewrite_head=False, reuse_ordinary_choice=False, reuse_joint_choice=False,
                 retain_paid_history=True, paid_block_factory=None):
        if (not spec.request_id or not spec.prompt_ids or mask_id in spec.prompt_ids
                or type(spec.q) is not int or spec.q not in q_tiers() or spec.max_new_tokens < 1
                or not eos_ids or mask_id in eos_ids or any(type(t) is not int or
                not 0 <= t < vocab_size for t in (*spec.prompt_ids, *eos_ids, mask_id))):
            raise ValueError("Invalid frozen request")
        self.spec, self.mask_id, self.eos_ids = spec, mask_id, tuple(eos_ids)
        self.origin = len(spec.prompt_ids)
        self.ctrl = None
        self.last_event = None
        self.observe_spawn = observe_spawn
        self.spawn_fired = None
        self._projection_prefix = None
        self.observe_planning_head = observe_planning_head
        self._paid_head = None
        self.paid_block_factory = paid_block_factory
        self.packed_heads_built = 0
        self.reuse_prewrite_head = reuse_prewrite_head
        self.audit_prewrite_head = False
        self.reused_prewrite_head = False
        self.reuse_ordinary_choice = reuse_ordinary_choice
        self.reuse_joint_choice = reuse_joint_choice
        self.reused_ordinary_choice = False
        self.reused_joint_choice = False
        self._prepared_choice = None
        self.retain_paid_history = retain_paid_history

    @property
    def ids(self):
        return self.spec.prompt_ids if self.ctrl is None else self.ctrl.ids

    @property
    def head(self):
        return self.origin // B * B if self.ctrl is None else self.ctrl.head

    @property
    def cached_end(self):
        return max(self.ctrl.initialized, default=-1) + 1 if self.ctrl else 0

    def finish_prefill(self, end):
        if self.ctrl is not None or end != self.origin:
            raise RuntimeError("Frozen request requires one paid full-prompt prefill")
        rows = tuple(range(end))
        prepaid = _Payment(Projection(rows, (), "prefill", self.spec.prompt_ids,
                                      frozenset(rows), end, (), self.spec.request_id, -1, end),
                           None, prefill=True)
        controller = _ReuseChoiceController if self.reuse_ordinary_choice or self.reuse_joint_choice else _Controller
        self.ctrl = controller(prepaid, self.spec.prompt_ids, offer=self.spec.q,
                               cap=self.spec.max_new_tokens, law=Law(1, 8),
                               mask_id=self.mask_id, eos_ids=self.eos_ids)
        if not prepaid.used:
            raise RuntimeError("Frozen controller did not consume the prefill")
        if not self.retain_paid_history:
            self.ctrl.records = _PaidEventCount()

    def ready_budget(self):
        c = self.ctrl
        return ReadyBudget(self.spec.request_id, c.version, self.spec.q, self.may_execute_2b())

    def may_execute_2b(self):
        c = self.ctrl
        if c.eos_stop is None:
            return c.head+2*B <= c.end and not c.eos_in(c.head)
        return any(p >= c.head+B for p in c.dirty)

    def paid_head_for_planning(self):
        snapshot = self._paid_head
        if snapshot is not None and snapshot[0] == self.ctrl.version and snapshot[1] == self.head:
            return snapshot[2]
        return None

    def select(self, offer=None, *, permit_head_only_2b=False, reuse_prefix=False, direct_rows=False,
               projection_profile=None):
        if self.reuse_ordinary_choice or self.reuse_joint_choice:
            self._prepared_choice = None
        prefix = None
        prefix_prepare_ns = 0
        if reuse_prefix and self.head:
            start = perf_counter_ns() if projection_profile is not None else 0
            if self._projection_prefix is None or len(self._projection_prefix) != self.head:
                self._projection_prefix = frozenset(range(self.head))
            prefix = self._projection_prefix
            if projection_profile is not None:
                prefix_prepare_ns = perf_counter_ns()-start
        capture = _Capture(prefix, projection_profile, prefix_prepare_ns)
        capture.prepare_joint = self.reuse_joint_choice
        if self.reuse_prewrite_head:
            head = self.paid_head_for_planning()
            if head is not None:
                if self.audit_prewrite_head and head != self.ctrl.block(self.head):
                    raise RuntimeError("cached prewrite head differs from the live head")
                capture.prewrite_head = (self.head, self.ctrl.version, head)
        call = self._quote(offer, permit_head_only_2b=permit_head_only_2b, capture=capture,
                           direct_rows=direct_rows)
        if capture.selected_choice is not None:
            # Only the exact selected projection can authorize the shortcut.
            self._prepared_choice = call, self.head, capture.selected_choice
        return call

    def quote_budget(self, offer):
        """Run the frozen row and sample selection without materializing inputs or KV keys."""
        return self._quote(offer, permit_head_only_2b=False, capture=None)

    def quote_budgets(self, offers, *, head):
        """Build a revision-local menu, sharing ordered head rows across ordinary offers."""
        ctrl = self.ctrl
        if not ctrl or ctrl.done or ctrl.failed:
            raise RuntimeError("Cannot quote an inactive request")
        offers, tiers = tuple(offers), q_tiers()
        if any(type(q) is not int or q not in tiers for q in offers):
            raise InvalidBudgetVector("unregistered LLaDA offer in menu")
        revision, split = ctrl.version, ctrl.head+B
        quoted = {}
        if ctrl.eos_stop is not None:
            debt = tuple(sorted(ctrl.dirty))
            if not debt:
                raise RuntimeError("Invalid EOS settlement grant or debt")
            for q in offers:
                rows = debt[:q]
                if (rows[-1] >= split) == (q == 2*B):
                    quoted[q] = BudgetQuote(rows, (), "paid_eos", revision)
            return quoted
        if ctrl.pending is not None:
            raise RuntimeError("Unexpected external grant/OPEN")
        if ctrl.stall >= 8*B+2:
            raise RuntimeError(NONCONVERGENT)
        dirty = tuple(sorted(head.dirty))
        span = tuple(range(head.start, head.start+head.size))
        masks = tuple(sorted(head.masks-head.dirty))
        anchor = min(head.masks, default=head.start)
        prefix = tuple(sorted((p for p in head.resident-head.dirty if p < anchor), reverse=True))
        for q in offers:
            if q == 2*B:
                # Delegate the dense joint's one-shot resample to the frozen controller.
                try:
                    quoted[q] = self.quote_budget(q)
                except InvalidBudgetVector:
                    continue
            elif q == B and head.masks:
                quoted[q] = BudgetQuote(span, span, "ordinary", revision)
            else:
                paid = dirty[:q]
                room = q-len(paid)
                sampled = ()
                if room and head.masks:
                    mask, refresh = ranked_mask_and_prefix(room, B, masks, prefix, True, ctrl.law)
                    sampled = tuple(sorted((*mask, *refresh)))
                rows = tuple(sorted((*paid, *sampled))) if sampled else paid
                quoted[q] = BudgetQuote(rows, sampled, "ordinary", revision)
        return quoted

    def _validate_usage_state(self):
        ctrl = self.ctrl
        if not ctrl or ctrl.done or ctrl.failed:
            raise RuntimeError("Cannot quote an inactive request")
        if ctrl.eos_stop is None:
            if ctrl.pending is not None:
                raise RuntimeError("Unexpected external grant/OPEN")
            if ctrl.stall >= 8*B+2:
                raise RuntimeError(NONCONVERGENT)

    def ordinary_quote_counts(self, head):
        """Count the usable MASK and prefix positions in a head with live MASKs."""
        self._validate_usage_state()
        anchor = min(head.masks)
        return len(head.masks-head.dirty), sum(p < anchor for p in head.resident-head.dirty)

    def counted_budget_state(self, head, joint):
        """Numeric inputs shared by the menu cache key and count-only quoting."""
        self._validate_usage_state()
        return self._counted_budget_state(head, joint)

    def terminal_budget_state(self):
        """Summarize the mandatory post-EOS grant without building a menu of rejected offers."""
        self._validate_usage_state()
        ctrl = self.ctrl
        if ctrl.eos_stop is None or not ctrl.dirty:
            raise RuntimeError("Invalid EOS settlement grant or debt")
        split = ctrl.head+B
        start, stop = max(ctrl.head, self.origin), min(split, ctrl.end)
        span = range(start, stop)
        dirty_total = len(ctrl.dirty)
        tail = sum(p >= split for p in ctrl.dirty)
        offer = 2*B if tail and dirty_total-tail < B else B
        rows = min(offer, dirty_total)
        mud = (ctrl.ids[start:stop].count(ctrl.mask_id), len(span)-len(ctrl.initialized.intersection(span)),
               len(ctrl.dirty.intersection(span)))
        return mud, offer, rows, bool(tail), rows == dirty_total

    def compact_budget_state(self, head, joint, prefix_limit):
        """Count the data needed by the numeric menu without materializing a new Block."""
        self._validate_usage_state()
        ctrl = self.ctrl
        if head is None:
            start, end = max(ctrl.head, self.origin), min(ctrl.head+B, ctrl.end)
            ids = ctrl.ids[start:end]
            mask_count = ids.count(ctrl.mask_id)
            anchor = start+ids.index(ctrl.mask_id) if mask_count else start
            size = end-start
            span = range(start, end)
            resident, dirty = ctrl.initialized.intersection(span), ctrl.dirty.intersection(span)
            dirty_masks = sum(ctrl.ids[p] == ctrl.mask_id for p in dirty) if mask_count else 0
        else:
            start, size = head.start, head.size
            resident, dirty = head.resident, head.dirty
            mask_count = len(head.masks)
            anchor = min(head.masks, default=start)
            dirty_masks = len(head.masks & dirty) if dirty else 0
        unresolved = size-len(resident)
        dirty_count = len(dirty)
        prefix = 0
        if mask_count and prefix_limit and resident:
            for p in range(anchor-1, start-1, -1):
                if p in resident and p not in dirty:
                    prefix += 1
                    if prefix == prefix_limit:
                        break
        required_count = 0 if mask_count else unresolved+len(dirty & resident)
        usage_2b = self._joint_budget_usage(start, size, bool(mask_count), dirty_count) if joint else None
        return size, (mask_count, unresolved, dirty_count), (
            dirty_count, required_count, mask_count-dirty_masks, prefix, usage_2b)

    def _counted_budget_state(self, head, joint):
        has_mask = bool(head.masks)
        dirty_count = len(head.dirty)
        required_count = mask_count = prefix_count = 0
        if has_mask:
            anchor = min(head.masks)
            mask_count = len(head.masks-head.dirty)
            prefix_count = sum(p < anchor for p in head.resident-head.dirty)
        else:
            required_count = head.size-len(head.resident)+len(head.dirty & head.resident)
        usage_2b = self._joint_budget_usage(head.start, head.size, has_mask, dirty_count) if joint else None
        return dirty_count, required_count, mask_count, prefix_count, usage_2b

    def _joint_budget_usage(self, start, size, has_mask, dirty_count):
        ctrl = self.ctrl
        split = ctrl.head+B
        if split+B > ctrl.end or ctrl.eos_in(ctrl.head):
            return None
        # CombinedRequest can resample a MASK-free physical block once.
        head_sample = has_mask or (bool(dirty_count) and start not in ctrl.resampled_blocks)
        tail_sample = (not head_sample and (ctrl.mask_id in ctrl.ids[split:split+B]
                       or (split not in ctrl.resampled_blocks and any(split <= p < split+B for p in ctrl.dirty))))
        sampled = head_sample or tail_sample
        return BudgetUsage(size+B, sampled, True, not sampled, not head_sample)

    def quote_budget_usage(self, offers, *, head, direct_joint=False, counts=None):
        """Summarize candidate costs without expanding the ordinary offers into row lists."""
        self._validate_usage_state()
        ctrl = self.ctrl
        offers, tiers = tuple(offers), q_tiers()
        if any(type(q) is not int or q not in tiers for q in offers):
            raise InvalidBudgetVector("unregistered LLaDA offer in menu")
        if ctrl.eos_stop is not None:
            return {
                q: BudgetUsage(len(call.rows), False, call.rows[-1] >= ctrl.head+B,
                               len(call.rows) == len(ctrl.dirty), False)
                for q, call in self.quote_budgets(offers, head=head).items()
            }
        has_mask = bool(head.masks)
        if counts is None:
            counts = self._counted_budget_state(head, direct_joint and 2*B in offers)
        dirty_count, required_count, mask_count, prefix_count, usage_2b = counts
        quoted = {}
        for q in offers:
            if q == 2*B:
                if direct_joint:
                    if usage_2b is not None:
                        quoted[q] = usage_2b
                    continue
                try:
                    call = self.quote_budget(q)
                except InvalidBudgetVector:
                    continue
                required = head.dirty | (set(range(head.start, head.start+head.size))-head.resident)
                pays_head = (not has_mask and required.issubset(call.rows)
                             and all(r >= ctrl.head+B for r in call.sampled))
                quoted[q] = BudgetUsage(len(call.rows), bool(call.sampled), True,
                                        pays_head and not call.sampled, pays_head)
            elif q == B and has_mask:
                quoted[q] = BudgetUsage(head.size, True, False, False, False)
            elif has_mask:
                paid = min(q, dirty_count)
                room = q-paid
                prefix = ranked_prefix_count(room, B, mask_count, prefix_count, ctrl.law) if room else 0
                drawn = prefix+min(mask_count, room-prefix)
                quoted[q] = BudgetUsage(paid+drawn, bool(drawn), False, False, False)
            else:
                paid = min(q, dirty_count)
                pays_head = required_count == paid
                quoted[q] = BudgetUsage(paid, False, False, pays_head, pays_head)
        return quoted

    def _quote(self, offer, *, permit_head_only_2b, capture, direct_rows=False):
        if not self.ctrl or self.ctrl.done or self.ctrl.failed:
            raise RuntimeError("Cannot quote an inactive request")
        q = self.spec.q if offer is None else offer
        if type(q) is not int or q not in q_tiers():
            raise InvalidBudgetVector(f"unregistered LLaDA offer {q!r}")
        try:
            if direct_rows and capture.prefix and q <= B and self.ctrl.eos_stop is None:
                head = capture.prewrite_head[2] if capture.prewrite_head is not None else self.ctrl.block(self.head)
                if self.reuse_ordinary_choice:
                    self._validate_usage_state()
                    call = _ordinary_head_choice(q, head, self.ctrl.law)
                    if self.audit_prewrite_head and call != ordinary(q, self.ctrl.block(self.head), self.ctrl.law):
                        raise RuntimeError("prepared ordinary choice differs from the frozen selector")
                    capture.selected_choice = head, call
                else:
                    call = self.quote_budgets((q,), head=head)[q]
                capture.sampling = call.sampled, "ordinary"
                capture.try_prefix(self.ctrl, call.rows, direct_rows=True)
                capture.selected_choice = None
            # Joint one-shot resampling can modify its preview's ledger.
            # The real controller advances only on the paid path.
            preview = copy(self.ctrl)
            preview.resampled_blocks = self.ctrl.resampled_blocks.copy()
            preview.q = q
            preview.backend = capture if capture is not None else _ROWS_ONLY
            preview.step()
        except _Planned as quote:
            data = quote.args[0]
            rows, sampled, phase = data[:3]
            if offer is not None:
                uses_tail = any(p >= self.head+B for p in rows)
                if uses_tail and q <= B:
                    raise InvalidBudgetVector(f"{self.spec.request_id!r} must settle parked EOS debt with Q64")
                if q == 2*B and not uses_tail and not permit_head_only_2b:
                    raise InvalidBudgetVector(f"{self.spec.request_id!r} cannot execute a two-block projection")
            if capture is None:
                return BudgetQuote(rows, sampled, phase, self.ctrl.version)
            inputs, keys, end = data[3:]
            return Projection(rows, sampled, phase, inputs, keys, end,
                              tuple(sorted(self.ctrl.dirty.intersection(rows))),
                              self.spec.request_id, self.ctrl.version, q)
        raise RuntimeError("Frozen step did not request a projection")

    def finish(self, call, logits, *, sampled_scores=None, reuse_paid_prefix=False, payment_profile=None,
               compact_event=False):
        prepared, self._prepared_choice = self._prepared_choice, None
        self.reused_ordinary_choice = False
        self.reused_joint_choice = False
        if (call.request_id != self.spec.request_id or call.revision != self.ctrl.version
                or self.ctrl.done or self.ctrl.failed):
            raise InvalidBudgetVector("projection quote has no matching live state revision")
        head_start = self.head
        choice = selected_head = None
        if (prepared is not None and prepared[0] is call and prepared[1] == head_start
                and self.ctrl.eos_stop is None):
            selected_head, choice = prepared[2]
        gate_rows = ()
        prewrite_head = selected_head
        if prewrite_head is None and self.reuse_prewrite_head:
            prewrite_head = self.paid_head_for_planning()
        if self.observe_spawn:
            head = prewrite_head if prewrite_head is not None else self.ctrl.block(head_start)
            if self.reuse_prewrite_head:
                prewrite_head = head
            full = set(range(head.start, head.start+head.size))
            if full.issubset(call.rows) and head.masks.issubset(call.sampled):
                gate_rows = tuple(sorted(head.masks))
        self.ctrl.q = call.requested_q
        prefix = self._projection_prefix if reuse_paid_prefix else None
        if prefix is not None and len(prefix) != head_start:
            prefix = None
        self.ctrl.backend = payment = _Payment(call, logits, gate_rows=gate_rows,
                                               sampled_scores=sampled_scores, prefix=prefix,
                                               observe_head=self.observe_planning_head,
                                               prewrite_head=(head_start, call.revision, prewrite_head)
                                               if prewrite_head is not None else None,
                                               selected_choice=choice, paid_block_factory=self.paid_block_factory,
                                               audit_paid_block=self.audit_prewrite_head)
        payment.compact_event = compact_event
        try:
            self.last_event = event = self.ctrl.step()
            if (not payment.used or event["rows"] != list(call.rows)
                    or event["offer"] != call.requested_q or self.ctrl.version != call.revision+1):
                raise RuntimeError("Frozen controller did not consume the paid wave")
        finally:
            # Do not pin a previous full-vocabulary batch via a sliced logits tensor.
            self.ctrl.backend = None
        self.spawn_fired = payment.spawn_fired if self.head == head_start else None
        if self.reuse_prewrite_head:
            self.reused_prewrite_head = payment.reused_prewrite_head
        self.reused_ordinary_choice = type(choice) is OrdinaryCall
        self.reused_joint_choice = type(choice) is _JointChoice
        if self.observe_planning_head:
            snapshot = payment.next_head
            self._paid_head = ((self.ctrl.version, *snapshot) if snapshot is not None and snapshot[0] == self.head
                               and not self.ctrl.done and not self.ctrl.failed and self.ctrl.eos_stop is None else None)
        if self.paid_block_factory is not None:
            self.packed_heads_built = payment.packed_heads_built
        if payment_profile is not None:
            payment_profile.append(payment.reused_prefix)
        return {p: new for p, _, new in event["updates"]}, bool(event["retired"])

    @property
    def dirty(self):
        return self.ctrl.dirty

    @property
    def done(self):
        return self.ctrl.done

    @property
    def tokens(self):
        return self.ctrl.tokens

    @property
    def stop_reason(self):
        return "eos" if self.tokens and self.tokens[-1] in self.eos_ids else "max_new_tokens"

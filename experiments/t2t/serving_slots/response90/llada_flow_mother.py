"""Post-settlement bridge from the original LLaDA FlowBlock W2 packed loop."""
import ast
from hashlib import sha256
from inspect import unwrap
import os
from pathlib import Path
import time
from types import MethodType

import torch

from bdlm_serving.evaluation.scoring import score
from bdlm_serving.methods.flowblock import control
from bdlm_serving.methods.flowblock.llada_active_w2 import PACKED
from bdlm_serving.runtime.batch import ForwardBatcher, ModelFacade

from ..ordered_p.llada_open32 import B, Law, ordinary
from ..ordered_p.llada_v5_2b import P, digest
from .llada_probe_round import scan_menu
from .llada_sampling import MENU, CombinedRequest, _non_special, snapshot
from .llada_source import _bank_with_prefix, _needs

CAP = 512
W2 = 2 * B
PROFILE = dict(confidence_threshold=.5, editing_threshold=.5, max_post_steps=16)


def _instrument(packed, original, owner):
    """Insert observers at two verified locations; keep every source statement."""
    _needs(sha256(packed).hexdigest() == PACKED, "not the archived FlowBlock packed source")
    original = unwrap(original)
    fn, = [n for n in ast.parse(packed).body
           if isinstance(n, ast.FunctionDef) and n.name == original.__name__]
    loop, = [n for n in fn.body if isinstance(n, ast.While)]
    forward, = [i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == "self.model"]
    _needs(ast.unparse(loop.body[-1]) == "spawn_all()", "missing post-settlement boundary")
    loop.body.insert(forward, ast.parse(
        "self._response_before(step, o_start, commit_ptr, right_ptr, q_tokens)"
    ).body[0])
    loop.body.append(ast.parse(
        "self._response_after(step, max_total_steps, first_block_start, commit_ptr, right_ptr, "
        "done, x.data, data, prefill_length, blk_finished, blk_post_edit, blk_steps)"
    ).body[0])
    ns = dict(original.__globals__)
    exec(compile(ast.fix_missing_locations(ast.Module([fn], [])),
                 original.__code__.co_filename, "exec"), ns)
    return MethodType(ns[fn.name], owner)


def _diff(rows, mask_id):
    return dict(updates=rows, M2T=sum(a == mask_id and b != mask_id for _, a, b in rows),
                T2T=sum(a != mask_id and b != mask_id for _, a, b in rows),
                T2M=sum(a != mask_id and b == mask_id for _, a, b in rows))


def _menu(req, gate):
    post = snapshot(req, gate)
    # Unlike a padded slot, an admitted (possibly as-yet unprojected) successor
    # is a real source block. Tentative EOS is not a committed stop in W2.
    tail = post["succ_resident"]
    if tail:
        return [*MENU, W2], "2b_resident", post
    fired = gate and gate["block_start"] == req.head and gate["fired"]
    if fired and post["succ_openable"]:
        return [*MENU, W2], "2b_source_gate", post
    return list(MENU), "2b_not_offered", post


class _FlowFork(CombinedRequest):
    """The registered candidate, with a clipped joint plan for a source tail."""
    def _step(self, grant):
        if grant != W2:
            a = self.block(self.head)
            if not a.masks and self.eos_stop is None:
                # W2 can still be in its post-edit phase with M=0. As in
                # scan_refresh, actually recheck rows, putting debt first.
                dirty = sorted(a.dirty)
                rest = [r for r in range(a.start, a.start+a.size) if r not in a.dirty]
                rows = tuple(sorted((dirty + rest)[:grant]))
                return self._call(rows, rows, "refresh", head_rows=rows)
            return super()._step(grant)
        _needs(not self.done and self.eos_stop is None and self.allow_joint,
               "unwitnessed W2 branch offer")
        a, b = self.block(self.head), self.block(self.head + B)
        pa, pb = ordinary(B, a, self.law), ordinary(B, b, self.law)
        ar = tuple(range(a.start, a.start + a.size))
        br = tuple(range(b.start, b.start + b.size))
        _needs(ar and br, "legal joint offer has no real successor rows")
        sa = pa.sampled if a.masks else ar
        sb = () if self.head + B in self.source_finished else (pb.sampled if b.masks else br)
        return self._call(ar + br, sa + sb, "dense_joint",
                          head_rows=ar, tail_rows=br)


def _bridge(model, ids, data, *, origin, end, head, tail, paid_ids, mask, eos, source_finished=()):
    """Import exact scattered absolute K/V. Never infer validity from storage."""
    _needs(len(ids) >= end and data.shape[4] >= head and data.shape[1:3] == (2, 1),
           "invalid stock W2 cache geometry")
    initialized = {r for r in paid_ids if r < end}
    # The source may freeze final cached bytes at its own step limit. Preserve
    # the stock committed prefix, including any such byte/token mismatch.
    _needs(set(range(head)) <= initialized, "unpaid source prefix")
    upper = max(initialized, default=-1) + 1
    _needs(upper <= data.shape[4], "paid W2 rows outside source cache")
    legacy = tuple((layer[0, :, :, :upper, :], layer[1, :, :, :upper, :]) for layer in data)
    be, bank = _bank_with_prefix(model, legacy, len(ids))
    bank.initialized = initialized.copy()
    bank.last_end = bank.visible_end = upper
    req = object.__new__(_FlowFork)
    req.backend, req.q, req.arm = be, B, "S"
    req.law, req.mask_id = Law(*P), mask
    req.eos_ids, req.origin, req.end = frozenset([eos]), origin, end
    req.ids, req.head = ids[:end], head
    req.initialized = initialized
    req.dirty = {r for r in initialized if r >= head and ids[r] != paid_ids[r]}
    req.pending, req.version, req.stall = None, 0, 0
    req.opened = {head + B} if tail else set()
    req.source_finished = frozenset(source_finished)
    req.promoted, req.discarded = set(), set()
    # A locally finished source tail may still pay KV, but must not be
    # sampled by the combined controller's once-per-block dirty fallback.
    req.resampled_blocks = set(source_finished)
    req.early_resident = req.opened
    req.records, req.signals, req.tokens = [], [], ids[origin:head]
    req.done = req.failed = req.allow_joint = False
    req.eos_stop, req.eos_signal_F = None, None
    return req


def _audit_scan(req, menu, scans, group):
    widths = [arm["Q"] for arm in scans]
    _needs([arm["offer"] for arm in scans] == group["lanes"] == menu
           and widths == group["lane_widths"] and group["physical_F"] == 1
           and group["useful_rows"] == sum(widths)
           and group["physical_rows"] == max(widths) * len(menu) <= 512
           and group["padding_rows"] == group["physical_rows"] - sum(widths),
           "W2 shared physical bill does not reconcile")
    lo, split = max(req.origin, req.head), req.head+B
    for arm in scans:
        q, rows = arm["offer"], arm["actual_rows"]
        sampled, updates = set(arm["sampled_rows"]), arm["updates"]
        _needs(arm["F"] == 1 and arm["group_id"] == group["group_id"]
               and 0 < len(rows) == arm["Q"] <= q and
               set(r for r, _, _ in updates) <= sampled <= set(rows),
               f"W2 q={q} branch projected or wrote unbilled rows")
        if q <= B:
            _needs(all(lo <= r < min(split, req.end) for r in rows),
                   "head-only branch touched parked successor")
        else:
            _needs(req.allow_joint and arm["phase"] == "dense_joint"
                   and rows == list(range(lo, min(split+B, req.end)))
                   and any(r >= split for r in rows),
                   "W2 joint branch missed its real head/tail span")
            _needs(split not in req.source_finished or all(r < split for r in sampled),
                   "W2 joint branch sampled a locally finished tail")
        arm.update(_diff(updates, req.mask_id))


def _output_hash(ids):
    return sha256(str(ids).encode()).hexdigest()  # llada_formal convention


def _capture_blocks(tape, ids, *, origin, end, head, tail, dirty, initialized):
    captures = {}
    blocks = (("head", head), ("tail", head+B)) if tail else (("head", head),)
    for role, start in blocks:
        stop = min(start+B, end)
        # The stock decoder has no acceptance latch separate from its canvas.
        captures[role] = tape.capture(start, ids[start:stop], accepted=None,
                                      dirty=[r in dirty for r in range(start, stop)],
                                      eligible=[r >= origin for r in range(start, stop)],
                                      role=role,
                                      initialized=[r in initialized for r in range(start, stop)])
        _needs(isinstance(captures[role], str), "invalid W2 BlockTape reference")
    return captures


class _Observer:
    def __init__(self, engine, facade, model, task, prompt, emit, special, mask, eos, *, tape):
        self.engine, self.facade, self.model = engine, facade, model
        self.task, self.prompt, self.emit, self.special = task, prompt, emit, special
        self.tape = tape
        self.mask, self.eos, self.end = mask, eos, len(prompt) + CAP
        self.decisions = self.F = self.Q = 0
        self.paid_ids = {}
        self.pre = self.terminal = None
        owner = engine.owner
        owner._response_before, owner._response_after = self.before, self.after
        old_gate = owner._spawn_signal_per_row_packed
        old_joint = owner._joint_decode_slot_packed
        old_write = owner._packed_kv_writeback

        def gate(confidence, masked, has_mask):
            ratio = old_gate(confidence, masked, has_mask)
            num = int(((confidence >= owner.decoder.threshold) & masked).sum().item())
            den = int(masked.sum().item())
            raw = float(ratio.item())
            self.pre["gates"].append(dict(den=den, num=num, seen=den, ratio=raw, complete=True,
                                          fired=raw >= owner.phase1_spawn_threshold,
                                          source="original_W2_acceptance_ratio"))
            return ratio

        owner._spawn_signal_per_row_packed = gate

        def joint(logits, tokens, prompt_mask, post_edit, finished, active):
            slot = len(self.pre["updates"])
            out = old_joint(logits, tokens, prompt_mask, post_edit, finished, active)
            start = self.pre["head"] + slot*B
            self.pre["updates"].append([(start+j, a, b) for j, (a, b) in
                                        enumerate(zip(tokens[0].tolist(), out[0][0].tolist()))
                                        if a != b])
            return out

        def write(data, present, dst, tail_start, q):
            _needs(self.pre["write_rows"] is None and q == W2
                   and dst[0].tolist() == list(range(self.pre["head"], self.pre["head"]+q)),
                   "stock W2 writeback alias or geometry drift")
            old_write(data, present, dst, tail_start, q)
            self.pre["write_rows"] = q

        owner._joint_decode_slot_packed = joint
        owner._packed_kv_writeback = write

    def before(self, step, start, commit, right, q_tokens):
        c, r, head = int(commit.item()), int(right.item()), int(start.item())
        _needs(step == self.decisions + 1 and 1 <= r-c <= 2 and
               q_tokens.shape == (1, W2), "invalid live W2 input")
        self.pre = dict(c=c, r=r, head=head, ids=q_tokens[0].tolist(), gates=[],
                        updates=[], write_rows=None, time=time.perf_counter())

    def after(self, step, limit, first, commit, right, done, x, data, prefill,
              finished, post_edit, steps):
        p = self.pre
        c, r = int(commit.item()), int(right.item())
        stopped = bool(done.item())
        ids = x[0].tolist()
        if step == 1:
            self.paid_ids.update((i, self.prompt[i] if i < len(self.prompt) else self.mask)
                                 for i in range(prefill))
        ev, call = self.engine.backend.events[-1], self.facade.calls[-1]
        head_in, live = p["head"], p["r"]-p["c"]
        positions = ev["absolute_positions"]
        _needs(len(self.facade.calls) == len(self.engine.backend.events) == step+1 and
               ev["physical_forwards"] == call["batch"] == 1
               and ev["q_tokens"] == call["physical_rows"] == call["rows"] == W2
               and positions[:live*B] == list(range(head_in, head_in + live*B))
               and p["write_rows"] == W2 and len(p["updates"]) == len(p["gates"]) == live
               and p["c"] <= c <= p["r"] <= r,
               "source packed decision/call/scatter does not reconcile")
        # All W2 physical rows are paid. Only pre-forward active slots establish
        # usable resident KV; padded rows must never warm a newly opened slot.
        pre_write = [(head_in+j, a) for j, a in enumerate(p["ids"][:live*B])
                     if head_in+j < self.end]
        self.paid_ids.update(pre_write)
        new_head = first + c*B
        # These are decoder writes before any stock EOS sentinel fill.
        changed = [(i, a, b) for slot in p["updates"] for i, a, b in slot
                   if len(self.prompt) <= i < self.end]
        outside_cap_writes = sum(i >= self.end for slot in p["updates"] for i, _, _ in slot)
        _needs(not any(i < len(self.prompt) for slot in p["updates"] for i, _, _ in slot),
               "stock W2 wrote an immutable prompt row")
        gate_before = dict(p["gates"][0], block_start=head_in)
        gate = gate_before if head_in == new_head and not stopped else None
        self.F += ev["physical_forwards"]
        self.Q += call["physical_rows"]
        mother = dict(F=ev["physical_forwards"], Q=call["physical_rows"],
                      phase=ev["phase"], physical_positions=positions,
                      physical_KV_writes=p["write_rows"], padded_token_writes=outside_cap_writes,
                      real_KV_written_rows=[i for i, _ in pre_write],
                      active_blocks_before=live, opens=list(range(p["r"], r)),
                      retired=list(range(head_in, new_head, B)), gate_before=gate_before,
                      mother_step_wall_ms=(time.perf_counter()-p["time"])*1000,
                      **_diff(changed, self.mask))
        common = dict(path="flow2", index=self.task["index"], decision=self.decisions,
                      mother=mother, gate=gate)
        self.decisions += 1
        if stopped:
            self.terminal = min(new_head, self.end)
            self.emit("decision", **common, terminal=True, menu=[], scan=[], q64_admitted=False)
            return
        _needs(step < limit and 1 <= r-c <= 2 and new_head < self.end,
               "original W2 failed to reach EOS/cap")
        blocks = [dict(start=first+j*B, steps=int(steps[j, 0]), post_edit=int(post_edit[j, 0]),
                       finished=bool(finished[j, 0])) for j in range(c, r)]
        req = _bridge(self.model, ids, data, origin=len(self.prompt), end=self.end,
                      head=new_head, tail=r-c == 2, paid_ids=self.paid_ids,
                      mask=self.mask, eos=self.eos,
                      source_finished=[b["start"] for b in blocks if b["finished"]])
        menu, why, post = _menu(req, gate)
        req.allow_joint = W2 in menu
        post.update(decision=self.decisions, source="original_W2_post_settlement",
                    source_blocks=blocks,
                    committed_kv_id_mismatch_rows=[i for i in range(new_head)
                                                   if ids[i] != self.paid_ids[i]],
                    state_sha256=digest([req.ids, req.head, sorted(self.paid_ids.items()),
                                         sorted(req.dirty), list(range(c, r)), gate]))
        block_tape = _capture_blocks(self.tape, ids, origin=req.origin, end=req.end,
                                     head=new_head, tail=r-c == 2, dirty=req.dirty,
                                     initialized=req.initialized)
        scans, group = scan_menu(req, menu, self.special)
        _audit_scan(req, menu, scans, group)
        self.emit("decision", **common, menu=menu, menu_why=why, q64_admitted=req.allow_joint,
                  state=post, block_tape=block_tape, tape_source="block_tape",
                  scan=scans, shared_physical_calls=[group])


def run_task(*, handle, task, prompt, emit, cap=CAP):
    """Run the archived W2 mother to EOS/cap; `emit(kind, **fields)` is llada_formal's callback."""
    from .block_tape import VERSION, BlockTape

    _needs(type(cap) is int and cap == CAP, "Response90 LLaDA W2 requires cap=512")
    _needs(os.environ.get("PACKED_FULL_CACHE", "0") != "1", "not the archived W2 cache mode")
    model, tok, mask, eos = (handle[k] for k in ("model", "tok", "mask_id", "eos_id"))
    _needs(bool(prompt) and mask not in prompt and model.device.type == "cuda",
           "invalid frozen W2 inputs")
    special = set(tok.all_special_ids) | {mask, eos}
    batch = ForwardBatcher(model, "llada21", 1)
    facade = ModelFacade(batch, "response90/flow2", task["seed"])
    engine = control.FlowBlockControl(facade, 2, mask, eos, PROFILE)
    obs = _Observer(engine, facade, model, task, prompt, emit, special, mask, eos,
                    tape=BlockTape(mask))
    packed = control.control_directory("FlowBlock")/"flowblock_packed.py"
    engine.generate = _instrument(packed.read_bytes(), engine.generate, engine.owner)
    emit("source", path="flow2", index=task["index"], provenance=engine.provenance,
         observer_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
         tape_source="block_tape", tape_version=VERSION,
         kv="actual_absolute_scatter; unopened-padding invalid")
    start = time.perf_counter()

    def run():
        with torch.random.fork_rng(devices=[model.device.index]):
            torch.manual_seed(task["seed"])
            return engine.run(torch.tensor([prompt], device=model.device), cap)

    (raw, events, extra), = batch.run([run])
    torch.cuda.synchronize(model.device)
    gen = events[1:]
    _needs(obs.terminal is not None and events[0]["phase"] == "prefill"
           and obs.decisions == len(gen) == obs.F == extra["official_metrics"][0]["steps"]
           and sum(e["q_tokens"] for e in gen) == obs.Q, "unsealed original W2 mother terminal")
    all_ids = raw[0, len(prompt):len(prompt)+cap].tolist()
    committed = all_ids[:obs.terminal-len(prompt)]
    eos_hit = eos in committed
    output = committed[:committed.index(eos)+1] if eos_hit else committed
    _needs(bool(output) and (eos_hit or len(output) == cap), "W2 returned neither EOS nor cap")
    return dict(decisions=obs.decisions, N=_non_special(output, special), F=obs.F, Q=obs.Q,
                eos=eos_hit, termination="eos" if eos_hit else "cap", tokens=len(output),
                gen_len=len(output), output_sha256=_output_hash(output),
                score=score(tok.decode(output, skip_special_tokens=True), task),
                wall_s=time.perf_counter()-start, output_ids=output)

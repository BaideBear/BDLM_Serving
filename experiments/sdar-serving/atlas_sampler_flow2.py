"""Pinned stock FlowBlock W2 mother, with SDAR-only sampling/EOS adaptation.

The source loop, slot decoder, gate and KV scatter are extracted from the
archived controller. Physical Q remains 64 for inactive and virtual slots.
Observers do not resample, edit source tensors, or infer KV validity from
allocated storage. Scans fork the actually scattered KV and private RNG.
This reference path is not the upstream fused backend's speed implementation.
"""
from __future__ import annotations

import ast
import copy
from contextlib import ExitStack
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache

from bdlm_serving.methods.flowblock import control
from bdlm_serving.upstream import ROOT, control_directory

atlas = import_module("experiments.sdar-serving.atlas_sampler")
B = atlas.B


def source_directory(path=None):
    """Explicit source roots are allowed only with all three archived hashes."""
    base = Path(path) if path is not None else control_directory("FlowBlock")
    expected = json.loads((ROOT / "third_party/controls.json").read_text())["FlowBlock"]["files"]
    for name, checksum in expected.items():
        if sha256((base / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"not the pinned FlowBlock controller: {name}")
    return base


def _require(ok, message):
    if not ok:
        raise atlas.UnsupportedSdarAtlas(message)


class _ScanRequest(atlas.AtlasRequest):
    def menu(self):
        if self.done:
            return []
        # A source-admitted partial final block is real. A virtual packed slot
        # is not. Tentative EOS in a resident window is not a committed stop.
        tail = self.head + B
        real = tail < self.end
        resident = tail in self.opened
        cold = not (set(self.span(tail)) & self.backend.bank.initialized)
        fired = bool(self.gate and self.gate["head"] == self.head
                     and self.gate["complete"] and self.gate["fired"])
        return list(atlas.MENU) + ([64] if real and (resident or cold and fired) else [])


class StockW2:
    """One mother; expose post-settlement snapshots and independent scans."""
    scan_request_cls = _ScanRequest
    def __init__(self, request, *, source=None, observe=True, scan_candidates=True):
        _require(not request.events and not request.tokens and not request.dirty
                 and not request.opened and not request.done
                 and request.head == request.origin//B*B
                 and all(t == request.mask_id for t in request.ids[request.origin:]),
                 "stock mother requires a fresh request")
        _require(os.environ.get("PACKED_FULL_CACHE", "0") != "1",
                 "stock atlas requires archived compact cache mode")
        self.request, self.source = request, source_directory(source)
        self.backend = request.backend.fork()
        self.model, self.device = self.backend.model, self.backend.device
        self.observe, self.scan_candidates = observe, scan_candidates
        self.events, self.calls, self.paid_ids, self.last_gates = [], [], {}, {}
        self.raw_tokens = self.pending = None
        self.finished = False
        self.prefill = None
        self._build()

    def _forward(self, *, ids=None, embeds=None, positions, mask, cache, phase):
        q = positions.shape[1]
        projected, written, lm_rows = [], [], []
        def q_hook(_module, args):
            projected.append(int(args[0].shape[1]))
        def lm_hook(_module, args):
            lm_rows.append(int(args[0].shape[1]))
        # Count writes in addition to projections: raw SDAR needs store_kv.
        original_update = cache.update
        def update(k, v, layer, cache_kwargs=None):
            written.append((layer, int(k.shape[-2])))
            return original_update(k, v, layer, cache_kwargs)
        cache.update = update
        try:
            with ExitStack() as stack:
                for layer in self.backend.layers:
                    stack.enter_context(layer.self_attn.q_proj.register_forward_pre_hook(q_hook))
                stack.enter_context(self.model.lm_head.register_forward_pre_hook(lm_hook))
                kwargs = dict(position_ids=positions, cache_position=positions[0],
                              attention_mask=mask, past_key_values=cache,
                              use_cache=True, store_kv=True, return_dict=True)
                if embeds is not None:
                    kwargs["inputs_embeds"] = embeds
                else:
                    kwargs["input_ids"] = ids
                out = self.model(**kwargs)
        finally:
            cache.update = original_update
        _require(projected == [q] * len(self.backend.layers)
                 and written == list(enumerate(projected)) and lm_rows == [q]
                 and out.logits.shape[:2] == (1, q), "stock SDAR physical forward drift")
        self.calls.append(dict(F=1, Q=q, phase=phase, rows=positions[0].tolist(),
                               layer_query_rows=projected, layer_kv_writes=[n for _, n in written],
                               lm_head_rows=q, visible_kv=mask.shape[-1]))
        return out

    def _build(self):
        util = control.extract(self.source / "utils.py",
                               ["TokenArray", "BlockIterator", "BlockLoc"],
                               {"torch": torch, "copy": copy})
        contiguous = control.extract(self.source / "generate_uniform.py",
                                     ["_contiguous"], {"torch": torch})._contiguous
        runner = self
        class Tokens(util.TokenArray):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                runner.raw_tokens = self

        names = ["_joint_decode_slot_packed", "_spawn_signal_per_row_packed",
                 "_packed_kv_writeback", "flowblock_joint_generate_packed"]
        module = control.extract(self.source / "flowblock_packed.py", names,
                                 {"torch": torch, "TokenArray": Tokens, "_contiguous": contiguous})
        owner = SimpleNamespace(
            phase1_window_size=2, phase1_spawn_signal="acceptance_ratio",
            phase1_spawn_threshold=.8, early_stop=True, prefilling_limit=8192,
            cache_factory=SimpleNamespace(max_length=self.request.end,
                                          create=lambda: control.Buffer(self.model)),
            iterator_factory=SimpleNamespace(
                create=lambda x, b: util.BlockIterator(x, b, start_block_align=True)),
            diff_iteration=SimpleNamespace(num_forwards=0, iter_no=0),
            decoder=SimpleNamespace(mask_id=self.request.mask_id,
                                    eos_id=self.request.primary_eos_id, threshold=.9,
                                    edit_threshold=1., max_post_edit_steps=0, penalty_lambda=0.,
                                    _top1_and_confidence=self.backend.sample),
            _get_embedding_layer=self.model.get_input_embeddings,
            _get_bd_attn_mask=lambda batch, n, b: (
                torch.arange(n*b, device=self.device)[:, None] // b
                >= torch.arange(n*b, device=self.device)[None] // b)[None].expand(batch, -1, -1),
            _get_pos_ids=lambda batch, n, device: torch.arange(
                n, device=device)[None].expand(batch, -1),
            _make_block_locs=lambda first, total, b: [
                util.BlockLoc(s, min(s+b, total)) for s in range(first, total, b)],
            _atlas_eos=torch.tensor(sorted(self.request.eos_ids), device=self.device),
        )

        def prefill(_model, tokens, cache, positions, mask, _limit, _block):
            bank = DynamicCache()
            self._forward(ids=tokens, positions=positions, mask=mask[:, None],
                          cache=bank, phase="prefill")
            cache.past_key_values._data = torch.stack(
                [torch.stack(pair) for pair in bank.to_legacy_cache()])
            self.prefill = dict(self.calls[-1])
            self.paid_ids.update(enumerate(tokens[0].tolist()))

        def packed(_unused, *, inputs_embeds, position_ids, past_key_values,
                   attention_mask, **_kwargs):
            cache = control.TailCache(past_key_values._data, inputs_embeds.shape[1])
            out = self._forward(embeds=inputs_embeds, positions=position_ids,
                                mask=attention_mask[:, None], cache=cache, phase="stock_w2")
            _require(all(t is not None for t in cache.present), "SDAR store_kv was not executed")
            return SimpleNamespace(logits=out.logits, past_key_values=cache.present)
        # Special methods are resolved on the type.
        class Packed:
            device = self.device
            __call__ = staticmethod(packed)
        owner.model = Packed()
        owner.block_runner = SimpleNamespace(prefill=prefill)
        for name in names[:-1]:
            setattr(owner, name, MethodType(getattr(module, name), owner))
        self.owner = owner
        tree = ast.parse((self.source / "flowblock_packed.py").read_text())
        fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == names[-1]]
        # Same immutable-prompt exclusion as historical SDAR, extended to the
        # checkpoint's entire EOS set. The canonical EOS still fills stopped
        # suffixes in the unchanged source; such fills are not sample M2T.
        guards = [n for n in ast.walk(fn) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and t.id == "has_eos" for t in n.targets)]
        _require(len(guards) == 1, "stock EOS guard structure changed")
        _require(ast.unparse(guards[0].value)
                 == "bool((x.data[b, loc.start:loc.end] == eos_id).any().item())",
                 "stock EOS guard changed")
        guards[0].value = ast.parse(
            "bool(torch.isin(x.data[b, max(loc.start, prompt_length):loc.end], "
            "self._atlas_eos).any().item())", mode="eval").body
        if self.observe:
            loop, = [n for n in fn.body if isinstance(n, ast.While)]
            forwards = [i for i, n in enumerate(loop.body) if isinstance(n, ast.Assign)
                        and isinstance(n.value, ast.Call)
                        and ast.unparse(n.value.func) == "self.model"]
            _require(len(forwards) == 1 and ast.unparse(loop.body[-1]) == "spawn_all()",
                     "stock observer boundary changed")
            loop.body.insert(forwards[0], ast.parse(
                "self._atlas_before(step, o_start, commit_ptr, right_ptr, q_tokens, x.data)"
            ).body[0])
            loop.body.append(ast.parse(
                "self._atlas_after(step, max_total_steps, first_block_start, commit_ptr, "
                "right_ptr, done, x.data, data, blk_finished, blk_post_edit, blk_steps)"
            ).body[0])
            owner._atlas_before, owner._atlas_after = self.before, self.after
            self._wrap_observers()
        # Drop the source no_grad decorator; run() provides inference_mode.
        fn.decorator_list = []
        ns = dict(module.__dict__)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                     str(self.source / "flowblock_packed.py"), "exec"), ns)
        self.generate = MethodType(ns[fn.name], owner)

    def _wrap_observers(self):
        owner = self.owner
        old_joint, old_gate = owner._joint_decode_slot_packed, owner._spawn_signal_per_row_packed
        old_write = owner._packed_kv_writeback
        def joint(logits, tokens, prompt_mask, post_edit, finished, active):
            slot = len(self.pending["slots"])
            self.pending["slot"] = slot
            out = old_joint(logits, tokens, prompt_mask, post_edit, finished, active)
            updates = [[self.pending["head"] + slot*B + i, a, b]
                       for i, (a, b) in enumerate(zip(tokens[0].tolist(), out[0][0].tolist()))
                       if a != b]
            _require(all(a == self.request.mask_id and b != self.request.mask_id
                         for _, a, b in updates), "SDAR stock path attempted a resolved-token edit")
            self.pending["slots"].append(dict(slot=slot, finished_before=bool(finished.item()),
                                             finished_after=bool(out[1].item()),
                                             updates=updates))
            return out
        def gate(confidence, masked, has_mask):
            ratio = old_gate(confidence, masked, has_mask)
            head = self.pending["head"] + self.pending["slot"]*B
            value = dict(head=head, complete=True,
                         num=int(((confidence >= .9) & masked).sum()),
                         den=int(masked.sum()), seen=int(masked.sum()),
                         ratio=float(ratio.item()), fired=bool(ratio.item() >= .8),
                         source="stock_W2_acceptance_ratio", F=0, Q=0)
            self.pending["gates"].append(value)
            self.last_gates[head] = value
            return ratio
        def write(data, present, dst, tail, q):
            p = self.pending
            _require(q == 64 and dst[0].tolist() == list(range(p["head"], p["head"]+64))
                     and p["write_rows"] is None, "stock physical KV scatter drift")
            old_write(data, present, dst, tail, q)
            p["write_rows"] = dst[0].tolist()
            self.paid_ids.update((r, t) for r, t in zip(p["write_rows"], p["q_tokens"])
                                 if r < self.request.physical_end)
        owner._joint_decode_slot_packed = joint
        owner._spawn_signal_per_row_packed = gate
        owner._packed_kv_writeback = write

    def before(self, step, start, commit, right, q_tokens, x):
        head, c, r = int(start.item()), int(commit.item()), int(right.item())
        _require(step == len(self.events)+1 and 1 <= r-c <= 2
                 and q_tokens.shape == (1, 64), "invalid live stock W2 geometry")
        ids = x[0].tolist()
        self.pending = dict(head=head, commit=c, right=r, q_tokens=q_tokens[0].tolist(),
                            tokens_before=ids, slots=[], gates=[], write_rows=None,
                            dirty_before=[i for i, paid in self.paid_ids.items() if ids[i] != paid],
                            initialized_before=sorted(self.paid_ids))

    def bridge(self, ids, data, head, tail, finished):
        """Crop absolute stock scatter, never the tail-aligned forward output."""
        base = self.request
        initialized = set(self.paid_ids)
        _require(set(range(head)) <= initialized, "unpaid stock committed prefix")
        mismatch = [r for r in initialized if r < head and self.paid_ids[r] != ids[r]]
        _require(not mismatch, "stock step-limit committed stale KV; scan unsupported")
        _require(not any(ids[r] == base.mask_id for start in finished
                         for r in range(start, min(start+B, len(ids)))),
                 "stock locally finished with unresolved MASK; scan unsupported")
        branch = object.__new__(self.scan_request_cls)
        branch.backend = self.backend.fork()
        branch.backend.bank.buffers = [(layer[0, :, :, :base.physical_end].clone(),
                                        layer[1, :, :, :base.physical_end].clone())
                                       for layer in data]
        # The source cache can be shorter than the final canvas.
        for i, (k, v) in enumerate(branch.backend.bank.buffers):
            if k.shape[-2] < base.physical_end:
                def padded(t):
                    out = t.new_zeros((*t.shape[:-2], base.physical_end, t.shape[-1]))
                    out[..., :t.shape[-2], :] = t
                    return out
                branch.backend.bank.buffers[i] = padded(k), padded(v)
        branch.backend.bank.initialized = initialized
        branch.backend.bank.last_end = branch.backend.bank.visible_end = max(initialized, default=-1)+1
        branch.origin, branch.end, branch.physical_end = base.origin, base.end, base.physical_end
        branch.mask_id, branch.eos_ids, branch.special = base.mask_id, base.eos_ids, base.special
        branch.primary_eos_id = base.primary_eos_id
        branch.ids, branch.head = list(ids), head
        branch.dirty = {r for r in initialized if r >= head and ids[r] != self.paid_ids[r]}
        branch.opened = {head+B} if tail else set()
        branch.gate = self.last_gates.get(head)
        branch.done, branch.stall, branch.events = False, 0, []
        branch.tokens = list(ids[base.origin:min(head, base.end)])
        branch.source_finished = tuple(finished)
        return branch

    def after(self, step, limit, first, commit, right, done, x, data, finished, post_edit, steps):
        p, base = self.pending, self.request
        ids, c, r = x[0].tolist(), int(commit.item()), int(right.item())
        head = first+c*B
        stopped = bool(done.item())
        _require(p["write_rows"] is not None and self.calls[-1]["Q"] == 64,
                 "stock step missing physical writeback")
        physical_positions = self.calls[-1]["rows"]
        expected_positions = [min(p["head"]+i, base.physical_end-1) for i in range(64)]
        _require(physical_positions == expected_positions, "stock virtual-tail positions drift")
        updates = [u for slot in p["slots"] for u in slot["updates"]]
        replay = list(p["tokens_before"])
        for row, old, new in updates:
            _require(replay[row] == old, "stock token update cannot be replayed")
            replay[row] = new
        control_updates = [[i, a, b] for i, (a, b) in enumerate(zip(replay, ids)) if a != b]
        _require(not control_updates or stopped and all(
            b == self.owner.decoder.eos_id for _, _, b in control_updates),
            "unexplained stock token mutation")
        delivered = ids[max(base.origin, first+p["commit"]*B):min(head, base.end)]
        stop = next((i for i, t in enumerate(delivered) if t in base.eos_ids), None)
        if stop is not None:
            delivered = delivered[:stop+1]
        if stopped:
            committed = ids[base.origin:min(head, base.end)]
            eos = next((i for i, t in enumerate(committed) if t in base.eos_ids), None)
            final_end = base.origin+eos+1 if eos is not None else min(head, base.end)
            _require(base.mask_id not in ids[base.origin:final_end],
                     "stock step limit left unresolved output MASK")
            _require(all(self.paid_ids.get(i) == ids[i] for i in range(final_end)),
                     "stock step-limit committed stale KV; terminal unsupported")
        m2t = len(updates)
        in_cap = sum(base.origin <= row < base.end for row, _, _ in updates)
        mother = dict(self.calls[-1], offer=64, head_before=p["head"], head_after=head,
                      M2T=m2t, M2T_in_cap=in_cap, padding_M2T=m2t-in_cap, T2T=0,
                      TPF=m2t, updates=updates, control_updates=control_updates,
                      delivered_ids=delivered, dN=sum(t not in base.special for t in delivered),
                      slots=p["slots"], gates=p["gates"], write_rows=p["write_rows"],
                      sampled_rows=list(range(p["head"], p["head"]+len(p["slots"])*B)),
                      validation_rows=sorted(set(p["write_rows"]) & set(p["dirty_before"])),
                      cold_rows=sorted(set(p["write_rows"]) - set(p["initialized_before"])),
                      dirty_after=sorted(i for i, paid in self.paid_ids.items() if ids[i] != paid),
                      active_blocks=p["right"]-p["commit"],
                      inactive_physical_rows=64-(p["right"]-p["commit"])*B,
                      virtual_query_rows=sum(p["head"]+i >= base.physical_end for i in range(64)),
                      tokens_sha256=atlas.digest(ids),
                      rng_sha256=atlas.digest(self.backend.generator.get_state().tolist()),
                      done=stopped)
        source_blocks = [dict(start=first+j*B, finished=bool(finished[j, 0]),
                              steps=int(steps[j, 0]), post_edit=int(post_edit[j, 0]))
                         for j in range(c, r)]
        record = dict(kind="decision", path="flow2", requested_path="flow2",
                      variant="stock_w2_sdar", decision=step-1, mother=mother,
                      source_blocks=source_blocks, scan=[], state=None, terminal=stopped)
        if not stopped:
            _require(step < limit and head < base.end and 1 <= r-c <= 2,
                     "stock W2 exhausted without reaching EOS/cap")
            branch = self.bridge(ids, data, head, r-c == 2,
                                 [b["start"] for b in source_blocks if b["finished"]])
            record["state"] = branch.snapshot()
            record["state"].update(source="stock_W2_post_settlement",
                                   source_finished=list(branch.source_finished),
                                   paid_ids_sha256=atlas.digest(sorted(self.paid_ids.items())))
            if self.scan_candidates:
                state = branch.snapshot()
                record["scan"] = atlas.scan(branch)
                _require(branch.snapshot() == state, "stock scans mutated their source")
        self.events.append(record)
        self.emit(record)
        self.finished = stopped

    @torch.inference_mode()
    def run(self, emit=lambda _value: None):
        _require(not self.calls, "stock mother is single-use; create a fresh request")
        self.emit = emit
        base = self.request
        initial = list(base.ids)
        provenance = dict(commit=control.SOURCE_COMMIT,
                          source_hashes={name: sha256((self.source/name).read_bytes()).hexdigest()
                                         for name in ("flowblock_packed.py", "utils.py", "generate_uniform.py")},
                          control="pinned stock packed loop; physical W2; compact absolute KV scatter",
                          adaptations=["SDAR 0.6/20/0.95 filtered sampler",
                                       "MASK-only: edit_threshold=1/max_post_edit_steps=0",
                                       "immutable prompt excluded from all-checkpoint-EOS guard"],
                          fallback="stock masked confidence.argmax (native SerialKernel uses topk)",
                          scan="response90 selected-row candidate; distinct from stock physical64 mother",
                          prefill="stock max(aligned_prefix, B32); shared request prefill separately recorded",
                          validation="all source projections/scatters charged, including M2T=0 drain",
                          numerical_gpu_qualification=False)
        emit(dict(kind="source", path="flow2", initial_ids=initial, provenance=provenance))
        self.generate(torch.tensor([initial[:base.origin]], device=self.device),
                      gen_length=base.end-base.origin, block_length=B)
        raw = self.raw_tokens.data[0].tolist()
        output = raw[base.origin:base.end]
        eos = next((i for i, t in enumerate(output) if t in base.eos_ids), None)
        if eos is not None:
            output = output[:eos+1]
        _require(base.mask_id not in output, "stock step limit left unresolved output MASK")
        official = self.owner.last_generation_metrics[0]
        _require(len(self.calls) == official["steps"]+1
                 and all(c["Q"] == 64 for c in self.calls[1:]), "stock forward accounting mismatch")
        if self.observe:
            _require(self.finished and len(self.events) == official["steps"],
                     "stock mother not sealed")
        summary = dict(path="flow2", requested_path="flow2", variant="stock_w2_sdar",
                       status="complete", output_ids=output, F=official["steps"],
                       Q=sum(c["Q"] for c in self.calls[1:]), prefill=self.prefill,
                       shared_request_prefill=base.prefill,
                       raw_ids=raw, provenance=provenance,
                       gate_observation_F=0, gate_observation_Q=0,
                       probe_F=sum(a["F"] for e in self.events for a in e["scan"]),
                       probe_Q=sum(a["Q"] for e in self.events for a in e["scan"]),
                       dN=sum(t not in base.special for t in output))
        if self.observe:
            for key in ("M2T", "M2T_in_cap", "padding_M2T"):
                summary[key] = sum(e["mother"][key] for e in self.events)
            summary["TPF"] = summary["M2T"]/summary["F"]
        return summary


def collect_stock(request, emit, *, source=None):
    return StockW2(request, source=source).run(emit)

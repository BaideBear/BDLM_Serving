"""Bridge the SDAR request controller to a single packed SGLang forward.

TimeDB and serving share full unpadded prompt prefill and the LLaDA row policy.
"""
from importlib import import_module
import atexit
from contextlib import nullcontext
from os import environ
from types import SimpleNamespace

import torch

from bdlm_serving.runtime.batch import ModelFacade
from bdlm_serving.runtime.mixedq_llada_v1 import Projection


_atlas = import_module("experiments.sdar-serving.atlas_sampler")
# See atlas_sampler.FAST.  The post-settlement scan re-derives the controller's
# dirty set by walking every initialised position for every request and wave.
# It is an audit: `settle` already maintains `state.dirty`, and the full
# comparison still runs on every DEBT_AUDIT_EVERY-th physical forward.
FAST = environ.get("SCHEDULER_SDAR_FAST") == "1"
DEBT_AUDIT_EVERY = 64


class _ServingRows(_atlas.FrozenAtlasRequest):
    # Serving opts into the small-Q right-KV refresh; atlas probes keep the
    # frozen row policy so their historical receipts remain reproducible.
    right_kv_refresh = True


class ServingController(_ServingRows):
    def menu(self):
        if not self.done and self.eos_stop is not None and self.dirty:
            rows = sorted(self.dirty)[:32]
            tail = self.head + 32
            if rows[-1] >= tail:
                if (tail not in self.opened or rows[-1] >= tail + 32
                        or not self.backend.bank.initialized.issuperset(rows)):
                    raise ValueError("EOS writeback requires an already resident tail")
                return [64]
        return super().menu()

    def _call_plan(self, q):
        if q == 64 and self.eos_stop is not None and self.menu() == [64]:
            # Only widen the addressable window. Keep the original B-row drain.
            return tuple(sorted(self.dirty)[:32]), ()
        return super()._call_plan(q)


class _PaidBackend:
    def __init__(self, capacity, seed, device):
        self.bank = SimpleNamespace(capacity=capacity, initialized=set())
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.pending = None

    def project(self, rows, inputs, clean, end, phase):
        pending = self.pending
        if pending is not None:
            # The controller now forwards the very frozenset select() built, so
            # the read-set check is an identity test instead of a set compare.
            held = pending[0]
            if (held[0] == tuple(rows) and held[1] == tuple(inputs) and held[3] == end
                    and (held[2] is clean or held[2] == frozenset(clean))):
                pass
            else:
                raise RuntimeError("SDAR controller requested rows without a matching paid projection")
        else:
            raise RuntimeError("SDAR controller requested rows without a matching paid projection")
        _, logits, prefill = self.pending
        if prefill != (phase == "prefill"):
            raise RuntimeError("SDAR paid projection phase mismatch")
        self.pending = None
        self.bank.initialized.update(rows)
        return logits, dict(F=1, Q=len(rows), phase=phase, rows=list(rows))

    sample = ModelFacade.sdar_sample

    def use_native_greedy(self):
        self.sample = self._native_greedy
        self.native_block_fallback = True

    @staticmethod
    def _native_greedy(logits):
        ids = logits.argmax(dim=-1)
        confidence = logits.softmax(dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        return ids, confidence


class ServingRequest:
    def __init__(self, spec, seed, device, *, special_ids=(), resident_eos_drain=False):
        if not spec.prompt_ids or spec.max_new_tokens != 512 or 151669 in spec.prompt_ids:
            raise ValueError("expected a nonempty SDAR prompt and cap512")
        self.spec = spec
        self.mask_id, self.origin = 151669, len(spec.prompt_ids)
        self.prefill_end = self.origin
        self.special_ids = tuple(special_ids)
        self.resident_eos_drain = resident_eos_drain
        capacity = (self.origin + spec.max_new_tokens + 31) // 32 * 32
        self.backend = _PaidBackend(capacity, seed, device)
        self.controller = None
        self.version = 0
        if not self.prefill_end:
            self.finish_prefill(0)

    @property
    def cached_end(self):
        return self.prefill_end if self.controller is not None else 0

    @property
    def ids(self):
        return self.spec.prompt_ids if self.controller is None else self.controller.ids

    @property
    def ctrl(self):
        # The SGLang binder reads initialized slot ownership, not sampler state.
        return self.backend.bank

    @property
    def head(self):
        return self.origin // 32 * 32 if self.controller is None else self.controller.head

    @property
    def dirty(self):
        return self.controller.dirty

    def finish_prefill(self, end):
        if end != self.prefill_end or self.controller is not None:
            raise RuntimeError("expected the complete SDAR prompt")
        if end:
            rows = tuple(range(end))
            self.backend.pending = ((rows, self.spec.prompt_ids[:end], frozenset(rows), end), None, True)
        cls = (ServingController if self.resident_eos_drain or environ.get("SDAR_RESIDENT_EOS_DRAIN") == "1"
               else _ServingRows)
        self.controller = cls(self.backend, self.spec.prompt_ids, cap=self.spec.max_new_tokens,
                              mask_id=self.mask_id, eos_ids=(151645, 151643), special_ids=self.special_ids)
        self.controller.allow_new_joint = environ.get("SDAR_SINGLE_BLOCK") != "1"
        self.controller.right_kv_refresh = environ.get("SDAR_RIGHT_KV_REFRESH", "1") == "1"
        if self.backend.pending is not None:
            raise RuntimeError("paid prefill was not consumed")

    def select(self, offer, quote=None):
        state = self.controller
        if quote is None:
            rows, sampled = state._call_plan(offer)
        else:
            # The allocator already quoted this offer in this wave; reuse the
            # same (rows, sampled) instead of recomputing the ordinary call.
            rows, sampled = quote.rows, quote.sampled
        stop = (rows[-1] // 32 + 1) * 32
        keys = frozenset(p for p in self.ctrl.initialized - state.dirty if p < stop).union(rows)
        return Projection(rows, sampled, "sdar_decode",
                          tuple(state.ids[p] for p in rows), keys, max(keys) + 1,
                          tuple(p for p in rows if p in state.dirty), self.spec.request_id, self.version, offer)

    def settle(self, call, logits, scores=None, host_pack=None):
        if (call.request_id != self.spec.request_id or call.revision != self.version
                or self.backend.pending is not None
                or logits is None and scores is None and bool(call.sampled)
                or logits is not None and (logits.ndim != 2 or logits.shape[0] != len(call.rows))):
            raise RuntimeError("SDAR settlement requires this request's current, complete paid rows")
        self.backend.pending = (
            (call.rows, call.inputs, call.keys, call.end),
            None if logits is None else logits.unsqueeze(0),
            False,
        )
        event = self.controller.step(call.requested_q, scores, host_pack,
                                     (call.rows, call.sampled, call.keys, call.end))
        if self.backend.pending is not None or event["F"] != 1 or event["Q"] != len(call.rows):
            raise RuntimeError("SDAR request did not consume its physical projection")
        self.version += 1
        return event


class TimedRequest(ServingRequest):
    def __init__(self, spec, seed, device):
        if len(spec.prompt_ids) != 32 or spec.max_new_tokens != 512:
            raise ValueError("SDAR TimeDB requires the registered prompt32/cap512 workload")
        super().__init__(spec, seed, device)


BATCH_SAMPLE = environ.get("SCHEDULER_SDAR_BATCH_SAMPLE", "1") != "0"


def _sample_batch(selected, logits, indptr, chunk=256, *, finite_flag=None,
                  token_scores=None):
    """One gather, one argmax+softmax stream and one host copy per wave.

    All sampled rows are indexed once against the wave's logits (in request
    order) instead of copying per request and concatenating per chunk. The
    math stays row-wise, so each request's slice is identical to sampling it
    alone. The single host copy carries the draft ids, both 0.9 masks and the
    per-block fallback picks (decided by the same device topk ``step`` used to
    run), so ``step`` issues no device-to-host read at all.
    """
    import torch
    block = _atlas.B
    scores = [None] * len(selected)
    packs = [None] * len(selected)
    entries = []  # (request index, flat offset, width)
    flat = []
    sampled_flat = []
    sampled_base = 0
    for index, (live, call, _) in enumerate(selected):
        width = len(call.sampled)
        if not call.sampled or not getattr(live.state.backend, "native_block_fallback", False):
            sampled_base += width
            continue
        base = indptr[index]
        rows = call.rows
        if call.sampled == rows:
            picked = [base + k for k in range(len(rows))]
        else:
            where = {p: k for k, p in enumerate(rows)}
            picked = [base + where[p] for p in call.sampled]
        entries.append((index, len(flat), len(picked)))
        flat.extend(picked)
        sampled_flat.extend(range(sampled_base, sampled_base + width))
        sampled_base += width
    if not flat:
        if finite_flag is not None and not finite_flag.item():
            raise RuntimeError("Expected finite vocabulary logits for every requested row")
        return scores, packs
    if token_scores is not None:
        if token_scores.num_rows != sampled_base:
            raise RuntimeError(
                "distributed token scores changed the paid sampled row count"
            )
        device = token_scores.token_ids.device
        if sampled_flat == list(range(len(flat))):
            all_ids = token_scores.token_ids[:len(flat)]
            all_conf = token_scores.confidence[:len(flat)]
        else:
            indices = torch.tensor(sampled_flat, device=device, dtype=torch.long)
            all_ids = token_scores.token_ids.index_select(0, indices)
            all_conf = token_scores.confidence.index_select(0, indices)
    else:
        device = logits.device
        compact_logits = logits.shape[0] == sampled_base
        index_rows = torch.tensor(
            sampled_flat if compact_logits else flat,
            device=device,
            dtype=torch.long,
        )
        all_ids = torch.empty(len(flat), device=device, dtype=torch.long)
        all_conf = torch.empty(len(flat), device=device, dtype=logits.dtype)
        for start in range(0, len(flat), chunk):
            piece = logits.index_select(0, index_rows[start:start+chunk])
            ids = piece.argmax(dim=-1)
            conf = piece.softmax(dim=-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            all_ids[start:start+chunk] = ids
            all_conf[start:start+chunk] = conf
    for index, off, width in entries:
        scores[index] = (all_ids[off:off+width].unsqueeze(0),
                         all_conf[off:off+width].unsqueeze(0))
    width_total = len(flat)
    # Per-block fallback candidates: (request index, block ordinal, conf
    # indices, physical offsets), in the same order ``step`` rebuilds them.
    specs = []
    order = [i for i, score in enumerate(scores) if score is not None]
    offset_of = {}
    cursor = 0
    for index in order:
        offset_of[index] = cursor
        cursor += scores[index][0].numel()
    for index in order:
        live, call, _ = selected[index]
        ids_host, mask_id = live.state.ids, live.state.mask_id
        mask_rows = {p for p in call.sampled if ids_host[p] == mask_id}
        if not mask_rows:
            continue
        blocks = sorted({r // block for r in mask_rows})
        for ordinal, blk in enumerate(blocks):
            cand = [k for k, r in enumerate(call.sampled) if r in mask_rows and r // block == blk]
            offs = [call.sampled[k] % block for k in cand]
            specs.append((index, ordinal, [offset_of[index] + k for k in cand], offs))

    parts = [all_ids.to(torch.int32),
             (all_conf >= .9).to(torch.int32),
             (all_conf > .9).to(torch.int32)]
    pick_at = {}
    if specs:
        device = all_conf.device
        matrix = all_conf.new_full((len(specs), block), float("-inf"))
        flat = torch.tensor([row * block + off for row, spec in enumerate(specs) for off in spec[3]],
                            device=device, dtype=torch.long)
        take = torch.tensor([i for spec in specs for i in spec[2]], device=device, dtype=torch.long)
        matrix.view(-1).index_put_((flat,), all_conf.index_select(0, take))
        picks = matrix.topk(1, dim=1).indices.squeeze(1).to(torch.int32)
        parts.append(picks)
        for row, spec in enumerate(specs):
            pick_at.setdefault(spec[0], []).append((spec[1], 3 * width_total + row))
    if finite_flag is not None:
        parts.append(finite_flag.reshape(1).to(torch.int32))
    packed = torch.cat(parts).cpu().tolist()
    if finite_flag is not None and not packed[-1]:
        raise RuntimeError("Expected finite vocabulary logits for every requested row")
    for index in order:
        size = scores[index][0].numel()
        off = offset_of[index]
        picks_host = None
        if index in pick_at:
            picks_host = [packed[pos] for _, pos in sorted(pick_at[index])]
        packs[index] = (packed[off:off+size],
                        packed[width_total+off:width_total+off+size],
                        packed[2*width_total+off:2*width_total+off+size],
                        picks_host)
    return scores, packs


_CUDA_PROBE = {"waves": 0, "cuda_ms": 0.0, "wall_ms": 0.0}


def _cuda_probe_dump():
    if environ.get("SDAR_CUDA_PROBE") == "1" and _CUDA_PROBE["waves"]:
        w = _CUDA_PROBE["waves"]
        print("cuda_probe", {k: (round(v, 1) if k != "waves" else v) for k, v in _CUDA_PROBE.items()},
              "per_wave_cuda_ms", round(_CUDA_PROBE["cuda_ms"] / w, 1),
              "per_wave_wall_ms", round(_CUDA_PROBE["wall_ms"] / w, 1), flush=True)


atexit.register(_cuda_probe_dump)

# --- diagnostic-only wave timing probe (no effect unless SDAR_WAVE_TIMING is set) ---
_WAVE_TIMING_PATH = environ.get("SDAR_WAVE_TIMING")
_WAVE_TIMING_ROWS = []


class _WaveRecorder:
    thread_phases = False

    def __init__(self):
        self.events = []
        self.header = None
        self.model_pairs = []

    def begin(self, header):
        self.header = header
        self.events = []

    def mark(self, name):
        from time import perf_counter_ns
        self.events.append((name, perf_counter_ns()))

    def call(self, forward, batch):
        import torch
        self.mark("x_model_submit")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = forward(batch)
        end.record()
        self.model_pairs.append((start, end))
        self.mark("x_model_return")
        return value


_WAVE_RECORDER = _WaveRecorder() if _WAVE_TIMING_PATH else None

_ADVANCE_ROWS = []


def note_advance(**fields):
    """Record one between-wave bookkeeping sample (diagnostic only)."""
    if _WAVE_TIMING_PATH:
        _ADVANCE_ROWS.append(fields)


def _wave_timing_dump():
    if not _WAVE_TIMING_PATH or not _WAVE_TIMING_ROWS:
        return
    import json
    model_ms = None
    if _WAVE_RECORDER is not None and _WAVE_RECORDER.model_pairs:
        try:
            import torch
            torch.cuda.synchronize()
            model_ms = sum(a.elapsed_time(b) for a, b in _WAVE_RECORDER.model_pairs)
        except Exception:
            model_ms = None
    with open(_WAVE_TIMING_PATH, "w", encoding="utf-8") as handle:
        json.dump({"rows": _WAVE_TIMING_ROWS, "advance": _ADVANCE_ROWS,
                   "model_cuda_ms": model_ms}, handle)


atexit.register(_wave_timing_dump)




_PROFILE = {"start": None, "count": 0, "seen": 0, "rows": {}}

_TRACE_SPEC = environ.get("SDAR_TORCH_TRACE")
_TRACE_STATE = {"seen": -1, "done": False}


def _profile_dump():
    window = environ.get("SDAR_TORCH_PROFILE")
    if not window or not _PROFILE["rows"]:
        return
    top = sorted(_PROFILE["rows"].items(), key=lambda kv: -kv[1])[:25]
    total = sum(_PROFILE["rows"].values())
    print("torch_profile total_ms", round(total / 1000, 1), flush=True)
    for name, us in top:
        print(f"torch_profile {us/1000:9.1f} ms  {name[:90]}", flush=True)


atexit.register(_profile_dump)

FORWARD_EVENTS = None


def execute(driver, offers, *, reserve=False, lives=None, quotes=None):
    if _WAVE_RECORDER is not None:
        driver.decoder_timing = _WAVE_RECORDER
        _WAVE_RECORDER.begin((driver.physical_forwards, len(offers)))
        _WAVE_RECORDER.mark("x_wave_entry")
    selected = []
    for index, (live, offer) in enumerate(zip(driver.live if lives is None else lives, offers, strict=True)):
        call = live.state.select(offer, None if quotes is None else quotes[index])
        selected.append((live, call, call.end))
    jobs = [(live, call.rows, end, end-len(call.rows)) for live, call, end in selected]
    if reserve:
        driver.reserve_wave(jobs)
    if _WAVE_RECORDER is not None:
        _WAVE_RECORDER.mark("x_select_reserve")
    before = driver.physical_forwards
    defer_check = getattr(driver, "packed_decoder_readback", False)
    if defer_check and not BATCH_SAMPLE:
        raise RuntimeError("packed decoder validation requires the SDAR batch sampler")
    forward_options = {"defer_decoder_check": True} if defer_check else {}
    trace_this = _TRACE_SPEC is not None and not _TRACE_STATE["done"] and _TRACE_STATE["seen"] >= int(_TRACE_SPEC.split(":")[0])
    window = environ.get("SDAR_TORCH_PROFILE")
    profiling = False
    if window and _CUDA_PROBE["waves"] < 10**9:
        try:
            start_s, count_s = window.split(":")
            start, count = int(start_s), int(count_s)
        except ValueError:
            start = count = 0
        seen = _PROFILE["seen"]
        _PROFILE["seen"] = seen + 1
        profiling = start <= seen < start + count
    _TRACE_STATE["seen"] += 1
    trace_now = (_TRACE_SPEC is not None and not _TRACE_STATE["done"]
                 and _TRACE_STATE["seen"] == int(_TRACE_SPEC.split(":")[0]))

    def forward():
        workspace = getattr(driver, "decoder_fa2_workspace", None)
        context = workspace.wave() if workspace is not None else nullcontext()
        with context:
            return driver.forward(jobs, selected=selected, **forward_options)

    if trace_now:
        import torch
        from torch.profiler import ProfilerActivity
        _parts = _TRACE_SPEC.split(":")
        with torch.profiler.profile(activities=[ProfilerActivity.CUDA],
                                    record_shapes=True) as prof:
            logits, plan = forward()
        prof.export_chrome_trace(_parts[2] if len(_parts) > 2 else _parts[1])
        _TRACE_STATE["done"] = True
    elif profiling:
        import torch
        from torch.profiler import ProfilerActivity
        with torch.profiler.profile(activities=[ProfilerActivity.CUDA]) as prof:
            logits, plan = forward()
        for item in prof.key_averages():
            if item.self_device_time_total:
                _PROFILE["rows"][item.key] = _PROFILE["rows"].get(item.key, 0.0) + item.self_device_time_total
    elif environ.get("SDAR_CUDA_PROBE") == "1":
        import torch
        from time import perf_counter
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        wall0 = perf_counter()
        start_ev.record()
        logits, plan = forward()
        end_ev.record()
        end_ev.synchronize()
        _CUDA_PROBE["waves"] += 1
        _CUDA_PROBE["cuda_ms"] += start_ev.elapsed_time(end_ev)
        _CUDA_PROBE["wall_ms"] += (perf_counter() - wall0) * 1e3
    elif FORWARD_EVENTS is not None:
        import torch
        event_pair = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        event_pair[0].record()
        logits, plan = forward()
        event_pair[1].record()
        FORWARD_EVENTS.append(event_pair)
    else:
        logits, plan = forward()
    if _WAVE_RECORDER is not None:
        _WAVE_RECORDER.mark("x_forward_return")
    indptr = tuple(plan.request_qo_indptr)
    if (driver.physical_forwards != before + 1 or len(indptr) != len(selected) + 1
            or indptr[0] != 0 or indptr[-1] != plan.flat_size
            or tuple(plan.request_order_positions) != tuple(p for _, c, _ in selected for p in c.rows)):
        raise RuntimeError("SDAR packed forward changed physical rows, order or forward count")
    from bdlm_serving.runtime.tp_logits import SampledTokenScores

    token_scores = logits if isinstance(logits, SampledTokenScores) else None
    compact_logits = bool(getattr(driver, "decoder_compact_logits", False))
    if BATCH_SAMPLE:
        finite_flag = driver.take_decoder_finite_flag() if defer_check else None
        scores, packs = _sample_batch(
            selected,
            None if token_scores is not None else logits,
            indptr,
            finite_flag=finite_flag,
            token_scores=token_scores,
        )
    else:
        scores, packs = [None] * len(selected), [None] * len(selected)
    if _WAVE_RECORDER is not None:
        _WAVE_RECORDER.mark("x_sample")
    events = []
    for i, (live, call, _) in enumerate(selected):
        if indptr[i+1] - indptr[i] != len(call.rows):
            raise RuntimeError("SDAR packed forward changed per-request offsets")
        request_logits = (
            None
            if token_scores is not None or compact_logits
            else logits[indptr[i]:indptr[i+1]]
        )
        events.append(live.state.settle(call, request_logits, scores[i], packs[i]))
        if not FAST or driver.physical_forwards % DEBT_AUDIT_EVERY == 0:
            debt = {p for p in live.state.ctrl.initialized if live.kv_ids[p] != live.state.ids[p]}
            if debt != live.state.dirty:
                raise RuntimeError("SDAR KV slot versions disagree with post-sampling state")
    if _WAVE_RECORDER is not None:
        _WAVE_RECORDER.mark("x_settle_end")
        _WAVE_TIMING_ROWS.append({"header": _WAVE_RECORDER.header,
                                  "events": _WAVE_RECORDER.events})
    return selected, events, plan

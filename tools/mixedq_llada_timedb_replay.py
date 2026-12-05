"""Measure isolated decoder waves on recorded LLaDA FIFO states."""

from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from copy import copy, deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

from bdlm_serving.runtime.mixedq_prefix_cost import ClosingPrefixCost, interpolate
from bdlm_serving.runtime.mixedq_timedb import TimeDB, build_timedb, fingerprint, percentiles


def read_rows(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


class MixedLayerTrace:
    """Compare actual native activations at named boundaries on two isolated inputs."""

    def __init__(self, runner, decoder_rows, prompt_rows, n_layers, stack, *, stages=None):
        self.rows = {"decoder": decoder_rows, "prompt": prompt_rows}
        self.route = None
        self.refs = {part: {} for part in self.rows}
        self.metrics = {part: {} for part in self.rows}
        model = runner.model.model
        self.watch(stack, model.word_embeddings, "embedding")
        for i, block in enumerate(model.layers[:n_layers], 1):
            attention = block.attention
            mlp = block.mlp
            for label, module, capture_input in (
                ("qkv_input", attention.query_key_value, True),
                ("qkv", attention.query_key_value, False),
                ("rotary", attention.rotary_emb, False),
                ("context", attention.attn, False),
                ("attention_output", attention.dense, False),
                ("mlp_input", mlp, True),
                ("shared", getattr(mlp, "shared_experts", None), False),
                ("gate", getattr(mlp, "gate", None), False),
                ("topk", getattr(mlp, "topk", None), False),
                ("experts", getattr(mlp, "experts", None), False),
                ("mlp_output", mlp, False),
                ("residual_output", block, False),
            ):
                if module is not None and (stages is None or label in stages):
                    self.watch(stack, module, f"{i}.{label}", capture_input=capture_input)

    def watch(self, stack, module, name, *, capture_input=False):
        def before(_module, args):
            self.record(name, args[0])

        def after(_module, _args, result):
            self.record(name, result)

        hook = module.register_forward_pre_hook(before) if capture_input else module.register_forward_hook(after)
        stack.callback(hook.remove)

    def record(self, stage, result):
        import torch

        outputs = (result,) if torch.is_tensor(result) else tuple(result)
        for i, t in enumerate(outputs):
            if not torch.is_tensor(t):
                continue
            label = stage if len(outputs) == 1 else f"{stage}.{i}"
            if self.route != "mixed":
                if t.ndim == 0 or t.shape[0] != self.rows[self.route] or label in self.refs[self.route]:
                    raise RuntimeError(f"unexpected split model trace shape at {label}")
                self.refs[self.route][label] = t.detach().clone()
                continue
            if t.shape[0] != sum(self.rows.values()):
                raise RuntimeError(f"unexpected mixed model trace shape at {label}")
            for part, values in zip(self.rows, t.split(tuple(self.rows.values())), strict=True):
                ref = self.refs[part][label]
                if ref.shape != values.shape or ref.dtype != values.dtype or label in self.metrics[part]:
                    raise RuntimeError(f"unmatched activation at {label} for {part}")
                neq = (values != ref).sum().item()
                peak = (values.float()-ref.float()).abs().max().item() if neq else 0.
                self.metrics[part][label] = dict(different=neq, total=values.numel(), max_abs=peak)

    def summarize(self):
        first = {}
        for part, stages in self.metrics.items():
            if stages.keys() != self.refs[part].keys():
                raise RuntimeError(f"incomplete module trace for {part}")
            first[part] = next((name for name, row in stages.items() if row["different"]), None)
        return dict(first_difference=first, stages=self.metrics)


def standalone_prefill_width_probe(runner, cfg, bind, prompts, forward):
    """Repack fixed prompt jobs while retaining live KV ownership and slots."""
    import torch

    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime.mixedq_request_srt import _Driver, _forward_batch
    from bdlm_serving.runtime.mixedq_srt import bind_prompt

    if len(prompts) < 64:
        raise ValueError("prefill probe requires at least 64 registered FIFO prompts")
    driver = _Driver(runner, cfg, bind, {}, frozen=True, audit_kv=False, prefill_kv_only=True,
                     prefill_backend="sglang_triton", unique_prompt_ownership=True)
    capacity = driver.available()
    pool = runner.token_to_kv_pool
    buffers = [tensor for layer in range(driver.layers) for tensor in pool.get_kv_buffer(layer)]
    cases = []
    try:
        jobs = []
        for i, (_, ids) in enumerate(prompts[:64]):
            spec = RequestSpec(f"prefill-probe-{i}", ids, 32, 512)
            live = driver.admit(FrozenState(spec, 156895, (156892,), driver.vocab))
            jobs.append((live, tuple(range(len(ids))), len(ids), 0))
        driver.reserve_wave(jobs)

        for n in (33, 64):
            first, rest = jobs[:32], jobs[32:n]
            row_counts = tuple(sum(job[2] for job in group) for group in (first, rest))
            if sum(row_counts) > runner.server_args.max_prefill_tokens:
                raise ValueError("merged probe exceeds the real prefill row limit")
            slots = torch.tensor([slot for live, _, end, _ in jobs[:n] for slot in live.slots[:end]],
                                 device=runner.device, dtype=torch.long)
            if slots.numel() != sum(row_counts) or slots.unique().numel() != slots.numel():
                raise RuntimeError("prefill probe failed to reserve unique physical rows")

            def launch(group):
                batch = _forward_batch(runner, group)
                bind_prompt(batch, group, driver.prefill_backend, unique_ownership=True)
                batch.bdlm_prefill_kv_only = True
                hidden, used_graph = forward(batch)
                if (used_graph or hidden.shape[0] != sum(job[2] for job in group)
                        or not torch.isfinite(hidden).all().item()):
                    raise RuntimeError("expected finite standalone eager prefill")

            def run(merged, *, trace=None, reverse=False):
                for buffer in buffers:
                    buffer.index_fill_(0, slots, float("nan"))
                groups = (("mixed", first + rest),) if merged else (("decoder", first), ("prompt", rest))
                for name, group in reversed(groups) if reverse else groups:
                    if trace is not None:
                        trace.route = name
                    launch(group)
                stored = [buffer.index_select(0, slots) for buffer in buffers]
                if not torch.stack([torch.isfinite(t).all() for t in stored]).all().item():
                    raise RuntimeError("prefill did not write every requested KV slot")
                return stored

            with ExitStack() as stack:
                trace = MixedLayerTrace(runner, *row_counts, 1, stack,
                                        stages={"qkv_input", "qkv", "attention_output", "mlp_input", "mlp_output"})
                split = run(False, trace=trace)
                merged = run(True, trace=trace)
                activation = trace.summarize()
            repeated = run(False, reverse=True)
            if not all(torch.equal(x.view(torch.int16), y.view(torch.int16))
                       for x, y in zip(split, repeated, strict=True)):
                raise RuntimeError("split prompt replay changed with group execution order")
            del repeated
            if not all(torch.equal(x.view(torch.int16), y.view(torch.int16))
                       for x, y in zip(merged, run(True), strict=True)):
                raise RuntimeError("merged prompt replay did not repeat")
            differences = []
            for i, (x, y) in enumerate(zip(split, merged, strict=True)):
                for group, rows in enumerate((slice(0, row_counts[0]), slice(row_counts[0], None))):
                    a, b = x[rows], y[rows]
                    changed = (a.view(torch.int16) != b.view(torch.int16)).sum().item()
                    differences.append(dict(layer=i//2+1, bank=("K", "V")[i%2], group=group,
                                            changed=changed, total=a.numel(),
                                            max_abs=(a.float()-b.float()).abs().max().item() if changed else 0.))
            cases.append(dict(requests=n, group_q=row_counts, kv=differences, activations=activation))
    finally:
        for live in driver.live:
            driver.release(live)
        torch.cuda.synchronize(runner.device)
    if driver.available() != capacity:
        raise RuntimeError("prefill replay did not return all request and KV slots")
    return cases


class MixedPrefillProbe:
    """Replay prompt and decoder groups in the same physical slots without advancing the FIFO."""

    def __init__(self, rounds, trace_layers=0):
        self.rounds = frozenset(rounds)
        self.cases = []
        self.trace_layers = trace_layers

    def measure(self, driver, ready, chosen, round_id, timer):
        if round_id not in self.rounds:
            return
        fresh = {live.state.spec.request_id: live for live in ready if live.state.ctrl.version == 0}
        decoder = [(live, live.state.select(r["offer"]), r["quoted_rows"])
                   for live, r in zip(ready, chosen, strict=True) if live.state.spec.request_id not in fresh]
        if not fresh or len(decoder) < 2:
            raise RuntimeError(f"wave {round_id} needs replenished prompts and two existing decoders")
        first_fresh = next(iter(fresh))
        prefill = next(group for group in reversed(driver.report["prefill_waves"])
                       if group[0]["request_id"] == first_fresh)
        prompt_jobs = [(fresh[r["request_id"]], r["positions"], len(r["positions"]), 0) for r in prefill]
        # Reserve in the same order as the impending real wave. Positions already allocated
        # by this diagnostic are reused unchanged when that wave starts.
        calls = [live.state.select(r["offer"]) for live, r in zip(ready, chosen, strict=True)]
        driver.reserve_wave([(live, call.rows, call.end, call.end-len(call.rows))
                             for live, call in zip(ready, calls, strict=True)])
        if not self.cases:
            small_q = sorted(decoder, key=lambda item: (len(item[1].rows), item[0].row))
            ragged = next(job for job in prompt_jobs if job[2] > 32 and job[2] % 32)
            self.cases.append(self._case(driver, (small_q[0], small_q[-1]), (ragged,), round_id, "two_decoders"))
        self.cases.append(self._case(driver, decoder, prompt_jobs, round_id, "fifo", trace_layers=self.trace_layers))

    @staticmethod
    def _case(driver, decoder, prompts, round_id, kind, *, trace_layers=0):
        import torch
        from bdlm_serving.runtime.mixedq_plan import build_plan
        from bdlm_serving.runtime.mixedq_request_srt import _check_decoder_visibility, _decoder_receipt, _forward_batch
        from bdlm_serving.runtime.mixedq_srt import bind, bind_prompt, bind_prompt_decode, selective_decoder_logits

        if any(len(call.rows) != expected for _, call, expected in decoder):
            raise RuntimeError("probe did not reproduce the quoted physical Q")
        selected = [(live, call, call.end) for live, call, _ in decoder]
        jobs = [(live, call.rows, end, end-len(call.rows)) for live, call, end in selected]
        receipt = _decoder_receipt(selected, True, use_prefix=driver.use_committed_prefix,
                                   setwise_slot_checks=driver.setwise_slot_checks)
        reference_plan = build_plan(receipt)
        _check_decoder_visibility(reference_plan, selected, True, reuse_ordered=driver.reuse_ordered_visibility)
        decoder_slots = reference_plan.restore_request_order(reference_plan.writes.slots)
        prompt_slots = tuple(live.slots[p] for live, positions, _, _ in prompts for p in positions)
        paid = set((*decoder_slots, *prompt_slots))
        if len(paid) != len(decoder_slots)+len(prompt_slots):
            raise RuntimeError("the two routes must write disjoint physical slots")
        device = driver.runner.device
        slots = torch.tensor((*decoder_slots, *prompt_slots), dtype=torch.long, device=device)
        untouched = torch.tensor(sorted({0, *(s for live in driver.live for s in live.slots)} - paid),
                                 dtype=torch.long, device=device)
        cache = [tensor for i in range(driver.layers) for tensor in driver.runner.token_to_kv_pool.get_kv_buffer(i)]
        base = [t.index_select(0, slots) for t in cache]
        resident = [t.index_select(0, untouched) for t in cache]
        stream = torch.cuda.current_stream(device)
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        decoder_rows = len(decoder_slots)
        def restore():
            for t, previous in zip(cache, base, strict=True):
                t.index_copy_(0, slots, previous)
            stream.synchronize()

        def launch(batch):
            start.record(stream)
            output, graph_used = driver.runner.forward(batch)
            stop.record(stream)
            stop.synchronize()
            if graph_used:
                raise RuntimeError("mixed forward must execute the native eager model")
            return output, start.elapsed_time(stop)

        def run(mixed, *, audit=False, trace=None):
            # Restore discarded writes outside the latency window.
            restore()
            if audit:
                for tensor in cache:
                    tensor.index_fill_(0, slots, float("nan"))
                stream.synchronize()
            allocated = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter_ns()
            plan = build_plan(receipt)
            if mixed:
                if trace is not None:
                    trace.route = "mixed"
                fb = _forward_batch(driver.runner, jobs+list(prompts))
                bind_prompt_decode(fb, plan, prompts, decoder_backend=driver.backend, prompt_backend=driver.prefill_backend)
                output, gpu_ms = launch(fb)
            else:
                if trace is not None:
                    trace.route = "prompt"
                fb = _forward_batch(driver.runner, prompts)
                bind_prompt(fb, prompts, driver.prefill_backend)
                fb.bdlm_prefill_kv_only = True
                hidden, prompt_ms = launch(fb)
                if not isinstance(hidden, torch.Tensor) or hidden.shape[0] != len(prompt_slots):
                    raise RuntimeError("split control needs the registered KV-only prompt route")
                del hidden
                if trace is not None:
                    trace.route = "decoder"
                fb = _forward_batch(driver.runner, jobs)
                bind(fb, plan, driver.backend)
                output, decode_ms = launch(fb)
                gpu_ms = prompt_ms + decode_ms
            wall_ms = (perf_counter_ns()-t0)/1e6
            logits = output.full_logits
            if output.next_token_logits is not None or logits.shape != (decoder_rows, driver.vocab):
                raise RuntimeError("the vocabulary projection must cover exactly the decoder rows")
            return logits, dict(wall_ms=wall_ms, event_ms=gpu_ms,
                                peak_extra_bytes=torch.cuda.max_memory_allocated(device)-allocated)

        def audit_slots():
            for tensor, previous in zip(cache, resident, strict=True):
                if not torch.equal(tensor.index_select(0, untouched).view(torch.int16), previous.view(torch.int16)):
                    raise RuntimeError("mixed-prefill probe wrote an unselected KV slot")
            result = [t.index_select(0, slots) for t in cache]
            if not torch.stack([torch.isfinite(t).all() for t in result]).all().item():
                raise RuntimeError("not all selected K/V rows were written")
            return result

        def events(logits):
            calls = [call for _, call, _ in selected]
            scores = driver.sampled_scores(logits, calls, reference_plan)
            result = []
            indptr = reference_plan.request_qo_indptr
            for i, (live, call, _) in enumerate(selected):
                peer = deepcopy(live.state)
                peer.finish(call, logits[indptr[i]:indptr[i+1]], sampled_scores=scores[i])
                result.append(peer.last_event)
            return result

        with ExitStack() as stack:
            stack.callback(restore)
            stack.enter_context(selective_decoder_logits(driver.runner))
            baseline, _ = run(False, audit=True)
            kv_a = audit_slots()
            candidate, _ = run(True, audit=True)
            kv_b = audit_slots()
            kv_drift = {}
            for name, sl in (("decoder", slice(0, decoder_rows)), ("prompt", slice(decoder_rows, None))):
                changed, peak, first = 0, 0., None
                for i, (a, b) in enumerate(zip(kv_a, kv_b, strict=True)):
                    a, b = a[sl], b[sl]
                    different = (a.view(torch.int16) != b.view(torch.int16)).sum().item()
                    changed += different
                    if different:
                        peak = max(peak, (a.float() - b.float()).abs().max().item())
                        if first is None:
                            first = i//2+1
                kv_drift[name] = dict(different=changed, max_abs=peak, first_layer=first,
                                      total=sum(t[sl].numel() for t in kv_a))
            del kv_a, kv_b, resident
            a_events, b_events = events(baseline), events(candidate)
            decision_changes = sum(a != b for a, b in zip(a_events, b_events, strict=True))
            top1_changed = 0
            logits_peak = 0.
            for a, b in zip(baseline.split(64), candidate.split(64), strict=True):
                if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
                    raise RuntimeError("nonfinite decoder logits")
                top1_changed += (a.argmax(dim=-1) != b.argmax(dim=-1)).sum().item()
                logits_peak = max(logits_peak, (a.float()-b.float()).abs().max().item())
            del baseline, candidate
            # Warm both paths again from the same resident state and verify decisions are reproducible.
            for mixed, expected in ((False, a_events), (True, b_events)):
                repeat, _ = run(mixed)
                if events(repeat) != expected:
                    raise RuntimeError("fixed-input forward did not reproduce its own sampling decisions")
                del repeat
            pairs = []
            for i in range(8):
                first = bool(i % 2)
                output, a = run(first)
                del output
                output, b = run(not first)
                del output
                pairs.append(dict(order="mixed_first" if first else "split_first",
                                  split=b if first else a, mixed=a if first else b))
            detail = {}
            if trace_layers:
                with ExitStack() as hooks:
                    trace = MixedLayerTrace(driver.runner, decoder_rows, len(prompt_slots), trace_layers, hooks)
                    run(False, trace=trace)
                    run(True, trace=trace)
                    detail["layer_trace"] = trace.summarize()
            return dict(round=round_id, kind=kind, prompt_q=[len(p) for _, p, _, _ in prompts],
                        decoder_q=[len(call.rows) for _, call, _ in selected],
                        tail_requests=sum(r.tail_q > 0 for r in reference_plan.requests),
                        untouched_slots=untouched.numel(), kv=kv_drift, top1_changed=top1_changed,
                        logits_max_abs=logits_peak, decision_changes=decision_changes,
                        repeated_decisions_match=True, pairs=pairs, **detail)


def probe_rounds(rounds):
    """Spread a few seeds through the forced-close and old-table-hit populations."""
    groups = ([r["round"] for r in rounds if r["fallback_reason"]],
              [r["round"] for r in rounds if not r["fallback_reason"]])
    selected = {}
    for group, size in zip(groups, (5, 3)):
        for j in range(min(size, len(group))):
            i = j*(len(group)-1)//(min(size, len(group))-1) if min(size, len(group)) > 1 else 0
            selected[group[i]] = "holdout" if j % 2 else "train"
    return selected


def vectors(requests):
    """Keep the actual offer vector and add evenly spaced per-request row choices."""
    menus = [sorted(r["alternatives"], key=lambda a: (a[1], a[0])) for r in requests]
    actual = tuple(r["offer"] for r in requests)
    shapes = {"recorded": actual}
    for i, tag in enumerate(("small", "low_mid", "middle", "high_mid", "large")):
        offers = tuple(m[(len(m)-1)*i//4][0] for m in menus)
        if offers not in shapes.values():
            shapes[tag] = offers
    return shapes


def boundary_vector(requests, target, limit):
    """Use the smallest legal archived row total at or above the registered target."""
    menus = [sorted(((a[0], a[1]) for a in request["alternatives"]),
                    key=lambda a: (a[0] != request["offer"], abs(a[0]-request["offer"]), a[0]))
             for request in requests]
    mask = (1 << (limit+1))-1
    suffixes = [1]
    for menu in reversed(menus):
        possible = 0
        for _, rows in menu:
            possible |= suffixes[-1] << rows
        suffixes.append(possible & mask)
    above = suffixes[-1] >> target
    if not above:
        raise ValueError(f"no legal closing anchor at or above Q{target} within {limit} rows")
    remaining = target+(above & -above).bit_length()-1
    offers = []
    for menu, following in zip(menus, reversed(suffixes[:-1]), strict=True):
        offer, rows = next((q, r) for q, r in menu if remaining >= r and (following >> (remaining-r)) & 1)
        offers.append(offer)
        remaining -= rows
    return tuple(offers)


class LivePhaseReplay:
    def __init__(self, reference: Path, db, *, repeats=10, warmup=3, detail_rounds=(), defer_gen2=False,
                 boundary_manifest=None):
        self.history = read_rows(reference/"rounds.jsonl")
        self.environment = json.loads((reference/"environment.json").read_text())
        self.summary = json.loads((reference/"summary.json").read_text())
        self.waves = self.summary["warmup"]+self.history
        self.db = db
        self.probes = probe_rounds(self.history)
        self.trace_sha256 = sha256((reference/"rounds.jsonl").read_bytes()).hexdigest()
        self.boundary_targets = {}
        if boundary_manifest is not None:
            if boundary_manifest["source_trace_sha256"] != self.trace_sha256:
                raise ValueError("boundary manifest does not match the sealed source trace")
            edges = boundary_manifest["waves"]
            reserved = {r["round"] for r in self.history}
            if (not edges or len({e["round"] for e in edges}) != len(edges)
                    or any(e["round"] not in reserved or e["split"] not in {"train", "holdout"}
                           or type(e["target"]) is not int or not 0 < e["target"] <= db.config["runtime_row_limit"]
                           or e["split"] == "train" and self.probes.get(e["round"]) == "holdout" for e in edges)):
                raise ValueError("invalid boundary targets or training entry from a reserved holdout")
            self.probes = {e["round"]: e["split"] for e in edges}
            self.boundary_targets = {e["round"]: e["target"] for e in edges}
        self.detail_rounds = frozenset(detail_rounds)
        if self.detail_rounds:
            if len(self.detail_rounds) > 4 or not self.detail_rounds <= self.probes.keys():
                raise ValueError("detail requires at most four originally profiled rounds")
            self.probes = {i: split for i, split in self.probes.items() if i in self.detail_rounds}
        self.repeats, self.warmup = repeats, warmup
        self.defer_gen2 = defer_gen2
        self.index = 0
        self.cases = []
        self.n = self.summary["n_target"]
        if self.summary["status"] != "complete" or len(self.history) != 32 or len(self.waves) != 40:
            raise ValueError("phase replay requires a sealed 32-round FIFO trace")

    def choose(self, ready):
        saved = self.waves[self.index]
        self.index += 1
        if len(ready) != self.n:
            raise ValueError("replay batch size differs from its registered trace")
        for live, row in zip(ready, saved["requests"], strict=True):
            state = live.state
            head = state.ctrl.block(state.head)
            actual = state.spec.request_id, state.ctrl.version, len(head.masks), head.size-len(head.resident), len(head.dirty)
            if actual != tuple(row[k] for k in ("rid", "revision", "M", "U", "D")):
                raise ValueError(f"replay state differs from the recorded input at round {saved['round']}")
        return deepcopy(saved["requests"]), {
            "preview_ms": 0.0, "solver_ms": 0.0, "predicted_iter": saved["predicted_iter"],
            "coverage": saved["coverage"], "fallback_reason": saved["fallback_reason"],
        }

    def verify(self, warmup, rounds):
        for a, b in zip(warmup+rounds, self.waves, strict=True):
            keys = ("round", "n_actual", "actual_Q", "M2T", "committed", "admitted", "observed_phase")
            changed = [k for k in keys if fingerprint(a[k]) != fingerprint(b[k])]
            if changed:
                raise RuntimeError(f"replay changed {changed} at round {b['round']}")
            for c, d in zip(a["requests"], b["requests"], strict=True):
                keys = ("actual_rows", "m2t", "committed", "paid_phase", "retired", "tail_q", "visible_k")
                changed = [k for k in keys if fingerprint(c[k]) != fingerprint(d[k])]
                if changed:
                    raise RuntimeError(f"replay changed request {changed} at round {b['round']}")

    def measure(self, driver, ready, chosen, round_id, timer):
        if round_id not in self.probes:
            return
        import torch

        from tools.mixedq_scheduler32 import B, CLOSING, TAIL, compare_gc, observe_gc, phase, settles_head
        from tools.mixedq_timedb_profile import classify

        menus = [{row[0]: row[1] for row in req["alternatives"]} for req in chosen]
        row_limit = self.db.config["runtime_row_limit"]
        target = self.boundary_targets.get(round_id)
        if target is not None:
            shapes = {f"anchor{target}": boundary_vector(chosen, target, row_limit)}
        else:
            shapes = {tag: offers for tag, offers in vectors(chosen).items()
                      if sum(rows[q] for rows, q in zip(menus, offers, strict=True)) <= row_limit}
            if "recorded" not in shapes:
                raise ValueError("the recorded decoder wave is outside the physical row cap")
        offers_by_request = tuple({q[i] for q in shapes.values()} for i in range(self.n))
        plans = [{q: live.state.select(q) for q in offers}
                 for live, offers in zip(ready, offers_by_request, strict=True)]
        write_slots = []
        for live, options in zip(ready, plans, strict=True):
            driver.reserve(live, max(c.end for c in options.values()))
            write_slots.extend(live.slots[pos] for pos in {p for c in options.values() for p in c.rows})
        slots = torch.tensor(sorted(write_slots), dtype=torch.long, device=driver.runner.device)
        buffers = [kv for layer in range(driver.layers)
                   for kv in driver.runner.token_to_kv_pool.get_kv_buffer(layer)]
        snapshots = [kv.index_select(0, slots) for kv in buffers]

        def restore():
            for kv, snapshot in zip(buffers, snapshots, strict=True):
                kv.index_copy_(0, slots, snapshot)
            timer.stream.synchronize()

        for tag, offers in shapes.items():
            calls = [options[q] for options, q in zip(plans, offers, strict=True)]
            flags = 0
            tail_requests = settling_requests = 0
            for live, call in zip(ready, calls, strict=True):
                state = live.state
                if any(p >= state.head+B for p in call.rows):
                    flags |= TAIL
                    tail_requests += 1
                if settles_head(state, state.ctrl.block(state.head), call):
                    flags |= CLOSING
                    settling_requests += 1
            if target is not None and phase(flags) != "closing":
                raise ValueError("a designated closing anchor has a different prospective phase")
            self.cases.append(dict(case_id=f"r{round_id:02d}-{tag}", round=round_id,
                                   split=self.probes[round_id], n=self.n, prospective_phase=phase(flags),
                                   actual_q=[len(call.rows) for call in calls], offers=offers,
                                   sampling_rows=sum(len(call.sampled) for call in calls),
                                   sampling_requests=sum(bool(call.sampled) for call in calls),
                                   settling_requests=settling_requests, tail_requests=tail_requests,
                                   observed_phase=None, transition_sha256=None, observations=[]))

        order = list(zip(shapes, self.cases[-len(shapes):], strict=True))
        generator = Random(20261203+round_id)
        driver.decoder_timing = timer

        def probe(attempt, tag, record, gc_events):
            restore()
            peers = [copy(live) for live in ready]
            for peer in peers:
                peer.state = deepcopy(peer.state)
                peer.srt_req = copy(peer.srt_req)
                peer.kv_ids = peer.kv_ids.copy()
            gc_start = len(gc_events)
            timer.begin()
            quotes = [p.state.select(q) for p, q in zip(peers, shapes[tag], strict=True)]
            selected = [(p, call, call.end) for p, call in zip(peers, quotes, strict=True)]
            if self.detail_rounds:
                timer.mark("selection")
            jobs = [(p, call.rows, end, end-len(call.rows)) for p, call, end in selected]
            logits, plan = driver.forward(jobs, selected=selected)
            lengths = [len(call.rows) for _, call, _ in selected]
            if lengths != record["actual_q"] or logits.shape[0] != sum(lengths):
                raise RuntimeError("probe executed a different set of physical Q rows")
            events = []
            samples = driver.sampled_scores(logits, quotes, plan)
            for (p, call, _), left, right, scores in zip(selected, plan.request_qo_indptr[:-1],
                                                         plan.request_qo_indptr[1:], samples, strict=True):
                state = p.state
                state.finish(call, logits[left:right], sampled_scores=scores)
                if {pos for pos in state.ctrl.initialized if p.kv_ids[pos] != state.ids[pos]} != state.dirty:
                    raise RuntimeError("probe left inconsistent resident token versions")
                events.append(state.last_event)
            if self.detail_rounds:
                timer.mark("sample_and_commit")
            clock = timer.finish()
            del logits
            observed = classify({c.phase for _, c, _ in selected}, 0,
                                any(p.state.done or p.state.last_event["retired"] for p in peers),
                                any(r.tail_q for r in plan.requests))
            visible_qk = sum(len(g.query_positions)*g.read.kv_len for g in plan.groups)
            decision = fingerprint(events)
            if attempt and (record["observed_phase"], record["transition_sha256"], record["visible_qk"]) != (
                    observed, decision, visible_qk):
                raise RuntimeError("probe did not repeat the same decoder transition")
            record.update(observed_phase=observed, transition_sha256=decision, visible_qk=visible_qk)
            obs = dict(warmup=attempt < self.warmup, iteration_wall_ms=clock["iteration_wall_ms"],
                       forward_cuda_ms=clock["forward_cuda_ms"],
                       gc_gen2_wall_ms=sum(duration for _, generation, duration in gc_events[gc_start:]
                                           if generation == 2))
            if self.defer_gen2 and obs["gc_gen2_wall_ms"]:
                raise RuntimeError("generation-2 GC ran inside a deferred replay measurement")
            if self.detail_rounds:
                obs["phase_wall_ms"] = clock["phase_wall_ms"]
            record["observations"].append(obs)

        try:
            with observe_gc(True) as gc_events:
                for attempt in range(self.warmup+self.repeats):
                    generator.shuffle(order)
                    # Align with the measured runtime, and collect between sweeps of the candidates.
                    with compare_gc(True) if self.defer_gen2 else nullcontext():
                        for tag, record in order:
                            probe(attempt, tag, record, gc_events)
        finally:
            restore()
        for _, record in order:
            measured = [r for r in record["observations"] if not r["warmup"]]
            record.update(S=sum(record["actual_q"]),
                          iter_p50_ms=median(r["iteration_wall_ms"] for r in measured),
                          fwd_p50_ms=median(r["forward_cuda_ms"] for r in measured))
        print(f"phase replay n={self.n} wave={round_id} shapes={len(shapes)}", flush=True)


def compare(probes, legacy, *, sampling="per_request", replay_gc="automatic", committed_prefix=False, prior=None):
    """Fit only reported training waves and score intact, non-overlapping holdout waves."""
    config = dict(legacy.config, calibration="live_fifo_phase_replay", phase_key="predecision",
                  frozen_sampling=sampling, replay_gc=replay_gc, committed_prefix=committed_prefix,
                  timing_excludes=["prefill", "admission", "request_release", "DP", "restore"])
    key = fingerprint(config)
    rows = []
    for probe in probes:
        n, total = probe["n"], probe["S"]
        case_id = f'n{n}-{probe["case_id"]}'
        for repeat, obs in enumerate(probe["observations"]):
            rows.append(dict(config_hash=key, case_id=case_id, repeat_id=repeat, split=probe["split"],
                             context="live_fifo", phase=probe["prospective_phase"], status="measured",
                             warmup=obs["warmup"], n_executed=n, S=total, S_phys=total,
                             q_offers=probe["offers"], actual_q=probe["actual_q"], S_nom=sum(probe["offers"]),
                             state_ids=[f'n{n}-r{probe["round"]}-{i}' for i in range(n)],
                             physical_f=1, semantic_check="pass", service_eligible=False, encoder_calls=0,
                             admission_count=0, transition_sha256=probe["transition_sha256"],
                             T_iter_ms=obs["iteration_wall_ms"], T_fwd_ms=obs["forward_cuda_ms"]))
    table = build_timedb(config, rows, phases={"head", "joint", "closing"})
    candidate = TimeDB(table)
    comparisons = [("legacy", legacy, "prompt32"), ("candidate", candidate, "live_fifo")]
    if prior is not None:
        comparisons.append(("prior_closing", prior, "live_fifo"))
    holdout = defaultdict(list)
    for probe in probes:
        if probe["split"] != "holdout":
            continue
        n, total, phase = (probe[k] for k in ("n", "S", "prospective_phase"))
        for label, db, context in comparisons:
            guess = db.lookup(n, total, config_hash=db.config_hash, context=context, phase=phase)
            holdout[n, phase, label].append(dict(case_id=probe["case_id"], S=total, status=guess["status"],
                reason=guess.get("reason"), anchors=guess.get("matched_cells"), iter_actual_ms=probe["iter_p50_ms"],
                fwd_actual_ms=probe["fwd_p50_ms"], iter_pred_ms=guess.get("iter", {}).get("p50_ms"),
                fwd_pred_ms=guess.get("fwd", {}).get("p50_ms")))

    report = []
    for (n, phase, label), records in sorted(holdout.items()):
        errs = {}
        for clock in ("iter", "fwd"):
            errors = [100*abs(row[f"{clock}_pred_ms"]/row[f"{clock}_actual_ms"]-1) for row in records
                      if row[f"{clock}_pred_ms"] is not None]
            if errors:
                stats = percentiles(errors)
                errs[clock] = {"p50_pct": stats["p50_ms"], "p95_pct": stats["p95_ms"], "count": stats["count"]}
        report.append(dict(n=n, phase=phase, table=label, holdout_cases=len(records),
                           coverage=dict(Counter(r["status"] for r in records)), errors=errs, cases=records))
    return table, report


def compare_measured_choices(probes, references, prior, candidate):
    """Compare the two tables on the same measured, supported candidates in each held-out wave."""
    grouped = defaultdict(list)
    for probe in probes:
        if probe["split"] == "holdout":
            grouped[probe["n"], probe["round"]].append(probe)

    report = []
    for (n, round_id), cases in sorted(grouped.items()):
        requests = references[n][round_id]
        menus = [{q: (rows, gain) for q, rows, gain, _ in req["alternatives"]} for req in requests]
        common = []
        for case in cases:
            actions = [menu[q] for menu, q in zip(menus, case["offers"], strict=True)]
            if [rows for rows, _ in actions] != list(case["actual_q"]):
                raise ValueError("measured candidate differs from the sealed budget menu")
            gain = sum(value for _, value in actions)
            forecasts = [db.lookup(n, case["S"], config_hash=db.config_hash, context="live_fifo",
                                   phase=case["prospective_phase"]).get("iter")
                         for db in (prior, candidate)]
            if all(time is not None for time in forecasts):
                common.append(dict(case_id=case["case_id"], Q=case["S"], gain=gain,
                                   real_ms=case["iter_p50_ms"],
                                   prior_ms=forecasts[0]["p50_ms"], updated_ms=forecasts[1]["p50_ms"]))

        row = dict(n=n, round=round_id, measured_cases=len(cases), common_cases=len(common))
        if len(common) >= 2 and any(c["gain"] > 0 for c in common):
            def best(clock):
                return min(common, key=lambda c: (-c["gain"]/c[clock], c["Q"], c["case_id"]))

            oracle = best("real_ms")
            actual_best = oracle["gain"]/oracle["real_ms"]
            for name in ("prior", "updated"):
                pick = best(f"{name}_ms")
                actual = pick["gain"]/pick["real_ms"]
                row[name] = dict(chosen=pick["case_id"], Q=pick["Q"], measured_score=actual,
                                 regret_pct=100*(actual_best-actual)/actual_best)
            row["oracle"] = dict(chosen=oracle["case_id"], Q=oracle["Q"], measured_score=actual_best)
        report.append(row)
    return report


def reachable_phases(requests):
    """Return per-phase bitsets of physically reachable row totals."""
    phase_rank = {"head": 0, "joint": 1, "closing": 2}
    reachable = {0: 1}
    for req in requests:
        next_phases = defaultdict(int)
        for _, rows, _, phase in req["alternatives"]:
            for prior, bits in reachable.items():
                next_phases[max(prior, phase_rank[phase])] |= bits << rows
        reachable = next_phases
    return {phase: reachable[rank] for phase, rank in phase_rank.items() if rank in reachable}


def historic_coverage(root, candidate, counts):
    stats = []
    for n in counts:
        rounds = read_rows(root/f"n{n}"/"rounds.jsonl")
        failed = [r for r in rounds if r["fallback_reason"]]
        recovery = 0
        phases = Counter()
        for row in failed:
            reachable = reachable_phases(row["requests"])
            phases[",".join(sorted(reachable))] += 1
            mask = reachable.get("closing", 0)
            while mask:
                lowest = mask & -mask
                q = lowest.bit_length()-1
                if candidate.lookup(n, q, config_hash=candidate.config_hash, context="live_fifo",
                                    phase="closing")["status"] != "unsupported":
                    recovery += 1
                    break
                mask ^= lowest
        stats.append(dict(n=n, historical_fallbacks=len(failed), feasible_phases=dict(phases),
                          fallback_rounds_with_calibrated_closing_shape=recovery,
                          observed_phases=dict(Counter(r["observed_phase"] for r in rounds))))
    return stats


def fit_prefix_cost(probes, reference, database_path):
    """Fit the residual using only training waves and test the bounded adjustment."""
    n = 64
    database_bytes = database_path.read_bytes()
    db = TimeDB(json.loads(database_bytes))
    prefix_at_round = {r["round"]: sum(x["block_start"] for x in r["requests"]) for r in reference}
    closing = [dict(r, prefix_rows=prefix_at_round[r["round"]]) for r in probes
               if r["n"] == n and r["prospective_phase"] == "closing"]
    train = [r for r in closing if r["split"] == "train"]

    def grid(cases):
        by_total = defaultdict(list)
        for r in cases:
            by_total[r["S"]].append(r)
        axis = sorted(by_total)
        return axis, {s: median(r["iter_p50_ms"] for r in group) for s, group in by_total.items()}, {
            s: median(r["prefix_rows"] for r in group) for s, group in by_total.items()}

    # Removing a whole wave keeps both the regression and its anchor curve
    # independent of the correlated budget variants for that initial state.
    training_residuals = []
    for state in sorted({r["round"] for r in train}):
        axis, walls, prefixes = grid([r for r in train if r["round"] != state])
        for r in train:
            if r["round"] != state:
                continue
            baseline = interpolate(walls, axis, r["S"])
            if baseline is not None:
                x = r["prefix_rows"]-interpolate(prefixes, axis, r["S"])
                training_residuals.append((x, r["iter_p50_ms"]-baseline))
    xx = sum(x*x for x, _ in training_residuals)
    if not xx:
        raise ValueError("no independent training variation for the prefix correction")
    coefficient = sum(x*y for x, y in training_residuals)/xx
    axis, _, prefixes = grid(train)
    dataset_prefixes = [r["prefix_rows"] for r in train]
    digest = sha256(database_bytes).hexdigest()
    model = dict(feature="sum_committed_prefix_rows", n=n, timedb_sha256=digest,
                 trained_prefix_bounds=[min(dataset_prefixes), max(dataset_prefixes)],
                 coefficient_ms_per_row=coefficient, training_residuals=len(training_residuals),
                 anchors=[dict(S=s, prefix_rows=prefixes[s]) for s in axis])
    fit = ClosingPrefixCost(model, timedb_sha256=digest)
    scores = []
    for r in closing:
        if r["split"] != "holdout":
            continue
        cell = db.lookup(n, r["S"], config_hash=db.config_hash, context="live_fifo", phase="closing")
        entry = dict(case_id=r["case_id"], S=r["S"], prefix_rows=r["prefix_rows"],
                     iter_actual_ms=r["iter_p50_ms"], status=cell["status"])
        if cell["status"] != "unsupported":
            baseline = cell["iter"]["p50_ms"]
            adjustment, clipped = fit.correction(n, r["S"], r["prefix_rows"])
            entry.update(base_ms=baseline, corrected_ms=baseline+adjustment, prefix_clipped=clipped)
        scores.append(entry)
    return model, scores


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="guarded replay output indexed by concurrency")
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--prior-closing", type=Path, help="score an older closing TimeDB on the same holdout")
    parser.add_argument("--supplemental-root", type=Path, help="merge declared training anchors and fresh holdout probes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="original read-only FIFO traces")
    parser.add_argument("--counts", type=int, nargs="+", default=(32, 64),
                        help="concurrency levels present in both the replay and the reference")
    parser.add_argument("--fit-prefix-cost", action="store_true", help="calibrate the optional n64 closing correction")
    args = parser.parse_args()
    probes = []
    sources = {}
    references = {}
    profiles = set()
    legacy = TimeDB(json.loads(args.legacy.read_text()))
    prior = TimeDB(json.loads(args.prior_closing.read_text())) if args.prior_closing else None
    if prior is not None and (prior.config.get("calibration") != "live_fifo_phase_replay"
                              or any(prior.config.get(k) != v for k, v in legacy.config.items())):
        raise ValueError("prior closing table belongs to a different runtime")
    if len(set(args.counts)) != len(args.counts) or any(n < 1 for n in args.counts):
        parser.error("replay concurrency levels must be unique and positive")
    if args.fit_prefix_cost and 64 not in args.counts:
        parser.error("prefix calibration requires the n64 replay")
    for n in args.counts:
        folder = args.root/f"n{n}"
        receipt = json.loads((folder/"summary.json").read_text())
        records = read_rows(folder/"phase-probes.jsonl")
        if (receipt["status"] != "complete" or not receipt["replay_equal"]
                or receipt["n_target"] != n or receipt["probes"] != len(records) or receipt.get("detail_rounds")):
            raise ValueError("unsealed or unreconciled LLaDA replay")
        profiles.add((receipt.get("frozen_sampling", "per_request"), receipt.get("replay_gc", "automatic"),
                      receipt.get("committed_prefix", False), receipt["measured_gpu"]))
        probes.extend(records)
        sources[str(n)] = receipt["source_trace_sha256"]
        reference = args.reference/f"n{n}"/"rounds.jsonl"
        if sha256(reference.read_bytes()).hexdigest() != sources[str(n)]:
            raise ValueError("coverage audit must use the same original FIFO trace as the probes")
        references[n] = {row["round"]: row["requests"] for row in read_rows(reference)}
        if args.supplemental_root:
            extra = args.supplemental_root/f"n{n}"
            edge = json.loads((extra/"summary.json").read_text())
            edge_rows = read_rows(extra/"phase-probes.jsonl")
            keys = ("source_trace_sha256", "n_target", "frozen_sampling", "replay_gc", "committed_prefix", "measured_gpu")
            if (edge["status"] != "complete" or not edge["replay_equal"] or not edge.get("boundary_targets")
                    or edge.get("detail_rounds") or edge["probes"] != len(edge_rows)
                    or any(edge.get(k) != receipt.get(k) for k in keys)):
                raise ValueError("supplemental probes must use the same source and runtime profile")
            split_by_round = {r["round"]: r["split"] for r in records}
            if any(split_by_round.get(r["round"], r["split"]) != r["split"] for r in edge_rows):
                raise ValueError("supplemental probes overlap training and held-out states")
            probes.extend(edge_rows)
    if len(profiles) != 1:
        raise ValueError("the closing TimeDB requires a single sampling, KV metadata, GC and GPU configuration")
    (sampling, replay_gc, committed_prefix, gpu), = profiles
    if gpu != legacy.config["GPU"]:
        raise ValueError("closing profiles must be measured on the legacy TimeDB GPU")
    table, results = compare(probes, legacy, sampling=sampling, replay_gc=replay_gc,
                             committed_prefix=committed_prefix, prior=prior)
    args.out.mkdir()
    report = dict(sources=sources, results=results, frozen_sampling=sampling, replay_gc=replay_gc,
                  committed_prefix=committed_prefix, gpu=gpu,
                  historical=historic_coverage(args.reference, TimeDB(table), args.counts))
    if prior is not None:
        report["common_candidate_regret"] = compare_measured_choices(probes, references, prior, TimeDB(table))
    for path, result in (("timedb.json", table), ("holdout.json", report)):
        (args.out/path).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    if args.fit_prefix_cost:
        model, scores = fit_prefix_cost(probes, read_rows(args.reference/"n64"/"rounds.jsonl"),
                                        args.out/"timedb.json")
        for path, result in (("prefix-cost.json", model), ("prefix-holdout.json", scores)):
            (args.out/path).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

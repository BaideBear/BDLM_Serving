"""Controlled TimeDB profiles from fixed prompts and restored frozen Request states."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from itertools import groupby
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from bdlm_serving.runtime.mixedq_timedb import fingerprint
from tools.mixedq_timedb_spread import DRAIN, TAIL, Quote, quotas, select_cases


TIERS = {"llada21": (4, 8, 16, 32, 64), "gemma": (32, 64, 128, 256, 512), "sdar": (4, 8, 16, 32, 64)}
COUNTS = {"llada21": (1, 2, 4, 8, 16, 32, 64, 128, 256), "gemma": (1, 2, 4, 8, 16, 24, 32),
          "sdar": (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)}
ODD_COUNTS = {"llada21": (3, 12, 24, 48, 96, 192), "gemma": (3, 6, 12, 20, 28), "sdar": ()}
# The 2026-12-11 supplement extended LLaDA 2.1 to a step-4 grid up to 64 and step 16 above
# (31 batches in all); these levels are selectable with --requests for a spread profile.
SUPPLEMENT_COUNTS = {"llada21": (20, 28, 36, 40, 44, 52, 56, 60, 80, 112, 144, 160, 176, 208, 224, 240)}
VERIFIED_SERVICE_N = {"llada21": 64, "gemma": 24, "sdar": 0}
CAP, PROMPT = 512, 32
ROW_LIMIT = 8192


def spread_counts(model, requests):
    if not requests:
        return COUNTS[model]
    supported = set(COUNTS[model]) | set(ODD_COUNTS[model]) | set(SUPPLEMENT_COUNTS.get(model, ()))
    if model == "gemma":
        supported.add(64)
    if set(requests)-supported:
        raise ValueError("spread requested a batch size outside the registered grid")
    return tuple(sorted(set(requests)))


def shape_manifest(model, suite, seed, dense=False):
    tiers = TIERS[model]
    rng = Random(seed)
    cases = []

    def add(stage, offers, split="train"):
        offers = list(offers)
        rng.shuffle(offers)
        q = max(offers)
        cases.append(dict(case_id=f"{stage}-{len(cases):03}", stage=stage, split=split, q_offers=offers,
                          target_n=len(offers), target_S=sum(offers),
                          target_phase="joint" if q == tiers[-1] else "head"))

    if suite == "smoke":
        add("A", [tiers[0]])
        add("A", [tiers[-2], tiers[-2]])
        add("A", [tiers[-1], tiers[-1]])
        add("B", [tiers[0], tiers[1], tiers[-2], tiers[-1]])
        add("D", [tiers[0], tiers[1], tiers[-2]], "holdout")
    elif suite == "actions":
        for n in (4, 8, 16):
            for q in tiers[:-1]:
                add("V", [q]*n, "holdout")
            add("V", list(tiers[:4])*(n//4), "holdout")
    else:
        for n in COUNTS[model]:
            for q in tiers:
                add("A", [q]*n)
            if n >= 2:
                fractions = (1, 2, 3) if dense else (2,)
                for a, b in zip(tiers, tiers[1:]):
                    for k in sorted({round(n*f/4) for f in fractions} - {0, n}):
                        add("B", [a]*(n-k)+[b]*k)
        a, b, c, d, _ = tiers
        for n in (8, 32, COUNTS[model][-1]):
            if sum(x["stage"] == "C" and x["target_n"] == n for x in cases):
                continue
            add("C", [b]*(n//2)+[c]*(n//4)+[d]*(n//4))
            add("C", [a]*(n//2)+[c]*(n//8)+[d]*(3*n//8), "holdout")
        for n in ODD_COUNTS[model]:
            add("D", [rng.choice(tiers[:4]) for _ in range(n)], "holdout")
    rng.shuffle(cases)
    return cases


def fixed_inputs(tokenizer, model, seed, prompt_length=PROMPT, *, min_count=0):
    return fixed_input_pools(tokenizer, seed, prompt_length, max(max(COUNTS[model]), min_count))


def fixed_input_pools(tokenizer, seed, prompt_length, count):
    # Use ordinary vocabulary IDs, excluding added/reserved/special entries.
    excluded = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    universe = sorted({i for i in tokenizer.get_vocab().values() if 1024 <= i < 8192} - excluded)
    if len(universe) < prompt_length:
        raise ValueError("checkpoint tokenizer does not supply an audited ordinary token pool")
    bos = tokenizer.bos_token_id
    out = {}
    for split, shift in (("train", 0), ("holdout", 1)):
        rng = Random(seed+shift)
        prompts = []
        for i in range(count):
            ids = rng.sample(universe, prompt_length-int(bos is not None))
            if bos is not None:
                ids.insert(0, bos)
            prompts.append(dict(prompt_id=f"{split}-{i:03}", split=split, token_ids=ids,
                                prompt_sha256=fingerprint(ids), prompt_len=len(ids), cap=CAP,
                                seed=rng.randrange(2**31)))
        out[split] = prompts
    if len({p["prompt_sha256"] for pool in out.values() for p in pool}) != sum(map(len, out.values())):
        raise ValueError("fixed profiling prompts are not independent")
    return out


def read_fixed_inputs(path, cases, prompt_length=PROMPT):
    """Replay the registered token lists in their original order."""
    pools = {"train": [], "holdout": []}
    ids, digests = set(), set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        tokens = row["token_ids"]
        if (row["split"] not in pools or row["prompt_id"] in ids or row["prompt_sha256"] in digests
                or len(tokens) != prompt_length or row["prompt_len"] != prompt_length or row["cap"] != CAP
                or any(type(token) is not int or token < 0 for token in tokens)
                or type(row["seed"]) is not int or row["seed"] < 0
                or row["prompt_sha256"] != fingerprint(tokens)):
            raise ValueError("fixed input manifest has invalid or duplicate registered inputs")
        ids.add(row["prompt_id"])
        digests.add(row["prompt_sha256"])
        pools[row["split"]].append(row)
    if any(len(pools[c["split"]]) < c["target_n"] for c in cases):
        raise ValueError("fixed input manifest does not cover the registered case sizes")
    return pools


def emit(file, value):
    print(json.dumps(value, allow_nan=False, separators=(",", ":")), file=file, flush=True)


def classify(flags, encoder, closed, tail):
    if encoder:
        return "encoder"
    if closed:
        return "closing"
    if flags & {"verify", "rebuild", "eos_drain", "init"}:
        return "special"
    if "drain" in flags:
        return "joint_writeback" if tail else "special"
    return "joint" if tail else "head"


def phase_fields(groups, kinds, prefixes, flags, encoder, closed, *, extra=None):
    visible = {}
    for layer, pairs in groups.items():
        if len(pairs) != len(kinds):
            raise RuntimeError("attention groups changed between layer types")
        visible[layer] = dict(K=[k for _, k in pairs], visible_QK_pairs=sum(q*k for q,k in pairs))
    return dict(phase=classify(flags, encoder, closed, "tail" in kinds), phase_flags=sorted(flags),
                encoder_calls=encoder, admission_count=0, prefix_len=prefixes, g=len(kinds),
                group_kinds=kinds, visible=visible, **(extra or {}))


class IllegalState(ValueError):
    pass


@contextmanager
def llada_case(runner, config, bind, inputs, *, quote=False):
    import torch
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from bdlm_serving.runtime.mixedq_llada_v1 import FrozenState
    from bdlm_serving.runtime.mixedq_request import RequestSpec
    from bdlm_serving.runtime.mixedq_request_srt import _Driver
    from bdlm_serving.runtime.mixedq_timing import WaveTiming
    from tools.mixedq_request_smoke import MASK_ID

    driver = _Driver(runner, config, bind, {}, schedule_transport=True, backend="flashinfer_fa2",
                     prefill_backend="sglang_triton", audit_kv=False, frozen=True, single_schedule_plan=True)
    before = driver.available()
    try:
        for i, row in enumerate(inputs, 1):
            spec = RequestSpec(row["prompt_id"], tuple(row["token_ids"]), 32, CAP)
            driver.admit(FrozenState(spec, MASK_ID, (156892,), driver.vocab))
            driver.reserve(driver.live[-1], row["prompt_len"]+CAP)
            if i % 16 == 0 or i == len(inputs):
                driver.prefill()
        driver.decode(one_wave=True)
        if any(live.state.done for live in driver.live):
            raise IllegalState("LLaDA warm head has already terminated")
        bases = [(deepcopy(live.state), list(live.kv_ids)) for live in driver.live]
        slots = torch.tensor([s for live in driver.live
                              for s in live.slots[live.state.head:live.state.head+64]], device=runner.device)
        buffers = [t for layer in range(driver.layers) for t in runner.token_to_kv_pool.get_kv_buffer(layer)]
        initial_kv = [t.index_select(0, slots) for t in buffers]
        timer = driver.decoder_timing = WaveTiming(runner.device)

        quotes = []
        if quote:
            for state, _ in bases:
                options = []
                for offer in TIERS["llada21"]:
                    try:
                        call = state.select(offer, permit_head_only_2b=True)
                    except InvalidBudgetVector:
                        continue
                    tail = any(p >= state.head+32 for p in call.rows)
                    options.append(Quote(offer, len(call.rows), TAIL if tail else 0))
                quotes.append(options)

        def execute(offers):
            for live, (state, kv_ids) in zip(driver.live, bases, strict=True):
                live.state, live.kv_ids = deepcopy(state), list(kv_ids)
            for t, snapshot in zip(buffers, initial_kv, strict=True):
                t.index_copy_(0, slots, snapshot)
            timer.stream.synchronize()
            timer.begin()
            selected = []
            for live, offer in zip(driver.live, offers, strict=True):
                call = live.state.select(offer, permit_head_only_2b=True)
                if call.end > live.state.head+64:
                    raise RuntimeError("LLaDA selection escaped its restored slot window")
                selected.append((live, call, call.end))
            jobs = [(live, call.rows, end, end-len(call.rows)) for live, call, end in selected]
            logits, plan = driver.forward(jobs, selected=selected)
            transitions = []
            for i, (live, call, _) in enumerate(selected):
                live.state.finish(call, logits[plan.request_qo_indptr[i]:plan.request_qo_indptr[i+1]])
                debt = {p for p in live.state.ctrl.initialized if live.kv_ids[p] != live.state.ids[p]}
                if debt != live.state.dirty:
                    raise RuntimeError("live slot token versions disagree with the frozen state")
                transitions.append(live.state.last_event)
            timing = timer.finish()
            flags = {c.phase for _,c,_ in selected}
            return dict(actual_q=[len(c.rows) for _,c,_ in selected], S_phys=logits.shape[0],
                        transition_sha256=fingerprint(transitions), **timing,
                        **phase_fields({"decoder": [(len(g.query_positions), g.read.kv_len) for g in plan.groups]},
                                       [g.kind for g in plan.groups],
                                       [r.block_start for r in plan.requests], flags, 0,
                                       any(live.state.done or live.state.last_event["retired"]
                                           for live in driver.live)))

        yield execute, quotes
    finally:
        torch.cuda.synchronize(runner.device)
        for live in driver.live:
            driver.release(live)
        if before != driver.available():
            raise RuntimeError("LLaDA case leaked SGLang slots")


def gemma_quotes(live):
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from bdlm_serving.runtime.mixedq_gemma_dynamic import B, DynamicGemmaRequest

    class Quoted(Exception):
        pass

    class PlanningRequest(DynamicGemmaRequest):
        def _apply(self, states, positions, sample, prefix, cold, offer, route):
            flags = TAIL if len(states) == 2 else 0
            for canvas in states:
                start = self.origin+B*canvas.ordinal
                active = [p for p in positions if start <= p < start+B]
                if active and (not canvas.can_sample or not any(p in sample for p in active)):
                    flags |= DRAIN
            raise Quoted(Quote(offer, len(positions), flags))

        def _project(self, states, positions):
            # Terminal verification reaches this boundary without an ordinary decoding offer.
            raise Quoted(None)

    quotes = []
    for request, _, _ in live:
        if request.request_rng is not None:
            raise IllegalState("TimeDB quotes require request-local restartable canvas RNG")
        options = []
        for offer in TIERS["gemma"]:
            preview = object.__new__(PlanningRequest)
            preview.__dict__.update(request.__dict__)
            preview.stop_observer, preview.single_b_observer = deepcopy(
                (request.stop_observer, request.single_b_observer))
            try:
                preview.step(offer)
            except InvalidBudgetVector:
                continue
            except Quoted as captured:
                if captured.args[0] is not None:
                    options.append(captured.args[0])
            else:
                raise RuntimeError("Gemma quote escaped the frozen projection boundary")
        quotes.append(options)
    return quotes


@contextmanager
def gemma_case(runner, inputs, *, settle_head, reuse_cohort, prepare_batch=0, quote=False, detail=False,
               logit_workspace_rows=0, conditioning_workspace_rows=0, snapshot_storage="cuda"):
    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaPackedDecoder
    from bdlm_serving.runtime.mixedq_timing import WaveTiming, capture_host_nvtx, host_nvtx
    from integrations.sglang.gemma_cohort import _Exchange, _tick
    from integrations.sglang.gemma_fixed import open_fixed_runner_request
    from tools.mixedq_gemma_wave_replay import EXPERTS, ReplayConditioningWorkspace, fork_live, profile, restore_shadow

    bank = runner.model._packed_decoder
    span = inputs[0]["prompt_len"]+CAP
    needed = 1+len(inputs)*span
    if prepare_batch and bank._capacity < needed:
        if bank._canvas or any(bank._encoder):
            raise RuntimeError("Gemma arena cannot grow while it has live owners")
        # An empty arena has no resident rows to copy during growth.
        bank._slabs = ()
        bank._capacity = 0
    bank._reserve(needed)
    shadow = bank if reuse_cohort else GemmaPackedDecoder(
        bank.model, route=bank.route, logit_storage=bank.logit_storage,
        reuse_canonical_plan=True, share_encoder_requirements=True,
        conditioning_chunk_rows=bank.conditioning_chunk_rows)
    timer = WaveTiming(bank.device, detail=detail)
    live = []
    try:
        for i, entry in enumerate(inputs):
            rid = entry["prompt_id"]
            ids = torch.tensor([entry["token_ids"]], dtype=torch.long, device=bank.device)
            data = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
            first = 1+i*span
            lane = _Exchange()
            req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=256,
                seed=entry["seed"], cap=CAP, slots=tuple(range(first, first+span)), exchange=lane, dynamic=True)
            live.append((req, adapter, lane))
        with ThreadPoolExecutor(max_workers=len(live)) as executor:
            step = prepare_batch or len(live)
            for offset in range(0, len(live), step):
                _tick(runner, live[offset:offset+step], executor, timer.stream, expert_backend=EXPERTS)
            if settle_head:
                # Keep requests already below the minimum grant parked. Only
                # the Request's own debt-payment path builds the next anchor.
                for _ in range(8):
                    pending = [item for item in live if item[0].status == "ready"
                               and len(item[0].rows.dirty) >= TIERS["gemma"][0]]
                    if not pending:
                        break
                    events, _ = _tick(runner, pending, executor, timer.stream, expert_backend=EXPERTS,
                                      offers=(TIERS["gemma"][0],)*len(pending))
                    if any(e["sampled_absolute"] or e["encoder_F"] for e in events):
                        raise IllegalState("fixed head settling entered a different execution phase")
            if any(req.status != "ready" or req.rebuild or req.cursor for req,_,_ in live):
                raise IllegalState("Gemma warm head has already entered closing or rebuild")
            if settle_head and any(len(req.rows.dirty) >= TIERS["gemma"][0] for req,_,_ in live):
                raise IllegalState("Gemma head debt did not settle below the minimum grant")

            resident = []
            restore_buffers = {}
            if reuse_cohort:
                canvas_tags = bank._canvas.copy()
                encoder_tags = [tags.copy() for tags in bank._encoder]
                for layer, tags in zip(bank._slabs, encoder_tags, strict=True):
                    slots = torch.tensor(sorted(canvas_tags.keys() | tags.keys()),
                                         dtype=torch.long, device=bank.device)
                    state = tuple(t.index_select(0, slots).to(snapshot_storage) for t in layer)
                    resident.append((layer, slots, state))
                    if snapshot_storage == "cpu":
                        for t in state:
                            key = t.shape, t.dtype
                            if key not in restore_buffers:
                                restore_buffers[key] = torch.empty(t.shape, dtype=t.dtype, device=bank.device)

            quotes = gemma_quotes(live) if quote else []
            conditioning_workspace = None
            if conditioning_workspace_rows:
                sampler = live[0][0].sampler
                conditioning_workspace = ReplayConditioningWorkspace(
                    conditioning_workspace_rows, sampler.vocab, sampler.dtype, bank.device)

            def execute(offers):
                if reuse_cohort:
                    bank._canvas = canvas_tags.copy()
                    bank._encoder = [tags.copy() for tags in encoder_tags]
                    for layer, slots, snapshot in resident:
                        for output, saved in zip(layer, snapshot, strict=True):
                            if restore_buffers:
                                staged = restore_buffers[saved.shape, saved.dtype]
                                staged.copy_(saved)
                                saved = staged
                            output.index_copy_(0, slots, saved)
                else:
                    restore_shadow(bank, shadow)
                peers = [fork_live(item) for item in live]
                if conditioning_workspace is not None:
                    conditioning_workspace.begin()
                    for peer, _, _ in peers:
                        peer.replay_sc_writer = conditioning_workspace.store
                timer.stream.synchronize()
                with capture_host_nvtx() if detail else nullcontext():
                    with host_nvtx("timedb|decoder-wave"):
                        events, bill, plan, timing = profile(runner, shadow, peers, executor, timer, tuple(offers))
                if bill["expert_calls"] != 30 or plan.flat_size != sum(bill["actual_q"]):
                    raise RuntimeError("Gemma did not execute all packed rows with SGLang fused experts")
                reads = {layer.layer_type: layer.layer_index for layer in plan.groups[0].layer_reads}
                groups = {kind: [(len(g.query_positions), len(g.layer_reads[idx].visible_slots))
                                 for g in plan.groups] for kind,idx in reads.items()}
                flags = {e["route"] for e in events} | {p["phase"] for e in events for p in e["parts"]}
                return dict(actual_q=bill["actual_q"], S_phys=plan.flat_size,
                            transition_sha256=fingerprint(events), **timing,
                            **phase_fields(groups, [g.kind for g in plan.groups],
                                           [r.prefix_end for r in plan.receipt.requests], flags,
                                           sum(e["encoder_F"] for e in events),
                                           any(e.get("verify_range") or e.get("epoch_refresh") or e["promoted"]
                                               or req.status != "ready"
                                               for e,(req,_,_) in zip(events, peers, strict=True)),
                                           extra={"expert_calls": bill["expert_calls"]}))

            with shadow.shared_logit_workspace(logit_workspace_rows) if logit_workspace_rows else nullcontext():
                yield execute, quotes
    finally:
        timer.stream.synchronize()
        for i,(req,adapter,_) in enumerate(live):
            first = 1+i*span
            bank.release_request(adapter.rid, first, first+span)
        if bank._canvas or any(bank._encoder):
            raise RuntimeError("Gemma case retained packed KV ownership")


def profile_cases(args, cases, prompts, config_hash, open_case, raw):
    if not args.reuse_cohort:
        for case in cases:
            with ExitStack() as resources:
                profile_group(args, [case], prompts, config_hash, open_case, raw, resources)
        return
    def group(case):
        return case["target_n"], case["split"]

    for _, members in groupby(sorted(cases, key=lambda case: (*group(case), case["target_S"])), key=group):
        with ExitStack() as resources:
            profile_group(args, members, prompts, config_hash, open_case, raw, resources)


def profile_replay(args, cases, prompts, config_hash, open_case, raw):
    """Preserve the registered order and keep each fixed batch resident."""
    for (_, _, capacity), group in groupby(cases, key=lambda c: (
        c["target_n"], c["split"], c.get("replay_conditioning_capacity")
    )):
        if capacity is not None and (not args.conditioning_workspace_rows
                                     or not 0 < capacity <= args.conditioning_workspace_rows):
            raise ValueError("conditioning bucket exceeds the registered row ceiling")
        factory = partial(open_case, conditioning_rows=capacity) if capacity is not None else open_case
        with ExitStack() as resources:
            profile_group(args, group, prompts, config_hash, factory, raw, resources, blocked={})


def profile_group(args, cases, prompts, config_hash, open_case, raw, resources, execute=None, blocked=None):
    import torch
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from bdlm_serving.runtime.mixedq_timing import capture_host_nvtx, host_nvtx

    for case in cases:
        n, total, offers = case["target_n"], case["target_S"], case["q_offers"]
        base = dict(case, config_hash=config_hash, model_id=args.model, run_id=args.out.name,
                    seed=args.seed, context=f"prompt{args.prompt_length}", phase=case["target_phase"])
        if blocked is not None and case["quoted_S"] >= blocked.get(case["target_phase"], ROW_LIMIT+1):
            emit(raw, dict(base, status="boundary_skip", reason="above a measured slow or OOM boundary"))
            continue
        if total > args.profile_row_limit:
            emit(raw, dict(base, status="precheck_capacity",
                           reason=f"registered profiling row envelope {args.profile_row_limit}"))
            continue
        inputs = prompts[case["split"]][:n]
        anchor = "settled-head" if args.settle_gemma_head else "first-warm-head"
        if getattr(args, "sdar_first_open", False):
            anchor = "staggered-open" if getattr(args, "sdar_staggered_open", False) else "first-observed-open"
        state_ids = [f'{r["prompt_sha256"]}:{anchor}:n{n}' for r in inputs]
        case_start = perf_counter()
        consecutive_slow = 0
        try:
            if execute is None:
                execute, _ = resources.enter_context(open_case(inputs))
                print(args.model, "anchor", case["split"], n, round(perf_counter()-case_start, 3), flush=True)
            for i in range(args.warmup+args.repeats):
                old_memory = torch.cuda.memory_stats() if args.profile_detail else None
                with capture_host_nvtx() if args.profile_detail else nullcontext():
                    with host_nvtx(f"timedb|{case['case_id']}|n={n}|Q={case.get('quoted_S', total)}|r={i}"):
                        result = execute(offers)
                if old_memory is not None:
                    memory = torch.cuda.memory_stats()
                    result["cuda_allocator_delta"] = {k: memory[k]-old_memory[k] for k in (
                        "num_alloc_retries", "num_ooms", "num_device_alloc", "num_device_free",
                        "reserved_bytes.all.current", "allocated_bytes.all.current") if k in memory}
                actual = result["actual_q"]
                if (len(actual) != n or any(not 0 < r <= q for r,q in zip(actual,offers,strict=True))
                        or result["S_phys"] != sum(actual)):
                    raise RuntimeError("real decoder output differs from the registered budget or row count")
                if "quoted_q" in case and (case["quoted_q"] != actual
                        or case["quoted_tail"] != ("tail" in result["group_kinds"])):
                    raise RuntimeError("executed projection differs from the selection quote")
                result["T_fwd_ms"] = result.pop("forward_cuda_ms")
                result["T_iter_ms"] = result.pop("iteration_wall_ms")
                row = dict(base, **{k:v for k,v in result.items() if k != "phase"})
                row["phase"] = result["phase"]
                emit(raw, dict(row, state_ids=state_ids, repeat_id=i, warmup=i<args.warmup,
                         n_active=n, n_executed=len(actual), prompt_len=[args.prompt_length]*n,
                         S_nom=total, S=sum(actual),
                         physical_f=1, q_histogram=sorted((q,actual.count(q)) for q in set(actual)),
                         service_eligible=n <= VERIFIED_SERVICE_N[args.model] and row["phase"] in {"head","joint"},
                         full_offer=actual==offers, semantic_check="pass", status="measured"))
                # First-use allocator stalls are recorded, but do not establish a
                # sustained capacity boundary for a different shape.
                slow = (i >= args.warmup and args.high_load_abort_ms and total >= 4096
                        and row["T_iter_ms"] > args.high_load_abort_ms)
                consecutive_slow = consecutive_slow+1 if slow else 0
                if consecutive_slow == 2:
                    emit(raw, dict(base, observed_S=sum(actual), observed_phase=row["phase"],
                                   status="discontinuity",
                                   reason=f'two consecutive measured waves exceeded {args.high_load_abort_ms} ms'))
                    if blocked is not None:
                        blocked[case["target_phase"]] = case["quoted_S"]
                    break
        except (torch.OutOfMemoryError, IllegalState, InvalidBudgetVector) as exc:
            status = "oom" if isinstance(exc, torch.OutOfMemoryError) else "illegal_state"
            failure = dict(base, status=status, reason=str(exc))
            if status == "oom":
                from traceback import extract_tb

                frame = extract_tb(exc.__traceback__)[-1]
                failure["allocation_site"] = f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}"
            emit(raw, failure)
            if status == "oom":
                if blocked is not None:
                    blocked[case["target_phase"]] = case["quoted_S"]
                resources.close()
                execute = None
                torch.cuda.empty_cache()
        except Exception as exc:
            emit(raw, dict(base, status="measurement_failure", reason=f"{type(exc).__name__}: {exc}"))
            raise
        print(args.model, case["case_id"], n, total, round(perf_counter()-case_start, 3), flush=True)


def profile_spread(args, counts, prompts, config_hash, open_case, raw, previous, failures):
    import torch

    per_batch = args.per_batch_case_limit
    allocated = dict.fromkeys(counts, per_batch) if per_batch else quotas(counts, args.case_limit, TIERS[args.model])
    unused, registered = 0, 0
    with (args.out/"shape_manifest.jsonl").open("x") as manifest, (args.out/"selection_manifest.jsonl").open("x") as coverage:
        for n, budget in allocated.items():
            limit = budget if per_batch else min(30, budget+unused)
            if not limit:
                continue
            existing = previous[n]
            blocked = failures[n].copy() if per_batch else None
            with ExitStack() as resources:
                start = perf_counter()
                try:
                    execute, quotes = resources.enter_context(open_case(prompts["train"][:n]))
                except (IllegalState, torch.OutOfMemoryError) as exc:
                    unused += budget
                    status = "oom" if isinstance(exc, torch.OutOfMemoryError) else "illegal_state"
                    emit(coverage, dict(n=n, limit=limit, selected=0, status=status, reason=str(exc)))
                    print(args.model, "spread anchor unavailable", n, status, str(exc), flush=True)
                    if status == "oom":
                        torch.cuda.empty_cache()
                    continue
                anchor_s = perf_counter()-start
                cases, reachable = select_cases(quotes, TIERS[args.model], args.profile_row_limit, limit,
                                                 previous=existing, blocked=blocked,
                                                 joint_only=getattr(args, "sdar_first_open", False))
                if not per_batch and registered+len(cases) > args.case_limit:
                    raise RuntimeError("spread profile exceeded its registered case ceiling")
                unused += budget-len(cases)
                emit(coverage, dict(n=n, limit=limit, prior_attempts=len(existing), selected=len(cases),
                                    reachable=reachable, known_boundary=blocked,
                                    setup_s=anchor_s, plan_s=perf_counter()-start-anchor_s))
                for case in cases:
                    case["case_id"] = f"S-{registered:03}"
                    registered += 1
                    emit(manifest, case)
                print(args.model, "spread anchor", n, len(cases), reachable, round(anchor_s, 3), flush=True)
                profile_group(args, cases, prompts, config_hash, open_case, raw, resources, execute, blocked)


def _profile_transitions(path):
    """The (case, repeat, state and transition) sequence of one rank's raw iterations."""
    rows = []
    with (path / "raw_iterations.jsonl").open("rb") as handle:
        for line in handle:
            record = json.loads(line)
            rows.append((record["case_id"], record["repeat_id"], record["status"],
                         record.get("transition_sha256"), record.get("T_iter_ms")))
    return rows


def _compare_profile_rank(rank, peer_output):
    """A peer rank is accepted when it replayed the same states and transitions in the same order."""
    primary = _PROFILE_RANK_OUTPUT["primary"]
    peer = _profile_transitions(peer_output)
    mine = _profile_transitions(primary)
    same = [(case, repeat, status, transition) for case, repeat, status, transition, _ in mine] == [
        (case, repeat, status, transition) for case, repeat, status, transition, _ in peer]
    shapes = (primary / "shape_manifest.jsonl").read_bytes() == (peer_output / "shape_manifest.jsonl").read_bytes()
    return {"rank": rank, "agree": same and shapes, "iterations": len(peer),
            "median_iteration_ms": sorted(ms for *_, ms in peer if ms is not None)[len(peer) // 2] if peer else None}


_PROFILE_RANK_OUTPUT: dict = {}


def run(args):
    import torch
    from importlib.metadata import version
    from tools import mixedq_llada_runner as srt
    from bdlm_serving.runtime import mixedq_tp

    # Under tensor parallelism every rank profiles the same restored states on its own GPU;
    # rank 0's directory is the profile of record and the other ranks are compared with it.
    group = mixedq_tp.from_env()
    tp_size = group.size if group is not None else 1
    published = args.out
    if group is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = group.visible_device
        args.out = group.output_dir(args.out)
        group.start_peers(Path(str(published) + ".tp-peers"))
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("requires one authorized H800 through the GPU holder guard")
    if os.environ.get("SGLANG_MOE_CONFIG_DIR"):
        raise ValueError("TimeDB uses the pinned SGLang default expert tiles")
    spread = args.suite == "spread"
    if args.model == "sdar":
        import hashlib
        from importlib import import_module

        if (not spread or not args.per_batch_case_limit or not args.input_manifest or args.prompt_length != 32
                or args.seed != 20261203 or (args.warmup, args.repeats) != (3, 10)
                or os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models"):
            raise ValueError("SDAR requires the registered spread protocol, tokenizer manifest and model plugin")
        if hashlib.sha256(args.input_manifest.read_bytes()).hexdigest() != (
                "cca1d4bf7e0305f91bcac4936d2b003d7b2d0bb291b25698967e34f2f66ee2ef"):
            raise ValueError("wrong SDAR TimeDB input manifest")
        sdar_protocol = import_module("experiments.sdar-serving.atlas_sampler_backend").checkpoint_protocol(args.checkpoint)
    counts = spread_counts(args.model, args.requests) if spread else ()
    cases = [] if spread else shape_manifest(args.model, args.suite, args.seed, args.dense)
    if args.shape_manifest:
        cases = [json.loads(line) for line in args.shape_manifest.read_text().splitlines()]
        if not cases or len({c["case_id"] for c in cases}) != len(cases) or any(
            c["target_n"] != len(c["q_offers"]) or sum(c["q_offers"]) != c["target_S"]
            or not set(c["q_offers"]).issubset(TIERS[args.model]) or "quoted_S" not in c for c in cases
        ):
            raise ValueError("invalid registered replay shapes")
    if args.requests and not spread:
        cases = [c for c in cases if c["target_n"] in args.requests]
        if not cases:
            raise ValueError("no cases have the requested concurrency")
    if args.input_manifest:
        registered = [dict(target_n=max(counts), split="train")] if spread else cases
        prompts = read_fixed_inputs(args.input_manifest, registered, args.prompt_length)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
        prompts = fixed_inputs(tokenizer, args.model, args.seed, args.prompt_length,
                              min_count=max(counts, default=0))
    checkpoint_config = json.loads((args.checkpoint / "config.json").read_text())
    sdar_architecture = (checkpoint_config.get("architectures") or [None])[0]
    sdar_experts = ("sglang_FusedMoE"
                    if sdar_architecture == "SDARMoeForCausalLM" else "none_dense")
    runtime = dict(model=args.model, checkpoint_config=fingerprint(checkpoint_config),
                   upstream=srt.PIN, project_sources=args.project_sources, GPU=str(torch.cuda.get_device_properties(0).uuid),
                   cuda=torch.version.cuda, torch=str(torch.__version__), flashinfer=version("flashinfer-python"),
                   transformers=version("transformers"), device=torch.cuda.get_device_name(), tp=tp_size, eager=True,
                   dtype="bf16", runtime_row_limit=ROW_LIMIT, conditioning="native",
                   decoder_attention="flashinfer_fa2", full="sglang_triton" if args.model=="gemma" else None,
                   experts="sglang_fused_tanh" if args.model=="gemma" else "sglang_FusedMoE",
                   prompt_length=args.prompt_length, cap=CAP, snapshot="separate-fixed-warm-head-v1",
                   gemma_settled_head=args.settle_gemma_head if args.model=="gemma" else None,
                   gemma_reused_resident_snapshot=args.reuse_cohort if args.model=="gemma" else None,
                   gemma_prepare_batch=args.prepare_batch or None,
                   allocator=os.environ.get("PYTORCH_ALLOC_CONF"),
                   gemma_logit_storage="shared" if args.model=="gemma" else None,
                   gemma_preparation="reuse_canonical_and_share_encoder" if args.model=="gemma" else None)
    if group is not None:
        runtime["tensor_parallel_devices"] = list(group.devices)
    if args.logit_workspace_rows:
        runtime["gemma_logit_workspace_rows"] = args.logit_workspace_rows
    if args.conditioning_workspace_rows:
        runtime["gemma_conditioning_workspace_rows"] = args.conditioning_workspace_rows
    if args.conditioning_chunk_rows:
        runtime["gemma_conditioning_chunk_rows"] = args.conditioning_chunk_rows
    if args.snapshot_storage != "cuda":
        runtime["gemma_snapshot_storage"] = args.snapshot_storage
    if args.model == "sdar":
        runtime.update(experts=sdar_experts, conditioning="none", sdar_protocol=sdar_protocol,
                       request_policy="llada-frozen-rows-p1of8-sdar-mask-only-v1",
                       snapshot="sdar-post-Q32-KV-and-request-RNG-v1")
        if args.sdar_first_open:
            runtime["snapshot"] = ("sdar-staggered-open-joint-only-v1" if args.sdar_staggered_open
                                   else "sdar-first-observed-open-joint-only-v1")
    config_hash = fingerprint(runtime)
    args.out.mkdir()
    environment = dict(config=runtime, config_hash=config_hash, seed=args.seed, warmup=args.warmup,
                       repeats=args.repeats, profile_row_limit=args.profile_row_limit,
                       high_load_abort_ms=args.high_load_abort_ms, suite=args.suite,
                       case_limit=args.case_limit if spread and not args.per_batch_case_limit else None,
                       per_batch_case_limit=args.per_batch_case_limit,
                       requested_batches=list(counts) if spread else None,
                       prior_profile=str(args.prior_profile.resolve()) if args.prior_profile else None)
    (args.out/"environment.json").write_text(json.dumps(environment, indent=2)+"\n")
    with (args.out/"input_manifest.jsonl").open("x") as outfile:
        for prompt in prompts["train"]+prompts["holdout"]:
            emit(outfile, prompt)
    previous, failures = defaultdict(list), defaultdict(dict)
    if args.prior_profile:
        from tools.mixedq_timedb import load_continuation_base, validate_continuation

        old_env, old_shapes, old_records, old_sha, interrupted = load_continuation_base(args.prior_profile)
        validate_continuation(args.prior_profile, old_env, args.out, environment)
        for case in old_shapes:
            previous[case["target_n"]].append(case)
        for row in old_records:
            if row["status"] in ("discontinuity", "oom"):
                phase, total = row["target_phase"], row["quoted_S"]
                boundaries = failures[row["target_n"]]
                boundaries[phase] = min(total, boundaries.get(phase, total))
        print(args.model, "reusing", len(old_shapes), "prior cases",
              "interrupted" if interrupted else "complete", old_sha, flush=True)
    if not spread:
        with (args.out/"shape_manifest.jsonl").open("x") as outfile:
            for case in cases:
                emit(outfile, case)
    with torch.inference_mode(), (args.out/"raw_iterations.jsonl").open("x") as raw:
        def profile(open_case):
            if args.shape_manifest:
                with torch.cuda.profiler.profile() if args.nsys_capture else nullcontext():
                    profile_replay(args, cases, prompts, config_hash, open_case, raw)
            elif spread:
                profile_spread(args, counts, prompts, config_hash, open_case, raw, previous, failures)
            else:
                profile_cases(args, cases, prompts, config_hash, open_case, raw)

        if args.model == "sdar":
            module = import_module("experiments.sdar-serving.timedb_case")
            config = json.loads((args.checkpoint/"config.json").read_bytes())
            args.benchmark = False
            limit = max(counts)
            def exercise_sdar(runner, cfg, _, bind):
                profile(partial(module.open_case, runner, cfg, bind, illegal_state=IllegalState,
                                first_open=args.sdar_first_open, staggered=args.sdar_staggered_open))
            identity = {"SDARForCausalLM": ("SDARForCausalLM", "mixedq_sdar_models.sdar"),
                        "SDARMoeForCausalLM": ("SDARMoeForCausalLM", "mixedq_sdar_models.sdar_moe")}.get(
                            (config.get("architectures") or [None])[0])
            if identity is None:
                raise ValueError(f"unsupported SDAR architecture {config.get('architectures')!r}")
            srt.run(args, config, {}, srt.check_checkout(args.checkout, require_transport=True),
                    exercise_loaded=exercise_sdar, max_tokens=limit*(args.prompt_length+CAP)+32,
                    max_requests=limit, model_identity=identity)
        elif args.model == "llada21":
            config, _ = srt.check_checkpoint(args.checkpoint, srt.ROOT/"benchmarks/checkpoints/llada21.json")
            args.benchmark = False
            limit = max(counts) if spread else max(c["target_n"] for c in cases)

            def exercise(runner, config, _, bind):
                profile(lambda p: llada_case(runner, config, bind, p, quote=spread))

            srt.run(args, config, {}, srt.check_checkout(args.checkout, require_transport=True),
                    exercise_loaded=exercise, max_tokens=limit*(args.prompt_length+CAP)+32, max_requests=limit)
        else:
            from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
            from integrations.sglang.gemma_expert_groups import install_expert_groups, validate_expert_backend
            from integrations.sglang.gemma_runner import open_gemma_runner
            from integrations.sglang.gemma_runner_probe import check_environment

            check_environment(args.checkpoint, args.checkout)
            with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute("flashinfer_fa2", "sglang_triton")) as runner:
                bank = runner.model._packed_decoder
                bank.logit_storage = "shared"
                bank.reuse_canonical_plan = bank.share_encoder_requirements = True
                bank.conditioning_chunk_rows = args.conditioning_chunk_rows
                validate_expert_backend(bank.model, "sglang_fused_tanh")
                install_expert_groups(bank.model)
                def open_case(prompts, *, conditioning_rows=args.conditioning_workspace_rows):
                    return gemma_case(runner, prompts, settle_head=args.settle_gemma_head,
                                      reuse_cohort=args.reuse_cohort, prepare_batch=args.prepare_batch, quote=spread,
                                      detail=args.profile_detail, logit_workspace_rows=args.logit_workspace_rows,
                                      conditioning_workspace_rows=conditioning_rows,
                                      snapshot_storage=args.snapshot_storage)

                profile(open_case)
    (args.out/"terminal.json").write_text(json.dumps(dict(status="complete",config_hash=config_hash))+"\n")
    if group is not None:
        _PROFILE_RANK_OUTPUT["primary"] = args.out
        (args.out / "tensor-parallel.json").write_text(
            json.dumps(group.finish(published, compare=_compare_profile_rank), indent=2, sort_keys=True) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TIERS)
    p.add_argument("--suite", choices=("smoke", "grid", "actions", "spread"), default="smoke")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--settle-gemma-head", action="store_true",
                   help="separate Gemma cohort that pays head debt below Q32 before taking the snapshot")
    p.add_argument("--reuse-cohort", action="store_true",
                   help="restore only Gemma's resident rows and reuse the same snapshot across grants")
    p.add_argument("--preview", action="store_true", help="print the deterministic target grid without launching CUDA")
    p.add_argument("--input-manifest", type=Path, help="replay the exact registered token IDs and sampler seeds")
    p.add_argument("--shape-manifest", type=Path, help="replay registered shapes in their original order")
    p.add_argument("--profile-detail", action="store_true", help="add host phases and NVTX to a Gemma shape replay")
    p.add_argument("--nsys-capture", action="store_true", help="bracket a detailed shape replay with CUDA profiler API")
    p.add_argument("--logit-workspace-rows", type=int, default=0, help="reserve a fixed Gemma logits workspace")
    p.add_argument("--conditioning-workspace-rows", type=int, default=0,
                   help="reserve batch-owned self-conditioning rows for discarded Gemma replay forks")
    p.add_argument("--conditioning-chunk-rows", type=int, default=0,
                   help="bound the temporary vocabulary tensor in Gemma self-conditioning")
    p.add_argument("--snapshot-storage", choices=("cuda", "cpu"), default="cuda",
                   help="host-store the replay KV checkpoint and restore before each timed wave")
    p.add_argument("--write-input-manifest", type=Path, help="freeze tokenizer inputs before opening a GPU run")
    p.add_argument("--prompt-length", type=int, default=PROMPT)
    p.add_argument("--sdar-first-open", action="store_true",
                   help="profile only joint waves from the first observed legal SDAR Q64 state")
    p.add_argument("--sdar-staggered-open", action="store_true",
                   help="freeze distinct head requests while other real requests progress to a legal gate")
    p.add_argument("--case-limit", type=int, default=100, help="maximum attempted spread cases on this model")
    p.add_argument("--per-batch-case-limit", type=int, choices=range(1, 201), metavar="1..200",
                   help="spread cases per fixed batch including configurations from a prior profile")
    p.add_argument("--prior-profile", type=Path, help="sealed compatible spread profile to continue")
    for name in ("checkpoint", "checkout", "out"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--project-sources", help="SHA-256 of the GPU guard's source fingerprint list")
    p.add_argument("--seed", type=int, default=20261203)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--profile-row-limit", type=int, default=ROW_LIMIT)
    p.add_argument("--prepare-batch", type=int, default=0,
                   help="cap requests per untimed Gemma Q256 anchor preparation wave")
    p.add_argument("--requests", type=int, nargs="+", help="profile only these registered request counts")
    p.add_argument("--high-load-abort-ms", type=int, default=0,
                   help="end a high-Q shape after two consecutive slow post-warmup waves")
    args = p.parse_args()
    if args.sdar_staggered_open and not args.sdar_first_open:
        p.error("staggered open requires --sdar-first-open")
    if args.sdar_first_open and (args.model != "sdar" or args.suite != "spread" or args.prior_profile):
        p.error("first-open needs a separate SDAR spread profile")
    if (not 0 < args.profile_row_limit <= ROW_LIMIT or min(args.high_load_abort_ms, args.prepare_batch) < 0
            or min(args.prompt_length, args.case_limit) < 1):
        p.error("invalid profiling safety envelope")
    if (args.settle_gemma_head or args.reuse_cohort or args.prepare_batch) and args.model != "gemma":
        p.error("these cohort options are only supported for Gemma")
    if (args.per_batch_case_limit or args.prior_profile) and args.suite != "spread":
        p.error("continuations and per-batch ceilings apply to the spread suite")
    if args.prior_profile and not args.per_batch_case_limit:
        p.error("a prior profile requires an explicit per-batch ceiling")
    if args.shape_manifest and (args.suite != "smoke" or not args.input_manifest or not args.reuse_cohort):
        p.error("shape replay needs frozen inputs, a resident Gemma cohort, and the default suite")
    if args.profile_detail and not args.shape_manifest:
        p.error("detailed timing is only available for exact shape replay")
    if args.nsys_capture and not args.profile_detail:
        p.error("CUDA profiler capture needs detailed shape replay")
    if args.logit_workspace_rows and (not args.shape_manifest or not 0 < args.logit_workspace_rows <= ROW_LIMIT):
        p.error("the fixed logits workspace needs an exact Gemma shape replay and valid row capacity")
    replay = args.shape_manifest or (args.model == "gemma" and args.suite == "spread" and args.reuse_cohort)
    if args.conditioning_workspace_rows and (
            not replay or not 0 < args.conditioning_workspace_rows <= ROW_LIMIT):
        p.error("the conditioning workspace needs Gemma cohort replay and valid row capacity")
    if args.conditioning_chunk_rows and (not replay or not 0 < args.conditioning_chunk_rows <= ROW_LIMIT):
        p.error("conditioning chunks need Gemma cohort replay and valid row capacity")
    if args.snapshot_storage == "cpu" and not replay:
        p.error("host snapshot storage requires Gemma cohort replay")
    if args.write_input_manifest:
        if not args.checkpoint or args.preview or args.input_manifest:
            p.error("writing a fixed manifest needs a checkpoint tokenizer")
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
        counts = spread_counts(args.model, args.requests) if args.suite == "spread" else ()
        prompts = fixed_inputs(tokenizer, args.model, args.seed, args.prompt_length, min_count=max(counts, default=0))
        with args.write_input_manifest.open("x") as outfile:
            for row in prompts["train"]+prompts["holdout"]:
                emit(outfile, row)
    elif args.preview:
        if args.suite == "spread":
            try:
                counts = spread_counts(args.model, args.requests)
            except ValueError as exc:
                p.error(str(exc))
            plan = dict.fromkeys(counts, args.per_batch_case_limit) if args.per_batch_case_limit else quotas(
                counts, args.case_limit, TIERS[args.model])
            print(json.dumps(plan, indent=2))
        else:
            print(json.dumps(shape_manifest(args.model, args.suite, args.seed, args.dense), indent=2))
    else:
        if not all((args.checkpoint,args.checkout,args.out,args.project_sources)) or min(args.warmup,args.repeats)<1:
            p.error("GPU profiling requires checkpoint, checkout, out, source fingerprint and positive repeats")
        run(args)


if __name__ == "__main__":
    main()

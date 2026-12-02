"""Validate the pinned Gemma ModelRunner with one explicitly selected H800."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

from .gemma_entry import EXTERNAL_PACKAGE, HF_VERSION, SRT_PIN, checkpoint_architecture
from .gemma_runner import GemmaForwardPayload, make_forward_batch, open_gemma_runner


def check_environment(checkpoint, checkout):
    checkpoint_architecture(checkpoint)
    checkout = checkout.resolve(strict=True)
    head = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True,
    ).strip()
    if head != SRT_PIN:
        raise ValueError(f"expected SGLang HEAD {SRT_PIN}; found {head}")
    if os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != EXTERNAL_PACKAGE:
        raise ValueError(f"set SGLANG_EXTERNAL_MODEL_PACKAGE={EXTERNAL_PACKAGE} before launch")
    import sglang

    source = checkout / "python/sglang"
    if Path(sglang.__file__).resolve().parent != source.resolve():
        raise RuntimeError(f"PYTHONPATH must select {source}")
    return source


def _exercise(runner, case):
    import torch

    from bdlm_serving.runtime.mixedq_gemma_packed import PackedGemmaDecoder
    from tools.mixedq_gemma_packed_fixture import ALL_TIER_Q, all_tier_fixture, fixture

    if case == "two-wave":
        request_ids, lengths = ("a", "b"), (1500, 700)
        plans = fixture(lengths)
    elif case == "all-tiers":
        request_ids = tuple(f"q{q}" for q in ALL_TIER_Q)
        lengths = (15, 19, 27, 34, 1100)
        plans = (all_tier_fixture(lengths),)
    else:
        raise ValueError(f"unknown probe case: {case}")
    origins = dict(zip(request_ids, lengths))
    model = runner.model.hf_model
    vocab = model.config.text_config.vocab_size
    device = model.device
    generator = torch.Generator(device=device).manual_seed(20261202)
    # Plain vocabulary IDs, not padding/multimodal placeholders.
    caches = {
        rid: runner.model.encode_text(torch.randint(1024, 4096, (1, n), generator=generator, device=device))
        for rid, n in origins.items()
    }
    direct = PackedGemmaDecoder(model, route=runner.model._packed_decoder.route)
    waves = []
    for tick, plan in enumerate(plans):
        ids = torch.randint(1024, 4096, (plan.flat_size,), generator=generator, device=device)
        # Omit encoder input in wave 2: both runners must reuse their own encoder slabs.
        wave_caches = caches if tick == 0 else {}
        batch = make_forward_batch(GemmaForwardPayload(plan, wave_caches), ids)
        output, graph = runner.forward(batch, skip_attn_backend_init=True)
        logits = output.full_logits
        if (graph or output.next_token_logits is not None or logits is None
                or logits.shape != (plan.flat_size, vocab) or logits.dtype != torch.float32
                or not logits.isfinite().all()):
            raise RuntimeError(f"invalid packed output at wave {tick + 1}")
        # Independent K/V banks, identical native decoder, backend choices and inputs.
        reference = direct.project(plan, ids, wave_caches)
        exact = torch.equal(logits, reference)
        if not exact:
            delta = (logits - reference).abs().max().item()
            raise RuntimeError(f"packed logits differ from direct control at wave {tick + 1}: max_abs={delta}")
        waves.append({
            "actual_q": plan.flat_size,
            "request_tiers": [request.requested_q for request in plan.requests],
            "group_q": list(plan.group_qlens),
            "group_order": [[group.request_id, group.kind] for group in plan.groups],
            "logits_shape": list(logits.shape),
            "direct_packed_bitwise_equal": exact,
        })
        del reference, logits, output
    return waves


def _fixed_control(runner, checkpoint, *, promote=False, sparse_cross=False):
    from transformers import AutoProcessor
    from bdlm_serving.methods.t2t.fixed_request_v1 import _execution_context
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from experiments.t2t.serving_slots.ordered_p.gemma_combined_request import open_combined_request
    from tools.mixedq_request_smoke import PROMPTS
    from .gemma_fixed import open_fixed_runner_request

    model = runner.model.hf_model
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    prompt = ("List the integers from 1 to 300 in order, one integer per line. Do not skip any."
              if promote or sparse_cross else PROMPTS[0])
    data = tokenize_prompt(processor, prompt, device=str(model.device))
    seed, cap = 20261202, 512
    cases = []
    for q in ((512,) if promote else (32, 64, 128) if sparse_cross else (32, 64, 128, 256, 512)):
        case = {"q": q}
        for arm in ("frozen", "srt"):
            before = runner.forward_pass_id
            with _execution_context(model, seed):
                adapter = None
                if arm == "frozen":
                    req = open_combined_request(model, data, q=q, seed=seed, cap=cap)
                else:
                    req, adapter = open_fixed_runner_request(
                        runner, data, q=q, seed=seed, cap=cap, request_id=f"{arm}-{q}")
                trace = []
                while req.status == "ready":
                    if len(trace) >= 512:
                        raise RuntimeError(f"fixed request did not finish: Q{q}")
                    e = req.step()
                    if (e["decoder_F"] != 1 or e["offer"] != q or
                            not 0 < e["q"] == e["decoder_Q"] == len(e["positions"]) <= q):
                        raise RuntimeError("invalid decoder work accounting")
                    if adapter and adapter.calls[-1]["actual_q"] != e["q"]:
                        raise RuntimeError("frozen and runner physical Q disagree")
                    trace.append(e)
                if req.status != "done":
                    raise RuntimeError("frozen request failed to terminate")
                tokens = list(req.tokens)
                if adapter and not (runner.forward_pass_id-before == len(trace) == len(adapter.calls)):
                    raise RuntimeError("hidden or missing runner forward")
                case[arm] = dict(tokens=tokens, trace=trace, decoder_F=len(trace),
                                 decoder_Q=sum(e["decoder_Q"] for e in trace),
                                 encoder_F=sum(e["encoder_F"] for e in trace),
                                 stop="eos" if tokens and tokens[-1] in req.eos else "cap",
                                 runner_calls=adapter.calls if adapter else [])
                if (case[arm]["stop"] == "cap" and len(tokens) != cap or
                        promote and not any(e["promoted"] is not None for e in trace) or
                        sparse_cross and not any(e["ordinal"] == 1 for e in trace)):
                    raise RuntimeError("missing requested completion/promotion witness")
                del req, adapter
        left, right = case["frozen"], case["srt"]
        case["token_exact"] = left["tokens"] == right["tokens"]
        case["first_event_difference"] = next((i for i, (a, b) in enumerate(
            zip(left["trace"], right["trace"])) if a != b),
            None if len(left["trace"]) == len(right["trace"]) else min(left["decoder_F"],right["decoder_F"]))
        cases.append(case)
        print("frozen vs runner", q, left["decoder_F"], right["decoder_F"], case["token_exact"], flush=True)
    return dict(scope="serial fixed Request v1 vs same lifecycle using ModelRunner", prompt=prompt,
                prompt_ids=data["input_ids"][0].tolist(), seed=seed, cap=cap, cases=cases)


def _generate_control(runner, checkpoint, *, cross_epoch=False):
    """Q=B through the real native sampler, versus the untouched reference."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    from transformers import AutoProcessor
    from bdlm_serving.runtime.diffusiongemma import account, observe
    from bdlm_serving.runtime.mixedq_gemma import GemmaReceipt, GemmaRequestReceipt, build_plan
    from bdlm_serving.runtime.mixedq_plan import ResidentSlot, WriteSlot
    from tools.mixedq_gemma_reference import _generate_cohort
    from tools.mixedq_request_smoke import PROMPTS

    model = runner.model.hf_model
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    prompts = ("List the integers from 1 to 300 in order, one integer per line. Do not skip any.",) if cross_epoch else PROMPTS
    cap = 512 if cross_epoch else 256
    common = (model, processor, processor.tokenizer, model.generation_config, prompts, account, observe)
    original = _generate_cohort(*common, trace_stop=True, cap=cap)
    visits = {}

    @contextmanager
    def select(rid):
        plan = None
        cache = None
        epoch = 0
        visits[rid] = []

        def route(*, decoder_input_ids, self_conditioning_logits, decoder_attention_mask,
                  past_key_values, decoder_position_ids):
            nonlocal plan, cache, epoch
            b = model.config.canvas_length
            if (b != 256 or decoder_input_ids.shape != (1, b) or past_key_values.is_compileable
                    or decoder_attention_mask != {"full_attention": None, "sliding_attention": None}):
                raise ValueError("native probe only accepts one unpadded dynamic full canvas")
            prefix = int(past_key_values.get_seq_length())
            positions = tuple(range(prefix, prefix+b))
            if decoder_position_ids.tolist() != [list(positions)]:
                raise ValueError("native full-canvas positions do not match encoder length")
            initial = plan is None
            new_epoch = initial or plan.flat_positions != positions
            if new_epoch:
                if not initial and (not cross_epoch or cache is not past_key_values
                                    or prefix != plan.requests[0].head_end):
                    raise ValueError("unexpected encoder change instead of advancing by one full canvas")
                epoch += 1
                cache = past_key_values
                receipt = GemmaRequestReceipt(
                    request_id=rid, requested_q=b, query_positions=positions, block_start=prefix,
                    head_end=prefix+b, prefix_end=prefix, kv_epoch=epoch,
                    writes=tuple(WriteSlot(p, p) for p in positions),
                    resident=tuple(ResidentSlot(p, p, epoch, read_only=True) for p in range(prefix)))
                plan = build_plan(GemmaReceipt((receipt,)))
            elif cache is not past_key_values:
                raise ValueError("encoder changed without advancing to another canvas")
            sc = None if self_conditioning_logits is None else self_conditioning_logits[0]
            batch = make_forward_batch(GemmaForwardPayload(
                plan, {rid: cache} if new_epoch else {}, sc), decoder_input_ids[0])
            output, graph = runner.forward(batch, skip_attn_backend_init=True)
            logits = output.full_logits
            if graph or logits.shape != (b, model.config.text_config.vocab_size) or not logits.isfinite().all():
                raise RuntimeError("invalid full-canvas logits")
            visits[rid].append({"actual_q": b, "self_conditioned": sc is not None,
                                "epoch": epoch, "prefix_end": prefix, "encoder_import": new_epoch})
            return SimpleNamespace(logits=logits[None])

        # Only the outer LM entry is replaced. PackedGemmaDecoder calls the
        # underlying native decoder; sampling and adaptive stopping stay in generate.
        with patch.object(model, "forward", route):
            yield

    before = runner.forward_pass_id
    packed = _generate_cohort(*common, trace_stop=True, projector_context=select, cap=cap)
    for rid, records in visits.items():
        if not records or len(records) != len(packed[rid]["stop_trace"]):
            raise RuntimeError("runner and native sampler step counts disagree")
        if cross_epoch and (max(r["epoch"] for r in records) != 2 or any(
                sum(phase == "encoder" for phase, _ in arm[rid]["events"]) != 2
                for arm in (original, packed))):
            raise RuntimeError("fixture did not exercise two native encoder epochs in both arms")
    total = sum(map(len, visits.values()))
    if runner.forward_pass_id-before != total:
        raise RuntimeError("unaccounted ModelRunner forward")
    return dict(model_runner_forward_calls=total, scope=f"HF generate with runner decoder; Q256, cap {cap}",
                native=original, runner=packed, decoder_calls=visits,
                token_exact={k: original[k]["output_ids"] == packed[k]["output_ids"] for k in packed})


def _optimus_coverage(plan):
    """Check exact full-layer slot views with the native Optimus page contract."""
    from bdlm_serving.runtime.mixedq_optimus import OptimusLayoutBlocker, native_page_block_ids

    results = []
    for group in plan.groups:
        reads = [r for r in group.layer_reads if r.layer_type == "full_attention"]
        slots = reads[0].visible_slots
        if any(r.visible_slots != slots for r in reads):
            raise ValueError("full layers disagree on the physical slot view")
        row = dict(request_id=group.request_id, kind=group.kind, q=len(group.query_positions),
                   visible_k=len(slots))
        # The second check models aligning each request's slab base without
        # moving any token within its slab or changing which KV is visible.
        for label, view in (("current", slots),
                            ("aligned_base_counterfactual", tuple(s - slots[0] for s in slots))):
            try:
                ids = native_page_block_ids(view, 32)
                row[label] = dict(legal=True, pages=len(ids))
            except OptimusLayoutBlocker as exc:
                row[label] = dict(legal=False, reason=str(exc))
        results.append(row)
    return results


def _workload_geometry(plan):
    return [dict(request_id=g.request_id, kind=g.kind, q=len(g.query_positions), visible_k={
        layer_type: len(next(r.visible_slots for r in g.layer_reads if r.layer_type == layer_type))
        for layer_type in ("sliding_attention", "full_attention")
    }) for g in plan.groups]


def _cohort_control(runner, checkpoint, *, timing=False, profile=False, allocations=False, coverage=False,
                    workload_corpus=None, workload_extension=None, workload_profile=None,
                    workload_limit=None, workload_active=4, workload_interval_ms=None):
    import time
    import torch
    from contextlib import ExitStack
    from transformers import AutoProcessor
    from bdlm_serving.methods.t2t.fixed_request_v1 import _execution_context
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from tools.mixedq_request_smoke import PROMPTS
    from .gemma_cohort import run_fixed_cohort
    from .gemma_fixed import open_fixed_runner_request

    qs = (32, 64, 128, 256, 512)
    prompts = (*PROMPTS, "What is 2 plus 2? Answer with one digit.",
               "What color is snow? Answer with one word.",
               "List the integers from 1 to 300 in order, one integer per line. Do not skip any.")
    model = runner.model.hf_model
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    if workload_extension is not None:
        from collections import Counter
        from tools.mixedq_live_workload import arrival_digest, make_arrivals, registered_tasks
        from tools.mixedq_workload import envelope

        tasks = registered_tasks(workload_corpus, workload_extension)
        offered = make_arrivals(tasks, "gemma", workload_profile, limit=workload_limit,
                                interval_ms=workload_interval_ms)
        specs = [(a.rid, tokenize_prompt(processor, tasks[a.index]["prompt"], device=str(model.device)),
                  a.budget, tasks[a.index]["seed"], a.cap) for a in offered]
        with _execution_context(model, 20261202):
            result = run_fixed_cohort(runner, specs, observe_plan=_workload_geometry,
                                      arrival_ms=[a.offset_ms for a in offered], max_active=workload_active)
        rows = list(result["requests"].values())
        for row in rows:
            row["output_q"] = len(row.pop("tokens"))
            row["encoder_f"] = sum(step["encoder_F"] for step in row["trace"])
            row["encoder_q"] = sum(step["encoder_Q"] for step in row.pop("trace"))
            row.pop("runner_calls")
        waves = result["waves"]
        geometry = [g for w in waves for g in w["plan_observation"]]
        return dict(result, scope="registered offered arrivals through in-process SGLang ModelRunner",
                    manifest_sha256=arrival_digest(offered), profile=workload_profile, max_active=workload_active,
                    interval_override_ms=workload_interval_ms,
                    stats=dict(requests=len(rows), finished=Counter(r["stop"] for r in rows),
                               by_dataset=Counter(a.dataset for a in offered),
                               by_budget=Counter(a.budget for a in offered),
                               prompt_q=envelope(r["prompt_q"] for r in rows),
                               active=envelope(len(w["request_ids"]) for w in waves),
                               actual_q_per_wave=envelope(sum(w["actual_q"]) for w in waves),
                               total_decoder_q=sum(g["q"] for g in geometry),
                               full_visible_k=envelope(g["visible_k"]["full_attention"] for g in geometry),
                               sliding_visible_k=envelope(g["visible_k"]["sliding_attention"] for g in geometry),
                               dual_group_requests=sum(g["kind"] == "tail" for g in geometry),
                               mixed_q_and_k_waves=sum(len(set(w["actual_q"])) > 1 and len({
                                   g["visible_k"]["full_attention"] for g in w["plan_observation"]
                                   if g["kind"] == "head"}) > 1 for w in waves),
                               encoder_f=sum(r["encoder_f"] for r in rows),
                               encoder_q=sum(r["encoder_q"] for r in rows),
                               latency_ms=envelope(r["finished_ms"]-r["arrival_ms"] for r in rows),
                               wall_ms=max(r["finished_ms"] for r in rows)))
    if workload_corpus is not None:
        from bdlm_serving.evaluation.frozen90 import load_tasks
        from tools.mixedq_request_smoke import REPLAY_CASES, REPLAY_TICKS

        tasks = load_tasks(workload_corpus)
        specs = [(f"task-{i}", tokenize_prompt(processor, tasks[i]["prompt"], device=str(model.device)),
                  q, tasks[i]["seed"], 1024) for i, q in zip(REPLAY_CASES, qs)]
        with _execution_context(model, 20261202):
            result = run_fixed_cohort(runner, specs, observe_plan=_workload_geometry, arrival_ticks=REPLAY_TICKS)
        waves = result["waves"]
        if not any(w["admitted"] and len(w["request_ids"]) > len(w["admitted"]) for w in waves):
            raise RuntimeError("late arrivals never shared a wave with active requests")
        hits = sum(len(set(w["actual_q"])) > 1 and len({
            g["visible_k"]["full_attention"] for g in w["plan_observation"] if g["kind"] == "head"
        }) > 1 for w in waves)
        if hits == 0:
            raise RuntimeError("real Gemma requests never shared a wave with heterogeneous Q and KV")
        return dict(result, workload_cases=REPLAY_CASES, arrival_ticks=REPLAY_TICKS, cap=1024,
                    mixed_q_and_head_k_waves=hits, scope="workload replay using eager SGLang ModelRunner")
    specs = [(f"wave-{q}", tokenize_prompt(processor, text, device=str(model.device)),
              q, 20261202, 512) for q, text in zip(qs, prompts)]
    if timing:
        out = dict(scope="warm TP1 fixed cohort wall time: prefill, plan, decoder, sampling, commit; "
                         "excluding loading and tokenization", prompts=list(prompts), cap=512,
                   seed=20261202, observations=[])
        golden = {}
        order = ("serial", "mixed", "mixed", "serial") if (profile or allocations) else (
            "serial", "mixed", "mixed", "serial", "serial", "mixed")
        for i, arm in enumerate(order):
            tagged = [(f"timing-{i}-{rid}", data, q, seed, cap) for rid, data, q, seed, cap in specs]
            before = runner.forward_pass_id
            torch.cuda.synchronize()
            t = time.perf_counter()
            memory = None
            with ExitStack() as stack:
                if allocations and i >= 2:
                    from .gemma_profile import allocation_history
                    memory = stack.enter_context(allocation_history())
                if profile and i >= 2:
                    from .gemma_profile import profile_arm
                    if i == 2:
                        torch.cuda.profiler.start()
                    stack.enter_context(profile_arm(runner, arm))
                if arm == "mixed":
                    with _execution_context(model, 20261202):
                        h = run_fixed_cohort(runner, tagged)["requests"]
                    records = [(r["tokens"], r["trace"]) for r in h.values()]
                else:
                    records = []
                    for rid, data, q, seed, cap in tagged:
                        with _execution_context(model, seed):
                            req, _ = open_fixed_runner_request(runner, data, request_id=rid, q=q, seed=seed, cap=cap)
                            tr = []
                            while req.status == "ready" and len(tr) < 1024:
                                tr.append(req.step())
                            if req.status != "done":
                                raise RuntimeError("timed serial request did not finish")
                            records.append((list(req.tokens), tr))
                torch.cuda.synchronize()
            if profile and i == 3:
                torch.cuda.profiler.stop()
            dt = time.perf_counter()-t
            ids = [r[0] for r in records]
            if arm in golden and ids != golden[arm]:
                raise RuntimeError("timed repeat changed output")
            golden.setdefault(arm, ids)
            rec = dict(arm=arm, warmup=i<2, seconds=dt, output_lengths=list(map(len, ids)),
                       model_decoder_F=runner.forward_pass_id-before, request_F=[len(tr) for _, tr in records],
                       request_Q=[sum(e["q"] for e in tr) for _, tr in records],
                       generation_encoder_F=sum(e["encoder_F"] for _, tr in records for e in tr))
            if memory is not None:
                rec["allocator_history"] = memory
            out["observations"].append(rec)
            print("fixed wall", arm, round(dt, 3), rec["model_decoder_F"], flush=True)
        out.update(token_exact=golden["serial"]==golden["mixed"], token_ids=golden,
                   profiled=profile or allocations, allocator=torch.cuda.memory.get_allocator_backend(),
                   allocator_conf=os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"))
        return out
    with _execution_context(model, 20261202):
        out = run_fixed_cohort(runner, specs, observe_plan=_optimus_coverage if coverage else None)
    if (out["waves"][0]["actual_q"] != list(qs)
            or not any(len(w["actual_q"]) < len(qs) for w in out["waves"])
            or not any(e["promoted"] is not None for e in out["requests"]["wave-512"]["trace"])):
        raise RuntimeError("missing mixed initial wave, early exit or successor promotion")
    out.update(scope="fixed v1; mixed versus serial SRT, same prompts/seeds; not native quality",
               prompts=list(prompts), cap=512, seed=20261202, paired={})
    for rid, data, q, seed, cap in specs:
        with _execution_context(model, seed):
            req, adapter = open_fixed_runner_request(runner, data, request_id=f"serial-{q}", q=q, seed=seed, cap=cap)
            trace = []
            while req.status == "ready" and len(trace) < 1024:
                trace.append(req.step())
            if req.status != "done" or len(trace) != len(adapter.calls):
                raise RuntimeError("serial runner control did not complete")
            h = out["requests"][rid]
            out["paired"][rid] = dict(serial_trace=trace, serial_tokens=list(req.tokens),
                token_exact=h["tokens"] == list(req.tokens),
                first_event_difference=next((i for i, (a, b) in enumerate(zip(trace, h["trace"])) if a != b),
                                            None if len(trace)==len(h["trace"]) else min(len(trace),len(h["trace"]))))
            print("mixed vs serial", rid, len(h["trace"]), len(trace), out["paired"][rid]["token_exact"], flush=True)
    return out


def _dynamic_control(runner, checkpoint, *, promotion=False):
    from concurrent.futures import ThreadPoolExecutor
    import torch
    from transformers import AutoProcessor
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt
    from .gemma_cohort import _Exchange, _tick
    from .gemma_expert_groups import install_expert_groups
    from .gemma_fixed import open_fixed_runner_request

    model = runner.model.hf_model
    proc = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    prompt = ("List the integers from 1 to 300 in order, one integer per line. Do not skip any."
              if promotion else "Answer with one word. What is the capital of France?")
    data = tokenize_prompt(proc, prompt, device=model.device)
    offers = (512, 32, 512) if promotion else (512, 32, 512, 64, 128, 256)
    after = 256 if promotion else 512
    install_expert_groups(model)
    stream = torch.cuda.current_stream(model.device)
    arms = {}
    for wave_mode in (False, True):
        rid = "wave" if wave_mode else "serial"
        lane = _Exchange() if wave_mode else None
        req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=512, seed=20261202, cap=512,
                                                  dynamic=True, slot_base=1024 if wave_mode else 1, exchange=lane)
        events, receipts, before = [], [], runner.forward_pass_id
        with ThreadPoolExecutor(max_workers=1) as executor:
            while req.status == "ready":
                if req.tick > 160:
                    raise RuntimeError("dynamic Gemma reference did not terminate")
                offer = offers[req.tick] if req.tick < len(offers) else after
                if promotion and req.rebuild:
                    bank, sampler = req.bank, req.sampler
                    saved = (req.tick, req.ordinal, req.cursor, req.cache, tuple(req.rows.dirty),
                             tuple(bank.live), runner.forward_pass_id)
                    try:
                        req.step(128)
                    except InvalidBudgetVector as exc:
                        if "fresh full-canvas epoch payment" not in str(exc):
                            raise
                    else:
                        raise RuntimeError("underfunded epoch rebuild reached execution")
                    if (req.bank is not bank or req.sampler is not sampler or req.status != "ready"
                            or not req.rebuild or saved != (req.tick, req.ordinal, req.cursor, req.cache,
                                tuple(req.rows.dirty), tuple(bank.live), runner.forward_pass_id)):
                        raise RuntimeError("rejected offer changed the live request")
                    receipts.append(dict(tick=req.tick, ordinal=req.ordinal, rejected_offer=128,
                                         debt=len(req.rows.dirty), prior_resident=len(bank.live)))
                if wave_mode:
                    req.validate_offer(offer)
                    step, _ = _tick(runner, [(req, adapter, lane)], executor, stream, offers=(offer,))
                    event = step[0]
                else:
                    event = req.step(offer)
                events.append(event)
        if req.status != "done" or runner.forward_pass_id-before != len(events):
            raise RuntimeError("missing terminal state or decoder forward in dynamic reference")
        if ([e["decoder_Q"] for e in events[:3]] != [512, 32, 512]
                or events[1]["parked_successor"] is None or len({e["ordinal"] for e in events[:3]}) != 1):
            raise RuntimeError("reference did not exercise the same-head park and resume")
        if any(set(c["withheld_dirty"]) & set(c["visible_canvas"]) for c in adapter.calls):
            raise RuntimeError("reference exposed unpaid dirty KV")
        if promotion:
            promoted = [e for e in events if e["promoted"] is not None]
            rebuilt = [(e, c) for e, c in zip(events, adapter.calls) if e["epoch_refresh"]]
            if (len(promoted) != 1 or len(rebuilt) != 1 or len(receipts) != 1
                    or promoted[0]["parked_successor"] != promoted[0]["promoted"]
                    or promoted[0]["encoder_Q"] != 256):
                raise RuntimeError("request did not witness parked successor promotion")
            e, call = rebuilt[0]
            if (e["offer"] != 256 or e["decoder_Q"] != 256 or call["epoch"] != 2
                    or not call["encoder_import"] or call["visible_canvas"]):
                raise RuntimeError("new encoder epoch reused stale physical canvas")
        arms[rid] = dict(tokens=list(req.tokens), events=events, calls=adapter.calls,
                         end="eos" if req.tokens[-1] in req.eos else "cap", rejected_rebuilds=receipts)
        runner.model._packed_decoder.release_request(rid, adapter.start, adapter.start+req.origin+512)
    first, second = arms["serial"], arms["wave"]
    divergence = next((i for i, (x, y) in enumerate(zip(first["events"], second["events"])) if x != y), None)
    if divergence is None and len(first["events"]) != len(second["events"]):
        divergence = min(len(first["events"]), len(second["events"]))
    return dict(status="pass" if divergence is None and first["tokens"] == second["tokens"] else "diverged",
                waveform_equal=divergence is None, first_difference=divergence,
                output_equal=first["tokens"] == second["tokens"], arms=arms)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path, required=True)
    parser.add_argument("--case", choices=("two-wave", "all-tiers", "generate-b", "generate-epoch",
                                           "fixed-five", "fixed-promotion", "fixed-sparse-cross",
                                           "cohort-five", "cohort-speed", "cohort-profile", "cohort-allocations",
                                           "cohort-optimus-coverage", "cohort-workload", "cohort-fixed90",
                                           "first-event", "dynamic-reference", "dynamic-promotion"), default="two-wave")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sliding-backend", default="sglang_triton")
    parser.add_argument("--full-backend", default="sglang_triton")
    parser.add_argument("--workload-corpus", type=Path)
    from tools.mixedq_live_workload import PROFILES

    parser.add_argument("--workload-extension", type=Path)
    parser.add_argument("--workload-profile", choices=PROFILES)
    parser.add_argument("--workload-limit", type=int)
    parser.add_argument("--workload-active", type=int, default=4)
    parser.add_argument("--workload-interval-ms", type=int)
    parser.add_argument("--fixed-tiers", type=int, nargs="+", choices=(32, 64, 128, 256, 512))
    args = parser.parse_args()
    if (args.case in ("cohort-workload", "cohort-fixed90")) != (args.workload_corpus is not None):
        parser.error("workload and fixed90 cases require the registered corpus")
    if ((args.case == "cohort-fixed90") != bool(args.fixed_tiers)
            or (args.fixed_tiers and len(args.fixed_tiers) != len(set(args.fixed_tiers)))):
        parser.error("cohort-fixed90 requires one or more unique registered fixed tiers")
    if (args.workload_extension is not None) != (args.workload_profile is not None):
        parser.error("registered arrivals require an extension corpus and arrival profile")
    source = check_environment(args.checkpoint, args.sglang_checkout)
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("select exactly one authorized H800 with CUDA_VISIBLE_DEVICES")
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
    route = GemmaAttentionRoute(args.sliding_backend, args.full_backend)
    with args.out.open("x") as out, open_gemma_runner(args.checkpoint, route=route) as runner, torch.inference_mode():
        if args.case in ("dynamic-reference", "dynamic-promotion"):
            result = _dynamic_control(runner, args.checkpoint, promotion=args.case == "dynamic-promotion")
        elif args.case == "first-event":
            from .gemma_first_event import first_event
            result = first_event(runner, args.checkpoint)
        elif args.case == "cohort-fixed90":
            from tools.mixedq_frozen_eval import collect_gemma

            result = collect_gemma(runner, args)
        elif args.case.startswith("cohort-"):
            result = _cohort_control(runner, args.checkpoint,
                                     timing=args.case not in ("cohort-five", "cohort-optimus-coverage", "cohort-workload"),
                                     profile=args.case == "cohort-profile",
                                     allocations=args.case == "cohort-allocations",
                                     coverage=args.case == "cohort-optimus-coverage",
                                     workload_corpus=args.workload_corpus,
                                     workload_extension=args.workload_extension,
                                     workload_profile=args.workload_profile, workload_limit=args.workload_limit,
                                     workload_active=args.workload_active,
                                     workload_interval_ms=args.workload_interval_ms)
        elif args.case.startswith("fixed-"):
            result = _fixed_control(runner, args.checkpoint, promote=args.case == "fixed-promotion",
                                    sparse_cross=args.case == "fixed-sparse-cross")
        elif args.case in ("generate-b", "generate-epoch"):
            result = _generate_control(runner, args.checkpoint, cross_epoch=args.case == "generate-epoch")
        else:
            before = runner.forward_pass_id
            waves = _exercise(runner, args.case)
            forwards = runner.forward_pass_id - before
            if forwards != len(waves):
                raise RuntimeError("unexpected number of ModelRunner.forward calls")
            result = dict(model_runner_forward_calls=forwards, waves=waves)
        props = torch.cuda.get_device_properties(0)
        json.dump({
            "case": args.case,
            "sglang_sha": SRT_PIN,
            "sglang_source": str(source),
            "transformers": HF_VERSION,
            "torch": str(torch.__version__),
            "gpu": props.name,
            "gpu_uuid": str(getattr(props, "uuid", "unavailable")),
            "runner_bootstrap_backend": "torch_native (unused)",
            "packed_attention": route.full if route.full == route.sliding else "per_layer",
            "packed_attention_by_layer_type": {"full_attention": route.full, "sliding_attention": route.sliding},
            **result,
        }, out, indent=2)
        out.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

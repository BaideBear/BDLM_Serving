"""Time Gemma decoder iterations from the same real request state, then advance FA2."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import torch

from bdlm_serving.runtime.mixedq_budget_input import BudgetTrace, ReadyBudget, align_vector
from bdlm_serving.runtime.mixedq_gemma_dynamic import CONTRACT, DynamicGemmaRequest
from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
from bdlm_serving.runtime.mixedq_timing import WaveTiming
from experiments.t2t.serving_slots.gemma_fixed_dual import B, TIERS, Canvas
from integrations.sglang.gemma_cohort import _Exchange, _tick
from integrations.sglang.gemma_expert_groups import install_expert_groups
from integrations.sglang.gemma_fixed import open_fixed_runner_request
from integrations.sglang.gemma_runner import open_gemma_runner
from integrations.sglang.gemma_runner_probe import check_environment
from tools.mixedq_gemma_decision_audit import EXPERTS, FA2, FA3, fork_sampler


# External input, fixed before the run. The last entry includes the registered
# Q512 -> Q32 -> Q512 park/resume sequence used by the HTTP regression.
COHORTS = (
    ((0, 32), (10, 512), (20, 128), (31, 256), (62, 64), (5, 256), (15, 128), (25, 512)),
    ((30, 512), (40, 512), (50, 512), (70, 256), (80, 256), (9, 128),
     (19, 128), (29, 128), (39, 64), (49, 64), (59, 32), (69, 32)),
)
SWITCH = [512, 32, 512, 64, 128, 256]
CAP = 768


class ReplayRequest(DynamicGemmaRequest):
    def _project(self, states, positions):
        writer = getattr(self, "replay_sc_writer", None)
        if writer is not None:
            for state in states:
                state.sampler.sc_writer = writer
        return self.adapter.project(self, states, positions)


class ReplayConditioningWorkspace:
    """A single-wave store owned exclusively by discarded replay forks."""

    def __init__(self, rows, vocab, dtype, device):
        self.storage = torch.empty((rows, vocab), dtype=dtype, device=device)
        self.offset = 0

    def begin(self):
        self.offset = 0

    def store(self, scores):
        end = self.offset+scores.shape[0]
        if scores.shape[1:] != self.storage.shape[1:] or end > self.storage.shape[0]:
            raise ValueError("sampled rows exceed the reserved Gemma conditioning workspace")
        out = self.storage[self.offset:end]
        out.copy_(scores)
        self.offset = end
        return out


def fork_live(item):
    """Keep the shadow encoder and packed decoder on private KV tensors."""
    from transformers.cache_utils import DynamicCache, DynamicLayer, DynamicSlidingWindowLayer

    live, driver, _ = item
    if (type(live.cache) is not DynamicCache or live.cache.offloading or live.request_rng is not None
            or any(type(layer) not in (DynamicLayer, DynamicSlidingWindowLayer) for layer in live.cache.layers)):
        raise RuntimeError("unregistered in-place encoder or shared sampler RNG")
    peer = object.__new__(ReplayRequest)
    peer.__dict__.update(live.__dict__)
    peer.tokens = live.tokens.copy()
    peer.cache = copy(live.cache)
    peer.cache.layers = [copy(layer) for layer in live.cache.layers]
    for layer in peer.cache.layers:
        layer.keys, layer.values = layer.keys.clone(), layer.values.clone()
    peer.rows = deepcopy(live.rows)
    peer.sampler = fork_sampler(live.sampler)
    if live.tail is not None:
        peer.tail = Canvas(live.tail.ordinal, deepcopy(live.tail.rows), fork_sampler(live.tail.sampler))
    peer.bank = copy(live.bank)
    peer.bank.live = live.bank.live.copy()
    peer.stop_observer, peer.single_b_observer = deepcopy((live.stop_observer, live.single_b_observer))
    adapter = copy(driver)
    adapter.calls = []
    adapter.exchange = lane = _Exchange()
    if driver.ordinal == peer.ordinal:
        adapter.bank, adapter.cache = peer.bank, peer.cache
    peer.adapter = adapter
    return peer, adapter, lane


def restore_shadow(source, dest):
    """Restore an independent arena with the exact same relative physical addresses."""
    dest._reserve(source._capacity)
    for left, right in zip(source._slabs, dest._slabs, strict=True):
        for a, b in zip(left, right, strict=True):
            b[:source._capacity].copy_(a)
    dest._canvas = source._canvas.copy()
    dest._encoder = [tags.copy() for tags in source._encoder]


def profile(runner, bank, live, executor, timer, offers):
    plans = []
    with patch.object(runner.model, "_packed_decoder", bank):
        timer.begin()
        events, bill = _tick(runner, live, executor, timer.stream, plans.append,
                             expert_backend=EXPERTS, offers=offers, timing=timer)
        timing = timer.finish()
    plan, = plans
    return events, bill, plan, timing


def visible_work(plan):
    first = plan.groups[0].layer_reads
    indices = {kind: next(read.layer_index for read in first if read.layer_type == kind)
               for kind in ("sliding_attention", "full_attention")}
    return {kind: sum(len(g.query_positions)*len(g.layer_reads[index].visible_slots) for g in plan.groups)
            for kind, index in indices.items()}


def outcome(events, live, plan):
    work = []
    for event, (state, _, _), old in zip(events, live, plan.receipt.requests, strict=True):
        parts = [(p["phase"], *(len(p[k]) for k in ("rows", "sampled", "admitted", "edited", "revoked",
                                                   "input_changed", "dirty_after"))) for p in event["parts"]]
        work.append(dict(encoder_F=event["encoder_F"], encoder_Q=event["encoder_Q"], before=old.prefix_end,
                         after=state.cache.get_seq_length(), promoted=event["promoted"], discarded=event["discarded"],
                         verified_eos=event.get("verified_eos_end"), verify=event.get("verify_range"),
                         committed=len(state.tokens), status=state.status, stop_observer=event.get("fullstop"),
                         native_keys=[layer.keys.shape[-2] for layer in state.cache.layers], parts=parts))
    return work


def balanced_trials(runner, teacher, shadow, live, executor, timers, offers, order):
    """Restore the same arena before each observation, then advance the teacher once."""
    records = []
    stream = torch.cuda.current_stream(teacher.device)
    for route in order:
        restore_shadow(teacher, shadow)
        shadow.route = GemmaAttentionRoute(route)
        fork = [fork_live(item) for item in live]
        stream.synchronize()
        events, bill, plan, timing = profile(runner, shadow, fork, executor, timers[route], offers)
        records.append((events, bill, plan, timing, outcome(events, fork, plan)))
        del fork

    # Advance the real requests once on the production-equivalent FA2 state.
    plans = []
    events, bill = _tick(runner, live, executor, stream, plans.append, expert_backend=EXPERTS, offers=offers)
    plan, = plans
    teacher_work = outcome(events, live, plan)
    if any(plan != record[2] or bill["actual_q"] != record[1]["actual_q"] for record in records):
        raise RuntimeError("counterbalanced replay changed the real wave plan")
    if any(events != record[0] or teacher_work != record[4]
           for route, record in zip(order, records, strict=True) if route == FA2):
        raise RuntimeError("repeated FA2 changed its original request decision")
    return records


def measure_wave(args, runner, teacher, shadow, live, executor, timers, offers, wave, cohort, rng):
    order = [FA2, FA3]
    if args.balanced_order:
        if (wave//args.measure_every + cohort + args.seed) % 2:
            order.reverse()
        order += order[::-1]
        if args.both_orders:
            order += [order[1], order[0], order[0], order[1]]
        records = balanced_trials(runner, teacher, shadow, live, executor, timers, offers, order)
    else:
        restore_shadow(teacher, shadow)
        fork = [fork_live(item) for item in live]
        torch.cuda.current_stream(teacher.device).synchronize()
        rng.shuffle(order)
        arms = {FA2:(teacher,live), FA3:(shadow,fork)}
        records = []
        for route in order:
            bank, reqs = arms[route]
            events, bill, plan, timing = profile(runner, bank, reqs, executor, timers[route], offers)
            records.append((events, bill, plan, timing, outcome(events, reqs, plan)))
    return order, records


def make_cohort(runner, processor, tasks, items):
    from bdlm_serving.runtime.mixedq_gemma_reference import tokenize_prompt

    members, leases, inputs = [], {}, {}
    start = 1  # Preserve the service convention that native slot zero is reserved.
    for i, (case, q) in enumerate(items):
        task = tasks[case]
        data = tokenize_prompt(processor, task["prompt"], device=str(runner.model.hf_model.device))
        end = start+data["input_ids"].shape[-1]+CAP
        rid, lane = f"case-{case}", _Exchange()
        req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=q, seed=task["seed"],
                    cap=CAP, slots=tuple(range(start,end)), exchange=lane, dynamic=True)
        members.append((req, adapter, lane))
        leases[rid] = (start,end)
        inputs[rid] = dict(prefix=SWITCH if q == 512 and i == 1 else [], after=q, permit_head_only_2b=q == 512)
        start = end
    return members, leases, BudgetTrace(inputs, TIERS, request_contract=CONTRACT), start


@torch.inference_mode()
def run(args, sink):
    from transformers import AutoProcessor
    from bdlm_serving.evaluation.frozen90 import load_tasks
    from integrations.sglang.gemma_entry import HF_VERSION, SRT_PIN

    check_environment(args.checkpoint, args.checkout)
    tasks = load_tasks(args.corpus)
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True)
    rng = Random(args.seed)
    order_description = "AB/BA; separate arenas"
    if args.balanced_order:
        order_description = ("ABBA and BAAB at each state" if args.both_orders else "ABBA/BAAB across states")
        order_description += "; one restored arena"
    meta = dict(schema="mixedq-gemma-live-wave-paired-v1", experts=EXPERTS, torch=str(torch.__version__),
                sglang=SRT_PIN, transformers=HF_VERSION, seed=args.seed, cap=CAP, fixed_inputs=COHORTS,
                native_encoder_snapshot="private tensors", post_work_signature="encoder geometry and terminal branch",
                timing_order=order_description, measure_every=args.measure_every,
                budget_switch=SWITCH, gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                checkpoint_config_sha256=hashlib.sha256((args.checkpoint/"config.json").read_bytes()).hexdigest(),
                corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest())
    print(json.dumps(dict(kind="meta", **meta)), file=sink, flush=True)
    with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute(FA2)) as runner:
        from bdlm_serving.runtime.mixedq_gemma_packed import GemmaPackedDecoder

        teacher = runner.model._packed_decoder
        teacher.logit_storage = "shared"
        teacher.reuse_canonical_plan = teacher.share_encoder_requirements = True
        shadow = GemmaPackedDecoder(teacher.model, route=GemmaAttentionRoute(FA3), logit_storage="shared",
                                   reuse_canonical_plan=True, share_encoder_requirements=True)
        install_expert_groups(teacher.model)
        timers = {r: WaveTiming(teacher.device) for r in (FA2, FA3)}
        for cohort, items in enumerate(COHORTS[:args.cohorts]):
            live, leases, trace, limit = make_cohort(runner, processor, tasks, items)
            teacher._reserve(limit)
            with ThreadPoolExecutor(max_workers=len(items)) as executor:
                for wave in range(args.waves):
                    if not live:
                        break
                    ready = tuple(ReadyBudget(a.rid, s.tick, s.fixed_q,
                                  s.tail is not None or s.ordinal+1 < s.max_new_tokens//B) for s,a,_ in live)
                    grants = align_vector(wave, ready, trace(wave, ready), TIERS)
                    offers = tuple(g.q for g in grants)
                    for (s, _, _), offer in zip(live, offers, strict=True):
                        s.validate_offer(offer)
                    if wave % args.measure_every == 0:
                        order, records = measure_wave(args, runner, teacher, shadow, live, executor, timers,
                                                      offers, wave, cohort, rng)
                        row = summarize_wave(cohort, wave, order, records, ready, grants, offers)
                        print(json.dumps(row, allow_nan=False, separators=(",",":")), file=sink, flush=True)
                    else:
                        _tick(runner, live, executor, timers[FA2].stream, expert_backend=EXPERTS, offers=offers)
                    pending = []
                    for item in live:
                        req, adapter, _ = item
                        adapter.calls.clear()
                        if req.status == "ready":
                            pending.append(item)
                        else:
                            teacher.release_request(adapter.rid, *leases.pop(adapter.rid))
                    live = pending
                for rid, extent in leases.items():
                    teacher.release_request(rid, *extent)
            if teacher._canvas or any(teacher._encoder):
                raise RuntimeError("live Gemma cohort kept resident ownership after release")
            print(f"Gemma replay cohort {cohort}: {wave+1} loop iterations", flush=True)
    print(json.dumps(dict(kind="terminal", status="pass")), file=sink, flush=True)


def summarize_wave(cohort, wave, order, records, ready, grants, offers):
    a, bill, plan, _, work_a = records[order.index(FA2)]
    b, _, _, _, work_b = records[order.index(FA3)]
    if any(plan != record[2] or bill["actual_q"] != record[1]["actual_q"] for record in records):
        raise RuntimeError("same-state replay changed rows, slots, epoch or layer visibility")
    if any(e["sampled_absolute"] != f["sampled_absolute"] or e["route"] != f["route"]
           for record in records for e,f in zip(a,record[0],strict=True)):
        raise RuntimeError("same-state replay changed the frozen pre-forward decision")
    actuals = bill["actual_q"]
    if any(q > B and not state.may_execute_2b for q,state in zip(actuals,ready,strict=True)):
        raise RuntimeError("2B projection lacked an eligible successor")
    row = dict(kind="pair", cohort=cohort, wave=wave, order=order, n=len(ready), offers=offers,
               actual_q=actuals, group_q=plan.group_qlens, total_actual_q=sum(actuals),
               grants=[(s.rid,s.revision,s.may_execute_2b,g.permit_head_only_2b) for s,g in zip(ready,grants,strict=True)],
               prefix_len=[r.prefix_end for r in plan.receipt.requests], visible_qk=visible_work(plan),
               parked=sum(e["parked_successor"] is not None for e in a),
               head_only_2b=sum(q == 2*B and actual <= B for q,actual in zip(offers,actuals)),
               same_post_work=all(record[4]==work_a for record in records),
               post_work_hash=[hashlib.sha256(json.dumps(work, sort_keys=True).encode()).hexdigest()
                               for work in (work_a,work_b)],
               encoder_F=[sum(x["encoder_F"] for x in work) for work in (work_a,work_b)],
               same_events=sum(x==y for x,y in zip(a,b,strict=True)))
    metrics = ("forward_cuda_ms", "iteration_wall_ms")
    row["timing"] = {r: {key: mean(v[3][key] for route,v in zip(order,records,strict=True) if route==r)
                        for key in metrics} for r in (FA2, FA3)}
    if len(order) > 2:
        row["timing_replicates"] = [dict(v[3],
            post_work_sha256=hashlib.sha256(json.dumps(v[4], sort_keys=True).encode()).hexdigest(),
            encoder_F=sum(x["encoder_F"] for x in v[4]), same_events_vs_fa2=sum(x==y for x,y in zip(a,v[0],strict=True)))
            for v in records]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "checkout", "corpus", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--waves", type=int, default=32)
    parser.add_argument("--cohorts", type=int, choices=(1,2), default=2)
    parser.add_argument("--balanced-order", action="store_true", help="replay ABBA/BAAB on one restored arena")
    parser.add_argument("--both-orders", action="store_true", help="replay both ABBA and BAAB before advancing each measured wave")
    parser.add_argument("--measure-every", type=int, default=1, help="advance normally on intervening waves")
    args = parser.parse_args()
    if min(args.waves,args.measure_every) < 1 or (args.both_orders and not args.balanced_order):
        parser.error("expected a positive wave count and sampling interval; --both-orders requires --balanced-order")
    with args.out.open("x") as sink:
        run(args, sink)


if __name__ == "__main__":
    main()

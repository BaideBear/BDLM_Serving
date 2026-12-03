"""Controlled TimeDB profiles from fixed prompts and restored frozen Request states."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from itertools import groupby
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from bdlm_serving.runtime.mixedq_timedb import fingerprint


TIERS = {"llada21": (4, 8, 16, 32, 64), "gemma": (32, 64, 128, 256, 512)}
COUNTS = {"llada21": (1, 2, 4, 8, 16, 32, 64, 128, 256), "gemma": (1, 2, 4, 8, 16, 24, 32)}
ODD_COUNTS = {"llada21": (3, 12, 24, 48, 96, 192), "gemma": (3, 6, 12, 20, 28)}
VERIFIED_SERVICE_N = {"llada21": 64, "gemma": 24}
CAP, PROMPT = 512, 32
ROW_LIMIT = 8192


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


def fixed_inputs(tokenizer, model, seed):
    # Use ordinary vocabulary IDs, excluding added/reserved/special entries.
    excluded = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    universe = sorted({i for i in tokenizer.get_vocab().values() if 1024 <= i < 8192} - excluded)
    if len(universe) < PROMPT:
        raise ValueError("checkpoint tokenizer does not supply an audited ordinary token pool")
    bos = tokenizer.bos_token_id
    out = {}
    for split, shift in (("train", 0), ("holdout", 1)):
        rng = Random(seed+shift)
        prompts = []
        for i in range(max(COUNTS[model])):
            ids = rng.sample(universe, PROMPT-int(bos is not None))
            if bos is not None:
                ids.insert(0, bos)
            prompts.append(dict(prompt_id=f"{split}-{i:03}", split=split, token_ids=ids,
                                prompt_sha256=fingerprint(ids), prompt_len=len(ids), cap=CAP,
                                seed=rng.randrange(2**31)))
        out[split] = prompts
    if len({p["prompt_sha256"] for pool in out.values() for p in pool}) != sum(map(len, out.values())):
        raise ValueError("fixed profiling prompts are not independent")
    return out


def read_fixed_inputs(path, cases):
    """Replay the registered token lists in their original order."""
    pools = {"train": [], "holdout": []}
    ids, digests = set(), set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        tokens = row["token_ids"]
        if (row["split"] not in pools or row["prompt_id"] in ids or row["prompt_sha256"] in digests
                or len(tokens) != PROMPT or row["prompt_len"] != PROMPT or row["cap"] != CAP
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
def llada_case(runner, config, bind, inputs):
    import torch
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
            driver.reserve(driver.live[-1], PROMPT+CAP)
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

        yield execute
    finally:
        torch.cuda.synchronize(runner.device)
        for live in driver.live:
            driver.release(live)
        if before != driver.available():
            raise RuntimeError("LLaDA case leaked SGLang slots")


@contextmanager
def gemma_case(runner, inputs, *, settle_head, reuse_cohort, prepare_batch=0):
    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaPackedDecoder
    from bdlm_serving.runtime.mixedq_timing import WaveTiming
    from integrations.sglang.gemma_cohort import _Exchange, _tick
    from integrations.sglang.gemma_fixed import open_fixed_runner_request
    from tools.mixedq_gemma_wave_replay import EXPERTS, fork_live, profile, restore_shadow

    bank = runner.model._packed_decoder
    needed = 1+len(inputs)*(PROMPT+CAP)
    if prepare_batch and bank._capacity < needed:
        if bank._canvas or any(bank._encoder):
            raise RuntimeError("Gemma arena cannot grow while it has live owners")
        # An empty arena has no resident rows to copy during growth.
        bank._slabs = ()
        bank._capacity = 0
    bank._reserve(needed)
    shadow = bank if reuse_cohort else GemmaPackedDecoder(
        bank.model, route=bank.route, logit_storage=bank.logit_storage,
        reuse_canonical_plan=True, share_encoder_requirements=True)
    timer = WaveTiming(bank.device)
    live = []
    try:
        for i, entry in enumerate(inputs):
            rid = entry["prompt_id"]
            ids = torch.tensor([entry["token_ids"]], dtype=torch.long, device=bank.device)
            data = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
            first = 1+i*(PROMPT+CAP)
            lane = _Exchange()
            req, adapter = open_fixed_runner_request(runner, data, request_id=rid, q=256,
                seed=entry["seed"], cap=CAP, slots=tuple(range(first, first+PROMPT+CAP)), exchange=lane, dynamic=True)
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
            if reuse_cohort:
                canvas_tags = bank._canvas.copy()
                encoder_tags = [tags.copy() for tags in bank._encoder]
                for layer, tags in zip(bank._slabs, encoder_tags, strict=True):
                    slots = torch.tensor(sorted(canvas_tags.keys() | tags.keys()),
                                         dtype=torch.long, device=bank.device)
                    resident.append((layer, slots, tuple(t.index_select(0, slots) for t in layer)))

            def execute(offers):
                if reuse_cohort:
                    bank._canvas = canvas_tags.copy()
                    bank._encoder = [tags.copy() for tags in encoder_tags]
                    for layer, slots, snapshot in resident:
                        for output, saved in zip(layer, snapshot, strict=True):
                            output.index_copy_(0, slots, saved)
                else:
                    restore_shadow(bank, shadow)
                peers = [fork_live(item) for item in live]
                timer.stream.synchronize()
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

            yield execute
    finally:
        timer.stream.synchronize()
        for i,(req,adapter,_) in enumerate(live):
            first = 1+i*(PROMPT+CAP)
            bank.release_request(adapter.rid, first, first+PROMPT+CAP)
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


def profile_group(args, cases, prompts, config_hash, open_case, raw, resources):
    import torch
    from bdlm_serving.runtime.mixedq_budget_input import InvalidBudgetVector

    execute = None
    for case in cases:
        n, total, offers = case["target_n"], case["target_S"], case["q_offers"]
        base = dict(case, config_hash=config_hash, model_id=args.model, run_id=args.out.name,
                    seed=args.seed, context=f"prompt{PROMPT}", phase=case["target_phase"])
        if total > args.profile_row_limit:
            emit(raw, dict(base, status="precheck_capacity",
                           reason=f"registered profiling row envelope {args.profile_row_limit}"))
            continue
        inputs = prompts[case["split"]][:n]
        anchor = "settled-head" if args.settle_gemma_head else "first-warm-head"
        state_ids = [f'{r["prompt_sha256"]}:{anchor}:n{n}' for r in inputs]
        case_start = perf_counter()
        try:
            if execute is None:
                execute = resources.enter_context(open_case(inputs))
                print(args.model, "anchor", case["split"], n, round(perf_counter()-case_start, 3), flush=True)
            for i in range(args.warmup+args.repeats):
                result = execute(offers)
                actual = result["actual_q"]
                if (len(actual) != n or any(not 0 < r <= q for r,q in zip(actual,offers,strict=True))
                        or result["S_phys"] != sum(actual)):
                    raise RuntimeError("real decoder output differs from the registered budget or row count")
                result["T_fwd_ms"] = result.pop("forward_cuda_ms")
                result["T_iter_ms"] = result.pop("iteration_wall_ms")
                row = dict(base, **{k:v for k,v in result.items() if k != "phase"})
                row["phase"] = result["phase"]
                emit(raw, dict(row, state_ids=state_ids, repeat_id=i, warmup=i<args.warmup,
                         n_active=n, n_executed=len(actual), prompt_len=[PROMPT]*n, S_nom=total, S=sum(actual),
                         physical_f=1, q_histogram=sorted((q,actual.count(q)) for q in set(actual)),
                         service_eligible=n <= VERIFIED_SERVICE_N[args.model] and row["phase"] in {"head","joint"},
                         full_offer=actual==offers, semantic_check="pass", status="measured"))
                if args.high_load_abort_ms and total >= 4096 and row["T_iter_ms"] > args.high_load_abort_ms:
                    emit(raw, dict(base, observed_S=sum(actual), observed_phase=row["phase"],
                                   status="discontinuity",
                                   reason=f'one wave took {row["T_iter_ms"]:.3f} ms, over the high-load stop limit'))
                    break
        except (torch.OutOfMemoryError, IllegalState, InvalidBudgetVector) as exc:
            status = "oom" if isinstance(exc, torch.OutOfMemoryError) else "illegal_state"
            emit(raw, dict(base, status=status, reason=str(exc)))
            if status == "oom":
                resources.close()
                execute = None
                torch.cuda.empty_cache()
        except Exception as exc:
            emit(raw, dict(base, status="measurement_failure", reason=f"{type(exc).__name__}: {exc}"))
            raise
        print(args.model, case["case_id"], n, total, round(perf_counter()-case_start, 3), flush=True)


def run(args):
    import torch
    from importlib.metadata import version
    from tools import mixedq_llada_runner as srt

    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("requires one authorized H800 through the GPU holder guard")
    if os.environ.get("SGLANG_MOE_CONFIG_DIR"):
        raise ValueError("TimeDB uses the pinned SGLang default expert tiles")
    cases = shape_manifest(args.model, args.suite, args.seed, args.dense)
    if args.requests:
        cases = [c for c in cases if c["target_n"] in args.requests]
        if not cases:
            raise ValueError("no cases have the requested concurrency")
    if args.input_manifest:
        prompts = read_fixed_inputs(args.input_manifest, cases)
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
        prompts = fixed_inputs(tokenizer, args.model, args.seed)
    runtime = dict(model=args.model, checkpoint_config=fingerprint(json.loads((args.checkpoint/"config.json").read_text())),
                   upstream=srt.PIN, project_sources=args.project_sources, GPU=str(torch.cuda.get_device_properties(0).uuid),
                   cuda=torch.version.cuda, torch=str(torch.__version__), flashinfer=version("flashinfer-python"),
                   transformers=version("transformers"), device=torch.cuda.get_device_name(), tp=1, eager=True,
                   dtype="bf16", runtime_row_limit=ROW_LIMIT, conditioning="native",
                   decoder_attention="flashinfer_fa2", full="sglang_triton" if args.model=="gemma" else None,
                   experts="sglang_fused_tanh" if args.model=="gemma" else "sglang_FusedMoE",
                   prompt_length=PROMPT, cap=CAP, snapshot="separate-fixed-warm-head-v1",
                   gemma_settled_head=args.settle_gemma_head if args.model=="gemma" else None,
                   gemma_reused_resident_snapshot=args.reuse_cohort if args.model=="gemma" else None,
                   gemma_prepare_batch=args.prepare_batch or None,
                   allocator=os.environ.get("PYTORCH_ALLOC_CONF"),
                   gemma_logit_storage="shared" if args.model=="gemma" else None,
                   gemma_preparation="reuse_canonical_and_share_encoder" if args.model=="gemma" else None)
    config_hash = fingerprint(runtime)
    args.out.mkdir()
    (args.out/"environment.json").write_text(json.dumps(dict(config=runtime, config_hash=config_hash,
                  seed=args.seed, warmup=args.warmup, repeats=args.repeats,
                  profile_row_limit=args.profile_row_limit, high_load_abort_ms=args.high_load_abort_ms), indent=2)+"\n")
    with (args.out/"input_manifest.jsonl").open("x") as outfile:
        for prompt in prompts["train"]+prompts["holdout"]:
            emit(outfile, prompt)
    with (args.out/"shape_manifest.jsonl").open("x") as outfile:
        for case in cases:
            emit(outfile, case)
    with torch.inference_mode(), (args.out/"raw_iterations.jsonl").open("x") as raw:
        if args.model == "llada21":
            config, _ = srt.check_checkpoint(args.checkpoint, srt.ROOT/"benchmarks/checkpoints/llada21.json")
            args.benchmark = False
            limit = max(c["target_n"] for c in cases)

            def exercise(runner, config, _, bind):
                profile_cases(args, cases, prompts, config_hash,
                              lambda p: llada_case(runner, config, bind, p), raw)

            srt.run(args, config, {}, srt.check_checkout(args.checkout, require_transport=True),
                    exercise_loaded=exercise, max_tokens=limit*(PROMPT+CAP)+32, max_requests=limit)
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
                validate_expert_backend(bank.model, "sglang_fused_tanh")
                install_expert_groups(bank.model)
                profile_cases(args, cases, prompts, config_hash,
                              lambda p: gemma_case(runner, p, settle_head=args.settle_gemma_head,
                                                   reuse_cohort=args.reuse_cohort,
                                                   prepare_batch=args.prepare_batch), raw)
    (args.out/"terminal.json").write_text(json.dumps(dict(status="complete",config_hash=config_hash))+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=TIERS)
    p.add_argument("--suite", choices=("smoke", "grid", "actions"), default="smoke")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--settle-gemma-head", action="store_true",
                   help="separate Gemma cohort that pays head debt below Q32 before taking the snapshot")
    p.add_argument("--reuse-cohort", action="store_true",
                   help="restore only Gemma's resident rows and reuse the same snapshot across grants")
    p.add_argument("--preview", action="store_true", help="print the deterministic target grid without launching CUDA")
    p.add_argument("--input-manifest", type=Path, help="replay the exact registered token IDs and sampler seeds")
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
                   help="end a shape after one slow wave at a registered Q of at least 4096")
    args = p.parse_args()
    if not 0 < args.profile_row_limit <= ROW_LIMIT or min(args.high_load_abort_ms, args.prepare_batch) < 0:
        p.error("invalid profiling safety envelope")
    if (args.settle_gemma_head or args.reuse_cohort or args.prepare_batch) and args.model != "gemma":
        p.error("these cohort options are only supported for Gemma")
    if args.preview:
        print(json.dumps(shape_manifest(args.model, args.suite, args.seed, args.dense), indent=2))
    else:
        if not all((args.checkpoint,args.checkout,args.out,args.project_sources)) or min(args.warmup,args.repeats)<1:
            p.error("GPU profiling requires checkpoint, checkout, out, source fingerprint and positive repeats")
        run(args)


if __name__ == "__main__":
    main()

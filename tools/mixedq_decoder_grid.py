"""Compare uniform and mixed-Q full decoder calls on fixed resident snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from itertools import chain
from pathlib import Path
from statistics import mean, median, pstdev

from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, TailState, WriteSlot, build_plan,
)


def workload(width, suite):
    """A fixed geometry grid. A full successor increases work and stays unpaired."""
    ns = {"short": (4, 16, 32, 64, 128) if width == 32 else (4, 8, 12, 16, 24, 32),
          "near": (384, 512, 576, 640) if width == 32 else (24, 32, 40)}[suite]
    for n in ns:
        un = (width//2,) * n
        broad = (width, width//2, width//4, width//4) * (n//4)
        # Same total Q, a single big row group in a nearly uniform batch.
        skew = (width, width//4, width//4) + (width//2,) * (n-3)
        yield f"n{n}", {"uniform": un, "mixed": broad, "one_big": skew}
    if suite == "short":
        yield "five_tiers", {"mixed_2b": (width//8, width//4, width//2, width, 2*width)}
        yield "dual4", {"uniform_2b": (2*width,) * 4}
    else:
        total = 8 * width if width == 32 else 4 * width
        yield "cross_n", {f"n{total//q}_q{q}": (q,) * (total//q)
                          for q in (width, width//2, width//4, width//8)}
        draws = 80 if width == 32 else 8
        yield "near_five_tiers", {"mixed_2b": (width//8, width//4, width//2, width, 2*width) * draws}


def slots_positions(q, width, prefix, request_index):
    positions = sorted(prefix + (5*j+3+7*request_index) % width for j in range(min(q, width)))
    if q == 2*width:
        positions.extend(range(prefix+width, prefix+2*width))
    return tuple(positions)


def plan_for(qs, prefixes, slots, width, *, first=0, max_rows=8192):
    if not len(qs) == len(prefixes) == len(slots):
        raise ValueError("each request must own a prefix and a resident slab")
    gemma = width == 256
    if gemma:
        from bdlm_serving.runtime.mixedq_gemma import (
            GemmaReceipt, GemmaRequestReceipt, build_plan as gemma_plan,
        )

    reqs = []
    for i, (q, prefix, physical) in enumerate(zip(qs, prefixes, slots), first):
        dual = q == 2*width
        stop = prefix+width*(2 if dual else 1)
        pos = slots_positions(q, width, prefix, i)
        reqs.append((GemmaRequestReceipt if gemma else RequestReceipt)(
            request_id=f"grid-{i}", requested_q=q, query_positions=pos, block_start=prefix,
            prefix_end=prefix, head_end=prefix+width, kv_epoch=1,
            tail_state=TailState.OPEN if dual else TailState.CLOSED,
            tail_end=stop if dual else None,
            writes=tuple(WriteSlot(p, physical[p]) for p in pos),
            resident=tuple(ResidentSlot(p, physical[p], 1, read_only=p < prefix) for p in range(stop)),
        ))
    if gemma:
        return gemma_plan(GemmaReceipt(tuple(reqs), max_query_rows=max_rows))
    return build_plan(MixedQReceipt(tuple(reqs), max_query_rows=max_rows))


def geometry(plan, qs, width):
    if width == 32:
        groups = {"decoder": [(g.request_id, g.kind, len(g.query_positions), g.read.slots)
                              for g in plan.groups]}
    else:
        groups = {}
        for name in ("sliding_attention", "full_attention"):
            groups[name] = [(g.request_id, g.kind, len(g.query_positions),
                             next(r.visible_slots for r in g.layer_reads if r.layer_type == name))
                            for g in plan.groups]
    sizes = {name: [(rid, kind, n, len(s)) for rid, kind, n, s in rows] for name, rows in groups.items()}
    if any(sum(n for _, _, n, _ in rows) != sum(qs) for rows in sizes.values()):
        raise RuntimeError("physical groups did not reconcile with the full decoder rows")
    work = {name: dict(qk_pairs_per_head=sum(n*k for _, _, n, k in sizes[name]),
                       unique_slots=len(set(chain.from_iterable(s for _, _, _, s in rows))))
            for name, rows in groups.items()}
    layout = {name: [(rid, kind, s) for rid, kind, _, s in rows] for name, rows in groups.items()}
    record = dict(n=len(qs), actual_q=qs, S=sum(qs), work=work, groups=sizes)
    return record, layout


def require_match(work, *, cross_n=False):
    if cross_n:
        rows = [rec for rec, _ in work.values()]
        q_work = {(r["S"], tuple(w["qk_pairs_per_head"] for w in r["work"].values())) for r in rows}
        if len(q_work) != 1 or len({r["n"] for r in rows}) != len(rows):
            raise ValueError("cross-n comparison needs one fixed total Q and visible QK work")
        return "cross_n"
    if "uniform" not in work:
        return "unmatched"
    base, layout = work["uniform"]
    for shape, (record, observed) in work.items():
        for key in ("n", "S", "work"):
            if record[key] != base[key] or observed != layout:
                raise ValueError(f"{shape} is not matched by actual Q and physical visible KV")
    return "strict"


def metrics(samples):
    return dict(median_ms=median(samples), p95_ms=sorted(samples)[math.ceil(.95*len(samples))-1],
                mean_ms=mean(samples), std_ms=pstdev(samples))


def time_cell(arms, *, rounds, warmup, repeats, seed):
    import torch

    rng = random.Random(seed)
    stream = torch.cuda.current_stream()
    samples = {a: [] for a in arms}
    for _ in range(rounds):
        order = list(arms)
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(len(arms)*repeats)]
        for begin, end in events:
            begin.record(stream)
            end.record(stream)
        stream.synchronize()
        seen = []
        for rep in range(warmup+repeats):
            rng.shuffle(order)
            for arm in order:
                restore, invoke = arms[arm]
                restore()
                if rep < warmup:
                    invoke()
                else:
                    begin, end = events[len(seen)]
                    begin.record(stream)
                    invoke()
                    end.record(stream)
                    seen.append((arm, begin, end))
        stream.synchronize()
        for arm, begin, end in seen:
            elapsed = begin.elapsed_time(end)
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise RuntimeError("invalid full decoder event duration")
            samples[arm].append(elapsed)
    return samples


def bench(fixture, width, routes, args, report, out):
    import torch

    for name, shapes in workload(width, args.suite):
        if args.only and name not in args.only:
            continue
        plans = {kind: plan_for(qs, fixture.prefixes[:len(qs)], fixture.slots[:len(qs)], width,
                                max_rows=args.max_rows)
                 for kind, qs in shapes.items()}
        work = {kind: geometry(plans[kind], qs, width) for kind, qs in shapes.items()}
        status = require_match(work, cross_n=name == "cross_n")
        records, arms, fingerprints = {}, {}, {}
        for route in routes:
            for kind, qs in shapes.items():
                label = (route, kind)
                key = "/".join(label)
                record = records[key] = {}
                start = time.perf_counter()
                try:
                    restore, forward = fixture.prepare(plans[kind], qs, route)
                    torch.cuda.synchronize()
                    record["prepare_wall_ms"] = (time.perf_counter()-start)*1000
                    restore()
                    logits = forward(return_logits=True)
                    if logits.ndim != 2 or logits.shape[0] != sum(qs) or not all(
                            torch.isfinite(x).all().item() for x in logits.split(64)):
                        raise RuntimeError("incomplete or nonfinite decoder output")
                    best = logits.argmax(dim=-1).cpu()
                    del logits
                    first = fingerprints.setdefault(kind, best)
                    record.update(status="eligible", top1_different_from_first_route=(first != best).sum().item())
                    arms[label] = (restore, forward)
                except torch.OutOfMemoryError as exc:
                    record.update(status="oom", error=str(exc))
                    torch.cuda.empty_cache()
                except ValueError as exc:
                    record.update(status="unsupported", error=str(exc))
        if arms:
            samples = time_cell(arms, rounds=args.rounds, warmup=args.warmup, repeats=args.repeats, seed=args.seed)
            for (route, kind), ms in samples.items():
                record = records[f"{route}/{kind}"]
                record.update(status="measured", samples_ms=ms, **metrics(ms))
                uniform = samples.get((route, "uniform"))
                if uniform is not None and status == "strict" and kind != "uniform":
                    record["paired_median_mixed_over_uniform"] = median(m/u for m, u in zip(ms, uniform))
            anchors = [median(ms) for (_, kind), ms in samples.items() if kind == "uniform"]
            if status == "strict" and anchors:
                best_uniform = min(anchors)
                for record in records.values():
                    if record["status"] == "measured":
                        record["over_fastest_uniform"] = record["median_ms"] / best_uniform
        row = dict(report, case=name, match=status, geometry={k: v[0] for k, v in work.items()}, arms=records,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=out, flush=True)
        print(name, {k: round(v["median_ms"], 3) for k, v in records.items() if v["status"] == "measured"},
              flush=True)


def token(i, p, vocab):
    return 257 + (7919*i + 104729*p) % (vocab - 512)


class LLaDAFixture:
    def __init__(self, runner, config, bind, prefix, count):
        import torch

        from tools.mixedq_llada_runner import make_batch

        self.runner, self.bind, self.make_batch = runner, bind, make_batch
        self.vocab = config["vocab_size"]
        self.requests = runner.req_to_token_pool.alloc(count)
        self.physical = runner.token_to_kv_pool_allocator.alloc(count*(prefix+64))
        if self.requests is None or self.physical is None:
            raise RuntimeError("cannot allocate distinct resident fixture slots")
        self.prefixes = (prefix,) * count
        self.slots = self.physical.view(count, prefix+64).tolist()
        self.buffers = [t for l in range(config["num_hidden_layers"]) for t in runner.token_to_kv_pool.get_kv_buffer(l)]
        for r, slots in zip(self.requests, self.physical.view(count,prefix+64), strict=True):
            runner.req_to_token_pool.write((r, slice(0, prefix+64)), slots.int())
        for start in range(0, prefix+64, 32):
            for i in range(0, count, 32):
                n = min(32, count-i)
                pos = tuple(range(start, start+32))
                batch = make_batch(runner, self.requests[i:i+n],
                                   [token(j,p,self.vocab) for j in range(i,i+n) for p in pos],
                                   pos*n, [self.slots[j][p] for j in range(i,i+n) for p in pos], [32]*n,
                                   seq_lens=[start+32]*n, prefix_lens=[start]*n)
                result, graph = runner.forward(batch)
                if graph or result.full_logits.shape[0] != n*32:
                    raise RuntimeError("native fixture did not seed each absolute block")
                del result
            if start % 256 == 0:
                print("seed block", start+32, "of", prefix+64, flush=True)
        self.suffix = self.physical.view(count, prefix+64)[:, prefix:].flatten()
        self.seed = tuple(t.index_select(0, self.suffix) for t in self.buffers)
        torch.cuda.synchronize()

    def prepare(self, plan, qs, route):
        import torch

        runner = self.runner
        p = self.prefixes[0]
        source = [i*64+x-p for i,r in enumerate(plan.receipt.requests) for x in r.query_positions]
        batch = self.make_batch(runner, self.requests[:len(qs)],
                                [token(i,x,self.vocab) for i,r in enumerate(plan.receipt.requests) for x in r.query_positions],
                                plan.request_order_positions, plan.restore_request_order(plan.writes.slots), qs,
                                seq_lens=[p+(64 if q==64 else 32) for q in qs],
                                prefix_lens=[p+(64 if q==64 else 32)-q for q in qs])
        self.bind(batch, plan, route)
        indices = torch.tensor(source, device=runner.device)

        def restore():
            for buf, seed in zip(self.buffers, self.seed, strict=True):
                buf.index_copy_(0, batch.out_cache_loc, seed.index_select(0, indices))

        def forward(return_logits=False):
            value, graph = runner.forward(batch)
            if graph or value.full_logits.shape[0] != sum(qs):
                raise RuntimeError("LLaDA did not produce exactly the physical Q rows")
            if return_logits:
                return value.full_logits

        return restore, forward

    def close(self):
        self.runner.token_to_kv_pool_allocator.free(self.physical)
        self.runner.req_to_token_pool.free(self.requests)


def run_llada(args, count, report, out):
    from tools.mixedq_llada_runner import ROOT, check_checkpoint, check_checkout, run

    def exercise(runner, config, receipt, bind):
        fixture = LLaDAFixture(runner, config, bind, args.prefix, count)
        try:
            bench(fixture, 32, ("flashinfer_fa2","sgl_fa3"), args, receipt, out)
        finally:
            fixture.close()

    config, checkpoint = check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    report.update(checkpoint)
    args.benchmark = False
    args.sglang_checkout = args.checkout
    run(args, config, report, check_checkout(args.checkout), exercise_loaded=exercise,
        max_tokens=count*(args.prefix+64)+32, max_requests=count)


class GemmaFixture:
    def __init__(self, runner, prefix, count):
        import torch

        from integrations.sglang.gemma_expert_groups import install_expert_groups
        from integrations.sglang.gemma_runner import GemmaForwardPayload, make_forward_batch

        self.runner = runner
        self.model = runner.model.hf_model
        self.bank = runner.model._packed_decoder
        self.vocab = self.model.config.text_config.vocab_size
        self.prefixes = (prefix,) * count
        length = prefix+512
        self.slots = [range(i*length, (i+1)*length) for i in range(count)]
        self.bank._reserve(count*length)
        install_expert_groups(self.model)
        for start in range(0, count, 2):
            end = min(start+2, count)
            qs = (512,) * (end-start)
            plan = plan_for(qs, self.prefixes[start:end], self.slots[start:end], 256, first=start)
            caches = {}
            for i in range(start, end):
                ids = torch.tensor([[self.token(i, p) for p in range(prefix)]], device=self.model.device)
                caches[f"grid-{i}"] = runner.model.encode_text(ids)
            self.call(make_forward_batch(GemmaForwardPayload(plan, caches), self.inputs(plan)), qs)
            if start % 8 == 0:
                print("seed requests", end, "of", count, flush=True)
        suffix = torch.tensor([s for slab in self.slots for s in slab[prefix:]], device=self.model.device)
        self.buffers = tuple(t for pair in self.bank._slabs for t in pair)
        self.seed = tuple(t.index_select(0, suffix) for t in self.buffers)
        torch.cuda.synchronize()

    @staticmethod
    def token(i, p):
        return 1024 + (7919*i + 104729*p) % 3072

    def inputs(self, plan):
        import torch

        return torch.tensor([self.token(int(rid.removeprefix("grid-")), p)
                             for rid, p in zip(plan.flat_request_ids, plan.flat_positions, strict=True)],
                            device=self.model.device)

    def call(self, batch, qs, *, return_logits=False):
        from integrations.sglang.gemma_expert_groups import expert_groups

        sizes = tuple((256, 256) if q == 512 else (q,) for q in qs)
        with expert_groups(self.model, sizes):
            result, graph = self.runner.forward(batch, skip_attn_backend_init=True)
        if graph or result.full_logits.shape != (sum(qs), self.vocab):
            raise RuntimeError("Gemma did not produce exactly the physical Q rows")
        if return_logits:
            return result.full_logits

    def prepare(self, plan, qs, route):
        import torch

        from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
        from integrations.sglang.gemma_runner import GemmaForwardPayload, make_forward_batch

        sliding, full = route.split("+")
        selected = GemmaAttentionRoute(sliding, full)
        dst = torch.tensor(plan.writes.slots, device=self.model.device)
        src = torch.tensor([int(rid.removeprefix("grid-"))*512 + p-self.prefixes[0]
                            for rid, p in zip(plan.writes.request_ids, plan.writes.positions, strict=True)],
                           device=self.model.device)
        batch = make_forward_batch(GemmaForwardPayload(plan, {}), self.inputs(plan))

        def restore():
            for buf, seed in zip(self.buffers, self.seed, strict=True):
                buf.index_copy_(0, dst, seed.index_select(0, src))

        def forward(return_logits=False):
            self.bank.route = selected
            return self.call(batch, qs, return_logits=return_logits)

        return restore, forward


def run_gemma(args, count, report, out):
    import torch

    from integrations.sglang.gemma_entry import HF_VERSION, SRT_PIN
    from integrations.sglang.gemma_runner import open_gemma_runner
    from integrations.sglang.gemma_runner_probe import check_environment
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute

    check_environment(args.checkpoint, args.checkout)
    if torch.cuda.device_count() != 1 or "H800" not in torch.cuda.get_device_name():
        raise RuntimeError("select one authorized H800")
    report.update(sglang_sha=SRT_PIN, torch=str(torch.__version__), transformers=HF_VERSION,
                  gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
                  checkpoint_config_sha256=hashlib.sha256((args.checkpoint/"config.json").read_bytes()).hexdigest())
    routes = tuple(f"{a}+{b}" for a in ("flashinfer_fa2", "sgl_fa3")
                   for b in ("sglang_triton", "optimus_native_ragged_paged"))
    with open_gemma_runner(args.checkpoint, route=GemmaAttentionRoute("flashinfer_fa2")) as runner:
        with torch.inference_mode():
            fixture = GemmaFixture(runner, args.prefix, count)
            bench(fixture, 256, routes, args, report, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("llada21", "gemma"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--suite", choices=("short", "near"), default="short")
    p.add_argument("--only", nargs="+")
    p.add_argument("--max-rows", type=int, default=8192, help="explicit planner validation limit for this benchmark")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261202)
    args = p.parse_args()
    if args.prefix < 32 or args.prefix % 32 or min(args.rounds,args.warmup,args.repeats,args.max_rows) < 1:
        p.error("aligned positive prefix and positive timing repetitions required")
    width = 32 if args.model == "llada21" else 256
    cases = dict(workload(width, args.suite))
    if args.only and set(args.only) - cases.keys():
        p.error("unregistered case name")
    count = max(len(qs) for key, shapes in cases.items() if not args.only or key in args.only for qs in shapes.values())
    report = dict(model=args.model, B=width, prefix=args.prefix, graph="eager", scope="full_decoder",
                  suite=args.suite, warmup=args.warmup, rounds=args.rounds, repeats=args.repeats,
                  seed=args.seed, max_rows=args.max_rows)
    with args.out.open("x") as out:
        try:
            if args.model == "llada21":
                run_llada(args, count, report, out)
            else:
                run_gemma(args, count, report, out)
        except Exception as exc:
            print(json.dumps(dict(report, status="failed", error_type=type(exc).__name__, error=str(exc))),
                  file=out, flush=True)
            raise


if __name__ == "__main__":
    main()

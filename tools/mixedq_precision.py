"""One-load H800 precision diagnosis; interventions never enter serving code."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from statistics import median

from tools.mixedq_llada_runner import (
    BLOCK, ROOT, SCREEN_LIMITS, check_checkpoint, check_checkout, compare,
    forward_outputs, make_batch, make_plan, passes_screen, run,
)
from tools.mixedq_runner_pairs import CANDIDATES, package_versions


@contextmanager
def trace(runner, storage, override=None, rows=None):
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.models.llada2 import LLaDA2MoeSparseMoeBlock

    hooks = []

    def attn(i):
        def capture(_mod, inputs, output):
            storage["attn", i] = output.detach().clone()
            storage["q", i] = inputs[0].detach().clone()
        return capture

    def route(i):
        def capture(_mod, inputs, out):
            storage["route", i] = out.topk_ids.detach().clone()
            storage["weights", i] = out.topk_weights.detach().clone()
            if override is not None:
                return out._replace(topk_ids=override["route", i][rows],
                                    topk_weights=override["weights", i][rows])
        return capture

    try:
        for mod in runner.model.modules():
            if isinstance(mod, RadixAttention):
                hooks.append(mod.register_forward_hook(attn(mod.layer_id)))
            elif isinstance(mod, LLaDA2MoeSparseMoeBlock):
                hooks.append(mod.topk.register_forward_hook(route(mod.layer_id)))
        yield
    finally:
        for hook in hooks:
            hook.remove()


def metrics(out, base, rows):
    h, logits = out
    bh, bl = (x[rows] for x in base)
    hidden, logit = compare(h, bh), compare(logits, bl)
    return dict(hidden=hidden, logits=logit, native_argmax_different=int(
        (logits.argmax(1) != bl.argmax(1)).sum()), rows=len(rows),
        passes=passes_screen(hidden, logit))


def layer_deltas(current, ref, rows):
    results = []
    for i in sorted(i for label, i in current if label == "attn"):
        d = dict(layer=i)
        for tag in ("q", "attn"):
            a = current[tag, i].reshape(len(rows), -1).float()
            b = ref[tag, i][rows].reshape_as(a).float()
            d[f"{tag}_max_rel_l2"] = ((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-12)).max().item()
        if ("route", i) in current:
            a, b = current["route", i], ref["route", i][rows]
            d["rows_with_different_experts"] = int(
                a.sort(1).values.ne(b.sort(1).values).any(1).sum())
        results.append(d)
    return results


def exercise(runner, config, report, bind, *, mode="precision", directory=None):
    import torch

    pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    cache = [t for layer in range(config["num_hidden_layers"])
             for t in runner.token_to_kv_pool.get_kv_buffer(layer)]
    report.update(screen_limits=SCREEN_LIMITS, versions=package_versions(), cases=[])
    for fixture, shift, qs in (
        ("pair", 0, (8, 16)), ("uniform", 0, (16,)*4),
        ("mixed", 0, (32, 16, 8, 8)), ("mixed_second_input", 1009, (32, 16, 8, 8)),
    ):
        n = len(qs)
        full = (BLOCK,) * n
        req = pool.alloc(n)
        if req is None:
            raise RuntimeError("request pool exhausted")
        allocation = None
        try:
            # The original Optimus kernel addresses physical pages, not token slots.
            # Reserve extra owned slots for alignment; every backend sees the same slots.
            align = (mode == "optimus")
            allocation = allocator.alloc(n * BLOCK + (BLOCK-1 if align else 0))
            if allocation is None:
                raise RuntimeError("KV pool exhausted")
            if align:
                start = (-int(allocation[0])) % BLOCK
                physical = allocation[start:start+n*BLOCK]
                if physical.tolist() != list(range(int(physical[0]), int(physical[0])+n*BLOCK)):
                    raise RuntimeError("aligned contiguous fixture allocation unavailable")
            else:
                physical = allocation
            slots = physical.view(n, BLOCK)
            for r, addresses in zip(req, slots):
                pool.write((r, slice(0, BLOCK)), addresses.int())
            ids = [257 + shift + 128*i + p for i in range(n) for p in range(BLOCK)]

            def forward(budgets, backend, seed_kv=None, replay=None, timed=False):
                plan, _, rows = make_plan(budgets, slots.tolist(), group_order=None)
                batch = make_batch(runner, req, [ids[i] for i in rows],
                                   plan.request_order_positions,
                                   plan.restore_request_order(plan.writes.slots), budgets)
                if backend is not None:
                    bind(batch, plan, backend)
                for j, t in enumerate(cache):
                    if seed_kv is not None:
                        t.index_copy_(0, physical, seed_kv[j])
                    t.index_fill_(0, batch.out_cache_loc, float("nan"))
                observed = {}
                with trace(runner, observed, replay, rows):
                    out = forward_outputs(runner, batch, config)
                if timed:
                    selected = [t[batch.out_cache_loc] for t in cache]
                    pairs = []
                    for trial in range(16):
                        # Repeat the same state, excluding diagnostic hooks and restores.
                        for t, val in zip(cache, selected):
                            t.index_copy_(0, batch.out_cache_loc, val)
                        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        begin.record()
                        runner.forward(batch)
                        end.record()
                        if trial >= 4:
                            pairs.append((begin, end))
                    torch.cuda.synchronize()
                    observed["time_ms"] = median(a.elapsed_time(b) for a, b in pairs)
                return out, observed, rows

            def snapshot():
                return [t[physical] for t in cache]

            native, native_trace, full_rows = forward(full, None)
            native_kv = snapshot()
            candidates = CANDIDATES
            if mode == "optimus":
                from bdlm_serving.runtime.mixedq_optimus import audit_optimus_source
                report["optimus_source"] = audit_optimus_source().as_dict()
                candidates = (*CANDIDATES, "optimus_native_ragged_paged")
            elif mode != "precision":
                receipt = directory / f"{fixture}-native-reference.pt"
                if mode == "reference":
                    # Reference tensors stay on the cluster, never in the git archive.
                    with receipt.open("xb") as f:
                        torch.save(native, f)
                    default = native
                else:
                    with receipt.open("rb") as f:
                        default = torch.load(f, map_location="cpu", weights_only=True)
                for name in (("sglang_triton",) if mode == "reference" else CANDIDATES):
                    print(mode, fixture, name, flush=True)
                    out, local, rows = forward(qs, name, native_kv, timed=name == "sglang_triton")
                    report["cases"].append(dict(
                        fixture=fixture, backend=name, q=qs,
                        full_vs_original=metrics(native, default, full_rows),
                        sparse_vs_original=metrics(out, default, rows),
                        sparse_vs_same_mode_native=metrics(out, native, rows),
                        forward_median_ms=local.get("time_ms"),
                    ))
                continue
            for name in candidates:
                print(f"{fixture}: {name}", flush=True)
                own, tr, all_rows = forward(full, name)
                own_kv = snapshot()
                x, xtr, rows = forward(qs, name, native_kv)
                y, _, _ = forward(qs, name, own_kv)
                record = dict(fixture=fixture, backend=name, q=qs,
                              full_vs_native=metrics(own, native, all_rows),
                              native_seed_sparse_vs_native=metrics(x, native, rows),
                              own_seed_sparse_vs_own=metrics(y, own, rows),
                              own_seed_sparse_vs_native=metrics(y, native, rows),
                              full_layer_deltas=layer_deltas(tr, native_trace, all_rows),
                              sparse_layer_deltas=layer_deltas(xtr, native_trace, rows))
                if fixture in ("mixed", "mixed_second_input"):
                    forced, _, _ = forward(qs, name, native_kv, native_trace)
                    record["native_seed_forced_native_routing_vs_native"] = metrics(
                        forced, native, rows)
                report["cases"].append(record)
        finally:
            if allocation is not None:
                allocator.free(allocation)
            pool.free(req)
    report["status"] = "diagnostic_complete"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sglang-checkout", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=("precision", "reference", "deterministic", "optimus"), default="precision")
    args = p.parse_args()
    args.benchmark = False
    args.deterministic = args.mode == "deterministic"
    config, report = check_checkpoint(args.checkpoint, ROOT / "benchmarks/checkpoints/llada21.json")
    expected = check_checkout(args.sglang_checkout)
    with args.out.open("x") as f:
        try:
            from functools import partial
            report["mode"] = args.mode
            if args.deterministic:
                report["batch_invariant_deepgemm"] = os.environ.get(
                    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM", "default")
            run(args, config, report, expected, exercise_loaded=partial(
                exercise, mode=args.mode, directory=args.out.parent),
                max_tokens=2048 if args.mode == "optimus" else 512, max_requests=4)
        except Exception as exc:
            report.update(status="diagnosis_failed", error=str(exc))
            raise
        finally:
            json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()

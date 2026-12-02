"""Paired CUDA event measurements using an already loaded LLaDA ModelRunner."""

import math
import random
import socket
from importlib.metadata import PackageNotFoundError, version
from statistics import median

from tools.mixedq_llada_runner import (
    BLOCK,
    GEOMETRY,
    SCREEN_LIMITS,
    compare,
    forward_outputs,
    make_batch,
    make_plan,
    passes_screen,
)

CANDIDATES = ("sglang_triton", "flashinfer_fa2", "flashinfer_unified", "sgl_fa3")
CASES = {"uniform": (16, 16, 16, 16), "mixed": (32, 16, 8, 8)}
N, S = 4, 64
WARMUP, REPEATS = 8, 30
ORDER_SEED = 4179
ROWS_PER_FIXTURE = N * BLOCK
FIXTURES = 1 + len(CANDIDATES) * len(CASES)
REQUEST_SLOTS = FIXTURES * N
KV_SLOTS = FIXTURES * ROWS_PER_FIXTURE


def rounds(backends, count, rng):
    """Interleave paired arms, balancing which shape runs first for each backend."""
    first = {backend: rng.randrange(2) for backend in backends}
    for step in range(count):
        order = list(backends)
        rng.shuffle(order)
        for backend in order:
            shapes = tuple(CASES)
            if (first[backend] + step) % 2:
                shapes = shapes[::-1]
            yield step, backend, shapes[0]
            yield step, backend, shapes[1]


def validate(runner, batch, config, plan):
    from sglang.srt.layers.radix_attention import RadixAttention

    if (
        batch.input_ids.numel() != S
        or batch.num_token_non_padded.item() != S
        or batch.num_token_non_padded_cpu != S
        or batch.extend_num_tokens != S
        or batch.extend_seq_lens.tolist() != [r.actual_q for r in plan.requests]
    ):
        raise RuntimeError("Expected exactly 64 non-padding rows")

    seen = {}

    def capture(layer, inputs):
        q, k, v, fb = inputs[:4]
        if fb is not batch or layer.layer_id in seen:
            raise RuntimeError("Unexpected batch or repeated attention layer")
        if any(t.shape[0] != S for t in (q, k, v)):
            raise RuntimeError(f"Layer {layer.layer_id} did not project {S} Q/K/V rows")
        seen[layer.layer_id] = q.shape[0]

    handles = []
    try:
        for layer in runner.model.modules():
            if isinstance(layer, RadixAttention):
                handles.append(layer.register_forward_pre_hook(capture))
        hidden, logits = forward_outputs(runner, batch, config)
    finally:
        for handle in handles:
            handle.remove()
    if set(seen) != set(range(config["num_hidden_layers"])):
        raise RuntimeError(f"Did not observe all expected attention layers: {seen}")
    return hidden, logits, len(seen)


def prepare_case(runner, config, bind, backend, qs, reqs, physical, tokens, cache, native, record,
                 *, speed_first=False):
    import torch

    slots = physical.reshape(N, BLOCK).tolist()
    plan, positions, selected = make_plan(qs, slots, group_order=None)
    if (
        tuple(r.actual_q for r in plan.requests) != qs
        or plan.group_qlens != qs
        or plan.actual_q != S
        or plan.group_read_slots != tuple(map(tuple, slots))
    ):
        raise RuntimeError("Receipt did not preserve matched Q and per-request K")
    record.update(positions=positions, planned_group_q=qs, kv_read_lengths=[BLOCK] * N)
    batch = make_batch(
        runner, reqs, [tokens[i] for i in selected], plan.request_order_positions,
        plan.restore_request_order(plan.writes.slots), qs,
    )
    record["stage"] = "bind"
    bound = bind(
        batch, plan, backend, hq=GEOMETRY[0], hkv=GEOMETRY[1], dim=GEOMETRY[2]
    )
    if bound is None or batch.bdlm_mixedq is not bound:
        raise RuntimeError("bind did not attach the prepared metadata")

    record["stage"] = "validation"
    untouched = sorted(set(range(ROWS_PER_FIXTURE)) - set(selected))
    unselected_slots = physical[untouched]
    write_slots = batch.out_cache_loc
    for buffer, seed in zip(cache, native["kv"]):
        buffer.index_copy_(0, physical, seed)
        buffer.index_fill_(0, write_slots, float("nan"))
    hidden, logits, layers = validate(runner, batch, config, plan)
    for buffer, seed in zip(cache, native["kv"]):
        if not torch.isfinite(buffer[write_slots]).all().item():
            raise RuntimeError("Selected KV was not completely rewritten")
        if not torch.equal(buffer[unselected_slots], seed[untouched]):
            raise RuntimeError("Unselected resident KV changed")
    record.update(
        actual_q=list(qs),
        non_padding_rows=S,
        attention_layers_checked=layers,
        hidden=compare(hidden, native["hidden"][selected]),
        full_logits=compare(logits, native["full_logits"][selected]),
    )
    record["numerical_reference"] = "SGLang native BF16 dense; not Transformers"
    record["passes_historical_screen"] = passes_screen(record["hidden"], record["full_logits"])
    record["argmax_different"] = (logits.argmax(-1) != native["full_logits"][selected].argmax(-1)).sum().item()
    if not speed_first and not record["passes_historical_screen"]:
        raise ValueError("Hidden/logits failed the native numerical screen")
    baseline = tuple(seed[selected] for seed in native["kv"])
    record.update(status="validated", stage="ready")
    return batch, baseline


def restore_selected(cache, batch, baseline):
    for buffer, rows in zip(cache, baseline):
        buffer.index_copy_(0, batch.out_cache_loc, rows)


def time_pairs(runner, batches, eligible, report, cache):
    import torch

    rng = random.Random(ORDER_SEED)
    warm_order = list(rounds(eligible, WARMUP, rng))
    measure_order = list(rounds(eligible, REPEATS, rng))
    stream = torch.cuda.current_stream()
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in measure_order
    ]
    # Events are lazily initialized; do that outside the measurements.
    for begin, end in pairs:
        begin.record(stream)
        end.record(stream)
    stream.synchronize()
    report.update(stage="warmup", warmup_order=warm_order)
    for step, backend, shape in warm_order:
        report["active_sample"] = [step, backend, shape]
        batch, baseline = batches[backend, shape]
        restore_selected(cache, batch, baseline)
        runner.forward(batch)
    stream.synchronize()

    report["stage"] = "timing"
    for (step, backend, shape), (begin, end) in zip(measure_order, pairs):
        report["active_sample"] = [step, backend, shape]
        batch, baseline = batches[backend, shape]
        restore_selected(cache, batch, baseline)
        begin.record(stream)
        output = runner.forward(batch)
        end.record(stream)
        del output
    stream.synchronize()
    report.pop("active_sample", None)

    summary = {b: {s: [] for s in CASES} for b in eligible}
    for (step, backend, shape), (begin, end) in zip(measure_order, pairs):
        ms = begin.elapsed_time(end)
        if not math.isfinite(ms) or ms <= 0:
            raise RuntimeError(f"Invalid CUDA event duration for {(step, backend, shape)}")
        report["samples"].append(dict(round=step, backend=backend, shape=shape, ms=ms))
        summary[backend][shape].append(ms)
    for backend, values in summary.items():
        medians = {s: median(values[s]) for s in CASES}
        report["summary"][backend] = dict(
            samples_per_shape=REPEATS,
            median_ms=medians,
            mixed_over_uniform=medians["mixed"] / medians["uniform"],
            median_paired_ratio=median(
                m / u for m, u in zip(values["mixed"], values["uniform"])
            ),
        )


def package_versions():
    versions = {}
    for name in ("sglang", "torch", "sgl-kernel", "triton", "flashinfer-python"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def exercise(runner, config, report, bind, *, speed_first=False):
    import torch

    report.update(
        stage="native_seed",
        n=N,
        S=S,
        K_per_request=BLOCK,
        cases=CASES,
        candidates=CANDIDATES,
        warmup_per_shape=WARMUP,
        measured_per_shape=REPEATS,
        order_seed=ORDER_SEED,
        event_scope="one eager ModelRunner.forward on the current CUDA stream",
        kv_state="native seed; selected slots restored before each trial, outside the events",
        screen_limits=SCREEN_LIMITS,
        screen_policy="archive_numerical_differences" if speed_first else "historical_gate",
        hostname=socket.gethostname(),
        cuda=torch.version.cuda,
        versions=package_versions(),
        validation={},
        samples=[],
        summary={},
    )
    req_pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    reqs = req_pool.alloc(REQUEST_SLOTS)
    if reqs is None:
        raise RuntimeError(f"Could not allocate {REQUEST_SLOTS} native request rows")
    physical = None
    try:
        physical = allocator.alloc(KV_SLOTS)
        if physical is None:
            raise RuntimeError(f"Could not allocate {KV_SLOTS} BF16 native KV slots")
        fixtures = physical.reshape(FIXTURES, ROWS_PER_FIXTURE)
        for req, addresses in zip(reqs, physical.reshape(REQUEST_SLOTS, BLOCK)):
            req_pool.write((req, slice(0, BLOCK)), addresses.to(torch.int32))

        tokens = [257 + i * 128 + p for i in range(N) for p in range(BLOCK)]
        seed = make_batch(
            runner, reqs[:N], tokens, list(range(BLOCK)) * N,
            fixtures[0].tolist(), [BLOCK] * N,
        )
        print("Benchmark: native B32 seed/reference forward for four requests", flush=True)
        from tools.mixedq_layer_oracle import observe_seed
        report["attention_replay_max_row_relative_l2"] = {}
        with observe_seed(runner, seed, report["attention_replay_max_row_relative_l2"], CANDIDATES):
            hidden, logits = forward_outputs(runner, seed, config)
        pool = runner.token_to_kv_pool
        cache = [t for i in range(config["num_hidden_layers"]) for t in pool.get_kv_buffer(i)]
        seed_kv = [t[fixtures[0]] for t in cache]
        if not all(torch.isfinite(t).all().item() for t in seed_kv):
            raise RuntimeError("Native seed did not populate finite KV")
        native = {"hidden": hidden, "full_logits": logits, "kv": seed_kv}
        report.update(stage="validation", native_seed_calls=1)

        batches = {}
        eligible = []
        for b, backend in enumerate(CANDIDATES):
            results = report["validation"][backend] = {}
            for s, (shape, qs) in enumerate(CASES.items()):
                i = 1 + b * len(CASES) + s
                record = results[shape] = dict(stage="receipt")
                print(f"Qualifying {backend}/{shape}: Q={qs}", flush=True)
                try:
                    batches[backend, shape] = prepare_case(
                        runner, config, bind, backend, qs, reqs[i * N:(i + 1) * N],
                        fixtures[i], tokens, cache, native, record, speed_first=speed_first,
                    )
                except Exception as exc:
                    record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                    print(f"  {record['stage']} failed: {exc}", flush=True)
            if all(r["status"] == "validated" for r in results.values()):
                eligible.append(backend)
        report["timed_backends"] = eligible
        if eligible:
            print(f"Timing {len(eligible)} pairs: {WARMUP} warmups and {REPEATS} samples per arm", flush=True)
            time_pairs(runner, batches, eligible, report, cache)
        report["stage"] = "finished"
        report["status"] = (
            "pass" if len(eligible) == len(CANDIDATES) else "partial" if eligible else "failed"
        )
    finally:
        if physical is not None:
            allocator.free(physical)
        req_pool.free(reqs)

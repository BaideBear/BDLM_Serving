"""Replay one LLaDA experts layer in the pinned SGLang or Optimus environment."""

import argparse
import hashlib
import json
import random
import statistics
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
from safetensors import safe_open


def layer_weights(checkpoint, layer, expert_count):
    base = f"model.layers.{layer}.mlp"
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {}

        def get(key):
            full = f"{base}.{key}"
            shard = index[full]
            if shard not in shards:
                shards[shard] = stack.enter_context(safe_open(checkpoint / shard, framework="pt"))
            return shards[shard].get_tensor(full)

        def matrix(proj):
            return torch.stack([get(f"experts.{e}.{proj}_proj.weight")
                                for e in range(expert_count)]).to("cuda", torch.bfloat16)

        w1 = torch.cat((matrix("gate"), matrix("up")), dim=1)
        return (w1, matrix("down"), get("gate.weight").to("cuda", torch.float32),
                get("gate.expert_bias").to("cuda", torch.float32))


def route(x, gate, bias, config):
    scores = torch.nn.functional.linear(x.float(), gate).sigmoid()
    groups = config["n_group"]
    grouped = (scores + bias).reshape(x.shape[0], groups, -1)
    group_ids = grouped.topk(2, dim=-1).values.sum(-1).topk(config["topk_group"]).indices
    selected = torch.zeros_like(grouped[:, :, 0], dtype=torch.bool).scatter_(1, group_ids, True)
    ids = grouped.masked_fill(~selected[:, :, None], -torch.inf).flatten(1).topk(
        config["num_experts_per_tok"]).indices
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(1, keepdim=True) + 1e-20) * config["routed_scaling_factor"]
    return weights.contiguous(), ids.contiguous()


def inputs(width, hidden, seed, scale):
    # Integer draws avoid relying on identical Gaussian implementations across Torch versions.
    generator = torch.Generator().manual_seed(seed)
    return (torch.randint(-1024, 1024, (width, hidden), generator=generator,
                          dtype=torch.int32).float() * (scale / 1024)).to("cuda", torch.bfloat16)


def fingerprint(*tensors):
    sha = hashlib.sha256()
    for tensor in tensors:
        sha.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return sha.hexdigest()


def sample(call, context, repeats, inner, order):
    by_arm = {key: [] for key in call}
    for key in call:
        with context(key):
            for _ in range(3):
                call[key]()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(repeats * len(call))]
    for _ in range(repeats):
        keys = list(call)
        order.shuffle(keys)
        for key in keys:
            begin, end = events.pop()
            with context(key):
                wall = time.perf_counter_ns()
                begin.record()
                for _ in range(inner):
                    call[key]()
                end.record()
                submit_ms = (time.perf_counter_ns() - wall) / (inner * 1e6)
                end.synchronize()
                wall_ms = (time.perf_counter_ns() - wall) / (inner * 1e6)
            by_arm[key].append((begin.elapsed_time(end) / inner, submit_ms, wall_ms))
    return by_arm


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("optimus", "sglang"), required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sglang-table", type=Path)
    p.add_argument("--widths", nargs="+", type=int, required=True)
    p.add_argument("--layer", type=int, default=1)
    p.add_argument("--seed", type=int, default=31415)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--repeats", type=int, default=12)
    p.add_argument("--inner", type=int, default=6)
    p.add_argument("--matrix", action="store_true", help="Try alternate native SGLang tile configs.")
    p.add_argument("--extended-tiles", action="store_true",
                   help="Try a bounded grid of existing Triton kernel configurations.")
    p.add_argument("--flashinfer-cutlass", action="store_true",
                   help="Also measure the unquantized FlashInfer CUTLASS experts.")
    p.add_argument("--flashinfer-cutedsl", action="store_true",
                   help="Measure deterministic SM90 BF16 CuTe DSL experts.")
    p.add_argument("--exchange", type=Path, required=True,
                   help="Optimus writes compact sampled outputs; SGLang verifies against them.")
    args = p.parse_args()
    if min(*args.widths, args.repeats, args.inner) < 1:
        p.error("widths and repeat counts must be positive")
    if args.backend == "sglang" and args.sglang_table is None:
        p.error("SGLang requires the active tile table")
    if args.flashinfer_cutlass and args.flashinfer_cutedsl:
        p.error("Use a separate FlashInfer environment for each candidate")
    config = json.loads((args.checkpoint / "config.json").read_text())
    if args.backend == "sglang":
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(
            model_path=str(args.checkpoint), trust_remote_code=True, dtype="bfloat16",
            attention_backend="flashinfer", disable_cuda_graph=True))
    e, k = config["num_experts"], config["num_experts_per_tok"]
    w1, w2, gate, bias = layer_weights(args.checkpoint, args.layer, e)
    if args.backend == "sglang" and args.flashinfer_cutedsl:
        import flashinfer
        from flashinfer.fused_moe.cute_dsl.sm90_fused_moe import cute_dsl_fused_moe_bf16
        from flashinfer.fused_moe.cute_dsl.sm90_contiguous_gather_grouped_gemm_act_fusion import (
            interleave_up_gate_sm90,
        )

        if torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("The BF16 CuTe DSL candidate requires an SM90 GPU")
        cutedsl_w1 = interleave_up_gate_sm90(w1)
    torch.backends.cuda.matmul.allow_tf32 = False
    order = random.Random(args.seed)
    for width in args.widths:
        x = inputs(width, config["hidden_size"], args.seed, args.scale)
        weights, ids64 = route(x, gate, bias, config)
        count = ids64.flatten().bincount(minlength=e).cpu().tolist()
        checksum = fingerprint(x, weights, ids64)
        result_path = args.exchange / f"{args.layer}-{args.seed}-{width}.pt"
        if args.backend == "optimus":
            from lmdeploy.pytorch.kernels.cuda.fused_moe import fused_moe

            call = {"frozen": lambda: fused_moe(x, w1, w2, weights, ids64, k, renormalize=False)}
            configs = {"frozen": None}

            def context(key):
                return nullcontext()

            reference = None
        else:
            from sglang.srt.layers.moe.fused_moe_triton import override_config
            from sglang.srt.layers.moe.fused_moe_triton.fused_moe import fused_experts
            from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
            from sglang.srt.layers.moe.topk import StandardTopKOutput

            active_reference = torch.load(result_path, map_location="cpu", weights_only=True)
            if active_reference["input_sha256"] != checksum:
                raise RuntimeError(f"Q={width}: inputs or top-k differed between runtimes")
            reference = active_reference["output"].float()
            table = {int(q): c for q, c in json.loads(args.sglang_table.read_text()).items()}
            anchor = min(table, key=lambda q: abs(q - width))
            tuned = dict(table[anchor])
            configs = {"active": tuned}
            if args.matrix:
                configs["default"] = None
                for m in (16, 32, 64):
                    if m != tuned["BLOCK_SIZE_M"]:
                        configs[f"m{m}"] = dict(tuned, BLOCK_SIZE_M=m)
            if args.extended_tiles:
                for n, tile_k, group, warps, stages in (
                    (64, 32, 1, 4, 4), (64, 128, 1, 4, 3), (64, 64, 8, 4, 3),
                    (128, 32, 8, 4, 4), (128, 64, 1, 4, 3), (128, 64, 8, 4, 3),
                    (128, 64, 32, 4, 3), (128, 64, 8, 8, 3), (128, 128, 8, 8, 3),
                    (256, 32, 1, 4, 3), (256, 64, 1, 8, 3),
                ):
                    candidate = dict(tuned, BLOCK_SIZE_N=n, BLOCK_SIZE_K=tile_k,
                                     GROUP_SIZE_M=group, num_warps=warps, num_stages=stages)
                    if candidate != tuned:
                        configs[f"n{n}-k{tile_k}-g{group}-w{warps}-s{stages}"] = candidate
            topk = StandardTopKOutput(weights, ids64.to(torch.int32), None)
            runner = MoeRunnerConfig(num_experts=e, num_local_experts=e, top_k=k, inplace=True)
            # The native in-place path is timed with a reusable input; refresh it on GPU
            # between invocations so every invocation sees identical states.
            scratch = torch.empty_like(x)

            def replay():
                scratch.copy_(x)
                return fused_experts(scratch, w1, w2, topk, runner)

            call = dict.fromkeys(configs, replay)
            call["input_copy_control"] = lambda: scratch.copy_(x)
            configs["input_copy_control"] = None
            if args.flashinfer_cutlass or args.flashinfer_cutedsl:
                out_of_place = MoeRunnerConfig(num_experts=e, num_local_experts=e, top_k=k,
                                               inplace=False)
                call["active_out_of_place"] = lambda: fused_experts(x, w1, w2, topk, out_of_place)
                configs["active_out_of_place"] = tuned
            if args.flashinfer_cutlass:
                from flashinfer.fused_moe import cutlass_fused_moe

                # The two unquantized SGLang backends load opposite FC1 half orders.
                cutlass_w1 = torch.cat(w1.chunk(2, dim=1)[::-1], dim=1)
                cutlass_out = torch.empty_like(x)

                def replay_cutlass():
                    result = cutlass_fused_moe(
                        input=x, token_selected_experts=topk.topk_ids,
                        token_final_scales=topk.topk_weights, fc1_expert_weights=cutlass_w1,
                        fc2_expert_weights=w2, output_dtype=x.dtype, quant_scales=None,
                        output=cutlass_out, tune_max_num_tokens=1 << (width - 1).bit_length(),
                    )
                    return result if isinstance(result, torch.Tensor) else result[0]

                call["flashinfer_cutlass"] = replay_cutlass
                configs["flashinfer_cutlass"] = None
            if args.flashinfer_cutedsl:
                cutedsl_out = torch.empty_like(x)

                def replay_cutedsl():
                    return cute_dsl_fused_moe_bf16(
                        x, topk.topk_ids, topk.topk_weights, cutedsl_w1, w2, e, k,
                        use_fused_finalize=False, moe_output=cutedsl_out,
                    )

                call["flashinfer_cutedsl"] = replay_cutedsl
                configs["flashinfer_cutedsl"] = None

            def context(key):
                conf = configs[key]
                return override_config(dict(conf)) if conf is not None else nullcontext()

        samples = sample(call, context, args.repeats, args.inner, order)
        variants = {}
        active_output = None
        for key, times in samples.items():
            row = {"cuda_ms": statistics.median(t[0] for t in times),
                   "submit_ms": statistics.median(t[1] for t in times),
                   "batch_sync_wall_ms": statistics.median(t[2] for t in times),
                   "samples": times, "config": configs[key]}
            variants[key] = row
            if key == "input_copy_control":
                continue
            with context(key):
                out = call[key]()[::max(1, width // 128), :256].cpu().float()
            row["finite"] = bool(torch.isfinite(out).all())
            if reference is None:
                torch.save({"input_sha256": checksum, "output": out}, result_path)
            else:
                diff = out - reference
                row["optimus_sample_max_abs"] = float(diff.abs().max())
                row["optimus_sample_rel_l2"] = float(diff.norm() / reference.norm().clamp_min(1e-20))
                if active_output is None:
                    active_output = out
                row["active_sample_max_abs"] = float((out - active_output).abs().max())
            if configs[key] is not None:
                m = configs[key]["BLOCK_SIZE_M"]
                row["aligned_rows"] = sum((n + m - 1) // m * m for n in count)
            if key == "flashinfer_cutedsl":
                candidate = call[key]().clone()
                row["full_repeat_equal"] = bool(torch.equal(candidate, call[key]()))
                with context("active_out_of_place"):
                    baseline = call["active_out_of_place"]().float()
                diff = candidate.float() - baseline
                row["full_finite"] = bool(torch.isfinite(candidate).all())
                row["full_max_abs_vs_active"] = float(diff.abs().max())
                row["full_rel_l2_vs_active"] = float(diff.norm() / baseline.norm().clamp_min(1e-20))
                row["flashinfer_version"] = flashinfer.__version__
        print(json.dumps(dict(backend=args.backend, width=width, layer=args.layer, seed=args.seed,
                              scale=args.scale, input_sha256=checksum, expert_histogram=count,
                              experts_used=sum(n > 0 for n in count), routes=width * k,
                              gpu=str(torch.cuda.get_device_name()), torch=str(torch.__version__),
                              variants=variants), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Real TP1 LLaDA 2.1 ModelRunner smoke; --check-only never imports CUDA."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "5c8bd8b51b53b9b39eb1edec582ee43b21002106"
ARCH = "LLaDA2MoeModelLM"
BLOCK = 32
GEOMETRY = (16, 4, 128)
BACKENDS = (
    "sglang_triton",
    "flashinfer_fa2",
    "flashinfer_unified",
    "sgl_fa3",
    "sgl_fa4",
)
SCREEN_LIMITS = {"max_row_relative_l2": 0.05, "min_row_cosine": 0.995}


def check_checkpoint(path, manifest_path):
    manifest = {x["name"]: x for x in json.loads(manifest_path.read_text())}
    metadata = (
        "config.json",
        "configuration_llada2_moe.py",
        "model.safetensors.index.json",
    )
    hashes = {}
    for name in metadata:
        f = path / name
        hashes[name] = hashlib.sha256(f.read_bytes()).hexdigest()
        if hashes[name] != manifest[name]["sha256"]:
            raise ValueError(f"{f}: does not match frozen LLaDA 2.1 checkpoint SHA-256")
    config = json.loads((path / metadata[0]).read_text())
    if config.get("architectures") != [ARCH]:
        raise ValueError(f"Expected {ARCH}; got {config.get('architectures')!r}")
    geometry = tuple(
        config.get(key)
        for key in ("num_attention_heads", "num_key_value_heads", "head_dim")
    )
    if geometry != GEOMETRY or config.get("dtype") != "bfloat16":
        raise ValueError(
            f"Unexpected checkpoint attention geometry or dtype: {geometry}"
        )
    index = json.loads((path / metadata[2]).read_text())
    shards = {name for name in manifest if name.endswith(".safetensors")}
    if set(index["weight_map"].values()) != shards:
        raise ValueError(
            "Safetensors index and frozen manifest disagree on shard names"
        )
    for name in sorted(shards):
        if (path / name).stat().st_size != manifest[name]["bytes"]:
            raise ValueError(f"{path / name}: wrong shard size")
    return config, {
        "checkpoint": str(path),
        "architecture": ARCH,
        "geometry": geometry,
        "hidden_size": config["hidden_size"],
        "vocab_size": config["vocab_size"],
        "layers": config["num_hidden_layers"],
        "metadata_sha256": hashes,
        "shards_with_matching_size": len(shards),
    }


def check_checkout(path, *, require_transport=False):
    git = ["git", "-C", str(path)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        raise ValueError(f"Expected SGLang HEAD {PIN}; found {head}")
    patch = ROOT / "integrations/sglang/0001-bdlm-mixedq-p0-hook.patch"
    transport = patch.with_name("0002-bdlm-mixedq-transport.patch")
    scheduler = patch.with_name("0003-bdlm-mixedq-scheduler.patch")
    gemma = patch.with_name("0004-bdlm-gemma-service.patch")
    gemma_moe = patch.with_name("0005-bdlm-gemma-moe-tanh.patch")
    gemma_compact = patch.with_name("0006-bdlm-gemma-compact-q-tiles.patch")
    gemma_index_pool = patch.with_name("0007-bdlm-gemma-slot-index-pool.patch")
    llada_kv_prefill = patch.with_name("0008-bdlm-llada-prefill-kv-only.patch")
    prefill_last_logits = patch.with_name("0009-bdlm-prefill-last-logits.patch")
    if require_transport or subprocess.run(
        [*git, "apply", "--reverse", "--check", str(transport)],
        capture_output=True,
    ).returncode == 0:
        patches = [patch, transport]
        for optional in (scheduler, gemma, gemma_moe, gemma_compact, gemma_index_pool,
                         llada_kv_prefill, prefill_last_logits):
            if subprocess.run([*git, "apply", "--reverse", "--check", str(optional)],
                              capture_output=True).returncode == 0:
                patches.append(optional)
        # Reconstruct the expected patch tree without mutating the checkout.
        accepted = os.environ.get("SCHEDULER_ACCEPT_CHECKOUT_DIFF_SHA256")
        if accepted:
            actual = hashlib.sha256(subprocess.check_output([*git, "diff"], text=False)).hexdigest()
            if actual != accepted:
                raise RuntimeError(
                    f"checkout diff {actual} is not the accepted {accepted}")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
                subprocess.run([*git, "read-tree", PIN], env=env, check=True)
                for item in patches:
                    subprocess.run([*git, "apply", "--cached", str(item)], env=env, check=True)
                tree = subprocess.check_output([*git, "write-tree"], env=env, text=True).strip()
                subprocess.run([*git, "diff", "--quiet", tree, "--"], check=True)
    else:
        subprocess.run([*git, "apply", "--reverse", "--check", str(patch)], check=True)
    return path / "python/sglang/__init__.py"


def make_plan(qs, slots, *, group_order=(1, 0)):
    from bdlm_serving.runtime.mixedq_plan import (
        MixedQReceipt,
        RequestReceipt,
        ResidentSlot,
        WriteSlot,
        build_plan,
    )

    positions = [
        tuple(sorted((step * 5 + 3 + request * 7) % BLOCK for step in range(q)))
        for request, q in enumerate(qs)
    ]
    requests = []
    for i, (q, selected) in enumerate(zip(qs, positions)):
        requests.append(
            RequestReceipt(
                request_id=f"smoke-{i}",
                requested_q=q,
                query_positions=selected,
                block_start=0,
                prefix_end=0,
                head_end=BLOCK,
                kv_epoch=0,
                writes=tuple(WriteSlot(p, slots[i][p]) for p in selected),
                resident=tuple(
                    ResidentSlot(p, slot, 0) for p, slot in enumerate(slots[i])
                ),
                sampler_eligible=False,
            )
        )
    plan = build_plan(MixedQReceipt(tuple(requests)), group_order=group_order)
    reference_rows = [
        i * BLOCK + p for i, selected in enumerate(positions) for p in selected
    ]
    return plan, positions, reference_rows


def make_batch(runner, request_slots, token_ids, positions, write_slots, lengths,
               *, seq_lens=None, prefix_lens=None):
    import torch
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )

    def tensor(values, dtype=torch.int64):
        return torch.as_tensor(values, dtype=dtype, device=runner.device)

    bs = len(request_slots)
    ends = [BLOCK] * bs if seq_lens is None else list(seq_lens)
    prefixes = [0] * bs if prefix_lens is None else list(prefix_lens)
    if len(ends) != bs or len(prefixes) != bs or len(lengths) != bs:
        raise ValueError("Expected one length per request")
    return ForwardBatch(
        forward_mode=ForwardMode.DLLM_EXTEND,
        batch_size=bs,
        input_ids=tensor(token_ids),
        positions=tensor(positions),
        req_pool_indices=tensor(request_slots),
        seq_lens=tensor(ends),
        seq_lens_cpu=torch.tensor(ends, dtype=torch.int64),
        seq_lens_sum=sum(ends),
        out_cache_loc=tensor(write_slots),
        extend_num_tokens=sum(lengths),
        extend_seq_lens=tensor(lengths, torch.int32),
        extend_prefix_lens=tensor(prefixes, torch.int32),
        extend_start_loc=tensor([0, *accumulate(lengths[:-1])], torch.int32),
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=prefixes,
        extend_logprob_start_lens_cpu=[0] * bs,
        num_token_non_padded=tensor(sum(lengths), torch.int32),
        num_token_non_padded_cpu=sum(lengths),
        capture_hidden_mode=CaptureHiddenMode.NULL,
        spec_algorithm=runner.spec_algorithm,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool=runner.token_to_kv_pool,
        attn_backend=runner.attn_backend,
    )


def forward_outputs(runner, batch, config):
    import torch

    captured = []

    def capture(_module, inputs):
        if inputs[3] is not batch:
            raise RuntimeError(
                "Logits processor did not receive the submitted ForwardBatch"
            )
        captured.append(inputs[1].detach())

    handle = runner.model.logits_processor.register_forward_pre_hook(capture)
    try:
        result, graph_used = runner.forward(batch)
    finally:
        handle.remove()
    if graph_used or len(captured) != 1 or result.next_token_logits is not None:
        raise RuntimeError(
            "Expected exactly one eager DLLM model forward with full logits"
        )
    rows = batch.extend_num_tokens
    outputs = (captured[0], result.full_logits)
    for name, value, width in zip(
        ("hidden", "logits"), outputs, (config["hidden_size"], config["vocab_size"])
    ):
        if not isinstance(value, torch.Tensor) or value.shape != (rows, width):
            raise RuntimeError(
                f"{name}: expected a real tensor of shape {(rows, width)}"
            )
        if (
            value.device != batch.input_ids.device
            or not torch.isfinite(value).all().item()
        ):
            raise RuntimeError(f"{name}: wrong device or non-finite values")
    return tuple(x.float().cpu() for x in outputs)


def compare(actual, reference):
    import torch

    delta = actual - reference
    norms = reference.norm(dim=1)
    if (norms == 0).any().item():
        raise RuntimeError("Degenerate native reference rows")
    return {
        "shape": list(actual.shape),
        "max_abs": delta.abs().max().item(),
        "max_row_relative_l2": (delta.norm(dim=1) / norms).max().item(),
        "min_row_cosine": torch.nn.functional.cosine_similarity(
            actual, reference, dim=1
        )
        .min()
        .item(),
    }


def passes_screen(*metrics):
    return all(
        m["max_row_relative_l2"] <= SCREEN_LIMITS["max_row_relative_l2"]
        and m["min_row_cosine"] >= SCREEN_LIMITS["min_row_cosine"]
        for m in metrics
    )


def exercise(runner, args, config, report, bind, *, geometry=GEOMETRY):
    import torch

    req_pool = runner.req_to_token_pool
    allocator = runner.token_to_kv_pool_allocator
    request_slots = req_pool.alloc(2)
    if request_slots is None:
        raise RuntimeError("Could not allocate two native request rows")
    physical = None
    try:
        physical = allocator.alloc(2 * BLOCK)
        if physical is None:
            raise RuntimeError("Could not allocate 64 native KV slots")
        slots = physical.reshape(2, BLOCK).tolist()
        for req, addresses in zip(request_slots, physical.reshape(2, BLOCK)):
            req_pool.write((req, slice(0, BLOCK)), addresses.to(torch.int32))

        tokens = [257 + i * 128 + p for i in range(2) for p in range(BLOCK)]
        seed = make_batch(
            runner,
            request_slots,
            tokens,
            list(range(BLOCK)) * 2,
            physical.tolist(),
            [32, 32],
        )
        print("Running untagged native B32 seed/reference forward", flush=True)
        reference_hidden, reference_logits = forward_outputs(runner, seed, config)

        plan, positions, reference_rows = make_plan(args.q, slots)
        mixed = make_batch(
            runner,
            request_slots,
            [tokens[i] for i in reference_rows],
            plan.request_order_positions,
            plan.restore_request_order(plan.writes.slots),
            args.q,
        )
        prepared = bind(
            mixed, plan, args.backend, hq=geometry[0], hkv=geometry[1], dim=geometry[2]
        )
        if prepared is None or mixed.bdlm_mixedq is not prepared:
            raise RuntimeError(
                "bind did not return the adapter attached to ForwardBatch"
            )

        pool = runner.token_to_kv_pool
        cache = [pool.get_kv_buffer(i) for i in range(config["num_hidden_layers"])]
        other_rows = sorted(set(range(2 * BLOCK)) - set(reference_rows))
        unselected = physical[other_rows]
        before = []
        for keys, values in cache:
            for tensor in (keys, values):
                if not torch.isfinite(tensor[physical]).all().item():
                    raise RuntimeError("Native seed did not populate finite KV")
                before.append(tensor[unselected])
                tensor.index_fill_(0, mixed.out_cache_loc, float("nan"))

        print(f"Running one tagged ModelRunner forward, Q={args.q}", flush=True)
        hidden, logits = forward_outputs(runner, mixed, config)
        for buffer, saved in zip((t for pair in cache for t in pair), before):
            if not torch.isfinite(buffer[mixed.out_cache_loc]).all().item():
                raise RuntimeError(
                    "Mixed forward did not rewrite every selected KV slot"
                )
            if not torch.equal(buffer[unselected], saved):
                raise RuntimeError("Mixed forward changed unselected resident KV")
        report.update(
            requested_q=args.q,
            actual_q=[r.actual_q for r in plan.requests],
            positions=positions,
            planned_attention_group_q=list(plan.group_qlens),
            kv_read_lengths=[len(slots) for slots in plan.group_read_slots],
            mixed_forward_calls=1,
            native_seed_calls=1,
            rewritten_kv_slots=plan.actual_q,
            hidden=compare(hidden, reference_hidden[reference_rows]),
            full_logits=compare(logits, reference_logits[reference_rows]),
        )
        report["screen_limits"] = SCREEN_LIMITS
        report["status"] = (
            "pass"
            if passes_screen(report["hidden"], report["full_logits"])
            else "failed_numerical_screen"
        )
    finally:
        if physical is not None:
            allocator.free(physical)
        req_pool.free(request_slots)


def run(args, config, report, expected_import, *, exercise_loaded=None,
        max_tokens=None, max_requests=None, model_identity=(ARCH, "sglang.srt.models.llada2"),
        mem_fraction_static=0.80):
    if args.benchmark:
        from tools import mixedq_runner_pairs as pairs

    from bdlm_serving.runtime import mixedq_tp

    group = mixedq_tp.from_env()
    tp_size = group.size if group is not None else 1
    tp_rank = group.rank if group is not None else 0
    if group is not None:
        # One rank per process and one visible GPU per rank; the model forward is the only
        # part that is sharded across the group. Physical indices keep SGLang's custom
        # all-reduce usable on the NVLink pair.
        os.environ["CUDA_VISIBLE_DEVICES"] = group.visible_device
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            "Explicitly select one authorized H800 with CUDA_VISIBLE_DEVICES"
        )
    spec = importlib.util.find_spec("sglang")
    if (
        spec is None
        or spec.origin is None
        or Path(spec.origin).resolve() != expected_import
    ):
        raise RuntimeError(
            "PYTHONPATH must select the specified patched SGLang checkout"
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from bdlm_serving.runtime.mixedq_srt import bind
    import torch
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_loader.utils import get_model_architecture
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.common import get_open_port

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA device must be visible")
    name = torch.cuda.get_device_name(0)
    if "H800" not in name:
        raise RuntimeError(f"Expected an H800; selected {name}")
    server = ServerArgs(
        model_path=str(args.checkpoint),
        trust_remote_code=True,  # Verified local AutoConfig above; native model only.
        model_impl="sglang",
        load_format="safetensors",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        device="cuda",
        page_size=1,
        attention_backend="triton",
        max_total_tokens=max_tokens or (pairs.KV_SLOTS if args.benchmark else 512),
        max_running_requests=max_requests or (pairs.REQUEST_SLOTS if args.benchmark else 2),
        mem_fraction_static=mem_fraction_static,
        disable_cuda_graph=True,
        enable_piecewise_cuda_graph=False,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        enable_deterministic_inference=getattr(args, "deterministic", False),
        enable_torch_compile=os.environ.get("MIXEDQ_TORCH_COMPILE") == "1",
        skip_tokenizer_init=True,
        # The NVLink custom all-reduce is the low-latency path for a two-rank group; it is
        # irrelevant for a single rank.
        disable_custom_all_reduce=(tp_size == 1) or os.environ.get("MIXEDQ_TP_CUSTOM_AR") == "0",
        tp_size=tp_size,
        pp_size=1,
        dp_size=1,
        ep_size=1,
    )
    if tp_size > 1:
        # ModelRunner joins tcp://<dist_init_addr>; every rank of the group uses the same one.
        server.dist_init_addr = f"127.0.0.1:{group.port}"
    model_config = ModelConfig.from_server_args(server)
    expected_arch, expected_module = model_identity
    if config["architectures"] != [expected_arch] or expected_arch not in ModelRegistry.get_supported_archs():
        raise RuntimeError(
            f"{expected_arch} checkpoint/registry mismatch; inspect SGLang model import warnings"
        )
    model_class, architecture = get_model_architecture(model_config)
    if architecture != expected_arch or model_class.__module__ != expected_module:
        raise RuntimeError(
            f"Refusing substituted architecture {architecture}: {model_class}"
        )
    initialize_moe_config(server)
    initialize_fp8_gemm_config(server)
    print(f"Loading native {architecture} from {args.checkpoint} on {name}", flush=True)
    try:
        runner = ModelRunner(
            model_config=model_config,
            mem_fraction_static=server.mem_fraction_static,
            gpu_id=0,
            tp_rank=tp_rank,
            tp_size=tp_size,
            moe_ep_rank=0,
            moe_ep_size=1,
            pp_rank=0,
            pp_size=1,
            nccl_port=group.port if group is not None else get_open_port(),
            server_args=server,
        )
        if (
            type(runner.model) is not model_class
            or type(runner.attn_backend) is not TritonAttnBackend
        ):
            raise RuntimeError(f"ModelRunner did not load the expected {expected_arch}/Triton path")
        props = torch.cuda.get_device_properties(0)
        report.update(
            gpu=name,
            gpu_uuid=str(getattr(props, "uuid", "unavailable")),
            torch=str(torch.__version__),
            sglang_sha=PIN,
            runner_attention_backend="triton",
            tensor_parallel=group.to_dict() if group is not None else {"size": 1, "rank": 0},
        )
        with torch.inference_mode():
            if exercise_loaded is not None:
                exercise_loaded(runner, config, report, bind)
            elif args.benchmark:
                report["model_loads"] = 1
                pairs.exercise(runner, config, report, bind, speed_first=args.speed_first)
            else:
                report["attention_backend"] = args.backend
                exercise(runner, args, config, report, bind)
    finally:
        if torch.distributed.is_initialized():
            if tp_size > 1:
                try:
                    # Leave the collectives together so neither rank tears down NCCL under the other.
                    torch.distributed.barrier()
                except Exception as error:  # keep the original failure of this rank visible
                    print(f"tensor parallel closing barrier failed: {error!r}", flush=True)
            destroy_model_parallel()
            destroy_distributed_environment()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sglang-checkout", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "benchmarks/checkpoints/llada21.json"
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--backend", choices=BACKENDS)
    parser.add_argument(
        "--q", nargs=2, type=int, choices=(4, 8, 16, 32)
    )
    parser.add_argument("--benchmark", action="store_true", help="run the four fixed matched pairs")
    parser.add_argument("--speed-first", action="store_true",
                        help="archive SGLang-relative drift without excluding finite structurally valid arms")
    parser.add_argument("--timings", type=Path, help="fresh JSON output for --benchmark")
    args = parser.parse_args()
    if args.speed_first and not args.benchmark:
        parser.error("--speed-first requires --benchmark")
    if args.benchmark:
        if args.timings is None:
            parser.error("--benchmark requires --timings FILE")
        if args.check_only or args.backend is not None or args.q is not None:
            parser.error("--benchmark has fixed backends and shapes; omit --check-only, --backend, and --q")
        if args.timings.exists() or args.timings.is_symlink():
            parser.error(f"--timings already exists: {args.timings}")
        if not args.timings.parent.is_dir():
            parser.error(f"--timings parent does not exist: {args.timings.parent}")
    elif args.timings is not None:
        parser.error("--timings requires --benchmark")
    args.q = args.q or (8, 16)
    args.backend = args.backend or "sglang_triton"
    if args.q[0] == args.q[1]:
        parser.error("--q must specify two different budgets")
    if not args.check_only and args.sglang_checkout is None:
        parser.error("--sglang-checkout is required for the GPU smoke")
    args.checkpoint = args.checkpoint.resolve()
    config, report = check_checkpoint(args.checkpoint, args.manifest)
    expected_import = (
        check_checkout(args.sglang_checkout.resolve()) if args.sglang_checkout else None
    )
    if args.check_only:
        report.update(
            status="checkpoint_preflight_pass", patched_checkout=bool(expected_import)
        )
    elif args.benchmark:
        # Exclusive creation closes the race after the CLI's path check.
        with args.timings.open("x") as out:
            report.update(mode="paired_modelrunner_benchmark", sglang_sha=PIN)
            try:
                run(args, config, report, expected_import)
            except Exception as exc:
                report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
                raise
            finally:
                json.dump(report, out, indent=2, allow_nan=False)
                out.write("\n")
        print(f"{report['status']}: timings written to {args.timings}", flush=True)
        return 0 if report["status"] == "pass" else 1
    else:
        run(args, config, report, expected_import)
    print(json.dumps(report, allow_nan=False, sort_keys=True), flush=True)
    return 1 if report["status"] == "failed_numerical_screen" else 0


if __name__ == "__main__":
    raise SystemExit(main())

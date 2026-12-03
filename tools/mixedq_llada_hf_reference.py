r"""Native Transformers BF16 dense reference for mixedq_precision.py fixtures.

Use a fresh output directory and run HF and SGLang sequentially, not
concurrently. Choose an authorized card before running either capture.
The HF environment needs Transformers 4.57.1 and Accelerate for device_map.

    python -m tools.mixedq_llada_hf_reference fixtures
    CUDA_VISIBLE_DEVICES=$GPU python -m tools.mixedq_llada_hf_reference hf \
        --checkpoint "$CHECKPOINT" --out "$OUT/hf.pt"
    CUDA_VISIBLE_DEVICES=$GPU python -m tools.mixedq_llada_hf_reference sglang \
        --checkpoint "$CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \
        --out "$OUT/sglang.pt"
    python -m tools.mixedq_llada_hf_reference compare \
        --reference "$OUT/hf.pt" --candidate "$OUT/sglang.pt" --out "$OUT/compare.json"

For SGLang, use the same pinned environment/PYTHONPATH as mixedq_precision.py.
Native Triton is the default candidate; --backend can select a grouped backend
for a separate *all-row* capture. Only this tool's state-bearing artifacts are
accepted: existing SGLang native-reference.pt tuples and summary JSON do not
prove state identity. Resident-KV sparse runs are intentionally not compared.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from importlib.metadata import version
from pathlib import Path

from tools import mixedq_precision as precision
from tools.mixedq_llada_runner import ARCH


SCHEMA = "mixedq-llada-dense-reference-v1"
TRANSFORMERS_VERSION = "4.57.1"
# Keep the fixture labels, shifts and sparse requests from precision.exercise.
# Uniform and mixed share identical dense inputs but select different sparse rows.
FIXTURES = (
    ("pair", 0, (8, 16)),
    ("uniform", 0, (16,) * 4),
    ("mixed", 0, (32, 16, 8, 8)),
    ("mixed_second_input", 1009, (32, 16, 8, 8)),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_info(path):
    manifest = precision.ROOT / "benchmarks/checkpoints/llada21.json"
    config, info = precision.check_checkpoint(path, manifest)
    frozen = {item["name"]: item for item in json.loads(manifest.read_text())}
    model_code = "modeling_llada2_moe.py"
    digest = sha256(path / model_code)
    require(digest == frozen[model_code]["sha256"], "checkpoint modeling source is not frozen")
    info["metadata_sha256"][model_code] = digest
    # The frozen manifest only supplies shard sizes, not shard digests. Measure
    # the latter independently on both captures; equality is not a golden hash.
    info["shard_sha256"] = {
        name: sha256(path / name) for name in sorted(frozen) if name.endswith(".safetensors")
    }
    return config, info


def fixture_state(qs, shift, slots=None):
    block = precision.BLOCK
    n = len(qs)
    if slots is None:
        slots = [list(range(1 + i * block, 1 + (i + 1) * block)) for i in range(n)]
    full, _, full_rows = precision.make_plan((block,) * n, slots, group_order=None)
    _, selected, sparse_rows = precision.make_plan(qs, slots, group_order=None)
    state = {
        "input_ids": [[257 + shift + 128 * i + p for p in range(block)] for i in range(n)],
        "position_ids": [list(range(block)) for _ in range(n)],
        "read_positions": [list(range(block)) for _ in range(n)],
        "prefix_lens": [0] * n,
        "actual_q": [block] * n,
        "row_order": [[i, p] for i in range(n) for p in range(block)],
        "prior_kv": "none_read",
        "sparse_q": list(qs),
        "sparse_positions": [list(p) for p in selected],
        "sparse_reference_rows": sparse_rows,
    }
    require(full_rows == list(range(n * block)), "unexpected dense row order")
    require(full.request_order_positions == tuple(p for row in state["position_ids"] for p in row),
            "dense planner changed absolute positions")
    require([(g.request_index, list(g.read.positions)) for g in full.groups] ==
            list(enumerate(state["read_positions"])), "dense planner changed KV visibility")
    return state, full


def validate_outputs(outputs, shape, config):
    import torch

    require(isinstance(outputs, tuple) and len(outputs) == 2, "missing hidden/full logits")
    for tensor, width in zip(outputs, (config["hidden_size"], config["vocab_size"])):
        require(isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32 and
                tensor.device.type == "cpu" and tensor.shape == (shape, width) and
                torch.isfinite(tensor).all().item(), "invalid full hidden/logits tensor")


def load_native(args, config, info, *, stage_on_cpu=False):
    import torch
    from transformers import AutoModelForCausalLM

    require(version("transformers") == TRANSFORMERS_VERSION,
            f"expected frozen Transformers {TRANSFORMERS_VERSION}")
    require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(),
            "exactly one visible BF16 CUDA device is required")
    require(not torch.are_deterministic_algorithms_enabled(),
            "use a fresh process with default deterministic settings")
    device = torch.device("cuda:0")
    model, loading = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), trust_remote_code=True, local_files_only=True,
        use_safetensors=True, dtype=torch.bfloat16, device_map=None if stage_on_cpu else {"": "cuda:0"},
        output_loading_info=True,
    )
    require(not any(loading.get(k) for k in
                    ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
            f"checkpoint did not load exactly: {loading}")
    if stage_on_cpu:
        model.to(device)
    model.eval()
    cls = type(model)
    require(cls.__name__ == ARCH and
            sha256(Path(inspect.getfile(cls))) == info["metadata_sha256"]["modeling_llada2_moe.py"],
            "Transformers did not load the frozen native LM implementation")
    require(not getattr(model, "is_quantized", False) and
            all(p.dtype == torch.bfloat16 and p.device == device for p in model.parameters()),
            "expected unquantized single-device BF16 parameters")
    require(model.config._attn_implementation == "sdpa",
            "frozen model did not resolve to its expected default SDPA attention")
    attentions = [layer.attention for layer in model.model.layers]
    require(len(attentions) == config["num_hidden_layers"] and
            all(attn.is_causal is False for attn in attentions),
            "native layer visibility is not full single-block bidirectional")
    props = torch.cuda.get_device_properties(device)
    execution = {
        "class": f"{cls.__module__}.{cls.__name__}",
        "transformers": version("transformers"),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": props.name,
        "gpu_uuid": str(getattr(props, "uuid", "unavailable")),
        "dtype": "bfloat16",
        "attention_implementation": model.config._attn_implementation,
        "resolved_config": json.loads(model.config.to_json_string(use_diff=False)),
    }
    return model, execution


def hf_capture(args, config, info, artifact):
    import torch

    model, execution = load_native(args, config, info)
    device = model.device
    attentions = [layer.attention for layer in model.model.layers]
    artifact["execution"] = {
        **execution,
        "forward": "unmodified AutoModelForCausalLM.forward; eval; inference_mode",
        "mask": "native single-block all-ones BF16 [n,1,32,32]",
        "use_cache": False,
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "fp32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    with torch.inference_mode():
        for name, shift, qs in FIXTURES:
            state, _ = fixture_state(qs, shift)
            n, block = len(qs), precision.BLOCK
            observed_masks = []

            def observe(_module, _args, kwargs):
                observed_masks.append(kwargs.get("attention_mask"))

            hook = attentions[0].register_forward_pre_hook(observe, with_kwargs=True)
            try:
                result = model(
                    input_ids=torch.tensor(state["input_ids"], device=device),
                    position_ids=torch.tensor(state["position_ids"], device=device),
                    attention_mask=torch.ones((n, 1, block, block), device=device,
                                              dtype=torch.bfloat16),
                    use_cache=False, output_hidden_states=True, return_dict=True,
                )
            finally:
                hook.remove()
            require(len(observed_masks) == 1, "did not observe the native attention mask")
            mask = observed_masks[0]
            # HF may elide the mask, or treat the all-ones tensor as a constant
            # additive bias. Neither imposes a visibility restriction.
            require(mask is None or (
                mask.shape == (n, 1, block, block) and mask.is_floating_point() and
                torch.isfinite(mask).all().item() and
                torch.equal(mask, mask[..., :1].expand_as(mask))
            ), "native attention received a nonuniform or invalid mask")
            require(result.past_key_values is None and result.logits.dtype == torch.float32 and
                    result.logits.shape == (n, block, config["vocab_size"]) and
                    result.hidden_states[-1].shape == (n, block, config["hidden_size"]) and
                    result.hidden_states[-1].dtype == torch.bfloat16,
                    "expected dense native full logits and final BF16 hidden states")
            outputs = tuple(t.flatten(0, 1).float().cpu()
                            for t in (result.hidden_states[-1], result.logits))
            validate_outputs(outputs, n * block, config)
            artifact["cases"][name] = {"state": state, "outputs": outputs}


def sglang_capture(args, config, info, artifact):
    args.benchmark = args.deterministic = False
    expected = precision.check_checkout(args.sglang_checkout.resolve(strict=True))

    def exercise(runner, config, report, bind):
        import torch
        from sglang.srt.layers.radix_attention import AttentionType, RadixAttention

        layers = [layer for layer in runner.model.modules() if isinstance(layer, RadixAttention)]
        require(len(layers) == config["num_hidden_layers"] and all(
            layer.attn_type == AttentionType.ENCODER_ONLY and layer.sliding_window_size == -1
            for layer in layers), "SGLang is not using full bidirectional attention in every layer")
        pool = runner.req_to_token_pool
        allocator = runner.token_to_kv_pool_allocator
        cache = [tensor for i in range(config["num_hidden_layers"])
                 for tensor in runner.token_to_kv_pool.get_kv_buffer(i)]
        require(all(tensor.dtype == torch.bfloat16 for tensor in cache),
                "SGLang cache is not BF16")
        for name, shift, qs in FIXTURES:
            n, block = len(qs), precision.BLOCK
            req = pool.alloc(n)
            require(req is not None and len(set(req)) == n, "request pool exhausted or aliased")
            slots = None
            try:
                slots = allocator.alloc(n * block)
                require(slots is not None and slots.numel() == n * block,
                        "could not reserve the entire dense block for each request")
                address_rows = slots.reshape(n, block)
                require(slots.unique().numel() == n * block and slots.min().item() > 0,
                        "dense fixture has aliased or dummy KV slots")
                for row, addresses in zip(req, address_rows):
                    pool.write((row, slice(0, block)), addresses.to(torch.int32))
                state, plan = fixture_state(qs, shift, address_rows.tolist())
                batch = precision.make_batch(
                    runner, req, [i for seq in state["input_ids"] for i in seq],
                    plan.request_order_positions, plan.restore_request_order(plan.writes.slots),
                    (block,) * n,
                )
                require(
                    batch.forward_mode.is_dllm_extend() and batch.batch_size == n and
                    batch.extend_num_tokens == n * block and batch.seq_lens_sum == n * block and
                    batch.req_pool_indices.tolist() == req and
                    batch.input_ids.reshape(n, block).tolist() == state["input_ids"] and
                    batch.positions.reshape(n, block).tolist() == state["position_ids"] and
                    batch.extend_prefix_lens.tolist() == state["prefix_lens"] and
                    batch.extend_seq_lens.tolist() == batch.seq_lens.tolist() == state["actual_q"] and
                    batch.extend_start_loc.tolist() == list(range(0, n * block, block)) and
                    batch.out_cache_loc.tolist() == slots.tolist() and
                    torch.equal(pool.req_to_token[req, :block], address_rows.to(torch.int32)),
                    "SGLang ForwardBatch does not represent the declared dense state",
                )
                if args.backend != "native":
                    bind(batch, plan, args.backend)
                    require(batch.bdlm_mixedq is not None, "grouped backend not bound")
                for tensor in cache:
                    tensor.index_fill_(0, slots, float("nan"))
                outputs = precision.forward_outputs(runner, batch, config)
                require(all(torch.isfinite(tensor[slots]).all().item() for tensor in cache),
                        "SGLang did not produce finite K/V for every dense row")
                validate_outputs(outputs, n * block, config)
                artifact["cases"][name] = {"state": state, "outputs": outputs}
            finally:
                if slots is not None:
                    allocator.free(slots)
                pool.free(req)
        artifact["execution"] = {
            **report, "class": f"{type(runner.model).__module__}.{type(runner.model).__name__}",
            "attention_implementation": "triton" if args.backend == "native" else args.backend,
            "packages": precision.package_versions(), "dtype": "bfloat16",
            "forward": "mixedq_precision ForwardBatch and forward_outputs; eager DLLM_EXTEND",
            "prior_kv": "zero prefix; every owned row overwritten in each layer",
        }

    precision.run(args, config, dict(info), expected, exercise_loaded=exercise,
                  max_tokens=512, max_requests=4)


def compare_artifacts(reference, candidate):
    require(isinstance(reference, dict) and isinstance(candidate, dict) and
            reference.get("schema") == candidate.get("schema") == SCHEMA and
            reference.get("runtime") == "transformers_native" and
            candidate.get("runtime") == "sglang",
            "expected state-bearing Transformers/SGLang captures, not legacy tensors")
    left, right = reference["checkpoint"], candidate["checkpoint"]
    require(len(left["shard_sha256"]) == left["shards_with_matching_size"] ==
            right["shards_with_matching_size"] == 8 and
            all(left[key] == right[key] for key in ("metadata_sha256", "shard_sha256")),
            "checkpoint metadata or weight bytes do not match")
    config = reference["config"]
    require(config == candidate["config"], "checkpoint model configs do not match")
    report = {
        "reference": reference["execution"], "candidate": candidate["execution"],
        "checkpoint": left, "model_config": config, "cases": {},
        "precision_source_sha256": {
            "reference": reference["precision_source_sha256"],
            "candidate": candidate["precision_source_sha256"],
        },
        "scope": "native HF dense vs SGLang dense; full vocabulary, no cached history",
    }
    for name, shift, qs in FIXTURES:
        wanted, _ = fixture_state(qs, shift)
        ref = reference["cases"].get(name, {})
        trial = candidate["cases"].get(name, {})
        record = {"sparse_q": list(qs), "sparse_status": "not_compared",
                  "sparse_reason": "no verified native HF/SGLang resident-KV state correspondence"}
        if ref.get("state") != wanted or trial.get("state") != wanted:
            record.update(dense_status="not_compared", reason="missing or different dense state")
        else:
            count = len(wanted["row_order"])
            validate_outputs(ref["outputs"], count, config)
            validate_outputs(trial["outputs"], count, config)
            metrics = precision.metrics(trial["outputs"], ref["outputs"], list(range(count)))
            metrics["hf_argmax_different"] = metrics.pop("native_argmax_different")
            record.update(dense_status="compared", full_vs_transformers=metrics)
        report["cases"][name] = record
    return report


def generate_requests(args, config, info):
    """Full native generate, deliberately not a sparse same-state replay."""
    import torch
    from transformers import AutoTokenizer
    from tools.mixedq_request_smoke import FIVE_PROMPT, FIVE_Q, MASK_ID, PROMPTS

    model, execution = load_native(args, config, info)
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    params = {"gen_length": 96, "eos_early_stop": True}
    params_default = inspect.signature(model.generate).parameters
    effective = {k: p.default for k, p in params_default.items()
                 if k != "inputs" and p.default is not inspect.Parameter.empty}
    effective.update(params)
    require(effective["eos_id"] == tok.eos_token_id and effective["block_length"] == 32,
            "native generation/tokenizer configuration changed")
    report = dict(
        reference="unmodified Transformers checkpoint.generate, one request at a time",
        execution=execution, checkpoint=info, effective_generation=effective, requests={},
        tokenizer_sha256={name: sha256(args.checkpoint / name)
                          for name in ("tokenizer.json", "tokenizer_config.json")},
    )
    five = args.action == "five"
    for i, prompt in enumerate((FIVE_PROMPT,) if five else PROMPTS, start=1):
        inputs = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                         add_generation_prompt=True, return_tensors="pt").to(model.device)
        actual_q = []

        def count(_module, _args, kwargs):
            b, q = kwargs["input_ids"].shape
            require(b == 1 and q > 0, "unexpected native decoder geometry")
            actual_q.append(q)

        hook = model.model.register_forward_pre_hook(count, with_kwargs=True)
        try:
            seed = 20261202
            torch.manual_seed(seed)
            with torch.inference_mode():
                ids = model.generate(inputs=inputs, **params)[0].tolist()
        finally:
            hook.remove()
        eos = bool(ids and ids[-1] == tok.eos_token_id)
        require(actual_q and ids and (eos or len(ids) == params["gen_length"])
                and len(ids) <= params["gen_length"] and effective["mask_id"] not in ids,
                "native request did not reach EOS or the length cap")
        report["requests"][f"request-{i}"] = dict(
            seed=seed, prompt=prompt, prompt_ids=inputs[0].tolist(), output_ids=ids,
            output_text=tok.decode(ids, skip_special_tokens=True),
            stop="eos" if eos else "max_new_tokens", actual_q=actual_q,
        )
        if five:
            from bdlm_serving.runtime.serial import install_llada_rectangular_mask
            from experiments.t2t.serving_slots.ordered_p.llada_combined_request import open_combined_request

            # The native generate above must run before installing the v1 reference's mask.
            report["serial_mask_adapter"] = install_llada_rectangular_mask(model, allow_selected_cache=True)
            frozen = report["serial_frozen_request"] = {}
            for q in FIVE_Q:
                torch.manual_seed(seed)
                req = open_combined_request(model, inputs[0].tolist(), q, params["gen_length"],
                                            MASK_ID, [tok.eos_token_id])
                events = []
                while not req.done:
                    e = req.step()
                    events.append({k: e[k] for k in ("rows", "sampled", "updates", "phase",
                                                       "masked_kv", "dirty_after", "promoted")})
                frozen[q] = dict(output_ids=req.tokens, trace=events,
                                 stop="eos" if req.tokens[-1] == tok.eos_token_id else "max_new_tokens")
    with args.out.open("x") as sink:
        json.dump(report, sink, ensure_ascii=False, allow_nan=False, indent=2)


def compare_five(reference, candidate):
    """Compare projected trajectories and final tokens, not task accuracy."""
    from tools.mixedq_request_smoke import FIVE_Q

    native, = reference["requests"].values()
    require(candidate["status"] == "pass" and candidate["mode"] == "llada21_frozen_five"
            and candidate["allocator_restored"] and candidate["strict_five_q_waves"]
            and candidate["kv_layers_audited_per_forward"] == 20, "not an audited five-tier run")
    require(reference["tokenizer_sha256"] == candidate["tokenizer_sha256"] and
            reference["checkpoint"]["metadata_sha256"]["config.json"] ==
            candidate["metadata_sha256"]["config.json"], "checkpoint or tokenizer mismatch")
    prefill, = candidate["prefill_waves"]
    prompts = {r["request_id"]: r["input_ids"] for r in prefill}
    rows = {}
    for rid, r in candidate["requests"].items():
        q = str(r["q"])
        require(q not in rows and prompts[rid] == native["prompt_ids"] and r["prompt"] == native["prompt"]
                and r["max_new_tokens"] == reference["effective_generation"]["gen_length"]
                and not r["pending_kv"], "unmatched input, cap, budget or terminal KV")
        serial = reference["serial_frozen_request"][q]
        waves = [e for w in candidate["decoder_waves"] for e in w if e["request_id"] == rid]
        trace = serial["trace"]
        first = None
        for i, (a, b) in enumerate(zip(waves, trace), 1):
            if (a["positions"] != b["rows"] or a["sampled"] != b["sampled"]
                    or a["phase"] != b["phase"] or a["dirty_after"] != b["dirty_after"]
                    or a["promoted"] != b["promoted"] or
                    {int(k): v for k, v in a["changed"].items()} != {k: v for k, _, v in b["updates"]}):
                first = i
                break
        if first is None and len(waves) != len(trace):
            first = min(len(waves), len(trace)) + 1
        rows[q] = dict(srt_F=len(waves), srt_Q=sum(e["actual_q"] for e in waves),
                       hf_F=len(trace), hf_Q=sum(len(e["rows"]) for e in trace),
                       first_trace_difference=first, equals_native=r["output_ids"] == native["output_ids"],
                       equals_serial=r["output_ids"] == serial["output_ids"], stop=r["stop"])
    require(set(rows) == set(map(str, FIVE_Q)), "missing frozen tier")
    return dict(rows=rows, strict_waves=candidate["strict_five_q_waves"],
                decoder_waves=len(candidate["decoder_waves"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("fixtures", help="emit the exact dense and sparse fixture rows (CPU)")
    hf = sub.add_parser("hf", help="capture the default native Transformers dense logits")
    gen = sub.add_parser("generate", help="run the two request-smoke prompts through native HF generate")
    five = sub.add_parser("five", help="compare native generate with five serial frozen offers on the long prompt")
    sgl = sub.add_parser("sglang", help="capture matched dense cases using the precision runner")
    for capture in (hf, sgl, gen, five):
        capture.add_argument("--checkpoint", type=Path, required=True)
        capture.add_argument("--out", type=Path, required=True)
    sgl.add_argument("--sglang-checkout", type=Path, required=True)
    sgl.add_argument("--backend", default="native", choices=("native", *precision.CANDIDATES))
    compare = sub.add_parser("compare", help="verify artifacts and measure full-logit differences (CPU)")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    c5 = sub.add_parser("compare-five", help="summarize one audited SRT cohort against native and serial HF")
    for key in ("reference", "candidate", "out"):
        c5.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "compare-five":
        result = compare_five(json.loads(args.reference.read_text()), json.loads(args.candidate.read_text()))
        result["sha256"] = {k: sha256(getattr(args, k)) for k in ("reference", "candidate")}
        with args.out.open("x") as sink:
            json.dump(result, sink, indent=2, allow_nan=False)
        return
    if args.action == "fixtures":
        print(json.dumps({name: fixture_state(qs, shift)[0] for name, shift, qs in FIXTURES},
                         indent=2, allow_nan=False))
        return
    if args.action == "compare":
        import torch

        artifacts = [torch.load(p, map_location="cpu", weights_only=True)
                     for p in (args.reference, args.candidate)]
        report = compare_artifacts(*artifacts)
        report["artifact_sha256"] = {"reference": sha256(args.reference),
                                     "candidate": sha256(args.candidate)}
        with args.out.open("x") as sink:
            json.dump(report, sink, indent=2, allow_nan=False)
        return
    require(len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 1 and
            os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() not in ("", "-1"),
            "explicitly select one authorized CUDA device with CUDA_VISIBLE_DEVICES")
    require(not args.out.exists(), f"output already exists: {args.out}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args.checkpoint = args.checkpoint.resolve(strict=True)
    config, info = checkpoint_info(args.checkpoint)
    if args.action in ("generate", "five"):
        generate_requests(args, config, info)
        return
    artifact = {
        "schema": SCHEMA,
        "runtime": "transformers_native" if args.action == "hf" else "sglang",
        "config": config, "checkpoint": info, "cases": {},
        "precision_source_sha256": sha256(Path(precision.__file__)),
    }
    if args.action == "hf":
        hf_capture(args, config, info, artifact)
    else:
        sglang_capture(args, config, info, artifact)
    import torch

    with args.out.open("xb") as sink:
        torch.save(artifact, sink)


if __name__ == "__main__":
    main()

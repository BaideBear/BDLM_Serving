"""Run a sequence of frozen rates in one resident native or FOCUS Engine."""

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from runpy import run_path
import sys

from online_engine import run_scheduler_with_admissions, run_trace


SCHEDULE = run_path(str(Path(__file__).with_name("online-accounting.py")))
CAP = 512
MAX_ACTIVE = 256


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def write_or_verify(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"restarted engine changed {path.name}")
    else:
        write(path, value)


def engine_args(args, config_path, kv):
    from sglang.srt.server_args import ServerArgs

    model = args.model
    kwargs = {"model_path": str(args.checkpoint), "trust_remote_code": True, "dtype": "bfloat16",
              "tp_size": 1, "max_running_requests": MAX_ACTIVE, "max_total_tokens": kv,
              "disable_radix_cache": True, "mem_fraction_static": 0.80}
    if args.method == "focus":
        import yaml
        from release.sharegpt_main_20261210.focus.focus_native_runner import verify_upstream

        focus_checkout = args.focus_root
        source = verify_upstream(focus_checkout)
        basename = "sdar_focus.yaml" if model == "sdar" else "llada2_focus.yaml"
        config = yaml.safe_load((focus_checkout / "configs" / basename).read_text())
        config["threshold"] = {"llada20": 0.95, "llada21": 0.80, "sdar": 0.90}[model]
        if config_path.exists() and yaml.safe_load(config_path.read_text()) != config:
            raise RuntimeError("restarted FOCUS changed the decode configuration")
        config_path.write_text(yaml.safe_dump(config, sort_keys=True))
        return ServerArgs(**kwargs, random_seed=20261206, attention_backend="flashinfer",
                          disable_cuda_graph=True, dllm_algorithm="LowConfidence",
                          dllm_enable_focus=True, dllm_enable_delayed_cache=True,
                          dllm_algorithm_config=str(config_path), incremental_streaming_output=False), config, source
    if model == "sdar":
        native = import_module("experiments.sdar-serving.native_sdar_sglang")
        config = native.write_algorithm_config(config_path)
        source = import_module("experiments.sdar-serving.native_contract").build_source_contract(
            sglang_root=args.native_source, checkpoint_root=args.checkpoint)
        server = native.build_server_args(checkpoint=args.checkpoint, algorithm_config_path=config_path,
                                          max_active=MAX_ACTIVE, max_total_tokens=kv, mem_fraction_static=0.80,
                                          stream_output=False)
        return server, config, source
    config = {"block_size": 32, "threshold": 0.95 if model == "llada20" else 0.50}
    algorithm = "LowConfidence" if model == "llada20" else "JointThreshold"
    if model == "llada21":
        config.update(edit_threshold=0.0, max_post_edit_steps=16)
    write_or_verify(config_path, config)
    return ServerArgs(**kwargs, random_seed=20261206, attention_backend="flashinfer", dllm_algorithm=algorithm,
                      dllm_algorithm_config=str(config_path), stream_output=False), config, {}


def run(args):
    import torch
    from release.benchmark_queue import resident_kv_bound
    from release.sharegpt_main_20261210.focus.focus_native_runner import MODELS, encode_workload, load_tokenizer

    manifest, manifest_sha = read(args.manifest)
    traces = [(path, *read(path)) for path in args.trace]
    corpus = traces[0][1]["corpus"]
    if any((trace["schema"], trace["model"], trace["corpus"], trace["manifest_sha256"]) !=
           (1, args.model, corpus, manifest_sha) for _, trace, _ in traces):
        raise ValueError("all traces must use the selected model and one frozen manifest")
    if torch.cuda.device_count() != 1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") != (
            args.gpu_uuid.lower().removeprefix("gpu-")):
        raise ValueError("CUDA visibility differs from the selected physical GPU")
    family = "sdar" if args.model == "sdar" else "llada"
    tokenizer = load_tokenizer(args.checkpoint, family)
    encoded, _ = encode_workload(manifest, tokenizer, family)
    ids = [row["task_id"] for row in manifest["samples"]]
    inputs = dict(zip(ids, encoded))
    if len(inputs) != len(ids):
        raise ValueError("duplicate prompt identity in frozen manifest")
    kv = args.kv_capacity or resident_kv_bound([len(prompt) for prompt in encoded], MAX_ACTIVE, CAP, alignment=32) + 64
    special_ids = set(tokenizer.all_special_ids) | {MODELS[family][3]}
    sampling = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "ignore_eos": False, "max_new_tokens": CAP}
    if args.method == "native" and family == "sdar":
        sampling["top_k"] = -1
    if args.resume_after_overload:
        if not args.output.is_dir():
            raise RuntimeError("engine restart has no measured window")
        pending = []
        for path, trace, digest in traces:
            receipt = args.output / f"{path.stem}.receipt.json"
            summary = args.output / f"{path.stem}.summary.json"
            if not receipt.exists() and not summary.exists():
                pending.append((path, trace, digest))
            elif any(value["trace_sha256"] != digest for value, _ in (read(receipt), read(summary))):
                raise RuntimeError(f"engine restart found a mismatched trace: {path.name}")
        if not pending or len(pending) == len(traces):
            raise RuntimeError("engine restart has no eligible unfinished trace")
        traces = pending
    else:
        args.output.mkdir()
    if args.method == "focus":
        sys.path.insert(0, str(args.focus_root / "python"))
    from sglang.srt.entrypoints.engine import Engine

    class OnlineEngine(Engine):
        run_scheduler_process_func = staticmethod(run_scheduler_with_admissions)

    config_path = args.output / ("algorithm.yaml" if args.method == "focus" else "algorithm.json")
    server, config, source = engine_args(args, config_path, kv)
    admission = args.output / "scheduler-admissions.tsv"
    os.environ["BDLM_ONLINE_ADMISSIONS"] = str(admission)
    engine = OnlineEngine(server_args=server)
    restart = False
    try:
        info = engine.scheduler_info if args.method == "native" else engine._scheduler_init_result.scheduler_infos[0]
        write_or_verify(args.output / "manifest.json", {
            "model": args.model, "method": args.method, "corpus": corpus,
            "manifest_sha256": manifest_sha, "algorithm": config, "source": json.loads(json.dumps(source)),
            "gpu_uuid": args.gpu_uuid, "sampling": sampling, "requested_kv": kv,
            "effective_kv": info.get("max_total_num_tokens"), "max_running_requests": server.max_running_requests,
            "disable_radix_cache": server.disable_radix_cache, "disable_cuda_graph": server.disable_cuda_graph,
            "mem_fraction_static": server.mem_fraction_static})
        engine.generate(input_ids=[inputs[rid] for rid in ids[-4:]], sampling_params=sampling)
        for index, (path, trace, trace_sha) in enumerate(traces):
            flushed = engine.flush_cache()
            if getattr(flushed, "success", True) is False:
                raise RuntimeError("unable to reset engine cache before the next rate")
            result = engine.loop.run_until_complete(run_trace(
                engine, trace, trace_sha, inputs, sampling, special_ids, admission,
                load_end_ns=SCHEDULE["LOAD_END"], drain_end_ns=SCHEDULE["DRAIN_END"]))
            summary = SCHEDULE["summarize"](trace, result["requests"], MAX_ACTIVE,
                                            100 if corpus == "longbench" else 50)
            write(args.output / f"{path.stem}.receipt.json", result)
            write(args.output / f"{path.stem}.summary.json", {
                **summary, "trace_sha256": trace_sha, "engine_reset_required": result["engine_reset_required"]})
            if result["engine_reset_required"] and index + 1 < len(traces):
                restart = True
                break
    finally:
        engine.shutdown()
    if restart:
        arguments = sys.argv if args.resume_after_overload else [*sys.argv, "--resume-after-overload"]
        os.execv(sys.executable, [sys.executable, "-B", "-u", *arguments])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("focus", "native"), required=True)
    p.add_argument("--model", choices=("llada20", "llada21", "sdar"), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--trace", type=Path, nargs="+", required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--focus-root", type=Path)
    p.add_argument("--native-source", type=Path)
    p.add_argument("--kv-capacity", type=int)
    p.add_argument("--resume-after-overload", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.method == "focus" and args.focus_root is None:
        p.error("--focus-root is required for FOCUS")
    if args.method == "native" and args.model == "sdar" and args.native_source is None:
        p.error("--native-source is required for SDAR's pinned SGLang contract")
    args.output = args.output.resolve()
    args.checkpoint = args.checkpoint.resolve()
    run(args)

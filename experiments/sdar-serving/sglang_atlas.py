"""GPU-guarded SDAR atlas qualification using SGLang for every paid probe.

Stock FlowBlock W2 is deliberately unavailable until its packed physical-64
mother and absolute KV scatter are implemented on SGLang.  It is never
substituted with the active two-block controller.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path


atlas = import_module("experiments.sdar-serving.atlas_sampler")
backend_module = import_module("experiments.sdar-serving.sglang_atlas_backend")
protocol_module = import_module("experiments.sdar-serving.atlas_sampler_backend")
guard = import_module("experiments.sdar-serving.gpu_handoff")
runner_module = import_module("tools.mixedq_llada_runner")

SCHEMA = "sdar-sglang-atlas-qualification-v1"
PATHS = ("native", "flow2", "uniform")


class StockW2Unavailable(RuntimeError):
    pass


def require_paths(paths):
    if not paths or len(set(paths)) != len(paths) or set(paths) - set(PATHS):
        raise ValueError("expected unique SDAR atlas paths")
    if "flow2" in paths:
        raise StockW2Unavailable(
            "stock W2 packed physical64/virtual-tail KV scatter has no SGLang "
            "adapter; active_w2 is not a substitute"
        )


def scan_frozen(request):
    """Candidate probes use the frozen ordinary law, regardless of mother."""
    before = request.snapshot()
    frozen = backend_module.frozen_request(request.fork())
    frozen_before = frozen.snapshot()
    retired = frozen._retire()
    normalized = frozen.snapshot()
    arms = []
    for q in normalized["menu"]:
        branch = frozen.fork()
        event = branch.step(q)
        if event["head_before"] != normalized["head"] or event["offer"] != q:
            raise RuntimeError("probe target drifted from normalized frozen head/menu")
        bounds = (normalized["head"], normalized["head"] + (64 if q == 64 else 32))
        if not all(bounds[0] <= row < bounds[1] for row in event["rows"]):
            raise RuntimeError("probe rows do not belong to normalized head/tail")
        arms.append(dict(event, after_ids_sha256=atlas.digest(branch.ids),
                         probe_target_head=normalized["head"],
                         m2t_by_block={
                             str(block): sum(row // atlas.B == block
                                             for row, _, _ in event["updates"])
                             for block in sorted({row // atlas.B
                                                  for row, _, _ in event["updates"]})
                         }))
    if request.snapshot() != before:
        raise RuntimeError("SGLang probe changed its mother state or RNG")
    return dict(arms=arms, fork_prefill=frozen.backend.prompt_suffix,
                free_retired=retired, frozen_before=frozen_before,
                normalized_probe_state=normalized,
                frozen_done=frozen.done,
                padding_dirty_ignored=frozen.backend.padding_dirty_ignored)


def collect_native(request, emit):
    """Keep the native SDAR B32 mother separate from Mixed-Q candidates."""
    gate_f = gate_q = probe_f = probe_q = 0
    while not request.done:
        state = request.snapshot()
        scan = scan_frozen(request) if request.events else None
        arms = scan["arms"] if scan else []
        probe_f += sum(arm["F"] for arm in arms) + (
            (scan["fork_prefill"] or {}).get("F", 0) if scan else 0)
        probe_q += sum(arm["Q"] for arm in arms) + (
            (scan["fork_prefill"] or {}).get("Q", 0) if scan else 0)
        mother = request.step(atlas.B)
        emit(dict(
            kind=("decision" if arms else
                  "native_mother_after_frozen_free_retire" if scan and scan["frozen_done"]
                  else "bootstrap_mother"),
            path="native", requested_path="native",
            variant="sdar_native_B32_mother_frozen_ordinary_probes",
            probe_policy="FrozenAtlasRequest",
            mother_policy="AtlasRequest",
            same_policy_parity_required=False,
            state=state, scan=arms, frozen_preflight=scan,
            normalized_probe_state=scan["normalized_probe_state"] if scan else None,
            mother=mother,
            gate_observation=dict(F=0, Q=0),
        ))
    forwards = sum(e["F"] for e in request.events)
    m2t = sum(e["M2T"] for e in request.events)
    return dict(
        path="native", requested_path="native", status="complete",
        output_ids=list(request.tokens), F=forwards,
        Q=sum(e["Q"] for e in request.events),
        M2T=m2t, TPF=m2t / forwards if forwards else None,
        M2T_in_cap=sum(e["M2T_in_cap"] for e in request.events),
        padding_M2T=sum(e["padding_M2T"] for e in request.events),
        gate_observation_F=gate_f, gate_observation_Q=gate_q,
        probe_F=probe_f, probe_Q=probe_q,
        native_prompt_prefill=request.prefill,
        dN=sum(t not in request.special for t in request.tokens),
        numerical_gpu_qualification=False,
    )


def collect_one(runner, config, bind, row, paths, special_ids, emit):
    require_paths(paths)
    driver, live, base, before = backend_module.open_request(
        runner, config, bind, row, special_ids=special_ids,
    )
    try:
        results = {}
        for path in paths:
            branch = base.fork()
            if path == "uniform":
                branch = backend_module.frozen_request(branch)
                summary = atlas.collect(branch, path, row["seed"],
                                        lambda value: emit(path, value))
            else:
                summary = collect_native(branch, lambda value: emit(path, value))
            if summary["status"] != "complete" or not branch.backend.calls:
                raise RuntimeError(f"{path}: no completed SGLang projection")
            if path == "uniform":
                summary["fork_prompt_prefill"] = branch.backend.prompt_suffix
            results[path] = summary
        return results
    finally:
        backend_module.close_request(driver, live, before)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extension", "checkpoint", "checkout"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--indices", nargs="+", type=int, default=[0])
    parser.add_argument("--paths", nargs="+", choices=PATHS, default=list(PATHS))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mode", choices=("check", "run"), default="check")
    parser.add_argument("--allow-gpu", action="store_true")
    args = parser.parse_args(argv)
    if (len(set(args.indices)) != len(args.indices)
            or any(i not in range(180) for i in args.indices)):
        parser.error("unique indices in 0..179 required")
    # Fail closed before any CUDA initialization or model load.
    require_paths(args.paths)
    protocol = protocol_module.checkpoint_protocol(args.checkpoint)
    tok, rows, frozen = atlas.frozen_inputs(
        args.original, args.extension, args.checkpoint,
    )
    expected = runner_module.check_checkout(args.checkout, require_transport=True)
    report = dict(
        schema=SCHEMA, status="checked", gpu_executed=False,
        numerical_gpu_qualification=False, backend="SGLang ModelRunner",
        requested_paths=args.paths, requested_indices=args.indices,
        completed_trajectories=[], inputs=frozen, protocol=protocol,
        checkout=str(args.checkout.resolve()),
        code_sha256={Path(file).name: sha256(Path(file).read_bytes()).hexdigest()
                     for file in (__file__, backend_module.__file__,
                                  atlas.__file__, protocol_module.__file__)},
        differences_from_llada={
            "native": "SDAR atlas B32 mother; candidates use FrozenAtlasRequest ordinary rows and are not same-policy parity arms",
            "uniform": "FrozenAtlasRequest ordinary row/debt policy; SDAR checkpoint sampling and per-block fallback remain model-specific",
            "stock_w2": "archived packed physical64 mother is independent; no SGLang adapter qualified",
            "prompt": "native pays complete B32 prefix blocks; frozen forks separately pay and report the remaining prompt suffix",
        },
        stock_w2_sglang_supported=False,
    )
    if args.mode == "check":
        print(json.dumps(report, sort_keys=True))
        return 0
    from bdlm_serving.runtime import mixedq_tp

    group = mixedq_tp.from_env()
    published = args.output
    if group is not None:
        # Tensor parallel: every rank samples the same trajectories on its own GPU; rank 0's
        # directory is the atlas of record and the others are compared with it.
        os.environ["CUDA_VISIBLE_DEVICES"] = group.visible_device
        args.output = group.output_dir(args.output)
        group.start_peers(Path(str(published) + ".tp-peers"))
    if (not args.allow_gpu or args.device != "cuda:0"
            or args.output.exists()
            or os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE") != "mixedq_sdar_models"):
        parser.error("run requires the GPU guard, fresh output and SDAR model plugin")
    if group is None:
        report["device_uuid"] = guard.verify_device(
            int(os.environ.get("SDAR_PHYSICAL_GPU", "-1")),
        )
    else:
        verify_devices = import_module("experiments.sdar-serving.tp2_handoff").verify_devices
        report["device_uuids"] = list(verify_devices())
    args.output.mkdir(parents=True, exist_ok=False)
    report["status"] = "loading"

    def save():
        (args.output / "manifest.json").write_text(
            json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
        )

    save()
    config = json.loads((args.checkpoint / "config.json").read_text())
    identity = {"SDARForCausalLM": ("SDARForCausalLM", "mixedq_sdar_models.sdar"),
                "SDARMoeForCausalLM": ("SDARMoeForCausalLM", "mixedq_sdar_models.sdar_moe")}.get(
                    (config.get("architectures") or [None])[0])
    if identity is None:
        raise ValueError("not the SDAR checkpoint")
    args.backend, args.benchmark = "flashinfer_fa2", False

    def exercise(runner, config, _result, bind):
        report["gpu_executed"] = True
        for row in rows:
            if row["index"] not in args.indices:
                continue
            streams = {}
            try:
                for path in args.paths:
                    streams[path] = (args.output / f"{row['index']:03d}-{path}.jsonl").open("x")

                def emit(path, record):
                    streams[path].write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                    streams[path].flush()

                results = collect_one(
                    runner, config, bind, row, args.paths, tok.all_special_ids, emit,
                )
                for path, summary in results.items():
                    emit(path, dict(kind="summary", **summary))
                    report["completed_trajectories"].append([row["index"], path])
                save()
            finally:
                for stream in streams.values():
                    stream.close()
        report["status"] = "complete"
        save()

    try:
        runner_module.run(
            args, config, report, expected, exercise_loaded=exercise,
            max_tokens=2048, max_requests=2,
            model_identity=identity,
        )
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    if group is not None:
        _ATLAS_PRIMARY["report"] = str(args.output)
        report["tensor_parallel"] = group.finish(published, compare=_compare_atlas_rank)
        save()
    return 0


def _atlas_summaries(output: Path) -> dict:
    summaries = {}
    for path in sorted(output.glob("*-*.jsonl")):
        lines = path.read_text().splitlines()
        if lines:
            last = json.loads(lines[-1])
            if last.get("kind") == "summary":
                summaries[path.name] = {
                    key: last.get(key) for key in
                    ("status", "F", "Q", "M2T", "M2T_in_cap", "padding_M2T", "dN", "output_ids")}
    return summaries


def _compare_atlas_rank(rank, peer_output):
    primary = _ATLAS_PRIMARY["report"]
    mine = _atlas_summaries(Path(primary))
    theirs = _atlas_summaries(peer_output)
    return {"rank": rank, "agree": mine == theirs, "trajectories": len(theirs)}


_ATLAS_PRIMARY = {}


if __name__ == "__main__":
    raise SystemExit(main())

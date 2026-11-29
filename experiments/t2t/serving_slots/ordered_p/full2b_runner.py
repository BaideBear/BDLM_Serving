"""Deployable frozen90 runner for the direct two-block (2B) arm.

It is intentionally *not* a launcher: it never reserves a card, starts a
background job or pushes.  The operator must provide a card they already own
and pass ``--confirm-own-card``.

Examples (paths on the receipt host):

    python -m experiments.t2t.serving_slots.ordered_p.full2b_runner reference
    python -m experiments.t2t.serving_slots.ordered_p.full2b_runner probe \
        --model llada21 --checkpoint /data0/ysy/models/LLaDA2.1-mini \
        --samples /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/samples.json \
        --reference /data1/project_data/gx-erqw-20261123/runtime/t2t-native-1125/prefix90/native32 \
        --out /tmp/full2b-llada-probe.json --gate-control

    python -m experiments.t2t.serving_slots.ordered_p.full2b_runner run \
        --model llada21 --checkpoint ... --samples ... --reference ... \
        --out /data1/project_data/gx-erqw-20261123/results/full2b-llada-q64-v1 \
        --gpu-uuid GPU-... --confirm-own-card
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

from experiments.t2t.serving_slots.ordered_p import full2b_common as common

REPO = Path(__file__).resolve().parents[4]


def _sha(path: Path) -> str:
    from hashlib import sha256

    return sha256(Path(path).read_bytes()).hexdigest()


def _save_new(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with tmp.open("x") as handle:
        json.dump(obj, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.link(tmp, path)
    tmp.unlink()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except Exception:
        return None


def _check_idle(gpu_uuid: str) -> dict:
    """Refuse to allocate if any process already owns the requested card."""
    if not gpu_uuid:
        raise ValueError("--gpu-uuid is required for run")
    try:
        apps = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_uuid, "--query-compute-apps=pid",
             "--format=csv,noheader"],
            text=True, stderr=subprocess.STDOUT,
        ).strip()
        memory = subprocess.check_output(
            ["nvidia-smi", "-i", gpu_uuid, "--query-gpu=memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:  # pragma: no cover - host tooling
        raise RuntimeError(f"cannot inspect {gpu_uuid}: {exc}") from exc
    if apps:
        raise RuntimeError(f"{gpu_uuid} already has compute processes: {apps.splitlines()}")
    return dict(gpu_uuid=gpu_uuid, compute_apps=apps, memory_utilisation=memory)


def _load_tasks(samples: Path):
    from bdlm_serving.evaluation.frozen90 import load_tasks

    return load_tasks(samples)


def _summarise(rows: list[dict], model: str) -> dict:
    def cohort(indices):
        take = [r for r in rows if r["index"] in indices]
        if not take:
            return dict(requests=0)
        n = sum(r["N"] for r in take)
        q = sum(r["decoder_Q"] for r in take)
        tpf = [r["TPF"] for r in take if r["TPF"] is not None]
        te = [r["TE"] for r in take if r["TE"] is not None]
        return dict(
            requests=len(take),
            correct=sum(bool(r["correct"]) for r in take),
            N=n,
            F=sum(r["F"] for r in take),
            Q=sum(r["Q"] for r in take),
            decoder_Q=q,
            macro_TPF=(sum(tpf) / len(tpf)) if tpf else None,
            pooled_TE=(n / q) if q else None,
            mean_TE=(sum(te) / len(te)) if te else None,
            probe_ok=all(r["probe"]["ok"] for r in take),
            attention_mask_verified=sum(bool(r.get("attention_mask_verified")) for r in take),
            logits_checked=sum(bool(r.get("logits_equality", {}).get("checked")) for r in take),
            logits_bitwise_equal=sum(
                r.get("logits_equality", {}).get("bitwise_equal") is True for r in take
            ),
            dual_events=sum(r["probe"]["dual_events"] for r in take),
            full_ab_events=sum(r["probe"]["full_ab_events"] for r in take),
            gate_witness=sum(r["probe"]["gate_witness"] for r in take),
        )

    return dict(
        schema=common.SCHEMA,
        model=model,
        block=common.spec(model).block,
        offer=common.spec(model).offer,
        original30=cohort(range(0, 30)),
        new60=cohort(range(30, 90)),
        full90=cohort(range(0, 90)),
    )


def _manifest(model: str, args, indices, handle) -> dict:
    sources = [
        Path(__file__),
        Path(__file__).with_name("full2b_common.py"),
        Path(__file__).with_name("full2b_exec.py"),
        Path(__file__).with_name("full2b_probe.py"),
        Path(__file__).with_name("full2b_moe.py"),
        Path(__file__).with_name("llada_open32_cuda.py"),
        REPO / "bdlm_serving/methods/t2t/llada_budget_request.py",
        REPO / "experiments/t2t/serving_slots/llada_fixed_family_eval.py",
        REPO / "experiments/t2t/serving_slots/gemma_fixed_dual.py",
        REPO / "experiments/t2t/serving_slots/gemma_fixed_dual_eval.py",
        REPO / "experiments/t2t/serving_slots/gemma_wave_kv.py",
    ]
    spec = common.spec(model)
    manifest = dict(
        schema=common.SCHEMA,
        state="running",
        model=model,
        offer=spec.offer,
        block=spec.block,
        executor=spec.executor,
        admission=spec.admission,
        route=spec.route,
        checkpoint=str(args.checkpoint),
        samples=str(args.samples),
        samples_sha256=_sha(args.samples),
        indices=list(indices),
        max_new_tokens=2048,
        gpu_uuid=args.gpu_uuid,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        idle=args.idle,
        sources={str(p.relative_to(REPO)): _sha(p) for p in sources if p.is_file()},
        command=list(sys.argv),
        git_commit=_git_commit(),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        no_push=True,
        claims=dict(
            attention_mask_verified=True,
            full_model_logits_bitwise_equal="not_checked_here",
        ),
    )
    if model == "llada21":
        manifest["reference"] = str(args.reference)
        manifest["checkpoint_fingerprint"] = handle.get("fingerprint")
        manifest["weights"] = handle.get("weights")
    else:
        manifest["processor"] = type(handle.processor).__name__
    return manifest


def _run_llada(args, out: Path, indices) -> dict:
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from experiments.t2t.serving_slots.ordered_p import full2b_exec
    from experiments.t2t.serving_slots.ordered_p import full2b_moe

    if args.reference is None:
        raise ValueError("LLaDA run needs --reference or BDLM_LLADA_REFERENCE")
    os.environ["BDLM_LLADA_REFERENCE"] = str(args.reference)
    handle = worker.load(args.checkpoint)
    tasks = _load_tasks(args.samples)
    root = worker.reference_root()
    context = (full2b_moe.moe_physical_isolation(handle["model"])
               if getattr(args, "moe_isolation", False) else nullcontext(None))
    with context as moe_meta:
        manifest = _manifest("llada21", args, indices, handle)
        manifest["moe_isolation"] = moe_meta
        _save_new(out / "run.json", manifest)
        rows = []
        for index in indices:
            task = tasks[index]
            ref = json.loads((root / f"{index:02d}-native32.json").read_bytes())
            prompt, how = worker.canonical_prompt(handle["tok"], task, ref["prompt_ids"])
            row = full2b_exec.eval_llada(
                handle, task, prompt, require_dual=False, moe_meta=moe_meta
            )
            row["prompt_encoding"] = how
            row["reference"] = str(root / f"{index:02d}-native32.json")
            _save_new(out / f"{index:02d}.json", row)
            rows.append(row)
            print(json.dumps(dict(
                kind="case", index=index, correct=row["correct"], N=row["N"],
                F=row["F"], Q=row["Q"], mask_verified=row["attention_mask_verified"],
                logits_checked=row["logits_equality"]["checked"],
                moe_split_calls=row["moe_isolation"].get("split_calls"),
                probe_ok=row["probe"]["ok"],
            ), separators=(",", ":")), file=sys.stderr, flush=True)
        return dict(manifest=manifest, rows=rows, moe_meta=moe_meta)


def _run_gemma(args, out: Path, indices) -> dict:
    from experiments.t2t.serving_slots import shared_gemma_worker as worker
    from experiments.t2t.serving_slots.ordered_p import full2b_exec

    handle = worker.load(args.checkpoint)
    tasks = _load_tasks(args.samples)
    manifest = _manifest("gemma", args, indices, handle)
    _save_new(out / "run.json", manifest)
    rows = []
    for index in indices:
        row = full2b_exec.eval_gemma(handle, tasks[index], require_dual=False)
        _save_new(out / f"{index:02d}.json", row)
        rows.append(row)
        print(json.dumps(dict(
            kind="case", index=index, correct=row["correct"], N=row["N"],
            F=row["F"], Q=row["Q"], mask_verified=row["attention_mask_verified"],
            logits_checked=row["logits_equality"]["checked"],
            probe_ok=row["probe"]["ok"],
        ), separators=(",", ":")), file=sys.stderr, flush=True)
    return dict(manifest=manifest, rows=rows)


def run(args) -> int:
    if not args.confirm_own_card:
        raise SystemExit("refusing to run without --confirm-own-card")
    if not args.gpu_uuid:
        raise SystemExit("refusing to run without --gpu-uuid")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, args.gpu_uuid):
        raise SystemExit("CUDA_VISIBLE_DEVICES must be unset or exactly --gpu-uuid")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
    idle = None if args.skip_idle_check else _check_idle(args.gpu_uuid)
    args.idle = idle
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"output already exists: {out}")
    out.mkdir(parents=True)
    os.umask(0o077)
    if args.model == "llada21":
        result = _run_llada(args, out, args.indices)
    else:
        result = _run_gemma(args, out, args.indices)
    summary = _summarise(result["rows"], args.model)
    complete = dict(
        schema=common.SCHEMA,
        status="complete" if args.indices == tuple(range(90)) else "partial",
        run_sha256=_sha(out / "run.json"),
        cases={f"{r['index']:02d}.json": _sha(out / f"{r['index']:02d}.json")
               for r in result["rows"]},
        summary=summary,
        probe_ok=all(r["probe"]["ok"] for r in result["rows"]),
        attention_mask_verified=sum(
            bool(r.get("attention_mask_verified")) for r in result["rows"]
        ),
        logits_checked=sum(
            bool(r.get("logits_equality", {}).get("checked")) for r in result["rows"]
        ),
        logits_bitwise_equal=sum(
            r.get("logits_equality", {}).get("bitwise_equal") is True
            for r in result["rows"]
        ),
        claim="attention-mask verified; full-model logits bitwise equality is not claimed",
        moe_isolation=result.get("moe_meta"),
        gate_witness=sum(r["probe"]["gate_witness"] for r in result["rows"]),
        dual_events=sum(r["probe"]["dual_events"] for r in result["rows"]),
        full_ab_events=sum(r["probe"]["full_ab_events"] for r in result["rows"]),
    )
    _save_new(out / "complete.json", complete)
    print(json.dumps(complete, sort_keys=True, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reference", help="pure CPU contract; no torch or weights")
    for name in ("probe", "run"):
        p = sub.add_parser(name)
        p.add_argument("--model", choices=("llada21", "gemma"), required=True)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--samples", type=Path, required=True)
        p.add_argument("--reference", type=Path, default=None,
                       help="LLaDA native reference directory")
        p.add_argument("--index", type=int, default=0)
        p.add_argument("--indices", default="0-89")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--gate-control", action="store_true")
        p.add_argument("--gpu-uuid", default=None)
        p.add_argument("--confirm-own-card", action="store_true")
        p.add_argument("--skip-idle-check", action="store_true")
        p.add_argument("--moe-isolation", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "reference":
        from experiments.t2t.serving_slots.ordered_p import full2b_probe

        result = full2b_probe.reference()
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0 if result["ok"] else 1
    if args.command == "probe":
        from experiments.t2t.serving_slots.ordered_p import full2b_probe

        return full2b_probe.main([
            "probe", "--model", args.model, "--checkpoint", str(args.checkpoint),
            "--samples", str(args.samples), "--index", str(args.index),
            "--out", str(args.out),
            *(["--reference", str(args.reference)] if args.reference else []),
            *(["--gate-control"] if args.gate_control else []),
            *(["--gpu-uuid", args.gpu_uuid] if getattr(args, "gpu_uuid", None) else []),
            *(["--skip-idle-check"] if getattr(args, "skip_idle_check", False) else []),
            *(["--confirm-own-card"] if args.confirm_own_card else []),
        ])
    args.indices = common.parse_indices(args.indices)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

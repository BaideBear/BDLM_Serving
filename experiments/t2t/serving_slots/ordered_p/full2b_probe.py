"""Admission probe for the direct two-block (2B) arm.

Two entry points:

``reference``
    Pure CPU contract check (no torch, no weights).  It proves the row and
    visibility rules, and that a gated/W2 configuration is rejected.

``probe``
    One real GPU request.  It loads the pinned checkpoint, executes the direct
    dense A+B arm, and fails unless every layer passes the block-causal audit.
    ``--gate-control`` additionally runs the registered gated control on the
    same prompt and requires it to open later (or not at all).

This module never reserves a GPU and never starts a multi-request run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from experiments.t2t.serving_slots.ordered_p import full2b_common as common


def _truth(queries, keys, block, anchor=0):
    return [
        [common.expected_visible(q, k, block, anchor) for k in keys]
        for q in queries
    ]


def _flip(mask, i, j):
    out = [list(row) for row in mask]
    out[i][j] = not out[i][j]
    return out


def _mask_cases():
    cases = []
    # LLaDA uses absolute 32-token physical blocks.
    queries = [70, 71, 102, 103]
    keys = list(queries)
    mask = _truth(queries, keys, 32, 0)
    cases.append(("llada", "aligned", mask, queries, keys, 32, 0, True))
    cases.append(("llada", "head-sees-tail", _flip(mask, 0, 2), queries, keys, 32, 0, False))
    cases.append(("llada", "tail-blind-to-head", _flip(mask, 2, 0), queries, keys, 32, 0, False))
    # Gemma blocks are anchored at the logical request origin.
    queries = [140, 300, 400, 500]
    keys = list(queries)
    mask = _truth(queries, keys, 256, 137)
    cases.append(("gemma", "origin-anchored", mask, queries, keys, 256, 137, True))
    cases.append(("gemma", "head-sees-tail", _flip(mask, 0, 2), queries, keys, 256, 137, False))
    cases.append(("gemma", "tail-blind-to-head", _flip(mask, 2, 0), queries, keys, 256, 137, False))
    return cases


def reference() -> dict:
    """Return a fully serialisable CPU contract receipt."""
    detail = {"schema": common.SCHEMA, "checks": []}

    def check(name, ok, **extra):
        detail["checks"].append(dict(name=name, ok=bool(ok), **extra))
        return bool(ok)

    llada = common.spec("llada21")
    gemma = common.spec("gemma")
    check("llada-constants", llada.block == 32 and llada.offer == 64,
          block=llada.block, offer=llada.offer)
    check("gemma-constants", gemma.block == 256 and gemma.offer == 512,
          block=gemma.block, offer=gemma.offer)

    aligned = common.dense_joint_rows(64, 64, 64 + 2048, 32)
    check("llada-two-full-blocks", aligned == tuple(range(64, 128)),
          rows=len(aligned), first=aligned[0], last=aligned[-1])
    unaligned = common.dense_joint_rows(0, 5, 5 + 2048, 32)
    check("llada-prompt-partial-block", unaligned == tuple(range(5, 64)),
          rows=len(unaligned), first=unaligned[0], last=unaligned[-1])
    check("llada-dirty-union",
          common.dense_joint_rows(64, 64, 64 + 2048, 32, dirty=[70, 130])
          == tuple(sorted(set(range(64, 128)) | {70, 130})),
          rows=len(common.dense_joint_rows(64, 64, 64 + 2048, 32, dirty=[70, 130])))
    terminal = common.dense_joint_rows(64, 64, 96, 32)
    check("llada-terminal-head-only", terminal == tuple(range(64, 96)),
          rows=len(terminal))
    gemma_aligned = common.dense_joint_rows(137, 137, 137 + 2048, 256)
    check("gemma-two-full-blocks", gemma_aligned == tuple(range(137, 649)),
          rows=len(gemma_aligned), first=gemma_aligned[0], last=gemma_aligned[-1])
    gemma_short = common.dense_joint_rows(137, 137, 137 + 300, 256)
    check("gemma-short-tail-keeps-valid-rows", gemma_short == tuple(range(137, 437)),
          rows=len(gemma_short), last=gemma_short[-1])

    for model, name, mask, queries, keys, block, anchor, want_ok in _mask_cases():
        bad = common.audit_bool_visibility(mask, queries, keys, block, anchor)
        check(f"{model}-bool-{name}", (not bad) is want_ok, violations=bad[:4])
        bias = [[0.0 if v else -3.4e38 for v in row] for row in mask]
        bad = common.audit_additive_visibility(bias, queries, keys, block, anchor)
        check(f"{model}-additive-{name}", (not bad) is want_ok, violations=bad[:4])

    gate = common.gate_evidence(32, 32)
    check("quarter-gate-would-block-full-head", gate["quarter_would_block"] and
          gate["open_defies_quarter_gate"], gate=gate)
    gate = common.gate_evidence(8, 32)
    check("quarter-gate-allows-25pct-head", not gate["quarter_would_block"], gate=gate)
    gate = common.gate_evidence(256, 256)
    check("gemma-quarter-gate-would-block", gate["quarter_would_block"], gate=gate)

    for kwargs in (
        dict(route="sparse"),
        dict(route="flowblock_w2"),
        dict(top_gate="half"),
        dict(top_gate="quarter"),
        dict(spawn_threshold=0.8),
        dict(policy={"flowblock_spawn_threshold": 0.8}),
        dict(policy={"top_gate": "half"}),
    ):
        check(f"reject-{sorted(kwargs)}", bool(common.gated_policy_reasons(**kwargs)), **kwargs)

    llada_event = dict(
        phase="dense_joint",
        rows=list(range(64, 128)),
        full2b=dict(
            head_start=64, lo=64, split=96, end=128, has_next=True,
            head_masks=32, head_width=32, dirty=[],
            expected_rows=list(range(64, 128)), phase="dense_joint",
            rows=list(range(64, 128)), sampled=list(range(64, 128)), cap=64,
        ),
    )
    row = common.audit_llada_event(llada_event, 64, 64 + 2048)
    check("llada-event-full-ab", row["ok"] and row["two_full_blocks"] and
          row["gate"]["open_defies_quarter_gate"], row=row)
    truncated = dict(llada_event, rows=list(range(64, 96)))
    truncated["full2b"] = dict(llada_event["full2b"], rows=list(range(64, 96)))
    row = common.audit_llada_event(truncated, 64, 64 + 2048)
    check("llada-event-rejects-head-only", not row["ok"], why=row["violations"])

    gemma_event = dict(
        route="dense_joint",
        ordinal=0,
        positions=list(range(137, 649)),
        dirty_before_absolute=[],
        head_mask_before=256,
        opened=1,
    )
    row = common.audit_gemma_event(gemma_event, 137, 137 + 2048)
    check("gemma-event-full-ab", row["ok"] and row["two_full_blocks"] and
          row["tail_opened"] and row["gate"]["open_defies_quarter_gate"], row=row)
    row = common.audit_gemma_event(dict(gemma_event, positions=list(range(137, 393))),
                                   137, 137 + 2048)
    check("gemma-event-rejects-head-only", not row["ok"], why=row["violations"])
    row = common.audit_gemma_event(dict(gemma_event, opened=2), 137, 137 + 2048)
    check("gemma-event-rejects-wrong-open-ordinal", not row["ok"], why=row["violations"])
    row = common.audit_gemma_event(dict(gemma_event, route="sparse"), 137, 137 + 2048)
    check("gemma-event-rejects-sparse", not row["ok"], why=row["violations"])

    agg = common.aggregate(
        "llada21",
        [llada_event],
        64,
        64 + 2048,
        require_dual=True,
    )
    check("aggregate-llada", agg["ok"] and agg["dual_events"] == 1 and
          agg["full_ab_events"] == 1, aggregate=agg)
    agg = common.aggregate(
        "gemma", [gemma_event], 137, 137 + 2048, require_dual=True
    )
    check("aggregate-gemma", agg["ok"] and agg["dual_events"] == 1 and
          agg["full_ab_events"] == 1, aggregate=agg)

    detail["ok"] = all(c["ok"] for c in detail["checks"])
    detail["failed"] = [c for c in detail["checks"] if not c["ok"]]
    return detail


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


def _load_tasks(samples: Path):
    from bdlm_serving.evaluation.frozen90 import load_tasks

    return load_tasks(samples)


def _probe_llada(args) -> dict:
    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from experiments.t2t.serving_slots.ordered_p import full2b_exec

    if not 0 <= args.index < 90:
        raise ValueError("probe index must lie in [0,89]")
    if args.reference:
        os.environ["BDLM_LLADA_REFERENCE"] = str(args.reference)
    handle = worker.load(args.checkpoint)
    tasks = _load_tasks(args.samples)
    task = tasks[args.index]
    root = worker.reference_root()
    ref = json.loads((root / f"{args.index:02d}-native32.json").read_bytes())
    prompt, how = worker.canonical_prompt(handle["tok"], task, ref["prompt_ids"])
    row = full2b_exec.eval_llada(handle, task, prompt, require_dual=True)
    row["prompt_encoding"] = how
    if args.gate_control:
        from bdlm_serving.methods.t2t.budget_family import Law
        from experiments.t2t.serving_slots import llada_fixed_family_eval as ev

        control = ev.evaluate_fixed(
            handle["model"], handle["tok"], task, prompt, 64, Law(),
            cross=("quarter", False), coverage="sparse",
        )
        control_probe = common.aggregate(
            "llada21", control["trace"], len(prompt), len(prompt) + ev.CAP,
            require_dual=False,
        )
        arm_first = min(
            (i for i, e in enumerate(row["trace"]) if e.get("phase") == "dense_joint"),
            default=None,
        )
        control_first = min(
            (i for i, e in enumerate(control["trace"]) if e.get("phase") == "dense_joint"),
            default=None,
        )
        if arm_first is None:
            raise RuntimeError("gate control: arm never took dense_joint")
        if control_first is not None and control_first <= arm_first:
            raise RuntimeError(
                "gate control did not discriminate: "
                f"arm first dense tick={arm_first}, control={control_first}"
            )
        row["gate_control"] = dict(
            ok=True,
            arm_first_dense_tick=arm_first,
            control_first_dense_tick=control_first,
            control_probe=control_probe,
        )
    return row


def _probe_gemma(args) -> dict:
    from experiments.t2t.serving_slots import shared_gemma_worker as worker
    from experiments.t2t.serving_slots.ordered_p import full2b_exec

    if not 0 <= args.index < 90:
        raise ValueError("probe index must lie in [0,89]")
    handle = worker.load(args.checkpoint)
    tasks = _load_tasks(args.samples)
    task = tasks[args.index]
    row = full2b_exec.eval_gemma(handle, task, require_dual=True)
    if args.gate_control:
        from bdlm_serving.methods.t2t.budget_family import Law
        from experiments.t2t.serving_slots import gemma_fixed_dual_eval as ev

        data = handle.processor.apply_chat_template(
            [{"role": "user", "content": task["prompt"]}],
            tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors="pt",
        ).to(handle.device)
        control = ev.audited(
            handle.model, data, seed=int(task["seed"]), q=512, ablation="00",
            policy={"top_gate": "half"}, law=Law(),
        )
        arm_first = min(
            (i for i, e in enumerate(row["trace"]) if e.get("route") == "dense_joint"),
            default=None,
        )
        control_first = min(
            (i for i, e in enumerate(control["trace"]) if e.get("route") == "dense_joint"),
            default=None,
        )
        if arm_first is None:
            raise RuntimeError("gate control: arm never took dense_joint")
        if control_first is not None and control_first <= arm_first:
            raise RuntimeError(
                "gate control did not discriminate: "
                f"arm first dense tick={arm_first}, control={control_first}"
            )
        row["gate_control"] = dict(
            ok=True,
            arm_first_dense_tick=arm_first,
            control_first_dense_tick=control_first,
        )
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("reference", help="pure CPU row/mask contract")
    probe = sub.add_parser("probe", help="one real GPU admission probe")
    probe.add_argument("--model", choices=("llada21", "gemma"), required=True)
    probe.add_argument("--checkpoint", type=Path, required=True)
    probe.add_argument("--samples", type=Path, required=True)
    probe.add_argument("--reference", type=Path, default=None,
                       help="LLaDA native reference directory (or BDLM_LLADA_REFERENCE)")
    probe.add_argument("--index", type=int, default=0)
    probe.add_argument("--out", type=Path, required=True)
    probe.add_argument("--gate-control", action="store_true",
                       help="also run a gated control and require it to open later")
    probe.add_argument("--gpu-uuid", default=None)
    probe.add_argument("--confirm-own-card", action="store_true")
    probe.add_argument("--skip-idle-check", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "reference":
        result = reference()
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0 if result["ok"] else 1
    if args.out.exists():
        raise FileExistsError(args.out)
    if not args.confirm_own_card:
        raise SystemExit("refusing to probe without --confirm-own-card")
    if args.gpu_uuid:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, args.gpu_uuid):
            raise SystemExit("CUDA_VISIBLE_DEVICES must be unset or exactly --gpu-uuid")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
        if not args.skip_idle_check:
            from experiments.t2t.serving_slots.ordered_p import full2b_runner

            full2b_runner._check_idle(args.gpu_uuid)
    row = _probe_llada(args) if args.model == "llada21" else _probe_gemma(args)
    _save_new(args.out, row)
    print(json.dumps(dict(
        ok=True,
        model=row["model"],
        index=row["index"],
        correct=row["correct"],
        N=row["N"],
        F=row["F"],
        Q=row["Q"],
        probe=row["probe"],
        gate_control=row.get("gate_control"),
        out=str(args.out),
    ), sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

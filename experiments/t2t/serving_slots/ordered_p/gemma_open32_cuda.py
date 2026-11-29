"""GPU probe for the DiffusionGemma OPEN32 S/L contrast.

Runs on the caller's current CUDA device.  This module never sets
``CUDA_VISIBLE_DEVICES``, never allocates or reserves a card, and refuses to
run on CPU.  The caller owns device selection, the model snapshot and the
lease/holder handshake.

What the probe establishes
--------------------------
* ``S`` never opens; its tape has no OPEN event and no accepted decision.
* ``L`` and ``S`` use exactly the same frozen ``p`` (digest equality).
* Before ``L``'s first OPEN, the two ordinary traces are identical in
  positions, sampled rows and sampled token IDs.
* The first OPEN after the 1/4 tail signal is exactly 32 physical rows and
  every one of the 85 projection streams is 32 wide (no dense B-row work).
* A tail OPEN leaves the head sampler clock, residency and acceptance
  unchanged; only the tail canvas is initialized.
* No commit publishes ``0 < n < B`` rows.  A separate ``partial-commit``
  command attempts ``sampler.commit()`` and ``request._commit()`` at that
  state and requires the specific "Incomplete terminal sweep" failure.

There is no dense reference and no dense replay.  Correctness comes from the
physical receipts and the paired pre-open trace.

Commands (the caller owns the GPU; do not export CUDA_VISIBLE_DEVICES here):
  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_cuda \
    probe --checkpoint "$DG_CHECKPOINT" --samples "$DATA/samples.json" \
    --index 0 --p 1/4 --q 32

  ../venv/bin/python -u -m experiments.t2t.serving_slots.ordered_p.gemma_open32_cuda \
    partial-commit --checkpoint "$DG_CHECKPOINT" --samples "$DATA/samples.json" \
    --index 0 --p 1/4 --q 32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from bdlm_serving.evaluation.frozen90 import load_tasks
try:  # worktree package layout
    from .gemma_open32 import (
        B, FULL, OPEN_ROWS, P, Open32Error, OpenToken, audit_pair, audit_report,
        inject_stage, request_class,
    )
except ImportError:  # flat A800 stage layout
    from gemma_open32 import (
        B, FULL, OPEN_ROWS, P, Open32Error, OpenToken, audit_pair, audit_report,
        inject_stage, request_class,
    )


def _cuda_only():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("DiffusionGemma OPEN32 requires CUDA; this host has no visible device")
    return torch.cuda.current_device()


def _data(handle, task):
    return handle.processor.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors="pt").to(handle.device)


def load_stack(checkpoint):
    """Load the pinned model exactly as the p-only runner does.

    No ``shared_gemma_worker`` and no ``unified_gemma``: those belong to a
    different executor.  The request stack is the stage's
    ``gemma_fixed_dual.AblationRequest`` (preferred by ``inject_stage``).
    """
    import torch
    from transformers import AutoProcessor, DiffusionGemmaForBlockDiffusion

    inject_stage()
    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = DiffusionGemmaForBlockDiffusion.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", experts_implementation="grouped_mm",
        device_map={"": "cuda:0"}).eval()
    eos = model.generation_config.eos_token_id
    eos = () if eos is None else (eos,) if isinstance(eos, int) else tuple(eos)
    special = frozenset(processor.tokenizer.all_special_ids).union(
        eos, (model.generation_config.pad_token_id,))
    return SimpleNamespace(model=model, processor=processor, device=model.device,
                           special_ids=special)


def run_request(handle, task, *, arm, p, q, max_new_tokens=2048):
    """Run one arm to completion and return its audited report."""
    _cuda_only()
    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm=arm, p=p, q=q, seed=task["seed"],
              max_new_tokens=max_new_tokens)
    while req.status == "ready":
        req.step(q)
    report = req.report()
    report["failures"] = audit_report(report, arm=arm, p=p)
    return report


def probe(handle, task, *, p, q, max_new_tokens=2048):
    """Primary S/L contrast plus the no-partial-commit receipt."""
    control = run_request(handle, task, arm="S", p=p, q=q, max_new_tokens=max_new_tokens)
    treatment = run_request(handle, task, arm="L", p=p, q=q, max_new_tokens=max_new_tokens)
    failures, exposed = audit_pair(control, treatment, p=p)
    return dict(verdict="pass" if not failures else "fail",
                failures=failures, exposed=exposed, p=str(p), q=q,
                control=control, treatment=treatment)


def _force_tail_open(req):
    """Open the next block's first 32 rows on the request's real paid state.

    No residency or acceptance is fabricated here.  The caller must have built
    the head's KV with real paid forwards (see ``_capture_run``).
    """
    token = OpenToken("tail", req.origin + B, req.origin, req.tick, req.tick)
    return req._open_call(token)


def _force_tail_open_perturbed(req, *, perturb):
    """Force the tail OPEN, optionally changing C's first input ID after spawn."""
    import torch

    if perturb != "C":
        return _force_tail_open(req)
    spawn = req._spawn

    def changed():
        canvas = spawn()
        with torch.inference_mode():
            canvas.sampler.ids[0, 0] = (
                int(canvas.sampler.ids[0, 0]) + 1) % canvas.sampler.vocab
        return canvas

    req._spawn = changed
    try:
        token = OpenToken("tail", req.origin + B, req.origin, req.tick, req.tick)
        return req._open_call(token)
    finally:
        req._spawn = spawn


def _math_run(handle, task, *, q, p, perturb):
    """Explicitly synthetic cross-block math test with fixed same-width paid rows.

    The head KV is built by one real paid q-row forward; the tail KV by one
    real paid 32-row OPEN.  The measured forward is a fixed geometry: the same
    number of head rows and tail rows, both already paid.  This isolates the
    block-causal math from the policy's natural overlap.
    """
    import torch

    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm="L", p=p, q=q, seed=task["seed"],
              max_new_tokens=2048)
    width = min(q, OPEN_ROWS)
    req.pending = None
    build = req.step(q)             # real paid head build (q rows)
    if perturb == "C":
        open_event = _force_tail_open_perturbed(req, perturb="C")
    else:
        if perturb == "A":
            with torch.inference_mode():
                req.sampler.ids[0, 0] = (
                    int(req.sampler.ids[0, 0]) + 1) % req.sampler.vocab
        open_event = _force_tail_open(req)
    head, tail = req._head_canvas(), req.tail
    base = req.origin
    pos = tuple(range(base, base + width)) + tuple(range(base + B, base + B + width))
    captured, hooks = [], []

    def hook(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured.append(hidden.detach().clone())

    for layer in handle.model.model.decoder.layers:
        hooks.append(layer.register_forward_hook(hook))
    try:
        event = req._run([head, tail], pos, set(pos), (), (), 2 * width, "sparse")
    finally:
        for handle_hook in hooks:
            handle_hook.remove()
    head_hidden = [hidden[0, :width].float().cpu() for hidden in captured]
    tail_hidden = [hidden[0, width:2 * width].float().cpu() for hidden in captured]
    return dict(valid=True, synthetic_math=True, fixed_same_width=width,
                head=head_hidden, tail=tail_hidden, event=event,
                open_event=open_event,
                preparatory_F=2, preparatory_Q=build["q"] + open_event["q"],
                measured_F=1, measured_Q=2 * width,
                head_built=len(req.rows.initialized),
                tail_built=len(req.tail.rows.initialized),
                origin=req.origin, head_start=base, tail_start=base + B)


def exposure(handle, task, *, q, p):
    """Real policy exposure: strict registered OPEN signals, actual next route.

    No forced open.  If the measured policy forward after a true OPEN has no
    tail rows, this reports that zero rather than relabelling it as efficacy.
    """
    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm="L", p=p, q=q, seed=task["seed"],
              max_new_tokens=2048)
    open_event = None
    measured = None
    while req.status == "ready":
        event = req.step(q)
        if event.get("route") == "open32":
            open_event = event
            if req.status == "ready":
                measured = req.step(q)
            break
    head_part = tail_part = None
    if measured:
        head_part = next((part for part in measured["parts"]
                          if part["ordinal"] == req.ordinal), None)
        tail_part = next((part for part in measured["parts"]
                          if part["ordinal"] == req.ordinal + 1), None)
    head_width = len(head_part["rows"]) if head_part else 0
    tail_width = len(tail_part["rows"]) if tail_part else 0
    return dict(exposed=bool(tail_width), open_event=open_event, measured=measured,
                open_F=1 if open_event else 0,
                open_Q=open_event["q"] if open_event else 0,
                measured_route=measured.get("route") if measured else None,
                measured_positions=measured.get("positions") if measured else None,
                head_width=head_width, tail_width=tail_width)


def _max_diff(a, b):
    return [float((x - y).abs().max()) for x, y in zip(a, b)]


def causal(handle, *, q, p, samples=None, indices=(0,)):
    """Real policy exposure plus a fixed same-width cross-block math test.

    The math test is explicitly synthetic: both sides are real paid rows of the
    same width.  The exposure probe uses the strict registered OPEN signals and
    the actual next route; a zero tail width is reported as zero exposure.
    """
    from types import SimpleNamespace
    from bdlm_serving.evaluation.frozen90 import load_tasks

    try:
        from .gemma_open32_run import stack_identity
    except ImportError:
        from gemma_open32_run import stack_identity
    tasks = load_tasks(Path(samples or "/gs/code/samples.json"))
    results = {}
    for q_ in (q if isinstance(q, (list, tuple)) else [q]):
        task = next(t for t in tasks if t["index"] == indices[0])
        exp = exposure(handle, task, q=q_, p=p)
        baseline = _math_run(handle, task, q=q_, p=p, perturb=None)
        c_changed = _math_run(handle, task, q=q_, p=p, perturb="C")
        a_changed = _math_run(handle, task, q=q_, p=p, perturb="A")
        runs = (baseline, c_changed, a_changed)
        valid = all(r["valid"] for r in runs)
        same = (valid and baseline["event"]["positions"] == c_changed["event"]["positions"]
                == a_changed["event"]["positions"]
                and baseline["fixed_same_width"] == c_changed["fixed_same_width"]
                == a_changed["fixed_same_width"])
        head_c = _max_diff(baseline["head"], c_changed["head"])
        head_a = _max_diff(baseline["head"], a_changed["head"])
        tail_a = _max_diff(baseline["tail"], a_changed["tail"])
        tail_c = _max_diff(baseline["tail"], c_changed["tail"])
        ok = (valid and same and head_c and max(head_c) == 0.0
              and head_a and max(head_a) > 0.0
              and tail_a and max(tail_a) > 0.0
              and tail_c and max(tail_c) > 0.0)
        results[str(q_)] = dict(
            status="pass" if ok else "fail", q=q_, p=[p.num, p.den],
            stack=stack_identity(handle, SimpleNamespace(q=q_), p),
            synthetic_math=True, fixed_same_width=baseline["fixed_same_width"],
            math=dict(
                valid=valid, same_geometry=same,
                head_C_changed_max=head_c, head_A_changed_max=head_a,
                tail_A_changed_max=tail_a, tail_C_changed_max=tail_c,
                baseline_positions=baseline["event"]["positions"],
                c_changed_positions=c_changed["event"]["positions"],
                a_changed_positions=a_changed["event"]["positions"],
                preparatory_F=baseline["preparatory_F"],
                preparatory_Q=baseline["preparatory_Q"],
                measured_F=baseline["measured_F"],
                measured_Q=baseline["measured_Q"],
                head_built=baseline["head_built"], tail_built=baseline["tail_built"],
                origin=baseline["origin"], head_start=baseline["head_start"],
                tail_start=baseline["tail_start"],
                open_written=baseline["open_event"].get("written_absolute", [])),
            exposure=dict(
                exposed=exp["exposed"], open_F=exp["open_F"], open_Q=exp["open_Q"],
                measured_route=exp["measured_route"],
                measured_positions=exp["measured_positions"],
                head_width=exp["head_width"], tail_width=exp["tail_width"]))
    return dict(status="pass" if all(r["status"] == "pass" for r in results.values()) else "fail",
                p=[p.num, p.den], results=results, synthetic_math=True)


def partial_commit(handle, task, *, p, q, max_new_tokens=2048):
    """Force the two partial-commit entry points at the first OPEN state."""
    _cuda_only()
    cls = request_class()
    data = _data(handle, task)
    req = cls(handle.model, data, arm="L", p=p, q=q, seed=task["seed"],
              max_new_tokens=max_new_tokens)
    opened = _force_tail_open(req)
    before = len(req.tokens)
    attempts = []
    for name, call in (("sampler.commit", lambda: req.sampler.commit()),
                       ("request._commit", lambda: req._commit())):
        try:
            block = call()
        except Exception as error:  # the specific failure is the expected result
            attempts.append(dict(call=name, raised=type(error).__name__, message=str(error)))
        else:
            attempts.append(dict(call=name, returned=len(block) if hasattr(block, "__len__") else None))
    published = len(req.tokens) - before
    ok = (published == 0 and all(
        a.get("raised") == "RuntimeError" and "Incomplete terminal sweep" in a.get("message", "")
        for a in attempts))
    return dict(verdict="pass" if ok else "fail", opened=opened["opened"],
                open_kind=opened.get("open_kind"), attempts=attempts, published=published,
                forced=True, failure=None if ok else "E_PARTIAL_COMMIT")


def qualification(handle, q, law):
    """Protocol-only qualification: synthetic prompt, never a frozen-90 case."""
    task = dict(index=-1, dataset="qualification", task_id="open32-qualification",
                seed=20261130, prompt="Qualification probe: reply with the single word OK.")
    pair = probe(handle, task, p=law, q=q)
    partial = partial_commit(handle, task, p=law, q=q)
    status = "pass" if pair["verdict"] == "pass" and partial["verdict"] == "pass" else "fail"
    return dict(status=status, q=q, p=[law.num, law.den], pair=pair,
                partial_commit=partial, synthetic=True)


def _load(checkpoint):
    return load_stack(checkpoint)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("probe", "partial-commit", "causal"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--samples")
    parser.add_argument("--index", type=int)
    parser.add_argument("--indices", default="0,1,2,3,4",
                        help="causal fixture screen order")
    parser.add_argument("--p", required=True)
    parser.add_argument("--q", default="32",
                        help="one offer, or a comma list for causal (32,64,128)")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    device = _cuda_only()
    qs = [int(x) for x in str(args.q).split(",") if x.strip()]
    if not qs or any(q not in (32, 64, 128) for q in qs):
        raise ValueError("Gemma OPEN32 ordinary offers are 32/64/128")
    p = P.parse(args.p)
    task = None
    if args.command in ("probe", "partial-commit"):
        if args.samples is None or args.index is None:
            parser.error("--samples and --index are required for probe/partial-commit")
        if len(qs) != 1:
            parser.error("--q must be one offer for probe/partial-commit")
        tasks = load_tasks(Path(args.samples))
        task = next(t for t in tasks if t["index"] == args.index)
    handle = _load(args.checkpoint)
    if str(handle.device) != f"cuda:{device}" and handle.device.index != device:
        raise RuntimeError("The checkpoint is not on the caller's current CUDA device")
    if args.command == "probe":
        result = probe(handle, task, p=p, q=qs[0], max_new_tokens=args.max_new_tokens)
    elif args.command == "causal":
        result = causal(handle, q=qs, p=p,
                        samples=args.samples or "/gs/code/samples.json",
                        indices=[int(x) for x in str(args.indices).split(",") if x.strip()])
    else:
        result = partial_commit(handle, task, p=p, q=qs[0],
                                max_new_tokens=args.max_new_tokens)
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                       default=str) + "\n")
        if args.command == "causal":
            for q, one in result.get("results", {}).items():
                per = args.out.with_name(f"{args.out.stem}.q{q}.json")
                per.write_text(json.dumps(one, indent=2, ensure_ascii=False,
                                          default=str) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0 if (result.get("verdict") in ("pass", "not_exposed")
                 or result.get("status") in ("pass", "not_exposed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())

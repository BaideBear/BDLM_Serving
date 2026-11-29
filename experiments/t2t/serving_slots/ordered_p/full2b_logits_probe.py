"""Full-model logits check for the direct LLaDA Q64 two-block state.

This is deliberately *separate* from the per-layer attention-mask probe:

* ``mask_ok``: every decoder layer receives the physical block-causal bias.
* ``head_bitwise_equal``: a joint A+B forward returns bitwise-identical
  logits for A rows compared with an A-only forward from the same prompt.
* ``head_invariant_to_tail``: changing only B's token values leaves A's
  logits bitwise unchanged in the same 64-row forward.
* ``tail_sensitive_to_head``: changing A's token values changes B's logits.

The last two separate "the mask is correct" from "the full model's numerical
result is bitwise causal".  They use the real model, not a reference mask.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.ordered_p import full2b_common as common
from experiments.t2t.serving_slots.ordered_p.full2b_exec import LLaDALayerProbe

B = 32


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


def _ids(tok, text: str, mask: int, eos: int) -> list[int]:
    banned = set(tok.all_special_ids) | {mask, eos}
    pool = [i for i in tok.encode(text, add_special_tokens=False) if i not in banned]
    if not pool:
        pool = [i for i in range(min(256, tok.vocab_size)) if i not in banned]
    out = [pool[i % len(pool)] for i in range(B)]
    if len(out) != B:
        raise RuntimeError("cannot build a 32-token probe prompt")
    return out


def _different(values: list[int], banned: set[int], vocab: int, offset: int) -> list[int]:
    out = []
    for i, value in enumerate(values):
        candidate = (value + offset + i) % vocab
        while candidate in banned:
            candidate = (candidate + 1) % vocab
        out.append(candidate)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuid", default=None)
    parser.add_argument("--confirm-own-card", action="store_true")
    parser.add_argument("--skip-idle-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_own_card:
        raise SystemExit("refusing to logits-probe without --confirm-own-card")
    if args.gpu_uuid:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, args.gpu_uuid):
            raise SystemExit("CUDA_VISIBLE_DEVICES must be unset or exactly --gpu-uuid")
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_uuid
        if not args.skip_idle_check:
            from experiments.t2t.serving_slots.ordered_p import full2b_runner

            full2b_runner._check_idle(args.gpu_uuid)
    if args.out.exists():
        raise FileExistsError(args.out)

    from experiments.t2t.serving_slots import shared_llada_worker as worker
    from bdlm_serving.methods.t2t.llada_budget_request import LLaDABudgetRequest

    handle = worker.load(args.checkpoint)
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    prompt = _ids(tok, "The quick brown fox jumps over the lazy dog.", mask, eos)
    banned = set(tok.all_special_ids) | {mask, eos}
    vocab = int(model.get_input_embeddings().weight.shape[0])
    a = prompt[:B]
    b = _different(a, banned, vocab, 17)
    a2 = _different(a, banned, vocab, 31)
    b2 = _different(b, banned, vocab, 43)

    def make(rows_a, rows_b):
        ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
        req = LLaDABudgetRequest(
            model, ids, mask_id=mask, eos_ids=[eos], max_new_tokens=2048,
            seed=0, law=Law(), ablation="00",
        )
        req.x[0, B:B + B] = torch.tensor(rows_a, dtype=torch.long, device=model.device)
        req.x[0, B + B:B + 2 * B] = torch.tensor(rows_b, dtype=torch.long, device=model.device)
        return req

    with torch.inference_mode(), LLaDALayerProbe(model) as probe:
        req = make(a, b)
        joint_event, joint = req._project(tuple(range(B, 3 * B)), 2 * B, "logits_joint")
        req = make(a, b)
        head_event, head = req._project(tuple(range(B, 2 * B)), B, "logits_head")
        req = make(a, b2)
        tail_event, tail = req._project(tuple(range(B, 3 * B)), 2 * B, "logits_tail_values")
        req = make(a2, b)
        head2_event, head2 = req._project(tuple(range(B, 3 * B)), 2 * B, "logits_head_values")
    mask_summary = probe.summary()

    if joint.shape != (1, 2 * B, vocab) or head.shape != (1, B, vocab):
        raise RuntimeError("unexpected full-model logits shapes")
    if joint_event["actual_q"] != 2 * B or head_event["actual_q"] != B:
        raise RuntimeError("unexpected physical Q")
    head_slice = joint[:, :B]
    tail_slice = joint[:, B:2 * B]
    result = dict(
        schema=common.SCHEMA,
        model="llada21",
        offer=2 * B,
        rows=dict(joint=2 * B, head=B),
        mask_ok=bool(mask_summary["ok"]),
        mask=mask_summary,
        logits=dict(
            head_bitwise_equal=bool(torch.equal(head_slice, head)),
            head_invariant_to_tail=bool(torch.equal(head_slice, tail[:, :B])),
            tail_sensitive_to_head=bool(not torch.equal(tail_slice, head2[:, B:2 * B])),
            joint_shape=list(joint.shape),
            head_shape=list(head.shape),
        ),
        claim=dict(
            attention_mask="verified per decoder layer",
            full_model_logits_bitwise_equal="reported separately above",
        ),
    )
    # A-only vs joint changes the MoE grouping shape.  Keep that diagnostic
    # separate; the causal pair below keeps the same 64-row shape and only
    # changes values, so it is the logits-level mask check.
    result["causal_logits_ok"] = bool(
        result["logits"]["head_invariant_to_tail"]
        and result["logits"]["tail_sensitive_to_head"]
    )
    result["ok"] = bool(result["mask_ok"] and result["causal_logits_ok"])
    _save_new(args.out, result)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

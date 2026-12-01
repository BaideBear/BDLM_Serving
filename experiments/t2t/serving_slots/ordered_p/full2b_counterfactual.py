"""Adjacent A+C same-shape counterfactual on the formal full2b projection path.

Geometry: a 32-token prompt, then adjacent physical block A = 32..63 and
block C = 64..95.  The forward is the formal
``Full2BLLaDARequest._project(range(32,96), 64)`` path, wrapped by
``full2b_moe.moe_physical_isolation`` which uses the validated
``llada_open32_cuda._isolated_experts`` splitter.

Gate (per review):
* identical repeat: all 64 logit rows bitwise identical;
* C -> A negative: A logits bitwise identical when only C values change;
* A -> C positive: C logits change when only A values change;
* optional C self-change: C logits change when C values change;
* per-layer physical mask verified on every forward.

C's own logits are expected to change in the C -> A negative; that is not a
failure.  The previous ungrouped negative receipt is kept separately.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from bdlm_serving.methods.t2t.budget_family import Law
from experiments.t2t.serving_slots.ordered_p.full2b_exec import LLaDALayerProbe, llada_request_class
from experiments.t2t.serving_slots.ordered_p.full2b_moe import moe_physical_isolation

B = 32
ORIGIN = B
ROWS = tuple(range(ORIGIN, ORIGIN + 2 * B))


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


def _top1(logits):
    return logits.argmax(dim=-1)[0].tolist()


def _compare(x, y, positions):
    diff = x != y
    max_abs = float((x.float() - y.float()).abs().max().item())
    return dict(
        positions=positions,
        bitwise_equal=bool(torch.equal(x, y)),
        max_abs=max_abs,
        changed_count=int(diff.sum().item()),
        top1_changes=sum(a != b for a, b in zip(_top1(x), _top1(y))),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-uuid", default=None)
    parser.add_argument("--confirm-own-card", action="store_true")
    parser.add_argument("--skip-idle-check", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirm_own_card:
        raise SystemExit("refusing counterfactual without --confirm-own-card")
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

    handle = worker.load(args.checkpoint)
    model, tok = handle["model"], handle["tok"]
    mask, eos = handle["mask_id"], handle["eos_id"]
    banned = set(tok.all_special_ids) | {mask, eos}
    vocab = int(model.get_input_embeddings().weight.shape[0])
    pool = [i for i in tok.encode(
        "The quick brown fox jumps over the lazy dog.", add_special_tokens=False
    ) if i not in banned] or [1]
    prompt = [pool[i % len(pool)] for i in range(ORIGIN)]
    a = [pool[(i + 3) % len(pool)] for i in range(B)]
    c = [pool[(i + 11) % len(pool)] for i in range(B)]

    def different(values, offset):
        out = []
        for i, value in enumerate(values):
            candidate = (value + offset + i) % vocab
            while candidate in banned:
                candidate = (candidate + 1) % vocab
            out.append(candidate)
        return out

    a2 = different(a, 29)
    c2 = different(c, 53)
    request_cls = llada_request_class()

    def make(a_values, c_values):
        ids = torch.tensor([prompt], dtype=torch.long, device=model.device)
        req = request_cls(
            model, ids, mask_id=mask, eos_ids=[eos], max_new_tokens=2048,
            seed=0, law=Law(), ablation="00",
        )
        req.x[0, ORIGIN:ORIGIN + B] = torch.tensor(
            a_values, dtype=torch.long, device=model.device
        )
        req.x[0, ORIGIN + B:ORIGIN + 2 * B] = torch.tensor(
            c_values, dtype=torch.long, device=model.device
        )
        return req

    with moe_physical_isolation(model) as moe_meta, LLaDALayerProbe(model) as mask_probe:
        with torch.inference_mode():
            base_event, base = make(a, c)._project(ROWS, 2 * B, "counterfactual")
            _, repeat = make(a, c)._project(ROWS, 2 * B, "counterfactual")
            _, cneg = make(a, c2)._project(ROWS, 2 * B, "counterfactual")
            _, apos = make(a2, c)._project(ROWS, 2 * B, "counterfactual")
        mask_summary = mask_probe.summary()

    if base.shape != (1, 2 * B, vocab):
        raise RuntimeError("unexpected formal projection logits shape")
    a_rows = list(range(B))
    c_rows = list(range(B, 2 * B))
    checks = dict(
        identical_repeat=dict(all=_compare(base, repeat, list(ROWS))),
        c_to_a_negative=dict(
            a=_compare(base[:, :B], cneg[:, :B], a_rows),
            c_self=_compare(base[:, B:], cneg[:, B:], c_rows),
        ),
        a_to_c_positive=dict(c=_compare(base[:, B:], apos[:, B:], c_rows)),
    )
    result = dict(
        schema="full2b-counterfactual-v1",
        geometry=dict(
            origin=ORIGIN,
            A=[ORIGIN, ORIGIN + B],
            C=[ORIGIN + B, ORIGIN + 2 * B],
            adjacent=True,
            rows=list(ROWS),
        ),
        projection=dict(
            path="full2b_exec.llada_request_class()._project",
            rows=list(ROWS),
            cap=2 * B,
            formal=True,
        ),
        wrapper=moe_meta,
        mask=dict(
            summary=mask_summary,
            event=dict(
                q=base_event.get("q_tokens"),
                visible_kv=base_event.get("visible_kv"),
                layer_physical_q=base_event.get("layer_physical_q"),
            ),
        ),
        checks=checks,
    )
    result["ok"] = bool(
        checks["identical_repeat"]["all"]["bitwise_equal"]
        and checks["c_to_a_negative"]["a"]["bitwise_equal"]
        and not checks["a_to_c_positive"]["c"]["bitwise_equal"]
        and checks["a_to_c_positive"]["c"]["max_abs"] > 0
        and checks["c_to_a_negative"]["c_self"]["changed_count"] > 0
        and mask_summary["ok"]
        and moe_meta["split_calls"] > 0
    )
    _save_new(args.out, result)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""GPU verification: archived Gemma IBS vs elastic-IBS at a constant offer.

Both controllers use the same prompt, seed, cap and Q:

* reference: ``open_fixed_runner_request(..., dynamic=False)`` →
  ``CombinedRequest`` with the archived IBS ``choose`` planner and the fixed
  IBS visibility branch.
* candidate: ``open_elastic_ibs_request`` → the same planner/visibility, with
  only the common offer changed by the elastic wrapper.

The compare is per-round ``selected positions``, real Q, next canvas,
promotion/discard/encoder events and terminal token/EOS sequence.  This is the
gate that must pass before a formal matrix is accepted as Optimus IBS.

Run only after GPU 0 is handed back; it uses the holder-guarded GPU path.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import fifo_contract as fifo  # noqa: E402
import optimus_elastic as oe  # noqa: E402
import optimus_executor as ex  # noqa: E402
import optimus_ibs as oi  # noqa: E402
import optimus_upstream as ou  # noqa: E402


def _data_for(request: fifo.FifoRequest, device) -> dict:
    import torch

    input_ids = torch.tensor(
        [list(request.input_ids)], dtype=torch.long, device=device
    )
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _run(open_fn, runner, request, q, slot_base, cap):
    import torch

    req, adapter = open_fn(
        runner,
        _data_for(request, runner.model.hf_model.device),
        request_id=f"verify-{slot_base}",
        q=q,
        seed=request.seed,
        cap=cap,
        slot_base=slot_base,
    )
    events = []
    while req.status == "ready":
        events.append(req.step(q))
    torch.cuda.synchronize()
    if req.status != "done":
        raise RuntimeError(f"verification request ended with {req.status!r}")
    return events, list(req.tokens), adapter


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-gpu-0-4", action="store_true")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q", type=int, choices=oe.GEMMA_IBS_TIERS, default=128)
    parser.add_argument("--sliding", default="flashinfer_fa2")
    parser.add_argument("--full-attention", default="sglang_triton")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    ex.validate_gpu(args.gpu, allow_gpu_0_4=args.allow_gpu_0_4)
    ou.assert_no_common_q_proxy(ex.ROOT)
    ou.verify_upstream(ex.ROOT)
    ou.require_formal_controller(ou.FORMAL_CONTROLLER)
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("SGLANG_EXTERNAL_MODEL_PACKAGE", "integrations.sglang")

    import torch
    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
    from integrations.sglang.gemma_cohort import _Exchange
    from integrations.sglang.gemma_expert_groups import install_expert_groups
    from integrations.sglang.gemma_fixed import open_fixed_runner_request
    from integrations.sglang.gemma_runner import open_gemma_runner

    contract, _ = ex.build_contract(
        checkpoint=args.checkpoint,
        corpus=args.corpus,
        batch_size=2,
    )
    contract = ex.slice_contract(
        contract, warmup_count=1, measurement_count=1
    )
    request = contract.measurement_requests[0]
    cap = contract.generation_cap
    slab_rows = len(request.input_ids) + cap
    route = GemmaAttentionRoute(args.sliding, args.full_attention)

    def reference(runner, data, *, request_id, q, seed, cap, slot_base=0, exchange=None):
        del exchange
        return open_fixed_runner_request(
            runner,
            data,
            request_id=request_id,
            q=q,
            seed=seed,
            cap=cap,
            slot_base=slot_base,
            dynamic=False,
        )

    def candidate(runner, data, *, request_id, q, seed, cap, slot_base=0, exchange=None):
        return oi.open_elastic_ibs_request(
            runner,
            data,
            request_id=request_id,
            q=q,
            seed=seed,
            cap=cap,
            slot_base=slot_base,
            exchange=None,
        )

    with open_gemma_runner(args.checkpoint, route=route) as runner:
        install_expert_groups(runner.model.hf_model)
        runner.model._packed_decoder._reserve(2 * slab_rows)
        with torch.inference_mode():
            ref_events, ref_tokens, ref_adapter = _run(
                reference, runner, request, args.q, 0, cap
            )
            cand_events, cand_tokens, cand_adapter = _run(
                candidate, runner, request, args.q, slab_rows, cap
            )

    comparison = oi.compare_traces(
        ref_events,
        cand_events,
        reference_tokens=ref_tokens,
        candidate_tokens=cand_tokens,
    )
    payload = {
        "schema": "gemma-optimus-ibs-elastic-verification-v1",
        "status": "match" if comparison["match"] else "mismatch",
        "q": args.q,
        "request": request.identity(),
        "contract_sha256": contract.contract_sha256,
        "reference": {
            "controller": "CombinedRequest/fixed IBS visibility",
            "rounds": len(ref_events),
            "calls": ref_adapter.calls,
            "tokens": ref_tokens,
        },
        "candidate": {
            "controller": "ElasticIBSRequest/fixed IBS visibility",
            "rounds": len(cand_events),
            "calls": cand_adapter.calls,
            "tokens": cand_tokens,
        },
        "comparison": comparison,
    }
    (args.output / "verify.json").write_text(
        json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(payload, indent=1, sort_keys=True))
    return 0 if comparison["match"] else 3


if __name__ == "__main__":
    raise SystemExit(main())

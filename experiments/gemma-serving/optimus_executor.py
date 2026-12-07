"""End-to-end Gemma IBS executor CLI on the pinned SGLang packed runner.

This is the executable bridge from the elastic chunk decision to a real
DiffusionGemma forward:

* `fifo_contract` owns the finite-FIFO input identities and audits the result.
* `optimus_policy` chooses the Gemini-256 Q from the LLaDA-calibrated elastic
  scheduler (explicit proxy) or a fixed control.
* `integrations.sglang.gemma_cohort._tick` packs every active request into one
  real `ForwardBatch`, calls `runner.forward` once, and returns per-request
  physical bills.
* This module owns admission/refill, per-wave common-offer legality, request
  tallies, and the result ledger accepted by
  `fifo_contract.summarize_fifo_result`.

No LMDeploy, no fake forward, no synthetic token stream.  The GPU path is
imported only after the CLI has validated the device selection and set
``CUDA_VISIBLE_DEVICES`` in a fresh process.

Cluster smoke order:

    python3 experiments/gemma-serving/optimus_executor.py \
      --gpu 1 --batch-size 8 --checkpoint ... --corpus ... \
      --output ... --mode pilot --pilot-warmup 8 --pilot-requests 16

GPU 0 and 4 are refused unless ``--allow-gpu-0-4`` is passed after their
current reservations are released.  ``--dry-run`` builds and audits the
contract without loading a model.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

ROOT = Path(__file__).resolve().parents[2]

import fifo_contract as fifo  # noqa: E402
import optimus_elastic as oe  # noqa: E402
import optimus_policy as op  # noqa: E402
import optimus_upstream as ou  # noqa: E402


# Original Optimus IBS chunks are 32/64/128/256 after the B32 -> B256 map.
# 512 is the Mixed-Q 2B reserve, not an original IBS tier.
GEMMA_TIERS = oe.GEMMA_IBS_TIERS
# Frozen `_GEMMA_EOS` from bdlm_serving.methods.t2t.fixed_request_v1.
GEMMA_EOS = frozenset((1, 50, 106))

# The packed CombinedRequest adapter is not the upstream Gemma IBS chain.
# A formal run stays fail-closed until optimus_upstream_executor.py passes the
# row-by-row acceptance against the archived diffusiongemma_optimus runs.
FORMAL_UPSTREAM_ACCEPTED = False


class ExecutorError(RuntimeError):
    """The executor cannot produce a valid finite-FIFO run."""


class GpuGuardError(ExecutorError):
    """The requested GPU is reserved or invalid."""


def validate_gpu(gpu: int, *, allow_gpu_0_4: bool = False) -> int:
    if isinstance(gpu, bool) or not isinstance(gpu, int) or gpu < 0:
        raise GpuGuardError(f"--gpu must be a non-negative integer, got {gpu!r}")
    if gpu in (0, 4) and not allow_gpu_0_4:
        raise GpuGuardError(
            f"GPU {gpu} is reserved for the current Gemma/SGLang tasks; "
            "pass --allow-gpu-0-4 only after those reservations are released"
        )
    return gpu


def _request_digest(requests: Sequence[fifo.FifoRequest]) -> str:
    identity = [
        request.identity() | {"input_ids": list(request.input_ids)}
        for request in requests
    ]
    return fifo.canonical_sha256(identity)


def slice_contract(
    contract: fifo.FifoContract,
    *,
    warmup_count: int,
    measurement_count: int,
) -> fifo.FifoContract:
    """Create a smaller, self-consistent finite-FIFO contract for a pilot.

    The official contract remains 2048 measurement requests.  This helper is
    only for cluster smoke tests; the pilot contract re-signs its own sliced
    inputs so `summarize_fifo_result` can still audit the ledger.
    """
    if not 1 <= warmup_count <= contract.warmup_count:
        raise ExecutorError(
            f"warmup_count must be in [1, {contract.warmup_count}]"
        )
    if not 1 <= measurement_count <= contract.measurement_count:
        raise ExecutorError(
            f"measurement_count must be in [1, {contract.measurement_count}]"
        )
    warmup = contract.warmup_requests[:warmup_count]
    measurement = contract.measurement_requests[:measurement_count]
    base = dataclasses.replace(
        contract,
        warmup_requests=tuple(warmup),
        measurement_requests=tuple(measurement),
        warmup_input_sha256=_request_digest(warmup),
        measurement_input_sha256=_request_digest(measurement),
        contract_sha256="",
    )
    return dataclasses.replace(
        base,
        contract_sha256=fifo.canonical_sha256(base.to_dict()),
    )


def event_m2t(event: Mapping[str, Any]) -> int:
    """Gemma M2T in one physical wave: newly admitted rows only."""
    return sum(len(part.get("admitted", ())) for part in event.get("parts", ()))


def event_encoder(event: Mapping[str, Any]) -> tuple[int, int]:
    return int(event.get("encoder_F", 0)), int(event.get("encoder_Q", 0))


@dataclass
class RequestTally:
    rid: str
    decoder_forwards: int = 0
    decoder_q: int = 0
    m2t: int = 0
    encoder_calls: int = 0
    encoder_q: int = 0
    tokens: list[int] = field(default_factory=list)
    finish_reason: str | None = None

    def observe(self, event: Mapping[str, Any]) -> None:
        if int(event.get("decoder_F", 1)) != 1:
            raise ExecutorError(f"{self.rid}: expected one decoder forward per event")
        self.decoder_forwards += 1
        self.decoder_q += int(event["decoder_Q"])
        self.m2t += event_m2t(event)
        enc_f, enc_q = event_encoder(event)
        self.encoder_calls += enc_f
        self.encoder_q += enc_q

    def finish(
        self,
        tokens: Sequence[int],
        *,
        cap: int,
        eos: Iterable[int] = GEMMA_EOS,
    ) -> None:
        self.tokens = [int(token) for token in tokens]
        if not self.tokens or len(self.tokens) > cap:
            raise ExecutorError(
                f"{self.rid}: committed {len(self.tokens)} tokens outside [1, {cap}]"
            )
        eos_set = set(eos)
        self.finish_reason = "eos" if self.tokens[-1] in eos_set else "length"
        if self.finish_reason == "length" and len(self.tokens) != cap:
            raise ExecutorError(
                f"{self.rid}: length stop below cap ({len(self.tokens)} != {cap})"
            )

    def row(self) -> dict[str, Any]:
        if self.finish_reason not in ("eos", "length"):
            raise ExecutorError(f"{self.rid}: request has no terminal record")
        return {
            "rid": self.rid,
            "phase": "measurement",
            "output_tokens": len(self.tokens),
            "output_ids": list(self.tokens),
            "finish_reason": self.finish_reason,
            "decoder_forwards": self.decoder_forwards,
            "decoder_q": self.decoder_q,
            "m2t": self.m2t,
            "encoder_calls": self.encoder_calls,
            "encoder_q": self.encoder_q,
        }


@dataclass
class LiveRequest:
    request: fifo.FifoRequest
    req: Any
    adapter: Any
    lane: Any
    owner: int
    slot_base: int


def common_offer(
    live: Sequence[LiveRequest],
    policy_q: int,
    *,
    tiers: Sequence[int] = GEMMA_TIERS,
) -> tuple[int, str | None]:
    """Pick one batch-wide offer legal for every current request.

    The upstream Optimus scheduler selects one common chunk for the batch.
    DynamicGemmaRequest exposes `validate_offer`; we use it to fail closed
    on a policy Q that would be illegal for one of the active states.
    """
    if not live:
        raise ExecutorError("cannot choose an offer for an empty batch")
    legal: list[int] = []
    errors: list[str] = []
    for q in sorted(tiers):
        for item in live:
            try:
                item.req.validate_offer(q)
            except Exception as exc:  # noqa: BLE001 - illegal state is expected
                errors.append(f"{item.request.rid}:Q{q}:{type(exc).__name__}:{exc}")
                break
        else:
            legal.append(q)
    if not legal:
        raise ExecutorError(
            "no common legal Gemma offer for the active batch: "
            + "; ".join(errors[:8])
        )
    if policy_q in legal:
        return policy_q, None
    lower = [q for q in legal if q <= policy_q]
    if lower:
        chosen = max(lower)
        return chosen, f"policy Q {policy_q} illegal; fell back to {chosen}"
    chosen = min(legal)
    return chosen, f"policy Q {policy_q} illegal; raised to {chosen}"


def _data_for(request: fifo.FifoRequest, device: Any) -> dict[str, Any]:
    import torch

    input_ids = torch.tensor(
        [list(request.input_ids)], dtype=torch.long, device=device
    )
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


def _build_policy(args: argparse.Namespace) -> Any:
    if args.policy == "elastic-proxy":
        return op.GemmaOptimusProxy.from_default_calibration()
    if args.policy == "fixed":
        if args.fixed_q is None:
            raise ExecutorError("--fixed-q is required with --policy fixed")
        return op.FixedGemmaPolicy(args.fixed_q)
    raise ExecutorError(f"unknown policy {args.policy!r}")


def run_elastic_cohort(
    runner: Any,
    requests: Sequence[fifo.FifoRequest],
    *,
    policy: Any,
    max_active: int,
    cap: int,
    expert_backend: str = "sglang_fused_tanh",
    validate_logits: bool = False,
    max_waves: int = 100_000,
) -> dict[str, Any]:
    """Run one finite FIFO with actual packed batches and re-admission.

    This is the GPU-facing function.  It is imported only by the CLI after
    the device guard; the pure ledger helpers above are unit-tested on CPU.
    """
    import torch
    from concurrent.futures import ThreadPoolExecutor

    from integrations.sglang.gemma_cohort import _Exchange, _tick
    from integrations.sglang.gemma_expert_groups import install_expert_groups
    from optimus_ibs import open_elastic_ibs_request

    requests = tuple(requests)
    if not requests:
        raise ExecutorError("expected at least one request")
    if len({request.rid for request in requests}) != len(requests):
        raise ExecutorError("request IDs must be unique")
    if isinstance(max_active, bool) or not isinstance(max_active, int) or max_active < 1:
        raise ExecutorError("max_active must be a positive integer")
    if not isinstance(cap, int) or cap < oe.GEMMA_BLOCK_WIDTH or cap % oe.GEMMA_BLOCK_WIDTH:
        raise ExecutorError("cap must be a positive multiple of 256")

    model = runner.model.hf_model
    install_expert_groups(model)
    device = model.device
    slab_rows = max(len(request.input_ids) + cap for request in requests)
    bank = runner.model._packed_decoder
    bank._reserve(slab_rows * max_active)

    pending = deque(requests)
    free = deque(range(max_active))
    live: list[LiveRequest] = []
    owners: dict[str, int] = {}
    tallies = {request.rid: RequestTally(request.rid) for request in requests}
    waves: list[dict[str, Any]] = []
    before_forward = runner.forward_pass_id
    started = time.monotonic_ns()
    stream = torch.cuda.current_stream(device)
    tick = 0
    executor = ThreadPoolExecutor(max_workers=max_active)
    try:
        while live or pending:
            added: list[str] = []
            while pending and len(live) < max_active:
                request = pending.popleft()
                owner = free.popleft()
                slot_base = owner * slab_rows
                q0 = policy.decide(max(1, len(live) + 1)).gemma_q
                lane = _Exchange()
                req, adapter = open_elastic_ibs_request(
                    runner,
                    _data_for(request, device),
                    request_id=request.rid,
                    q=q0,
                    seed=request.seed,
                    cap=cap,
                    slot_base=slot_base,
                    exchange=lane,
                )
                live.append(
                    LiveRequest(
                        request=request,
                        req=req,
                        adapter=adapter,
                        lane=lane,
                        owner=owner,
                        slot_base=slot_base,
                    )
                )
                owners[request.rid] = owner
                added.append(request.rid)
            if not live:
                continue
            if tick >= max_waves:
                raise ExecutorError(f"exceeded --max-waves={max_waves}")

            policy_q = policy.decide(len(live)).gemma_q
            wave_q, fallback = common_offer(live, policy_q)
            active = [(item.req, item.adapter, item.lane) for item in live]
            events, bill = _tick(
                runner,
                active,
                executor,
                stream,
                offers=[wave_q] * len(live),
                validate_logits=validate_logits,
                expert_backend=expert_backend,
            )
            if bill["request_ids"] != [item.request.rid for item in live]:
                raise ExecutorError("runner bill order differs from the active batch")

            groups: list[dict[str, Any]] = []
            encoder_calls = encoder_q = 0
            for item, event in zip(live, events, strict=True):
                if int(event["decoder_Q"]) != int(bill["actual_q"][len(groups)]):
                    raise ExecutorError(
                        f"{item.request.rid}: decoder Q differs from runner bill"
                    )
                tallies[item.request.rid].observe(event)
                groups.append(
                    {
                        "rid": item.request.rid,
                        "q": int(event["decoder_Q"]),
                        "m2t": event_m2t(event),
                    }
                )
                enc_f, enc_rows = event_encoder(event)
                encoder_calls += enc_f
                encoder_q += enc_rows

            waves.append(
                {
                    "physical_forward": 1,
                    "groups": groups,
                    "active": len(groups),
                    "encoder_calls": encoder_calls,
                    "encoder_q": encoder_q,
                    "work_remaining_after": len(pending),
                    "policy_q": policy_q,
                    "wave_q": wave_q,
                    "fallback": fallback,
                    "admitted": added,
                }
            )

            next_live: list[LiveRequest] = []
            for item, event in zip(live, events, strict=True):
                if item.req.status == "ready":
                    next_live.append(item)
                elif item.req.status == "done":
                    tallies[item.request.rid].finish(
                        item.req.tokens,
                        cap=cap,
                        eos=getattr(item.req, "eos", GEMMA_EOS),
                    )
                    bank.release_request(
                        item.adapter.rid,
                        item.adapter.start,
                        item.adapter.start + slab_rows,
                    )
                    free.append(owners.pop(item.request.rid))
                else:
                    raise ExecutorError(
                        f"{item.request.rid}: request ended with status "
                        f"{item.req.status!r}"
                    )
            live = next_live
            tick += 1
    finally:
        executor.shutdown(wait=True)

    finished = time.monotonic_ns()
    if runner.forward_pass_id - before_forward != len(waves):
        raise ExecutorError("hidden or missing packed Gemma forward")
    if owners:
        raise ExecutorError(f"resident Gemma slab owners leaked: {sorted(owners)}")
    return {
        "waves": waves,
        "requests": tallies,
        "started_monotonic_ns": started,
        "finished_monotonic_ns": finished,
        "forward_calls": len(waves),
    }


def build_result(
    contract: fifo.FifoContract,
    run: Mapping[str, Any],
    warmup_receipt: Mapping[str, Any],
    *,
    executor_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the ledger audited by `fifo_contract.summarize_fifo_result`."""
    tallies: Mapping[str, RequestTally] = run["requests"]
    rows = [tallies[request.rid].row() for request in contract.measurement_requests]
    waves = list(run["waves"])
    m2t_total = sum(group["m2t"] for wave in waves for group in wave["groups"])
    output_total = sum(row["output_tokens"] for row in rows)
    started = int(run["started_monotonic_ns"])
    finished = int(run["finished_monotonic_ns"])
    result = {
        "status": "complete",
        "batch_size": contract.batch_size,
        "contract_sha256": contract.contract_sha256,
        "started_monotonic_ns": started,
        "finished_monotonic_ns": finished,
        "wall_seconds": (finished - started) / 1_000_000_000,
        "warmup": dict(warmup_receipt),
        "waves": waves,
        "requests": rows,
        "m2t_ledger": {
            "source": "independent_actual",
            "total": m2t_total,
        },
        "output_ledger": {
            "source": "independent_actual",
            "committed_tokens": output_total,
        },
        "mode": (
            executor_metadata.get("mode") if executor_metadata is not None else None
        ),
        "qualification_only": (
            executor_metadata is not None
            and executor_metadata.get("mode") == "pilot"
        ),
        "controller": (
            executor_metadata.get("controller")
            if executor_metadata is not None
            else None
        ),
    }
    if executor_metadata is not None:
        result["executor"] = dict(executor_metadata)
    return result


def summarize_result(
    contract: fifo.FifoContract, result: Mapping[str, Any]
) -> dict[str, Any]:
    return fifo.summarize_fifo_result(contract, result)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def build_contract(
    *,
    checkpoint: Path,
    corpus: Path,
    batch_size: int,
) -> tuple[fifo.FifoContract, Any]:
    """Build the registered finite-FIFO fixture with the real tokenizer."""
    from transformers import AutoProcessor

    tasks, manifest_sha = fifo.load_extension90_snapshot(corpus)
    processor = AutoProcessor.from_pretrained(
        checkpoint, local_files_only=True
    )
    contract = fifo.build_fifo_contract(
        tasks,
        processor.tokenizer,
        batch_size=batch_size,
        corpus_manifest_sha256=manifest_sha,
    )
    return contract, processor


def _policy_table(policy: Any, batch_sizes: Sequence[int]) -> list[dict[str, Any]]:
    rows = []
    for batch in batch_sizes:
        decision = policy.decide(batch)
        rows.append(
            {
                "batch_size": batch,
                "gemma_q": decision.gemma_q,
                "llada_chunk": decision.llada_chunk,
                "calibration": decision.calibration,
                "gemma_calibrated": decision.gemma_calibrated,
            }
        )
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Finite-FIFO Gemma IBS executor on the pinned SGLang runner"
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--allow-gpu-0-4", action="store_true")
    parser.add_argument("--batch-size", type=int, choices=fifo.BATCH_SIZES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--pilot-warmup", type=int, default=8)
    parser.add_argument("--pilot-requests", type=int, default=16)
    parser.add_argument(
        "--policy", choices=("elastic-proxy", "fixed"), default="elastic-proxy"
    )
    parser.add_argument("--fixed-q", type=int, choices=GEMMA_TIERS)
    parser.add_argument(
        "--expert-backend",
        choices=("hf_grouped", "hf_packed", "sglang_fused_tanh"),
        default="sglang_fused_tanh",
    )
    parser.add_argument("--sliding", default="flashinfer_fa2")
    parser.add_argument("--full-attention", default="sglang_triton")
    parser.add_argument("--validate-logits", action="store_true")
    parser.add_argument("--max-waves", type=int, default=100_000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-packed-proxy",
        action="store_true",
        help="allow the non-formal packed common-Q proxy (pilot only)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    validate_gpu(args.gpu, allow_gpu_0_4=args.allow_gpu_0_4)
    if args.mode == "full":
        raise ExecutorError(
            "--mode full is fail-closed: formal BS>1 requires native Optimus "
            "scheduler/batch execution with a DiffusionGemma adapter. The "
            "packed CombinedRequest/SGLang path is not acceptable. Run "
            "optimus_native.require_native_optimus_batch for preflight."
        )
    if not args.allow_packed_proxy:
        raise ExecutorError(
            "--mode pilot is the non-formal packed common-Q proxy; pass "
            "--allow-packed-proxy only for debugging, never as an IBS result"
        )
    policy = _build_policy(args)
    # Never let the old Mixed-Q common-Q proxy be presented as Optimus IBS.
    ou.assert_no_common_q_proxy(ROOT)
    if args.mode == "full":
        ou.verify_upstream(ROOT)
        ou.require_formal_controller(ou.FORMAL_CONTROLLER)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.dry_run:
        # Do not expose a CUDA device while only tokenizing and auditing.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault(
            "SGLANG_EXTERNAL_MODEL_PACKAGE", "integrations.sglang"
        )

    contract, _processor = build_contract(
        checkpoint=args.checkpoint,
        corpus=args.corpus,
        batch_size=args.batch_size,
    )
    if args.mode == "pilot":
        contract = slice_contract(
            contract,
            warmup_count=args.pilot_warmup,
            measurement_count=args.pilot_requests,
        )
    _write_json(args.output / "contract.json", contract.to_dict())

    if args.dry_run:
        plan = {
            "status": "dry_run",
            "mode": args.mode,
            "gpu": args.gpu,
            "batch_size": contract.batch_size,
            "warmup_count": contract.warmup_count,
            "measurement_count": contract.measurement_count,
            "policy": args.policy,
            "fixed_q": args.fixed_q,
            "expert_backend": args.expert_backend,
            "contract_sha256": contract.contract_sha256,
            "policy_table": _policy_table(policy, fifo.BATCH_SIZES),
        }
        _write_json(args.output / "plan.json", plan)
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0

    from bdlm_serving.runtime.mixedq_gemma_packed import GemmaAttentionRoute
    from integrations.sglang.gemma_runner import open_gemma_runner

    route = GemmaAttentionRoute(args.sliding, args.full_attention)
    warmup = contract.warmup_requests
    measurement = contract.measurement_requests
    decision_probe = policy.decide(1)
    executor_metadata = {
        "gpu": args.gpu,
        "batch_size": contract.batch_size,
        "mode": args.mode,
        "policy": args.policy,
        "policy_calibration": decision_probe.calibration,
        "gemma_calibrated": decision_probe.gemma_calibrated,
        "controller": ou.FORMAL_CONTROLLER,
        "not_common_q_proxy": True,
        "fixed_q": args.fixed_q,
        "expert_backend": args.expert_backend,
        "sliding": args.sliding,
        "full_attention": args.full_attention,
        "checkpoint": str(args.checkpoint),
        "corpus": str(args.corpus),
        "contract_sha256": contract.contract_sha256,
    }
    try:
        with open_gemma_runner(args.checkpoint, route=route) as runner:
            warm_run = run_elastic_cohort(
                runner,
                warmup,
                policy=policy,
                max_active=contract.batch_size,
                cap=contract.generation_cap,
                expert_backend=args.expert_backend,
                validate_logits=args.validate_logits,
                max_waves=args.max_waves,
            )
            warm_receipt = {
                "status": "complete",
                "separate": True,
                "rids": [request.rid for request in warmup],
                "input_sha256": contract.warmup_input_sha256,
                "forward_calls": warm_run["forward_calls"],
            }
            run = run_elastic_cohort(
                runner,
                measurement,
                policy=policy,
                max_active=contract.batch_size,
                cap=contract.generation_cap,
                expert_backend=args.expert_backend,
                validate_logits=args.validate_logits,
                max_waves=args.max_waves,
            )
    except BaseException as exc:
        result = {
            "status": "oom" if "out of memory" in str(exc).lower() else "failed",
            "oom": "out of memory" in str(exc).lower(),
            "reason": f"{type(exc).__name__}: {exc}",
            "batch_size": contract.batch_size,
            "contract_sha256": contract.contract_sha256,
            "executor": executor_metadata,
        }
        _write_json(args.output / "result.json", result)
        raise

    result = build_result(
        contract,
        run,
        warm_receipt,
        executor_metadata=executor_metadata,
    )
    _write_json(args.output / "result.json", result)
    summary = summarize_result(contract, result)
    _write_json(args.output / "summary.json", summary)
    _write_json(args.output / "argv.json", {"argv": list(argv or sys.argv)})
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

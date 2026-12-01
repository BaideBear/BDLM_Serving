"""Same-input LLaDA BF16 attention comparison with the original Optimus kernel."""

import argparse
import importlib.util
import json
import os
import random
from statistics import median
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

from bdlm_serving.runtime.mixedq_optimus import (
    OPTIMUS_CUDA_UTILS_REL,
    OPTIMUS_KERNEL_REL,
    OptimusK3Contract,
    OptimusK3NativeArm,
    OptimusNativeUnavailable,
    audit_optimus_source,
)
from bdlm_serving.runtime.mixedq_plan import (
    MixedQReceipt, RequestReceipt, ResidentSlot, TailState, WriteSlot, build_plan,
)

B, HQ, HKV, D = 32, 16, 4, 128
SCALE = D ** -0.5
SEED = 4179
NATIVE = "optimus_original"
PEERS = ("sglang_triton", "flashinfer_fa2", "sgl_fa3", "flashinfer_unified")
LIMITS = dict(max_row_rel_l2=.02, min_row_cosine=.999, max_abs=.025)


@dataclass(frozen=True)
class Case:
    name: str
    requests: tuple[int, ...]
    prefix: int
    ragged: int = 0  # Omit at most the last prefix-of-page suffix from the head.


def cases():
    return (
        *(Case(f"q{q}_{size}", (q,), prefix)
          for q in (4, 8, 16, 32, 64) for size, prefix in (("short", 0), ("long", 2048))),
        *(Case(f"{arm}_{size}", counts, prefix)
          for size, prefix in (("short", 0), ("long", 2048))
          for arm, counts in (("uniform", (16, 16, 16, 16)), ("mixed", (32, 16, 8, 8)))),
        Case("ragged_final_page", (4, 16), 32, ragged=9),
    )


def layout(case, seed):
    """Build real LLaDA receipt geometry in scattered, representable B32 pages."""
    n = len(case.requests)
    pages_per_req = case.prefix // B + (2 if B * 2 in case.requests else 1)
    pages = list(range(1, n * pages_per_req + 7))
    random.Random(seed).shuffle(pages)
    receipts, logical_slots = [], []
    for i, q in enumerate(case.requests):
        end = case.prefix + (2 * B if q == 2 * B else B - case.ragged)
        positions = tuple(range(case.prefix, case.prefix + q))
        if not positions or positions[-1] >= end:
            raise ValueError("Fixture selects beyond its live span")
        slots = tuple(pg * B + off
                      for pg in pages[i * pages_per_req:(i + 1) * pages_per_req]
                      for off in range(B))[:end]
        logical_slots.append(slots)
        receipts.append(RequestReceipt(
            request_id=f"request-{i}", requested_q=q, query_positions=positions,
            block_start=case.prefix, prefix_end=case.prefix, head_end=case.prefix + B,
            kv_epoch=0, writes=tuple(WriteSlot(p, slots[p]) for p in positions),
            resident=tuple(ResidentSlot(p, slot, 0, read_only=p < case.prefix)
                           for p, slot in enumerate(slots)),
            tail_state=TailState.OPEN if q == 2 * B else TailState.CLOSED,
            tail_end=end if q == 2 * B else None, sampler_eligible=False,
        ))
    plan = build_plan(MixedQReceipt(tuple(receipts)))
    contract = OptimusK3Contract.from_mixedq_plan(
        plan, num_heads=HQ, num_kv_heads=HKV, head_dim=D, sm_scale=SCALE,
    )
    return plan, contract, tuple(logical_slots)


def fp32_attention(q, k, v, query_start):
    """Dense math and absolute B32 masking, independent of packed read metadata."""
    import torch

    heads = q.shape[-2] // k.shape[-2]
    qh = q.transpose(0, 1).float()
    kh = k.transpose(0, 1).float().repeat_interleave(heads, dim=0)
    vh = v.transpose(0, 1).float().repeat_interleave(heads, dim=0)
    qp = torch.arange(query_start, query_start + q.shape[0], device=q.device)
    kp = torch.arange(k.shape[0], device=q.device)
    mask = qp[:, None] // B >= kp[None, :] // B
    scores = ((qh @ kh.transpose(-2, -1)) * (q.shape[-1] ** -.5)).masked_fill(~mask, -torch.inf)
    return (scores.softmax(dim=-1) @ vh).transpose(0, 1)


def metrics(actual, reference):
    """Compare per query-token row across concatenated heads, in FP32."""
    import torch

    if actual.shape != reference.shape or actual.ndim != 3:
        raise ValueError("Expected aligned [query, head, dimension] tensors")
    a, r = actual.float().flatten(1), reference.float().flatten(1)
    if not (torch.isfinite(a).all() & torch.isfinite(r).all()).item():
        raise ValueError("Non-finite attention output")
    an, rn = a.norm(dim=1), r.norm(dim=1)
    if ((an == 0) | (rn == 0)).any().item():
        raise ValueError("Zero-norm attention row")
    delta = a - r
    cosine = ((a * r).sum(dim=1) / (an * rn)).clamp(-1, 1)
    return dict(
        max_row_rel_l2=(delta.norm(dim=1) / rn).max().item(),
        min_row_cosine=cosine.min().item(),
        max_abs=delta.abs().max().item(),
    )


def _inputs(case, contract, logical_slots, seed):
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)

    def bf16(shape):
        return torch.randn(shape, generator=rng).to(device="cuda", dtype=torch.bfloat16)

    q = bf16(contract.q_shape)
    # Finite, nonzero poison in ignored slots and unused final-page suffixes.
    k = torch.full(contract.k_shape, 13, device=q.device, dtype=q.dtype)
    v = torch.full_like(k, -23)
    flat_k, flat_v = k.flatten(0, 1), v.flatten(0, 1)
    ref_parts, offset = [], 0
    for count, slots in zip(case.requests, logical_slots):
        keys = bf16((len(slots), HKV, D))
        values = bf16(keys.shape)
        flat_k[list(slots)], flat_v[list(slots)] = keys, values
        ref_parts.append(fp32_attention(q[offset:offset + count], keys, values, case.prefix))
        offset += count
    return q, k, v, torch.cat(ref_parts)


def _case(case, audit, result, seed, *, return_runners=False):
    import torch
    from bdlm_serving.runtime.mixedq_backends import GroupedAttention

    plan, contract, slots = layout(case, seed)
    q, k, v, ref = _inputs(case, contract, slots, seed)
    gold = q.clone(), k.clone(), v.clone()
    for group in plan.groups:
        expected_k = slots[group.request_index][:group.read.end]
        if group.read.slots != expected_k:
            raise RuntimeError("Packed read map disagrees with the logical KV bank")
    prepared = OptimusK3NativeArm(contract, audit).prepare(q.device)
    indexed = GroupedAttention(plan.group_qlens, plan.group_read_slots, q.device)
    result.update(
        request_q=case.requests, group_q=contract.q_lens, group_kv=contract.kv_lens,
        visible_qk_pairs=contract.visible_qk_pairs, page_size=B, versus_fp32={},
        optimus_versus_peer={}, errors={},
    )
    outputs = {}
    calls = {}
    for backend in (NATIVE, *PEERS):
        try:
            if backend == NATIVE:
                out = torch.full_like(q, float("nan"))
                actual = prepared.run(q, k, v, out)
                # Match peers' returned-output ABI: allocate an output per call.
                calls[backend] = lambda: prepared.run(q, k, v)
            else:
                run = indexed.prepare(backend, HQ, HKV, D, q.dtype, scale=SCALE)
                actual = run(q, k.flatten(0, 1), v.flatten(0, 1))
                calls[backend] = lambda op=run: op(q, k.flatten(0, 1), v.flatten(0, 1))
            if actual.dtype != q.dtype or actual.device != q.device:
                raise ValueError("Unexpected output dtype/device")
            result["versus_fp32"][backend] = metrics(actual, ref)
            outputs[backend] = actual
        except Exception as exc:
            result["errors"][backend] = f"{type(exc).__name__}: {exc}"
        if not all(torch.equal(t, before) for t, before in zip((q, k, v), gold)):
            raise RuntimeError(f"{backend} mutated a shared input")
    if NATIVE in outputs:
        result["optimus_versus_peer"].update(
            (peer, metrics(outputs[NATIVE], outputs[peer])) for peer in PEERS if peer in outputs
        )
    result["all_supported_and_finite"] = not result["errors"] and set(outputs) == {NATIVE, *PEERS}
    result["pass"] = result["all_supported_and_finite"] and all(
        score["max_row_rel_l2"] <= LIMITS["max_row_rel_l2"]
        and score["min_row_cosine"] >= LIMITS["min_row_cosine"]
        and score["max_abs"] <= LIMITS["max_abs"]
        for score in result["versus_fp32"].values()
    )
    if return_runners and result["all_supported_and_finite"]:
        return calls, slots


def time_matched(report, audit, seed):
    import torch

    warm, samples = 50, 200
    report.update(warmup=warm, repeats=samples, mode="matched_returned_output_operator",
                  model_precision_reference="Transformers native inference; not evaluated by this operator test",
                  fp32_gate_scope="diagnostic only; not a model quality criterion",
                  timed_scope="BF16 attention wrapper including output; excludes plan and KV write",
                  cache_regime="resident, separate equivalent buffers per arm, randomized order",
                  pairs=[])
    for prefix, n in ((512,4), (512,16), (512,32), (2048,4), (2048,16), (2048,32),
                      (8192,16)):
        case = dict(n=n, prefix=prefix, arms={}, times={})
        report["pairs"].append(case)
        functions, layouts = {}, {}
        for label, counts in (("uniform", (16,)*n), ("mixed", (32,16,8,8)*(n//4))):
            arm = case["arms"][label] = {}
            result = _case(Case(label, counts, prefix), audit, arm, seed, return_runners=True)
            if not result:
                break
            group, layouts[label] = result
            functions.update({(label,b): fn for b,fn in group.items()})
        if len(layouts) != 2:
            case["status"] = "failed_correctness"
            continue
        u, m = case["arms"].values()
        eq = (layouts["uniform"] == layouts["mixed"] and sum(u["group_q"]) == sum(m["group_q"])
              and u["group_kv"] == m["group_kv"] and u["visible_qk_pairs"] == m["visible_qk_pairs"])
        if not eq:
            raise ValueError("Logical/physical matched work differs")
        del layouts
        case["matched"] = dict(S=sum(u["group_q"]), visible_qk_pairs_per_head=u["visible_qk_pairs"]//HQ,
                               visible_qk_pairs_all_heads=u["visible_qk_pairs"],
                               unique_kv_bytes=n*(prefix+B)*HKV*D*2*2, strict_match=True)
        rng = random.Random(seed)
        events = {key: [] for key in functions}
        keys = list(functions)
        orders = []
        for it in range(warm+samples):
            rng.shuffle(keys)
            if it >= warm:
                orders.append([f"{shape}:{b}" for shape,b in keys])
            if it == warm:
                torch.cuda.synchronize()
            for key in keys:
                if it < warm:
                    functions[key]()
                else:
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    functions[key]()
                    end.record()
                    events[key].append((start,end))
        torch.cuda.synchronize()
        for (shape, backend), pairs in events.items():
            us = [a.elapsed_time(b)*1000 for a,b in pairs]
            case["times"].setdefault(backend, {})[shape] = {"raw_us": us, "median_us": median(us)}
        for t in case["times"].values():
            t["median_paired_ratio"] = median(m/u for m,u in zip(t["mixed"]["raw_us"], t["uniform"]["raw_us"]))
        case["measured_orders"] = orders
        case["status"] = "measured"
        print(prefix, n, {b:t["mixed"]["median_us"] for b,t in case["times"].items()}, flush=True)
        del functions, group, result, events
    return all(c["status"] == "measured" for c in report["pairs"])


def run(root, report, seed, *, timing=False):
    import torch

    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one guard-selected CUDA device")
    device = torch.cuda.get_device_properties(0)
    if "H800" not in device.name:
        raise RuntimeError(f"Expected H800, got {device.name}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    root = root.resolve()
    audit = audit_optimus_source(root)
    if audit.root != str(root) or not audit.native_ready:
        raise OptimusNativeUnavailable(f"{root}: {audit.blockers or 'audit selected a different root'}")
    loading = dict(
        provenance="sha256_and_git_verified_checkout", module_path=str(root / OPTIMUS_KERNEL_REL),
        cuda_utils_path=str(root / OPTIMUS_CUDA_UTILS_REL),
        shim="module-local lmdeploy.utils.get_logger -> logging.getLogger",
        implementation="unmodified upstream ragged_paged_attention_fwd",
    )
    report.update(
        source_audit=audit.as_dict(), source_loading=loading,
        gpu=device.name, gpu_uuid=str(device.uuid),
        versions={p: version(p) for p in ("torch", "triton", "sgl-kernel", "flashinfer-python")},
        sglang_import=importlib.util.find_spec("sglang").origin,
        attention=dict(q_heads=HQ, kv_heads=HKV, dim=D, dtype="bfloat16", scale=SCALE),
        thresholds_versus_fp32=LIMITS, seed=seed, cases={},
    )
    with torch.inference_mode():
        if timing:
            report["status"] = "pass" if time_matched(report, audit, seed) else "failed"
            return
        for case in cases():
            result = report["cases"][case.name] = {}
            _case(case, audit, result, seed)
            print(f"{case.name}: {'pass' if result['pass'] else 'FAIL'}", flush=True)
    report["status"] = "pass" if all(c["pass"] for c in report["cases"].values()) else "failed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("optimus", "matched"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=os.environ.get("OPTIMUS_ROOT"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.root is None:
        parser.error("set OPTIMUS_ROOT or --root to the audited Optimus tree")
    report = {"mode": "identical_input_single_layer_attention"}
    with args.out.open("x") as out:
        try:
            run(args.root, report, args.seed, timing=args.backend == "matched")
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

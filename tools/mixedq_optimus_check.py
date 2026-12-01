#!/usr/bin/env python3
"""Host-only audit/contract check for the K3 Optimus native arm.

This script never imports torch/Triton/LMDeploy and never launches a GPU job.
It verifies the pinned standalone source, ABI signature, license and hashes,
then optionally prints the strict native workload metadata.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bdlm_serving.runtime.mixedq_optimus import (  # noqa: E402
    OptimusK3Contract,
    OptimusK3NativeArm,
    OptimusLayoutBlocker,
    audit_optimus_source,
    sample_contract,
)


def _plan_with_slots(request_id, query_positions, slot_by_position, *,
                     requested_q, tail_open=False):
    from bdlm_serving.runtime.mixedq_plan import (
        MixedQReceipt, RequestReceipt, ResidentSlot, TailState, WriteSlot,
        build_plan,
    )

    query_positions = tuple(query_positions)
    resident_positions = tuple(sorted(slot_by_position))
    request = RequestReceipt(
        request_id=request_id,
        requested_q=requested_q,
        query_positions=query_positions,
        block_start=0,
        head_end=32,
        prefix_end=0,
        kv_epoch=0,
        writes=tuple(WriteSlot(p, slot_by_position[p])
                     for p in query_positions),
        resident=tuple(ResidentSlot(p, slot_by_position[p], 0)
                       for p in resident_positions),
        tail_state=TailState.OPEN if tail_open else TailState.CLOSED,
        tail_end=64 if tail_open else None,
    )
    return build_plan(MixedQReceipt((request,)))


def _blocker_evidence():
    head_positions = tuple(range(32))
    dense = _plan_with_slots(
        "dense", tuple(range(4)), {p: p for p in head_positions},
        requested_q=4)
    dense_contract = OptimusK3Contract.from_mixedq_plan(
        dense, num_heads=16, num_kv_heads=4, head_dim=128)
    final_hole = _plan_with_slots(
        "final-hole", tuple(range(4)),
        {p: p for p in head_positions if p != 31}, requested_q=4)
    final_hole_contract = OptimusK3Contract.from_mixedq_plan(
        final_hole, num_heads=16, num_kv_heads=4, head_dim=128)
    holed = _plan_with_slots(
        "interior-hole", tuple(range(4)),
        {p: p for p in head_positions if p != 5}, requested_q=4)
    try:
        OptimusK3Contract.from_mixedq_plan(
            holed, num_heads=16, num_kv_heads=4, head_dim=128)
    except OptimusLayoutBlocker as exc:
        blocker = str(exc)
    else:
        raise AssertionError("holed plan unexpectedly produced a native contract")
    scattered = _plan_with_slots(
        "scattered-pages", (0, 1, 2, 3, 32, 33, 34, 35),
        {p: (p if p < 32 else p + 32) for p in range(64)},
        requested_q=64, tail_open=True)
    scattered_contract = OptimusK3Contract.from_mixedq_plan(
        scattered, num_heads=16, num_kv_heads=4, head_dim=128)
    if scattered_contract.block_offsets != ((0, 0), (0, 2)):
        raise AssertionError(
            f"unexpected scattered page table: {scattered_contract.block_offsets}")
    if final_hole_contract.kv_lens != (31,):
        raise AssertionError(
            f"unexpected final-partial length: {final_hole_contract.kv_lens}")
    return {
        "dense_plan_contract": dense_contract.metadata(),
        "final_hole_contract": final_hole_contract.metadata(),
        "scattered_pages_contract": scattered_contract.metadata(),
        "interior_hole_blocker": blocker,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", help="populated Optimus checkout")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--sample", action="store_true",
                        help="print strict native metadata after audit")
    parser.add_argument("--blocker", action="store_true",
                        help="show dense/final-hole/scattered arms and interior-hole blocker")
    args = parser.parse_args()

    audit = audit_optimus_source(args.root)
    sample = args.sample or args.blocker
    if sample and audit.native_ready:
        contract = sample_contract()
        arm = OptimusK3NativeArm(contract=contract, audit=audit)
        payload = {
            "audit": audit.as_dict(),
            "sample_contract": contract.metadata(),
            "native_arm": {
                "variant": arm.variant,
                "callable": arm.callable,
                "invocation": arm.invocation,
                "adapted_blocker": arm.adapted_blocker,
            },
        }
        if args.blocker:
            payload["layout_evidence"] = _blocker_evidence()
    else:
        payload = {"audit": audit.as_dict()}

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"root: {audit.root}")
        print(f"available: {audit.available}")
        print(f"commit: {audit.commit}")
        print(f"version: {audit.version}")
        print(f"license: {audit.license}")
        print(f"callable: {audit.callable}")
        print(f"signature: {', '.join(audit.signature)}")
        print(f"native_ready: {audit.native_ready}")
        if audit.blockers:
            print("blockers:")
            for blocker in audit.blockers:
                print(f"  - {blocker}")
        if sample and audit.native_ready:
            print(f"native variant: {payload['native_arm']['variant']}")
            print(f"native invocation: {payload['native_arm']['invocation']}")
            print("sample metadata:")
            print(json.dumps(payload["sample_contract"], indent=2, sort_keys=True))
        if args.blocker and audit.native_ready:
            print("layout evidence:")
            print(json.dumps(payload["layout_evidence"], indent=2, sort_keys=True))
    return 0 if audit.native_ready else 1


if __name__ == "__main__":
    raise SystemExit(main())

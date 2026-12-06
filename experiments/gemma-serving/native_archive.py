"""Public native serving archive and command printer; never starts GPU work.

Read the evidence:
    python -m experiments.gemma-serving.native_archive
Print formal commands for BS2/4/8/16/32/64 (does not execute them):
    python -m experiments.gemma-serving.native_archive --commands
Print one command for the separately labelled memory experiment:
    python -m experiments.gemma-serving.native_archive --commands --batch-size 2 --memory-mode bounded

Core: native_cli -> native_fifo -> native_sglang. Each request executes pinned
HF generate; only its decoder leaf rendezvous is batched in SRT. Encoder,
multinomial, accept/renoise, self-conditioning, canvas stopping and EOS remain
native. Fixed Mixed-Q Q256 is not used. FIFO refills before the next wave and
includes full drain, with separate 256 warmup and 2048 measurement identities.

Qualification scope is two short B256 requests on one H800, TP1/eager. Native
leaf control reproduced outputs, stops, F and M2T exactly. SRT produced matching
content with alternate registered EOS and different F. Its first paired logits
already differed, despite full first-step argmax agreement. This isolates a
difference at the decoder output, not its precise layer/kernel cause, and does
not certify broad quality, exact numerical parity, BS64, or serving throughput.
The original performance_qualified field meant permission to attempt FIFO after
that short check, not a completed formal measurement.

v4 BS64 failed in warmup allocating full-batch FP32 vocabulary logits, before
measurement. Its metrics remain null. The short qualification M2T is not a
fresh TPF study or a serving speed result. Mask counting matches archived native
response: accepted_now & ~accepted_before over all B256 physical positions,
including positions after a future EOS; revocation/reacceptance may count again.

Default --memory-mode v4 keeps the executed fixed-stride leases, shared full
logits, conditioning helper, and CUDA-forward boundary. --memory-mode bounded
opts into variable leases, deferred per-request full-vocabulary projection,
bounded conditioning and early borrowed-row release. That experiment has CPU
tests only and needs its own GPU qualification. It has no inherited v4 results.

Only sanitized aggregates, source/artifact digests and failure details are
embedded below. No original answers, prompt token IDs, credentials, weights,
large logs, private host paths or GPU UUIDs are included. Original JSON receipts
remain in the remote run named run_id; hashes below identify those bytes.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json


BATCH_SIZES = (2, 4, 8, 16, 32, 64)

_ARCHIVE = {
    "schema": "gemma-native-public-archive-v1",
    "run_id": "native-srt-fifo64-1207-v4",
    "date": "2026-12-07",
    "hardware": {"model": "NVIDIA H800 80GB", "physical_gpu": 4, "tensor_parallel": 1},
    "execution": {
        "memory_mode": "v4", "canvas": 256, "max_active": 64, "output_cap": 512,
        "warmup_target": 256, "measurement_target": 2048,
        "transformers": "5.12.0",
        "sglang_commit": "5c8bd8b51b53b9b39eb1edec582ee43b21002106",
        "native_generation_source_sha256":
            "cded57b7e365f0265b1c088e993c358b5f70acdf48055fce396540b4d9d691bc",
        "sliding_attention": "flashinfer_fa2", "full_attention": "sglang_triton",
        "experts": "hf_grouped",
    },
    "qualification": {
        "status_as_recorded": "qualified_numerical_difference",
        "scope": "two short requests, full B256, native generate sampling/stop, TP1 eager",
        "implementation_qualified": True,
        "native_leaf_control_exact": True,
        "native_leaf_control_fields": ["output_ids", "stop", "decoder_forwards", "decoder_m2t"],
        "numerical_exact": False,
        "original_performance_qualified_field": True,
        "performance_field_scope": "short-check gate to attempt FIFO, not measured performance",
        "comparisons": [
            {"request": 0, "content_ids_exact": True, "output_ids_exact": False, "stop_exact": True,
             "native_terminal_id": 1, "srt_terminal_id": 106, "native_decoder_f": 3, "srt_decoder_f": 4},
            {"request": 1, "content_ids_exact": True, "output_ids_exact": False, "stop_exact": True,
             "native_terminal_id": 106, "srt_terminal_id": 1, "native_decoder_f": 2, "srt_decoder_f": 3},
        ],
        "first_step_paired_logits": [
            {"request": 0, "q": 256, "max_abs": 12.359261512756348,
             "mean_abs": 0.7594425082206726, "argmax_different_rows": 0},
            {"request": 1, "q": 256, "max_abs": 11.523366928100586,
             "mean_abs": 0.8798404335975647, "argmax_different_rows": 0},
        ],
        "paired_decoder_inputs_identical": True,
        "precise_layer_or_kernel_cause": "not established",
        "short_check_ledger_only": {
            "decoder_m2t": 512, "physical_decoder_f": 4, "decoder_q": 1792,
            "request_participations": 7, "occupancy_histogram": {"1": 1, "2": 3},
            "serving_throughput": None, "new_tpf_study": False,
        },
    },
    "bs64_failure": {
        "status": "oom_excluded", "stage": "warmup",
        "measurement_started": False, "bs64_qualified": False, "performance_metrics": None,
        "allocation": "full [16384, 262144] FP32 logits in _project_logits_shared_storage",
        "attempted_allocation_gib": 16.00, "device_capacity_gib": 79.20,
        "free_gib": 9.07, "process_usage_gib": 70.13,
        "torch_allocated_gib": 65.09, "torch_reserved_unallocated_mib": 387.25,
        "error_excerpt": (
            "CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacity "
            "of 79.20 GiB of which 9.07 GiB is free. Including non-PyTorch memory, this "
            "process has 70.13 GiB memory in use."
        ),
        "logical_gpu_0_means": "physical H800 GPU4 selected as the only visible device",
        "exit_code": 3,
    },
    "holder_restoration": {
        "completed": True, "physical_gpu": 4, "advancing_heartbeat_iterations": 16032,
    },
    "original_artifact_sha256": {
        "qualification.json": "cd6deff86aa3c8473dc3eb9a85d9f53d41018fccb17534f8aba4ba6237d4ac25",
        "failure.json": "1e505c34effb395e2a55e55d1e554064f11b588d8d4d352d5e905566d0a94ce2",
        "contract.json": "5d1f71cbb57bddfcc8782132bb6132fe7acad7d769fe60e149cbedc1cb72513b",
    },
    "v4_executed_source_sha256": {
        "native_acceptance.py": "0287f26ca9e9d99bfdabd5f84c0865f7f5947cdb98a4dc3d0692e0d5a3e2cf6a",
        "native_cli.py": "267f4f7ccf1a9f263280a0d9a887d99eaa98b51bbd4b72bb92ebc10abb6bcb18",
        "native_fifo.py": "916b0c1c9bf2aef0d0c22cb9dd7ef4dc0e60819412ebf9719a77a86de808f591",
        "native_request.py": "6a1f480f41d2f78897c89a6b35f7678c9c872090e1bcefc50e9054e1f7b8224e",
        "native_sglang.py": "78a3ed8c900e71a794ee588ce0c64dbd2aac9a446cbc6ff3b595e5d566fa5304",
        "native_handoff.py": "019f7a5bec57c00b5f49d5a2ff6f94bd8cb79865c1624298e7395b6a93b4be1e",
    },
    "bounded_memory_experiment": {"enabled_by_default": False, "gpu_validated": False,
                                  "formal_performance": None},
}


def archive_summary():
    from .native_acceptance import M2T_BOUNDARY
    return deepcopy(_ARCHIVE) | {"m2t_boundary": dict(M2T_BOUNDARY)}


def formal_commands(batch_sizes=BATCH_SIZES, *, memory_mode="v4"):
    """Render a shell script as text. No subprocess, CUDA import or execution."""
    from .native_sglang import memory_policy
    memory_policy(memory_mode)
    batch_sizes = tuple(batch_sizes)
    if not batch_sizes or any(type(bs) is not int or bs not in BATCH_SIZES for bs in batch_sizes):
        raise ValueError("expected registered batch sizes 2,4,8,16,32,64")
    required = ("NATIVE_REPO", "PYTHON", "CHECKPOINT", "SGLANG_CHECKOUT", "NATIVE_DEPS",
                "TORCH_SITE", "TORCH_BIN", "CORPUS", "RUN_ROOT", "RUN_TAG")
    lines = [
        "#!/usr/bin/env bash", "set -euo pipefail",
        "# Printed commands only. Run on the shared host after an explicit GPU4 handoff.",
        "# PYTHON: verified SRT venv interpreter; NATIVE_DEPS: pinned transformers deps.",
        "# TORCH_SITE/TORCH_BIN: existing torch/FlashInfer environment and its ninja executable.",
        "# RUN_TAG: a fresh label; every output and handoff directory must be new.",
        "# BS64 v4 is a recorded warmup OOM, not an available speed result or an automatic retry.",
    ]
    lines.extend(f': "${{{name}:?set {name}}}"' for name in required)
    lines.extend([
        'export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"',
        'export PATH="$TORCH_BIN:$CUDA_HOME/bin:$PATH"',
        'export PYTHONPATH="$NATIVE_REPO:$SGLANG_CHECKOUT/python:$NATIVE_DEPS:$TORCH_SITE"',
        "export PYTHONDONTWRITEBYTECODE=1 SGLANG_EXTERNAL_MODEL_PACKAGE=integrations.sglang",
        'cd "$NATIVE_REPO"',
    ])
    for bs in batch_sizes:
        stem = f'native-bs{bs}-${{RUN_TAG}}-{memory_mode}'
        lines.extend([
            "", f"# Formal BS{bs}: its own short qualification, 256 warmup, 2048 measured, cap512.",
            '"$PYTHON" -m experiments.gemma-serving.native_handoff \\',
            f'  --receipt "$RUN_ROOT/{stem}-handoff" -- \\',
            '  --checkpoint "$CHECKPOINT" --sglang-checkout "$SGLANG_CHECKOUT" \\',
            f'  --corpus "$CORPUS" --out "$RUN_ROOT/{stem}" \\',
            f'  --mode fifo --batch-size {bs} --warmup-count 256 --measure-count 2048 \\',
            f'  --sliding flashinfer_fa2 --memory-mode {memory_mode}',
        ])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", action="store_true", help="print only; never execute")
    parser.add_argument("--batch-size", type=int, choices=BATCH_SIZES, action="append")
    parser.add_argument("--memory-mode", choices=("v4", "bounded"), default="v4")
    args = parser.parse_args(argv)
    if args.commands:
        print(formal_commands(args.batch_size or BATCH_SIZES, memory_mode=args.memory_mode), end="")
    else:
        print(json.dumps(archive_summary(), ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

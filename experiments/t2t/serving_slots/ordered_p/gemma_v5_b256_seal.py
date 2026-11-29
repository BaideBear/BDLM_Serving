"""Seal the Q=B S compact envelope.  CPU only; no torch, model or CUDA import.

The sealed file is an outer admission wrapper around ``compact()``.  The inner
compact carries only per-case bills, cohort metrics and source hashes; it never
carries generated IDs or per-step traces.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

from .gemma_v5_b256 import Q, B, NUM, DEN, CLOSE, PROFILE, V5Error, need, compact
from .gemma_v5_b256_gate import gate


def file_sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sources(items):
    out = {}
    for item in items or ():
        name, _, path = item.partition("=")
        need(name and path, f"bad --source {item!r}")
        out[name] = file_sha(path)
    return out


def envelope(*, log, qualify_log, qualify_rc, run_rc, samples_sha256,
             scorer_sha256, math_verify, native, sources):
    doc = gate(log, native=native, qualify=False)
    need(doc["padding_Q"] == 0 and doc["all_steps_full_head"], "not a full-head S run")
    need(doc["cases"] == 90, "formal panel is not 90")
    compact_doc = compact(doc["compact"]["rows"], dict(
        schema=doc["compact"]["schema"], cohorts=doc["cohorts"]), sources=sources)
    return dict(
        schema="gemma-v5-b256-sealed-v1",
        status="pass",
        qualify_rc=qualify_rc,
        run_rc=run_rc,
        raw_sha256=file_sha(log),
        qualify_raw_sha256=file_sha(qualify_log) if qualify_log else None,
        samples_sha256=samples_sha256,
        score_fixtures=dict(
            scorer_sha256=scorer_sha256,
            math_verify_version=math_verify,
            gsm8k_metric="numeric_exact_match",
            math500_metric="math_verify_0.8.0_last_box",
            humaneval=dict(
                metric="humaneval_base_pass1",
                sandbox="bwrap --unshare-all --die-with-parent --new-session "
                        "--ro-bind /usr /usr --ro-bind /lib /lib --ro-bind-try /lib64 /lib64 "
                        "--proc /proc --dev /dev --tmpfs /tmp --ro-bind <case> /work "
                        "--chdir /work --setenv OPENBLAS_NUM_THREADS 1 "
                        "/usr/bin/python3 -I /work/check.py",
                timeout_seconds=10,
                rlimits=dict(CPU=5, AS=2 * 1024 ** 3, FSIZE=1024 ** 2, NOFILE=64),
                env=["PATH=/usr/bin:/bin"],
            ),
            native_compare=doc.get("native_compare"),
        ),
        compact=compact_doc,
        provenance=dict(
            q=Q, b=B, p=[NUM, DEN], close=CLOSE, profile=PROFILE,
            continuous_rng=False,
            canvas_randomness="seed+ordinal",
            sampler="SelectedRowSampler",
            native_span="q>=b covers the whole 256-row head",
            share_independent_dense_rows=True,
            share_note="single_full reads no Law; p only reaches FamilyRows.plan on q<b",
            engine_delta_vs_q128_root="continuous_rng/generator additive only; "
                                       "False selects the original seed+ordinal path",
            engine_reference=dict(
                q128_root=dict(
                    gemma_strict_sampler_py="f927477dda44859036ef138ed9d51ad80bb4f648f9960acb3ff916aea009f293",
                    gemma_strict_request_py="d461a8a60cf67fd26846e87183c7524e30f4367987d379dc653d1e5edc16a5b4",
                    gemma_budget_family_py="5e2f7ad2532493599a5807c710f39e37bd9a2370fceeb3f79e0d4a0fdb3c26c4",
                    gemma_verified_eos_py="9e014408cd7d638107ba045ab72cb2cd7c6c0bf6c49a5430445fec324be3b048",
                    gemma_strict_rows_py="26b4a658142913b74b9ca9f82a1acd49c47ced43b992f2f66599d098d18c31d0",
                    gemma_fullstop_py="4c9fad92ebecf37158b0921abef954f8fe0337484929f43442efbd66b42e4061",
                    serving_profiles_py="fc03939e45e5a8343d30b08b2db0e581e1762a0181a04f6e78e3c0c487f7819d",
                ),
                q128_overlay_gemma_fixed_dual_py="7c6c322822cc73b502fffe0d705c8d99f9a1d850f3c7dd85374b2650fd0c3aa6",
                delta="The sealed runner uses the worktree files. Their only engine delta "
                      "from the Q128 S source is the additive continuous_rng/generator branch; "
                      "with continuous_rng=False the sampler seed and every step are the original "
                      "seed+ordinal path. active_coverage is not reached at q=B.",
            ),
        ),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--qualify-log", type=Path)
    ap.add_argument("--qualify-rc", type=int, required=True)
    ap.add_argument("--run-rc", type=int, required=True)
    ap.add_argument("--samples-sha256", required=True)
    ap.add_argument("--scorer-sha256", required=True)
    ap.add_argument("--math-verify", default="0.8.0")
    ap.add_argument("--native", type=Path)
    ap.add_argument("--source", action="append", metavar="NAME=PATH")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        doc = envelope(log=a.log, qualify_log=a.qualify_log,
                       qualify_rc=a.qualify_rc, run_rc=a.run_rc,
                       samples_sha256=a.samples_sha256,
                       scorer_sha256=a.scorer_sha256, math_verify=a.math_verify,
                       native=a.native, sources=parse_sources(a.source))
    except V5Error as exc:
        print(json.dumps(dict(status="fail", error=str(exc))), file=sys.stderr)
        return 2
    a.out.write_text(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                allow_nan=False) + "\n")
    print(json.dumps(dict(status=doc["status"], cases=doc["compact"]["cohorts"]["all90"]["cases"],
                          out=str(a.out), sha256=file_sha(a.out))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Verify a completed same-card Host KV vs. frozen Optimus pair."""
import argparse
import json
from math import isfinite
from pathlib import Path

from tools.mixedq_prompt_trace_report import (
    _matched_host_kv_windows, audit_split_read_prefix, first_window_prefill_tail,
)
from tools.mixedq_scheduler_report import MEASURED, equal_q_metrics, load_json, read_steady_row_targets


SEED_BY_CONCURRENCY = {8: 20261204, 32: 20261204, 128: 20261204, 256: 20261206}
HISTORICAL_CLOSING_DIAGNOSTIC_SHA = "0334256215f6e0ef75b45e4c8ee5ad45c48eba1a35d0141b4278788a3d5aa3c3"


def _combined_windows(windows):
    result = []
    for start, c, ref in windows:
        if (c.get("first_round") != start or c.get("decoder_F") != MEASURED
                or c.get("ownership_compact_waves") != MEASURED
                or c.get("ownership_expanded_waves", 0)
                or c.get("ownership_checked_rows", 0) <= 0
                or c.get("slot_prefix_waves") != MEASURED
                or not 0 < c.get("slot_prefix_groups", 0) == c.get("prefix_groups")):
            raise ValueError("combined run lacks proof of both fast paths in every measured wave")
        matched_control = {} if ref is None else {
            "same_trajectory_control_wall_ms": ref["wall_ms"]/MEASURED,
        }
        result.append(dict(first_wave=start, compact_waves=c["ownership_compact_waves"],
                           ownership_checked_rows=c["ownership_checked_rows"],
                           slot_prefix_waves=c["slot_prefix_waves"], prefix_groups=c["prefix_groups"],
                           candidate_wall_ms=c["wall_ms"]/MEASURED,
                           prefill_Q=c["prefill_Q"], prefill_F=c["prefill_F"], **matched_control))
    return result


def _combined_coverage(candidate, control=None):
    if control is not None:
        info, _, windows = _matched_host_kv_windows((candidate, control))
        return dict(**info, windows=_combined_windows(windows))
    summary = load_json(candidate / "summary.json")
    windows = [(start, w, None)
               for start, w in zip((0, MEASURED), summary["steady_windows"], strict=True)]
    return dict(windows=_combined_windows(windows))


def _native_paid_span_coverage(candidate):
    """Reject a run in which the candidate was merely configured but not used."""
    summary = load_json(candidate / "summary.json")
    result = []
    for start, w in zip((0, MEASURED), summary["steady_windows"], strict=True):
        built = w.get("native_paid_snapshots", 0)
        if (w.get("first_round") != start or w.get("decoder_F") != MEASURED
                or w.get("native_paid_snapshot_waves") != MEASURED
                or type(built) is not int or not 0 < built == w.get("native_paid_span_snapshots")):
            raise ValueError("the native paid span path did not cover both measured windows")
        result.append(dict(first_wave=start, native_snapshots=built))
    return result


def _layout_binding_coverage(candidate, control):
    """Verify that both incremental layout and typed binding actually executed."""
    info, keys, windows = _matched_host_kv_windows((candidate, control))
    rows = _combined_windows(windows)
    for row, (_, c, ref) in zip(rows, windows, strict=True):
        checked = c["ownership_checked_rows"]
        reused, typed = c.get("prefix_alias_reused_slots", 0), c.get("typed_prefix_rows", 0)
        if (checked != ref.get("ownership_checked_rows") or not 0 < reused <= checked
                or not 0 < typed <= checked
                or c.get("prefix_alias_index_waves") != MEASURED
                or c.get("typed_prefix_waves") != MEASURED
                or any(w.get("split_prefix_waves") != MEASURED or w.get("layout_phase_waves", 0)
                       or w.get("device_prefix_waves", 0) or w.get("packed_ownership_upload_waves", 0)
                       for w in (c, ref))
                or not 0 < c.get("split_prefix_groups", 0) == ref.get("split_prefix_groups")
                or ref.get("prefix_alias_index_waves", 0) or ref.get("typed_prefix_waves", 0)):
            raise ValueError("layout and binding combination lacks matched runtime coverage")
        row.update(
            {k: c[k] for k in keys}, reused_prefix_slots=reused, typed_prefix_rows=typed,
            layout_ms_per_wave=c["compiled_layout_ms"]/MEASURED,
            binding_ms_per_wave=c["decoder_bind_ms"]/MEASURED,
            prefill_ms_per_wave=c["standalone_prefill_wall_ms"]/MEASURED,
            forward_cuda_ms_per_wave=c["forward_cuda_ms"]/MEASURED,
        )
    return dict(**info, windows=rows)


def audit_charged_small_pool_prime(candidate, control):
    info, _, windows = _matched_host_kv_windows((candidate, control))
    results = {}
    for index, (name, arm, mib) in enumerate((("candidate", candidate, 4), ("control", control, 0)), 1):
        summary = load_json(arm / "summary.json")
        receipt = summary.get("prompt_small_pool_prime", {})
        setup = receipt.get("setup_ms", -1)
        before, after = (receipt.get(f"reserved_small_bytes_{step}", -1) for step in ("before", "after"))
        first, second = (row[index] for row in windows)
        if (summary.get("prompt_trace") is not None or receipt.get("mib") != mib
                or receipt.get("charged_first_window") is not True or not isfinite(setup)
                or not 0 <= setup < first["wall_ms"] or first.get("prompt_small_pool_charged_ms") != setup
                or second.get("prompt_small_pool_charged_ms", 0)
                or receipt.get("transient_active_bytes", -1) < mib * (1 << 20)
                or not 0 <= before <= after or receipt.get("device_allocs", -1) < 0
                or (not mib and (before != after or receipt["device_allocs"] or receipt["transient_active_bytes"]))):
            raise ValueError("small-pool setup must be verified and charged to the first window")
        results[name] = dict(setup=receipt, wall_ms_per_wave=[w["wall_ms"]/MEASURED for w in (first, second)])
    _, c, ref = windows[0]
    return dict(**info, **results, prefill_tail=first_window_prefill_tail(
        candidate, control, c["standalone_prefill_wall_ms"], ref["standalone_prefill_wall_ms"]))


def read_pair(mixed_lane, optimus_lane, n, row_target, corpus, checkpoint, *, combined_control=None,
              require_combined=False, split_read_control=None, require_native_paid_span=False,
              layout_binding_control=None, charged_prime_control=None):
    for lane in (mixed_lane, optimus_lane):
        if (lane / "exit").read_text().strip() != "0":
            raise ValueError(f"{lane}: the run and holder restore must exit successfully")
    mixed_path = mixed_lane / f"1-q{row_target}" / f"n{n}"
    optimus_path = optimus_lane / "reference" / "elastic"
    pair = read_steady_row_targets([mixed_path], optimus_path, corpus, checkpoint)
    mixed, = pair["sglang"]
    opt = pair["optimus"]
    meta = load_json(optimus_path / "summary.json")
    candidate = mixed_path / "1-tuned_decoder_moe"
    env = load_json(candidate / "environment.json")
    if (pair["n"] != n or pair["seed"] != SEED_BY_CONCURRENCY[n]
            or mixed["target_Q"] != row_target or mixed["decoder_F"] != 2 * MEASURED
            or mixed["underfilled"] or opt["underfilled"] or mixed["fallback_rounds"]
            or any(block["numeric_fallback_rounds"] for block in mixed["blocks"])
            or mixed["first_window"]["row_target_overruns"]
            or env.get("host_kv_leases") is not True
            or meta["fifo_backlog"] != n or meta["prefill_row_limit"] != 8192
            or meta["admission_trace"] or meta.get("forward_profile")):
        raise ValueError("run differs from the registered same-card online protocol")
    windows = [equal_q_metrics(a, b) for a, b in zip(mixed["blocks"], opt["blocks"], strict=True)]
    pooled = equal_q_metrics(mixed, opt)
    combined = {} if combined_control is None and not require_combined else {
        "combined_fast_paths": _combined_coverage(candidate, combined_control),
    }
    split_read = {} if split_read_control is None else {
        "split_read_ab": audit_split_read_prefix(candidate, split_read_control),
    }
    paid_span = {} if not (require_native_paid_span or layout_binding_control is not None) else {
        "native_paid_span": _native_paid_span_coverage(candidate),
    }
    layout_binding = {} if layout_binding_control is None else {
        "layout_binding": _layout_binding_coverage(candidate, layout_binding_control),
    }
    prime = {} if charged_prime_control is None else {
        "charged_prime": audit_charged_small_pool_prime(candidate, charged_prime_control),
    }
    diagnostic = env.get("closing_timedb_sha256") == HISTORICAL_CLOSING_DIAGNOSTIC_SHA
    coordinate_profile = env.get("diagnostic") == "closing_coordinate_profile"
    return dict(n=n, row_target=row_target, pair=pair, pooled=pooled, windows=windows,
                historical_closing_diagnostic=diagnostic,
                closing_coordinate_profile=coordinate_profile,
                meets_latency_goal=not (diagnostic or coordinate_profile) and pooled["meets_latency_goal"]
                and all(w["meets_latency_goal"] for w in windows),
                **combined, **split_read, **paid_span, **layout_binding, **prime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mixed_lane", type=Path)
    parser.add_argument("optimus_lane", type=Path)
    parser.add_argument("--n", type=int, choices=SEED_BY_CONCURRENCY, required=True)
    parser.add_argument("--row-target", type=int, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--combined-control", type=Path,
                        help="original same-GPU Host KV 1-tuned_decoder_moe receipt")
    parser.add_argument("--require-combined", action="store_true",
                        help="require coverage of both fast paths, even without an older Mixed-Q receipt")
    parser.add_argument("--split-read-control", type=Path,
                        help="same-GPU base combined 1-tuned_decoder_moe receipt without split read enabled")
    parser.add_argument("--require-native-paid-span", action="store_true",
                        help="require measured use of the native paid snapshot path in both windows")
    parser.add_argument("--layout-binding-control", type=Path,
                        help="same-GPU split-read and native paid span receipt without the layout/binding combination")
    parser.add_argument("--charged-prime-control", type=Path,
                        help="same-GPU zero-priming receipt with layout/binding and the charged setup counter")
    args = parser.parse_args()
    print(json.dumps(read_pair(args.mixed_lane, args.optimus_lane, args.n, args.row_target,
                               args.corpus, args.checkpoint, combined_control=args.combined_control,
                               require_combined=args.require_combined, split_read_control=args.split_read_control,
                               require_native_paid_span=args.require_native_paid_span,
                               layout_binding_control=args.layout_binding_control,
                               charged_prime_control=args.charged_prime_control),
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

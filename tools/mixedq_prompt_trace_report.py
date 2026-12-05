"""Compare a passive prompt trace with its uninstrumented FIFO run."""
import argparse
from collections import defaultdict
import json
from math import isclose
from pathlib import Path


def read_json(directory, name):
    return json.loads((directory / name).read_bytes())


def summarize(rows, windows, reference):
    if len(windows) != 2 or len(reference) != 2 or [w["wave"] for w in rows] != list(range(64)):
        raise ValueError("expected two uninterrupted 32-wave windows")
    counts = ("decoder_F", "actual_Q", "M2T", "committed", "prefill_Q", "prefill_F",
              "request_rounds", "underfilled", "fallback_rounds", "numeric_fallback_rounds")
    result = []
    for start, window, control in zip((0, 32), windows, reference, strict=True):
        samples = rows[start:start+32]
        if (window["first_round"] != start or control["first_round"] != start
                or any(window[k] != control[k] for k in counts)
                or sum(w["decoder_q"] for w in samples) != window["actual_Q"]
                or sum(sum(w["prefill_q"]) for w in samples) != window["prefill_Q"]
                or sum(len(w["groups"]) for w in samples) != window["prefill_F"]
                or not isclose(sum(w["prefill_ms"] for w in samples),
                               window["standalone_prefill_wall_ms"], abs_tol=0.01)):
            raise ValueError("trace, measured ledger and control do not agree")
        parts, waves, kernel_modes = defaultdict(float), [], set()
        for wave in samples:
            phases = defaultdict(float)
            for group in wave["groups"]:
                for name, timing in group["phases"].items():
                    for clock in ("wall_ms", "thread_ms"):
                        phases[f"{name}_{clock}"] += timing[clock]
                phases["model_stream_ms"] += group["model_stream_ms"]
                if "model_schedstat" in group:
                    stat = group["model_schedstat"]
                    kernel_modes.add(stat.get("kernel_enabled"))
                    for key in ("runtime_ms", "runnable_wait_ms", "slices"):
                        phases[f"model_schedstat_{key}"] += stat[key]
                    phases["model_schedstat_groups"] += 1
            for check in wave["checks"]:
                bucket = "deferred_readback" if check["deferred"] else "inline_readback"
                for clock in ("wall_ms", "thread_ms"):
                    phases[f"{bucket}_{clock}"] += check[clock]
            phases["fill_outside_groups_wall_ms"] = wave["prefill_ms"] - sum(
                t["wall_ms"] for g in wave["groups"] for t in g["phases"].values())
            for key, value in phases.items():
                parts[key] += value
            waves.append(dict(wave=wave["wave"], prompt_q=sum(wave["prefill_q"]),
                              wall_ms=wave["wall_ms"], prefill_ms=wave["prefill_ms"], **phases))
        result.append(dict(
            first_wave=start, traced_wall_per_wave_ms=window["wall_ms"]/32,
            control_wall_per_wave_ms=control["wall_ms"]/32,
            mean_phase_ms={k: v/32 for k, v in parts.items()},
            schedstats_kernel_enabled=next(iter(kernel_modes)) if len(kernel_modes) == 1 else None,
            slow_prefill=sorted(waves, key=lambda w: w["prefill_ms"], reverse=True)[:3],
            slow_waves=sorted(waves, key=lambda w: w["wall_ms"], reverse=True)[:3]))
    return result


def audit(trace, control):
    for arm in (trace, control):
        if (arm.parents[2] / "exit").read_text().strip() != "0":
            raise ValueError("run or holder restoration did not finish")
    a, b = (read_json(p, "summary.json") for p in (trace, control))
    qa, qb = (read_json(p, "quality.json")["requests"] for p in (trace, control))
    if (len(qa) != 90 or qa != qb or any(a[k] is None or a[k] != b[k] for k in
            ("decoder_metadata_sha256", "sample_steps_sha256", "warmup_sample_steps_sha256"))):
        raise ValueError("passive trace changed the frozen trajectory")
    return summarize(a["prompt_trace"], a["steady_windows"], b["steady_windows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="traced 1-tuned_decoder_moe receipt")
    parser.add_argument("control", type=Path, help="untraced 1-tuned_decoder_moe receipt")
    args = parser.parse_args()
    print(json.dumps(audit(args.trace, args.control), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

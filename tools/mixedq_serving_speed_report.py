"""Verify and summarize the fixed-request Mixed-Q serving speed matrix."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


BATCHES = (16, 32, 64, 128, 256)
METHODS = {
    "mixedq": ("Mixed-Q", "n{batch}/1-tuned_decoder_moe"),
    "optimus": ("Optimus IBS + T2T", "elastic"),
    "flowblock": ("FlowBlock W2 (static)", "static"),
    "ar": ("SGLang AR", "ar"),
}
COUNT = 2048
SEED = 20261206
FLOWBLOCK_BATCH = re.compile(
    r"\[iter\s+(\d+)\]nfe=\s*\d+,\s*token number=\s*(\d+),\s*sample_time=(\d+(?:\.\d+)?)"
)


def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9)


def ar_active_samples(log):
    """Count only log samples emitted inside the measurement window."""
    if not log.is_file():
        return {}
    active = Counter()
    with log.open() as lines:
        for line in lines:
            if "AR_END_MEASUREMENT" in line:
                break
            if "AR_BEGIN_MEASUREMENT" in line:
                for event in lines:
                    if "AR_END_MEASUREMENT" in event:
                        return dict(sorted(active.items()))
                    if "Decode batch" in event:
                        match = re.search(r"#running-req:\s*(\d+)", event)
                        if match:
                            active[int(match[1])] += 1
    return {}


def flowblock_generate_wall(log, warmup, offsets, native_tokens):
    """The native generation timer covers less than the enclosing batch timer."""
    if not log.is_file():
        return None
    batches = []
    with log.open() as lines:
        for line in lines:
            match = FLOWBLOCK_BATCH.search(line)
            if match and int(match[1]) >= warmup:
                batches.append((int(match[1]) - warmup, int(match[2]), float(match[3])))
    if [offset for offset, _, _ in batches] != offsets:
        raise ValueError(f"{log}: native generation log does not match the measured batch roster")
    if sum(tokens for _, tokens, _ in batches) != native_tokens:
        raise ValueError(f"{log}: native generation log does not match the output token ledger")
    return math.fsum(seconds for _, _, seconds in batches)


def load_point(lane, method, batch):
    marker = lane / f"b{batch}.exit"
    point = {"method": method, "batch": batch, "status": "pending"}
    if not marker.is_file():
        return point
    rc = int(marker.read_text())
    if rc:
        return {**point, "status": "failed", "exit_code": rc}

    _, folder = METHODS[method]
    base = lane / f"b{batch}"
    path = base / folder.format(batch=batch) / "summary.json"
    data = json.loads(path.read_text())
    if (data["status"], data.get("n_target", data.get("batch_size")),
        data["request_count"], data["seed"], data["warmup_requests"]) != (
        "complete", batch, COUNT, SEED, max(256, 2 * batch)
    ):
        raise ValueError(f"{path}: summary does not match the registered protocol")
    wall = data["wall_ms"] / 1000 if "wall_ms" in data else data["wall_seconds"]
    if not (math.isfinite(wall) and wall > 0 and close(data["requests_per_s"], COUNT / wall)):
        raise ValueError(f"{path}: invalid wall time or request rate")
    point.update(status="complete", wall_seconds=wall, requests_per_s=COUNT / wall,
                 tpf=None, summary=str(path.relative_to(lane.parent)))
    if method in ("mixedq", "optimus"):
        forward = data["decoder_F"] if method == "mixedq" else data["physical_decoder_F"]
        m2t = data["M2T"] if method == "mixedq" else data["m2t"]
        tokens = data["committed"]
        if forward <= 0 or m2t < 0 or not close(data["tpf"], m2t / forward):
            raise ValueError(f"{path}: invalid MASK-to-token / physical decoder forward count")
        point.update(tpf=m2t / forward, decoder_forwards=forward, m2t=m2t,
                     actual_q=data["actual_Q"] if method == "mixedq" else data["actual_q"],
                     active_when_backlogged=data["occupancy_when_work_remains"],
                     fallback_waves=data.get("fallback_waves"))
        rate = data["committed_tps"]
    elif method == "flowblock":
        if "m2t_probe" in data:
            raise ValueError(f"{path}: instrumented FlowBlock run cannot enter the speed matrix")
        batches = data["batches"]
        expected = [(offset, batch) for offset in range(0, COUNT, batch)]
        if [(record["offset"], record["n"]) for record in batches] != expected:
            raise ValueError(f"{path}: invalid static batch ledger")
        tokens = data["capped_output_tokens"]
        native = data["native_generated_tokens"]
        over_cap = data["native_lengths_over_cap"]
        if not 0 <= tokens <= min(native, COUNT * 512) or not 0 <= over_cap <= COUNT:
            raise ValueError(f"{path}: invalid native / capped output accounting")
        if (native > tokens) != (over_cap > 0):
            raise ValueError(f"{path}: inconsistent over-cap count")
        generate = flowblock_generate_wall(base / "flowblock.log", data["warmup_requests"],
                                           [offset for offset, _ in expected], native)
        point.update(native_tokens=native, native_token_rate=native / wall,
                     native_requests_over_cap=over_cap, static_batches=len(batches),
                     upstream_generate_seconds=generate)
        rate = data["capped_output_tokens_per_s"]
    else:
        tokens = data["generated_tokens"]
        hist = {int(length): n for length, n in data["output_length_hist"].items()}
        if (sum(hist.values()) != COUNT or sum(l * n for l, n in hist.items()) != tokens
                or any(not 0 <= length <= 512 or n < 0 for length, n in hist.items())
                or sum(data["stop_reasons"].values()) != COUNT):
            raise ValueError(f"{path}: invalid AR completion ledger")
        samples = ar_active_samples(base / "ar.log")
        if max(samples, default=0) > batch:
            raise ValueError(f"{path}: SGLang logged more active requests than allowed")
        point.update(model=Path(data["checkpoint"]).name, active_log_samples=samples,
                     prompt_text_sha256=data["prompt_text_sha256"])
        rate = data["generated_tokens_per_s"]
    if tokens < 0 or not close(rate, tokens / wall):
        raise ValueError(f"{path}: invalid output token count or rate")
    point.update(output_tokens=tokens, output_tokens_per_s=tokens / wall)
    if method != "ar":
        point["queue_sha256"] = data["queue_sha256"]
    return point


def summarize(root, suffix):
    points = [
        load_point(root / f"speed-matrix-{method}-{suffix}", method, batch)
        for batch in BATCHES for method in METHODS
    ]
    for key in ("queue_sha256", "prompt_text_sha256"):
        if len({p[key] for p in points if key in p}) > 1:
            raise ValueError(f"measured queues disagree on {key}")
    return points


def markdown(points):
    rows = [
        "| Max requests | Method | Status | Wall (s) | Requests/s | Output token/s | M2T / decoder F |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for p in points:
        label, _ = METHODS[p["method"]]
        status = p["status"]
        if status == "failed":
            status += f" ({p['exit_code']})"
        fields = [
            f"{p[key]:,.2f}" if p.get(key) is not None else "-"
            for key in ("wall_seconds", "requests_per_s", "output_tokens_per_s", "tpf")
        ]
        rows.append("| " + " | ".join([str(p["batch"]), label, status, *fields]) + " |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--suffix", default="v1-h4")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("run root must exist")
    points = summarize(args.root, args.suffix)
    print(json.dumps(points, indent=2) if args.format == "json" else markdown(points))


if __name__ == "__main__":
    main()

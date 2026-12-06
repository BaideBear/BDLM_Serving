"""Verify and summarize the fixed-request Mixed-Q serving speed matrix."""

import argparse
from collections import Counter
from itertools import zip_longest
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


def ar_decode_samples(log):
    """Count sampled decode occupancy and separate backlog from drain."""
    if not log.is_file():
        return {}
    active = Counter()
    by_queue = {"backlogged": Counter(), "queue_empty": Counter(), "queue_unknown": Counter()}
    measuring = False
    with log.open() as lines:
        for line in lines:
            if "AR_END_MEASUREMENT" in line:
                if measuring:
                    return {
                        "all": dict(sorted(active.items())),
                        **{k: dict(sorted(v.items())) for k, v in by_queue.items()},
                    }
                return {}
            if "AR_BEGIN_MEASUREMENT" in line:
                measuring = True
            if measuring and "Decode batch" in line:
                match = re.search(r"#running-req:\s*(\d+)", line)
                if match:
                    running = int(match[1])
                    queue = re.search(r"#queue-req:\s*(\d+)", line)
                    active[running] += 1
                    group = ("queue_unknown" if queue is None else
                             "backlogged" if int(queue[1]) else "queue_empty")
                    by_queue[group][running] += 1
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
        trace = path.parent / "flowblock_blocks_rank_0.jsonl"
        if trace.is_file():
            forwards = validated_flowblock_forwards(trace, data["warmup_requests"], batch)
            point.update(native_decoder_forwards=sum(forwards),
                         native_packed_projected_q_rows=sum(forwards) * batch * 2 * 32)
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
        samples = ar_decode_samples(base / "ar.log")
        active = samples.get("all", {})
        if max(active, default=0) > batch:
            raise ValueError(f"{path}: SGLang logged more active requests than allowed")
        point.update(model=Path(data["checkpoint"]).name, active_log_samples=active,
                     active_log_samples_by_queue={k: v for k, v in samples.items() if k != "all"},
                     decode_log_interval=data["decode_log_interval"],
                     prompt_text_sha256=data["prompt_text_sha256"])
        rate = data["generated_tokens_per_s"]
    if tokens < 0 or not close(rate, tokens / wall):
        raise ValueError(f"{path}: invalid output token count or rate")
    point.update(output_tokens=tokens, output_tokens_per_s=tokens / wall)
    if method != "ar":
        point["queue_sha256"] = data["queue_sha256"]
    return point


def flowblock_outputs(path, warmup):
    with path.open() as rows:
        for i, line in enumerate(rows):
            if i >= warmup:
                row = json.loads(line)
                yield row["answer"], row["generated_length"]


def flowblock_native_forwards(path, warmup):
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            if row["sorted_sample_index"] >= warmup:
                if (row["mode"], row["window_size"], row["block_length"]) != (
                    "flowblock_joint_packed", 2, 32
                ):
                    raise ValueError(f"{path}: not the registered native packed W2 trace")
                yield row["sorted_sample_index"] - warmup, row["total_forward_calls"]


def validated_flowblock_forwards(path, warmup, batch):
    rows = list(flowblock_native_forwards(path, warmup))
    if ([offset for offset, _ in rows] != list(range(0, COUNT, batch))
            or any(n <= 0 for _, n in rows)):
        raise ValueError(f"{path}: native decoder forward ledger does not match batch roster")
    return [n for _, n in rows]


def attach_flowblock_m2t(point, root, probe_lane):
    """Attach only matching observations, never probe timings."""
    batch = point["batch"]
    marker = probe_lane / f"b{batch}.exit"
    point["m2t_status"] = "pending"
    if not marker.is_file():
        return
    rc = int(marker.read_text())
    if rc:
        point.update(m2t_status="probe_failed", m2t_probe_exit_code=rc)
        return
    if point["status"] != "complete":
        point["m2t_status"] = "awaiting_speed_receipt"
        return
    ref = root / point["summary"]
    probe = probe_lane / f"b{batch}" / "static" / "summary.json"
    ref_data, data = (json.loads(p.read_text()) for p in (ref, probe))
    common = ("method", "model", "upstream", "batch_size", "request_count", "seed",
              "warmup_requests", "queue_sha256")
    if data["status"] != "complete" or any(data[k] != ref_data[k] for k in common):
        raise ValueError(f"{probe}: probe does not match the speed protocol")

    obs = data["m2t_probe"]
    counts = obs["batches"]
    forwards = [row["decoder_forwards"] for row in counts]
    m2t = [row["m2t"] for row in counts]
    if (obs["wall_is_instrumented"] is not True or len(forwards) != COUNT // batch
            or any(v <= 0 for v in forwards) or any(v < 0 for v in m2t)
            or sum(forwards) != obs["decoder_forwards"] or sum(m2t) != obs["m2t"]
            or not close(obs["tpf"], sum(m2t) / sum(forwards))):
        raise ValueError(f"{probe}: invalid probe count ledger")

    warmup = data["warmup_requests"]
    outputs = (flowblock_outputs(p.parent / "upstream.jsonl", warmup) for p in (ref, probe))
    matches = total = 0
    for a, b in zip_longest(*outputs):
        if a is None or b is None:
            raise ValueError(f"{probe}: output ledger length mismatch")
        matches += a == b
        total += 1
    if total != COUNT:
        raise ValueError(f"{probe}: output ledger does not cover the requested roster")
    native_trace = ref.parent / "flowblock_blocks_rank_0.jsonl"
    forward_match = validated_flowblock_forwards(native_trace, warmup, batch) == forwards
    point.update(m2t_output_matches=matches, m2t_forwards_match=forward_match,
                 m2t_probe_summary=str(probe))
    if matches == COUNT and forward_match:
        point.update(tpf=obs["tpf"], m2t=obs["m2t"], decoder_forwards=obs["decoder_forwards"],
                     tpf_source="separate_matching_probe", m2t_status="validated")
    else:
        point.update(m2t_status="parity_not_verified", independent_probe_tpf=obs["tpf"])


def summarize(root, suffix, flowblock_m2t_lane=None, *, flowblock_b256_retry_lane=None,
              flowblock_b256_retry_m2t_lane=None):
    if flowblock_b256_retry_m2t_lane is not None and flowblock_b256_retry_lane is None:
        raise ValueError("a B256 retry probe requires its matching retry speed lane")
    if (flowblock_b256_retry_m2t_lane is not None and flowblock_m2t_lane is not None
            and flowblock_b256_retry_m2t_lane.resolve() == flowblock_m2t_lane.resolve()):
        raise ValueError("B256 retry probe lane must differ from the original probe lane")
    points = [
        load_point(root / f"speed-matrix-{method}-{suffix}", method, batch)
        for batch in BATCHES for method in METHODS
    ]
    if flowblock_b256_retry_lane is not None:
        flowblock_b256_retry_lane = flowblock_b256_retry_lane.resolve()
        if flowblock_b256_retry_lane.parent != root.resolve():
            raise ValueError("B256 retry speed lane must be directly under the run root")
        if flowblock_b256_retry_lane == (root / f"speed-matrix-flowblock-{suffix}").resolve():
            raise ValueError("B256 retry speed lane must differ from the original lane")
        retry = load_point(flowblock_b256_retry_lane, "flowblock", 256)
        retry["variant"] = "expandable_segments"
        points.append(retry)
    for key in ("queue_sha256", "prompt_text_sha256"):
        if len({p[key] for p in points if key in p}) > 1:
            raise ValueError(f"measured queues disagree on {key}")
    for p in points:
        if p["method"] != "flowblock":
            continue
        lane = flowblock_b256_retry_m2t_lane if "variant" in p else flowblock_m2t_lane
        if lane is not None:
            attach_flowblock_m2t(p, root, lane)
    return points


def markdown(points):
    rows = [
        "| Max requests | Method | Status | Wall (s) | Requests/s | Output token/s | M2T / decoder F |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for p in points:
        label, _ = METHODS[p["method"]]
        if p.get("variant") == "expandable_segments":
            label += " + expandable segments"
        status = p["status"]
        if status == "failed":
            status += f" ({p['exit_code']})"
        fields = [
            f"{p[key]:,.2f}" if p.get(key) is not None else "-"
            for key in ("wall_seconds", "requests_per_s", "output_tokens_per_s", "tpf")
        ]
        if p.get("tpf_source") == "separate_matching_probe":
            fields[-1] += " (probe)"
        rows.append("| " + " | ".join([str(p["batch"]), label, status, *fields]) + " |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--suffix", default="v1-h4")
    parser.add_argument("--flowblock-m2t-lane", type=Path)
    parser.add_argument("--flowblock-b256-retry-lane", type=Path)
    parser.add_argument("--flowblock-b256-retry-m2t-lane", type=Path)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("run root must exist")
    if args.flowblock_b256_retry_m2t_lane and not args.flowblock_b256_retry_lane:
        parser.error("--flowblock-b256-retry-m2t-lane requires --flowblock-b256-retry-lane")
    points = summarize(
        args.root, args.suffix, args.flowblock_m2t_lane,
        flowblock_b256_retry_lane=args.flowblock_b256_retry_lane,
        flowblock_b256_retry_m2t_lane=args.flowblock_b256_retry_m2t_lane,
    )
    print(json.dumps(points, indent=2) if args.format == "json" else markdown(points))


if __name__ == "__main__":
    main()

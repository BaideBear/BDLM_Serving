"""Verify and aggregate a paired ShareGPT speed measurement."""
import argparse
import json
from math import isfinite
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def verify_phases(payload):
    require(payload["schema"] == "sharegpt-forward-cuda/v1", "invalid timing schema")
    phases = payload["phases"]
    require(set(phases) == {"prefill", "decode", "mixed"}, "missing phase")
    for phase, row in phases.items():
        require(all(type(row[k]) is int and row[k] >= 0
                    for k in ("forwards", "prompt_q", "decode_q")),
                f"invalid {phase} row counts")
        require(isfinite(row["cuda_ms"]) and row["cuda_ms"] >= 0, f"invalid {phase} GPU time")
        if row["forwards"]:
            require(row["cuda_ms"] > 0 and row["prompt_q"] + row["decode_q"] > 0,
                    f"nonempty {phase} has no time or rows")
        else:
            require(not (row["cuda_ms"] or row["prompt_q"] or row["decode_q"]),
                    f"empty {phase} has nonzero counts")
    require(phases["prefill"]["decode_q"] == phases["decode"]["prompt_q"] == 0,
            "phase accounting leaked rows")
    require(phases["prefill"]["prompt_q"] + phases["mixed"]["prompt_q"] > 0
            and phases["decode"]["decode_q"] + phases["mixed"]["decode_q"] > 0,
            "timing is missing either prompt or generated queries")
    return phases


def from_sdar(path, bs):
    handoff = read(path / f"bs{bs}" / "handoff.json")
    data = read(path / f"bs{bs}" / "sdar-gsm" / "receipt.json")
    uuid = data.get("gpu_uuid") or (data.get("runner") or {}).get("gpu_uuid")
    verify_handoff(handoff, uuid)
    require(data["status"] == "complete" and data["outputs_exported"]
            and data["batch"] == bs and data["cap"] == 512, "incomplete SDAR run")
    warm, measured = (data["summary"][key] for key in ("warmup", "measurement"))
    require(warm["completed_requests"] == 256, "SDAR warmup count changed")
    require(measured["completed_requests"] == 1024, "SDAR measured count changed")
    return dict(queue_sha256=data["queue_sha256"], gpu_uuid=uuid,
                wall_seconds=measured["wall_seconds"], delivered=measured["delivered_non_special"],
                decoder_forwards=measured["decoder_forwards"], m2t=measured["decoder_m2t"],
                decoder_q=measured["decoder_q"], t2t=measured["decoder_t2t"],
                kv_pool_tokens=data["max_total_tokens"],
                headroom_percent=data.get("headroom_percent"),
                phase_cuda=verify_phases(measured["forward_cuda"]))


def from_llada_native(path, bs):
    point = path / f"bs{bs}"
    handoff = read(point / "handoff.json")
    data = read(point / "native-gsm" / "summary.json")
    receipt = read(point / "native-gsm" / "receipt.json")
    verify_handoff(handoff, receipt["gpu_uuid"])
    require(receipt["status"] == data["status"] == "complete"
            and data["batch"] == bs and receipt["queue"]["cap"] == 512,
            "incomplete LLaDA native run")
    require(data["warmup_count"] == max(256, 2 * bs), "LLaDA native warmup count changed")
    require(data["measurement_count"] == 1024, "LLaDA native measured count changed")
    measured = data["measurement"]
    return dict(queue_sha256=data["queue_sha256"], gpu_uuid=receipt["gpu_uuid"],
                wall_seconds=measured["wall_seconds"], delivered=measured["delivered_non_special"],
                phase_cuda=verify_phases(measured["forward_cuda"]))


def from_llada_mixedq(path, bs):
    require((path / "exit").read_text().strip() == "0", "LLaDA Mixed-Q launcher failed")
    result = path / f"b{bs}"
    output = result / f"n{bs}"
    top = read(output / "summary.json")
    runs = [read(p) for p in output.glob("*/summary.json")]
    require(len(runs) == 1, "expected one sealed LLaDA Mixed-Q execution receipt")
    data = runs[0]
    audit = data["_llada_gsm_audit"]
    require(top["status"] == "complete" and audit == top["_llada_gsm_audit"],
            "LLaDA Mixed-Q execution and output receipts disagree")
    plan = read(result / "gsm-plan.json")
    require(plan["cap"] == 512 and plan["queue_sha256"] == audit["queue_sha256"],
            "LLaDA Mixed-Q queue or output cap changed")
    uuid = (result / "gpu.uuid").read_text().strip()
    require(uuid and f" {uuid} (iterations " in path.with_suffix(".launch.log").read_text(),
            "LLaDA Mixed-Q holder recovery does not identify the benchmark GPU")
    require(data["status"] == "complete" and data["n_target"] == bs and
            data["allocator_restored"] and audit["headroom_percent"] == 10
            and data["request_count"] == 1024 and data["warmup_requests"] == max(256, 2 * bs)
            and audit["output_export"]["rows"] == 1024
            and (output / "outputs.jsonl").is_file(), "incomplete LLaDA Mixed-Q run")
    require(not data.get("gpu_uuid") or gpu_key(data["gpu_uuid"]) == gpu_key(uuid),
            "LLaDA Mixed-Q summary and launcher GPU differ")
    return dict(queue_sha256=audit["queue_sha256"], gpu_uuid=uuid,
                wall_seconds=data["wall_ms"] / 1000, delivered=data["committed"],
                decoder_forwards=data["decoder_F"], m2t=data["M2T"], decoder_q=data["actual_Q"],
                phase_cuda=verify_phases(data["forward_cuda"]))


def gpu_key(uuid):
    if not uuid:
        return None
    uuid = uuid.lower()
    return uuid[4:] if uuid.startswith("gpu-") else uuid


def verify_handoff(handoff, uuid):
    require(handoff["exit_code"] == 0 and handoff["holder_restored"] and handoff["gpu_started"],
            "GPU handoff failed")
    require(uuid and gpu_key(handoff["uuid"]) == gpu_key(uuid),
            "GPU receipt and handoff differ")


def verify_pair(root, model, bs):
    if model == "llada":
        left, right = from_llada_native(root / "native", bs), from_llada_mixedq(root / "mixedq", bs)
    else:
        left, right = from_sdar(root / "native", bs), from_sdar(root / "mixedq", bs)
        require(left["kv_pool_tokens"] == right["kv_pool_tokens"], "SDAR arms used different KV capacity")
        require(right["headroom_percent"] == 0, "SDAR Mixed-Q headroom changed")
    require(left["queue_sha256"] == right["queue_sha256"], "paired queue fingerprints differ")
    require(right["gpu_uuid"] and gpu_key(right["gpu_uuid"]) == gpu_key(left["gpu_uuid"]),
            "paired runs used different physical GPUs")
    timed = right["phase_cuda"]
    require(timed["decode"]["forwards"] + timed["mixed"]["forwards"] == right["decoder_forwards"],
            "Mixed-Q CUDA timing and decoder forward ledger differ")
    require(timed["decode"]["decode_q"] + timed["mixed"]["decode_q"] == right["decoder_q"],
            "Mixed-Q CUDA timing and decoder Q ledger differ")
    for point in (left, right):
        require(point["wall_seconds"] > 0, "measurement wall clock must be positive")
        require(point["delivered"] > 0, "measurement delivered no tokens")
        point["requests_per_second"] = 1024 / point["wall_seconds"]
        point["delivered_per_second"] = point["delivered"] / point["wall_seconds"]
        if (total := point.get("decoder_q")) and point.get("m2t") is not None:
            point["token_efficiency"] = point["m2t"] / total
            point["tpf"] = point["m2t"] / point["decoder_forwards"]
    return {"model": model, "batch": bs, "native": left, "mixedq": right,
            "throughput_ratio": right["delivered_per_second"] / left["delivered_per_second"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="directory containing native/ and mixedq/")
    p.add_argument("model", choices=("llada", "sdar"))
    p.add_argument("batch", type=int, choices=(16, 32, 64, 128, 256))
    args = p.parse_args()
    print(json.dumps(verify_pair(args.path, args.model, args.batch), allow_nan=False, indent=2))

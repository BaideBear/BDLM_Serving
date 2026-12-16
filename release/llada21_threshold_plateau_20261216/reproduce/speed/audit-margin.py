"""Read completed ShareGPT speed receipts from one margin experiment stage."""
import json
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import isclose
from pathlib import Path
import re
from sys import argv

MANIFEST = "1cb755b2f809f0de7f284613838a774037aae862a0672fbc5a3e8db3cb36ba29"
UUIDS = {
    "n164": {0: "ceadb3cd-e63f-1446-a2d5-a291144f8efb", 4: "d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"},
    "n33": {2: "a54fb304-7bfb-5269-39c0-1c98fbe5f290", 3: "8eed03be-71c2-fa8a-5d9e-a883e41b75c5"},
}
TAG = re.compile(r"margin-(llada20|llada|sdar)-bs(1|2|4|8|16|32|64|128|256)-p(0|5|10|20)(-r[1-9][0-9]*)?")


def load(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def identity(path):
    return sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def source_lock(stage, model):
    """Verify the sealed stage and fingerprint the active model's execution sources."""
    stage = stage.resolve()
    manifest = stage / "ablation-code.sha256"
    declared = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        target = (stage / name).resolve()
        if stage not in target.parents or identity(target) != expected:
            raise ValueError(f"unverified staged code: {name}")
        declared[name] = expected
    runtime = "llada20" if model == "llada20" else "current"
    paths = ("release/sdar_gsm/runner_mixedq.py", "experiments/sdar-serving/srt_wave.py",
             "experiments/sdar-serving/budget_wave.py") if model == "sdar" else (
                 "tools/mixedq_scheduler32.py", "bdlm_serving/runtime/mixedq_llada_v1.py",
                 "bdlm_serving/runtime/mixedq_request_srt.py")
    for name in paths:
        relative = f"{runtime}/{name}"
        target = (stage / relative).resolve()
        if stage not in target.parents:
            raise ValueError(f"execution source is outside the staged runtime: {relative}")
        declared[relative] = identity(target)
    canonical = json.dumps(declared, sort_keys=True, separators=(",", ":")).encode()
    return {"source_manifest_sha256": identity(manifest), "execution_source_sha256": sha256(canonical).hexdigest()}


def response_digest(outputs):
    delivered = sorted((r["rid"], r["stop"], r["output_ids"]) for r in outputs)
    return sha256(json.dumps(delivered, separators=(",", ":")).encode()).hexdigest()


def receipt(run, model, batch, pct, host, gpu, *, gate=None, mask_threshold=None):
    count = 256 if batch < 16 else 1024
    warmup = 4 * batch if batch <= 64 else 512 if batch == 256 and model != "sdar" else 256
    uuid = UUIDS[host][gpu]
    request = run.with_suffix(".request.tsv")
    requested = request.read_text().split()
    assert requested[:5] == [host, "GPU-" + uuid, model, str(batch), str(pct)], requested
    assert gate is None or mask_threshold is None
    if gate is not None:
        assert requested[6:] == [gate, "sharegpt"], requested
    if mask_threshold is not None:
        assert requested[6:] == [mask_threshold, "sharegpt"], requested
    if model == "sdar":
        target = run / "sdar-gsm/receipt.json"
        info = load(target)
        perf = info["summary"]["measurement"]
        assert (info["status"], info["cap"], info["batch"], info["headroom_percent"]) == (
            "complete", 512, batch, pct)
        assert (perf["completed_requests"], info["summary"]["warmup"]["completed_requests"]) == (count, warmup)
        assert info["caliber"]["workload_sha256"] == MANIFEST
        row_target = batch * 2320 // 256 if gate is None else 8192
        assert info["soft_query_row_target"] == row_target, info["soft_query_row_target"]
        if gate is not None:
            assert info["ablation_2b_gate"] == gate
        assert info["decode"]["threshold"] == 0.9 and info["decode"]["token"] == "argmax"
        assert not info["decode"]["t2t"] and not perf["decoder_t2t"]
        assert info["runner"]["gpu_uuid"].removeprefix("GPU-") == uuid
        if host == "n164":
            lease = load(run / "handoff.json")
            assert lease["exit_code"] == 0 and lease["holder_restored"]
        else:
            assert info["device_access"] == "ordinary_n33"
        wall, cuda = perf["wall_seconds"], perf["forward_cuda_ms"] / 1000
        tokens, forwards, actual_q = (perf[k] for k in ("delivered_non_special", "decoder_forwards", "decoder_q"))
        decoder_m2t = perf["decoder_m2t"]
        participations = perf["decoder_request_participations"]
        assert isclose(actual_q / participations, perf["actual_q_per_participation"])
        output_file = target.with_name("outputs.jsonl")
        outputs = jsonl(output_file)
        ids = [r["rid"] for r in outputs]
        assert len(ids) == len(set(ids)) == count
        kv = [info["effective_max_total_tokens"]]
        fingerprint = [info[k] for k in ("checkpoint_config_fingerprint", "timing_sha256", "gains_sha256", "atlas_sha256")]
        fallback = perf.get("fallback_waves")
        q64 = {k: v for k, v in perf.items() if k.startswith("q64_")}
        output_hash = identity(output_file)
        response_hash = response_digest(outputs)
    else:
        target = run / "fifo/1-tuned_decoder_moe/summary.json"
        info = load(target)
        perf = info
        env = load(target.with_name("environment.json"))
        if model == "llada20" or gate is not None or mask_threshold is not None:
            policy = load(run / "fifo/decode-policy.json")
            threshold = (0.95, 1.0) if model == "llada20" else (float(mask_threshold or "0.85"), 0.50)
            assert (policy["mask_threshold"], policy["edit_threshold"]) == threshold
            assert policy["head_mask_gate"] == ("0" if gate is None else gate)
        else:
            # The frozen 2.1 entry used for the margin suite did not export a
            # separate policy receipt. Check its compiled-in controller defaults
            # against the exact preserved snapshot that produced these rows.
            code = run.parent.parent / "current"
            llada = (code / "bdlm_serving/runtime/mixedq_llada_v1.py").read_text()
            entry = (code / "release/quality_recovery_20261211/llada.py").read_text()
            assert 'pack("=f", .85)' in llada and "if old == mask_id else .50" in llada
            assert '--head-mask-gate", default="0"' in entry
        assert info["status"] == "complete" and info["allocator_restored"] and not info["soft_row_cap_enabled"]
        assert (env["corpus_sha256"], env["cap"]) == (MANIFEST, 512)
        assert isclose(info["time_headroom"], 1 + pct / 100)
        assert (info["request_count"], info["warmup_requests"], info["n_target"]) == (count, warmup, batch)
        assert env["gpu_uuid"].removeprefix("GPU-") == uuid
        assert env["host_fa2_metadata"] and env["packed_decoder_readback"]
        if host == "n164":
            assert "restored holder" in run.with_suffix(".launch.log").read_text()
        wall, cuda = info["wall_ms"] / 1000, info["forward_cuda_ms"] / 1000
        tokens, forwards, actual_q = (info[k] for k in ("committed", "decoder_F", "actual_Q"))
        decoder_m2t = info["M2T"]
        waves = jsonl(target.with_name("rounds.jsonl"))
        assert (len(waves), sum(r["actual_Q"] for r in waves), sum(r["M2T"] for r in waves)) == (
            forwards, actual_q, decoder_m2t)
        occupancies = Counter(r["n_actual"] for r in waves)
        assert {str(n): k for n, k in occupancies.items()} == info["active_hist"]
        participations = sum(n * k for n, k in occupancies.items())
        q64 = dict(sum_counters(waves, "q64_"))
        kv = [env.get("max_total_tokens"), info.get("kv_admission_available_tokens")]
        fingerprint = [env[k] for k in ("sglang_sha", "torch", "checkpoint_config_sha256", "timedb_sha256", "atlas_export_sha256")]
        fallback = info.get("fallback_waves")
        output_hash = info["gap_output_sha256"] if model == "llada20" else info["output_sha256"]
        response_hash = output_hash
    if gate is not None:
        eligible, selected, physical, new, eos, cross_block, eos_cross = (
            q64["q64_" + name + "_requests"]
            for name in ("eligible", "selected", "physical", "new_selected", "eos_writeback",
                         "cross_block", "eos_cross_block")
        )
        assert all(type(n) is int and n >= 0
                   for n in (eligible, selected, physical, new, eos, cross_block, eos_cross))
        assert new <= eligible and physical <= selected and selected == new + eos, q64
        assert eos_cross <= eos and 0 <= cross_block - eos_cross <= new, q64
        if gate == "off":
            assert eligible == new == physical == 0, q64
    assert min(wall, cuda, tokens, forwards, actual_q) > 0 and wall >= .98 * cuda
    assert forwards <= participations <= forwards * batch
    assert 0 <= decoder_m2t <= actual_q and isclose(decoder_m2t / forwards, perf["tpf"])
    return {
        "model": model, "batch": batch, "margin": pct, "host": host, "gpu": gpu, "gpu_uuid": uuid,
        "samples": count, "warmup": warmup, "workspace": int(requested[5]),
        "tokens": tokens, "average_output_tokens": tokens / count,
        "wall_seconds": wall, "decode_cuda_seconds": cuda,
        "wall_minus_decode_cuda_seconds": wall - cuda,
        "global_tok_s": tokens / wall, "decode_cuda_tok_s": tokens / cuda, "requests_per_s": count / wall,
        "delivered_tokens_per_decoder_forward": tokens / forwards,
        "decoder_m2t": decoder_m2t, "decoder_m2t_per_forward": decoder_m2t / forwards,
        "decoder_forwards": forwards, "decoder_query_rows": actual_q,
        "actual_q_per_forward": actual_q / forwards, "fallback_waves": fallback,
        "decoder_request_participations": participations,
        "actual_q_per_participation": actual_q / participations,
        "queue_sha256": info["queue_sha256"], "outputs_sha256": output_hash,
        "response_sha256": response_hash,
        "receipt_sha256": identity(target), "identity": fingerprint, "kv": kv,
        "path": str(run), "gate": gate, "mask_threshold": mask_threshold,
        **source_lock(run.parent.parent, model), **q64,
    }


def sum_counters(rows, prefix):
    counts = Counter()
    for row in rows:
        counts.update({k: v for k, v in row.items() if k.startswith(prefix)})
    return counts


def main(stage, host):
    groups = {}
    fails = {}
    repairs = stage / "llada20-isolation.json"
    excluded = load(repairs)["excluded_attempts"] if repairs.is_file() else {}
    for gpu in UUIDS[host]:
        for line in (stage / f"{host}-gpu{gpu}.plan").read_text().splitlines():
            model, batch, *arms = line.split()
            assert sorted(map(int, arms)) == [0, 5, 10, 20]
            key = (model, int(batch))
            assert key not in groups
            groups[key] = (gpu, {})
    for file in sorted((stage / "results").glob("margin-*.exit")):
        match = TAG.fullmatch(file.stem)
        if not match:
            continue
        if file.stem in excluded:
            continue
        model, b, p, _ = match.groups()
        batch, pct = int(b), int(p)
        gpu, arms = groups[model, batch]
        if file.read_text().strip() != "0":
            fails[file.stem] = file.read_text().strip()
            continue
        try:
            arms[pct] = receipt(file.with_suffix(""), model, batch, pct, host, gpu)
        except (AssertionError, OSError, ValueError, KeyError, TypeError) as error:
            import traceback
            frame = traceback.extract_tb(error.__traceback__)[-1]
            fails[file.stem] = f"{type(error).__name__} line {frame.lineno}: {error}"
    rows = []
    for (model, batch), (_, arms) in groups.items():
        signatures = {
            json.dumps([arm[k] for k in ("gpu_uuid", "queue_sha256", "identity", "kv", "workspace")])
            for arm in arms.values()
        }
        if len(signatures) <= 1:
            rows.extend(arms.values())
        else:
            fails[f"{model}-bs{batch}"] = "incompatible completed arms"
    return {"rows": rows, "failed": fails, "excluded_source_attempts": sorted(excluded)}


if __name__ == "__main__":
    print(json.dumps(main(Path(argv[1]), argv[2])))

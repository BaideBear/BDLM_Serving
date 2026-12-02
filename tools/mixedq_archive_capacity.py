"""Export compact numeric records only; preserve independent experiments/receipts."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys


def summarize(files, output):
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("run", "raw", "sha256", "gpu_uuid", "scope", "backend", "shape", "prefix", "n",
                     "actual_Q", "metric", "value", "unit"))
    for path in files:
        body = path.read_bytes()
        r = json.loads(body)
        source = [path.parent.name, path.name, hashlib.sha256(body).hexdigest(),
                  r.get("gpu_uuid", r.get("uuid", ""))]
        def row(dims, name, value, unit):
            writer.writerow([*source,*dims,name,value,unit])
        if r.get("mode") == "native_uniform_decoder_forward":
            if r["status"] != "measured":
                raise ValueError(f"Not a completed uniform run: {path}")
            for i in r["rows"]:
                dims = ["T_fwd", i["backend"], "uniform_B32", i["prefix"], i["n"], i["S"]]
                for name, unit in (("median_ms","ms"), ("p95_ms","ms"), ("rows_per_sec","Q_rows/s")):
                    row(dims,name,i[name],unit)
        elif r.get("schema") == "mixedq-gemma-b256-capacity-v1":
            source[-1] = r["meta"]["gpu_uuid"]
            for cohort in r["prefixes"].values():
                for point in cohort["points"]:
                    dims = ["T_fwd", "transformers_sdpa", "uniform_B256", point["prefix"],
                            point["n"], point.get("total_q", "")]
                    if point["status"] == "oom":
                        row(dims, "status", "oom", "")
                        continue
                    if point["status"] != "ok":
                        raise ValueError(f"Unexpected Gemma point status: {point['status']}")
                    for name, field, unit in (("median_ms", "decoder_median_ms", "ms"),
                                              ("p95_ms", "decoder_p95_ms", "ms"),
                                              ("rows_per_sec", "q_rows_per_s_median", "Q_rows/s")):
                        row(dims, name, point[field], unit)
        elif r.get("mode") == "matched_returned_output_operator":
            for p in r["pairs"]:
                if p["status"] != "measured":
                    row(["T_attn", "multiple", "pair", p["prefix"],p["n"],""],"status",p["status"],"")
                    continue
                for name,t in p["times"].items():
                    for arm in ("uniform", "mixed"):
                        dims=["T_attn",name,arm,p["prefix"],p["n"],p["matched"]["S"]]
                        row(dims,"median_us",t[arm]["median_us"],"us")
                    row(["T_attn",name,"paired",p["prefix"],p["n"],p["matched"]["S"]],
                        "median_paired_mixed_over_uniform",t["median_paired_ratio"],"ratio")
        elif "counter_status" in r and r["status"] == "timed":
            for key,i in r["measurements"].items():
                dims=["device","",key,"","",""]
                row(dims,"median_ms",i["median_ms"],"ms")
                for name, unit in (("dense_BF16_TFLOPs","TFLOP/s"),("logical_TBps","TB/s")):
                    if name in i:
                        row(dims,name,i[name],unit)
            row(["device","","profile","","",""],"counter_status",r["counter_status"],"")
        else:
            raise ValueError(f"Unknown or failed experiment: {path}")


def summarize_decoder_uniform(files, output):
    """Compact the paired uniform decoder records without bringing back raw logits or timing traces."""
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("model", "gpu_uuid", "run", "source_sha256", "route", "prefix", "n", "q",
                     "planned_S", "actual_S", "head_groups", "tail_groups", "status", "phase", "median_ms",
                     "p95_ms", "rows_per_s", "visible_qk_work", "snapshot_enabled"))
    for path in files:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        for record in map(json.loads, raw.splitlines()):
            if record.get("suite") == "uniform_full_decoder" and record.get("status") == "failed":
                print(f"{path}: no shape sealed for terminal {record.get('phase')} "
                      f"({record.get('error_type')})", file=sys.stderr)
                continue
            if record.get("suite") != "uniform_full_decoder" or record.get("match") != "uniform_only":
                raise ValueError(f"Expected a uniform decoder point: {path}")
            n, q, total = (record[key] for key in ("n", "nominal_q", "S"))
            work = record["geometry"]["uniform"]
            if total != n*q or work["actual_q"] != [q]*n:
                raise ValueError(f"Non-uniform or malformed physical rows: {path}")
            groups = next(iter(work["groups"].values()))
            tails = sum(group[1] == "tail" for group in groups)
            if len(groups) != n+tails or tails != (n if q == 2*record["B"] else 0):
                raise ValueError(f"Malformed physical head/tail groups: {path}")
            for arm, point in record["arms"].items():
                route, suffix = arm.rsplit("/", 1)
                if suffix != "uniform":
                    raise ValueError(f"Mixed arm in uniform grid: {path}")
                duration = point.get("median_ms")
                status = point["status"]
                if status == "unsupported" and point.get("error", "").startswith("unwritten or stale canvas slot "):
                    status = "fixture_error"
                if status == "measured" and (not duration or point["actual_logit_rows"] != total):
                    raise ValueError(f"Unverified projection count: {path}")
                writer.writerow((record["model"], record["gpu_uuid"], path.parent.name, digest, route,
                                 record["prefix"], n, q, total, point.get("actual_logit_rows"), n, tails,
                                 status, point["phase"],
                                 duration, point.get("p95_ms"), total*1000/duration if duration else None,
                                 json.dumps(work["work"], separators=(",", ":")), record["snapshots_enabled"]))


def summarize_uniform_coverage(files, output):
    """Count observed per-arm A1 coverage against the frozen full-decoder core grid."""
    from bdlm_serving.runtime.mixedq_capacity import A1_N

    models = {
        "llada21": ((4, 8, 16, 32, 64), ("flashinfer_fa2", "sgl_fa3")),
        "gemma": ((32, 64, 128, 256, 512), ("flashinfer_fa2+sglang_triton", "sgl_fa3+sglang_triton")),
    }
    grouped = defaultdict(list)
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                key = row["model"], int(row["prefix"]), row["route"], int(row["q"]), int(row["n"])
                if row["status"] not in {"measured", "oom", "unsupported", "not_run", "fixture_error"}:
                    raise ValueError(f"{path}: unexpected coverage status {row['status']}")
                grouped[key].append(row["status"])
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("model", "layer", "prefix", "route", "family", "q", "n_band", "S_over_ref",
                     "target", "observed_feasible", "tested", "timing_passed", "blocked",
                     "failed_attempts", "unsealed_n"))
    for model, (tiers, routes) in models.items():
        for prefix in (512, 2048, 8192):
            for route in routes:
                for q in tiers:
                    for lo, hi in ((1, 6), (8, 16), (24, 64), (96, 128)):
                        ns = [n for n in A1_N if lo <= n <= hi]
                        statuses = {n: grouped[model, prefix, route, q, n] for n in ns}
                        feasible = sum("measured" in values for values in statuses.values())
                        outcomes = {"measured", "oom", "unsupported"}
                        attempted = sum(not outcomes.isdisjoint(values) for values in statuses.values())
                        blocked = sum("measured" not in values and any(v in ("oom", "unsupported") for v in values)
                                      for values in statuses.values())
                        failed = sum(v in ("oom", "unsupported", "fixture_error")
                                     for values in statuses.values() for v in values)
                        unsealed = " ".join(str(n) for n, values in statuses.items()
                                            if outcomes.isdisjoint(values))
                        writer.writerow((model, "decoder", prefix, route, "A1_uniform", q, f"{lo}-{hi}",
                                         "unqualified", len(ns), feasible, attempted, feasible, blocked, failed, unsealed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", nargs="+",type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--decoder-uniform", action="store_true")
    mode.add_argument("--uniform-coverage", action="store_true")
    a = p.parse_args()
    method = summarize_uniform_coverage if a.uniform_coverage else summarize_decoder_uniform if a.decoder_uniform else summarize
    method(a.receipts, sys.stdout)

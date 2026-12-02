"""Export compact numeric records only; preserve independent experiments/receipts."""
import argparse
import csv
import hashlib
import json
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
                     "actual_S", "head_groups", "tail_groups", "status", "phase", "median_ms",
                     "p95_ms", "rows_per_s", "visible_qk_work", "snapshot_enabled"))
    for path in files:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        for record in map(json.loads, raw.splitlines()):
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
                if point["status"] == "measured" and (not duration or point["actual_logit_rows"] != total):
                    raise ValueError(f"Unverified projection count: {path}")
                writer.writerow((record["model"], record["gpu_uuid"], path.parent.name, digest, route,
                                 record["prefix"], n, q, total, n, tails, point["status"], point["phase"],
                                 duration, point.get("p95_ms"), total*1000/duration if duration else None,
                                 json.dumps(work["work"], separators=(",", ":")), record["snapshots_enabled"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", nargs="+",type=Path)
    p.add_argument("--decoder-uniform", action="store_true")
    a = p.parse_args()
    method = summarize_decoder_uniform if a.decoder_uniform else summarize
    method(a.receipts, sys.stdout)

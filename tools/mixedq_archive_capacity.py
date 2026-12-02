"""Export compact numeric records only; preserve independent experiments/receipts."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


DECODER_ROUTES = {
    "llada21": ("flashinfer_fa2", "sgl_fa3"),
    "gemma": ("flashinfer_fa2+sglang_triton", "sgl_fa3+sglang_triton"),
}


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
        "llada21": (4, 8, 16, 32, 64),
        "gemma": (32, 64, 128, 256, 512),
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
    for model, tiers in models.items():
        for prefix in (512, 2048, 8192):
            for route in DECODER_ROUTES[model]:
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


def summarize_decoder_serial(files, output):
    """Archive standalone reference receipts independently from capacity timings."""
    metrics = ("bitwise", "top1_different", "row_relative_l2_p50", "row_relative_l2_p95", "logit_max_abs")
    fields = ("model", "gpu_uuid", "run", "receipt", "sha256", "route", "prefix", "n", "q", "S",
              "status", "phase", "request_index", *metrics)
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for path in files:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        for record in map(json.loads, raw.splitlines()):
            if record.get("suite") != "uniform_full_decoder":
                raise ValueError(f"Expected a uniform decoder record: {path}")
            source = dict(model=record["model"], gpu_uuid=record["gpu_uuid"],
                          run=path.parent.parent.name, receipt=f"{path.parent.name}/{path.name}", sha256=digest,
                          prefix=record["prefix"])
            if record.get("status") == "failed":
                writer.writerow(dict(**source, status="process_failed", phase=record["phase"]))
                continue
            n, q, total = (record[k] for k in ("n", "nominal_q", "S"))
            if total != n*q or record["match"] != "uniform_only":
                raise ValueError(f"Expected a fully accounted uniform decoder shape: {path}")
            for key, arm in record["arms"].items():
                route, kind = key.rsplit("/", 1)
                if kind != "uniform":
                    raise ValueError(f"Unexpected non-uniform arm: {path} {key}")
                shape = dict(**source, route=route, n=n, q=q, S=total, status=arm["status"], phase=arm["phase"])
                references = arm.get("serial_reference", [])
                if not references:
                    if arm["status"] == "measured":
                        raise ValueError(f"Measured arm missing standalone evidence: {path} {key}")
                    writer.writerow(shape)
                    continue
                expected = sorted({0, n//2, n-1})
                if [ref["request_index"] for ref in references] != expected or any(ref["Q"] != q for ref in references):
                    raise ValueError(f"Standalone requests differ from registered shape: {path} {key}")
                for ref in references:
                    writer.writerow(dict(**shape, request_index=ref["request_index"],
                                         **{name: ref[name] for name in metrics}))


def summarize_kv_partition(files, output):
    fields = ("run", "receipt", "sha256", "scope", "layer", "distribution", "prefix", "n", "q", "S", "route",
              "status", "cuda_p50_ms", "cuda_p95_ms", "index", "visible", "bitwise", "max_row_relative_l2",
              "oracle_max_row_relative_l2", "first_layer", "first_stage", "top1_different", "error")
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for path in files:
        raw = path.read_bytes()
        base = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest())
        for item in map(json.loads, raw.splitlines()):
            n, total = item["n"], item["S"]
            common = dict(**base, n=n, q=total//n, S=total, prefix=item["prefix"])
            if item.get("mode") == "kv_partition_invariance":
                source = dict(**common, scope="attention", layer=item["layer"], distribution=item["distribution"])
                for route, arm in item["arms"].items():
                    arm_source = dict(**source, route=route, status=arm["status"])
                    if arm["status"] == "workspace_overflow":
                        writer.writerow(dict(**arm_source, error=arm["error"]))
                        continue
                    if arm["status"] != "measured" or len(arm["sampled"]) != 3:
                        raise ValueError(f"Incomplete partition arm: {path} {route}")
                    timing = arm["attn"]["cuda"]
                    for sample in arm["sampled"]:
                        writer.writerow(dict(**arm_source, cuda_p50_ms=timing["p50_us"]/1e3,
                                             cuda_p95_ms=timing["p95_us"]/1e3, index=sample["index"],
                                             visible=sample["visible"], bitwise=sample["bitwise"],
                                             max_row_relative_l2=sample["batch_vs_solo_max_row_rel_l2"],
                                             oracle_max_row_relative_l2=sample["batch_vs_oracle_max_row_rel_l2"]))
            elif item.get("comparison") == "llada_kv_partition_invariance":
                source = dict(**common, scope="decoder", layer="llada21", distribution="uniform")
                for key, arm in item["arms"].items():
                    if not key.endswith("/uniform") or arm["status"] != "measured":
                        raise ValueError(f"Incomplete decoder partition arm: {path} {key}")
                    for ref in arm["serial_reference"]:
                        first = next((stage for stage in ref.get("layer_stages", ()) if not stage["bitwise"]), {})
                        writer.writerow(dict(**source, route=key.rsplit("/", 1)[0], status=arm["status"],
                                             cuda_p50_ms=arm["median_ms"], cuda_p95_ms=arm["p95_ms"],
                                             index=ref["request_index"], bitwise=ref["bitwise"],
                                             first_layer=first.get("layer"), first_stage=first.get("stage"),
                                             top1_different=ref["top1_different"]))
            else:
                raise ValueError(f"Unknown partition receipt: {path}")


def summarize_gemma_logit_storage(files, output):
    fields = ("run", "receipt", "sha256", "gpu_uuid", "prefix", "n", "q", "planned_S", "actual_S", "expert_backend",
              "route", "storage", "status", "phase", "forward_start_allocated_bytes", "forward_peak_allocated_bytes",
              "median_ms", "p95_ms", "baseline_logits_bitwise", "baseline_kv_bitwise", "logits_sha256", "kv_sha256",
              "error")
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for path in files:
        raw = path.read_bytes()
        source = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest())
        for item in map(json.loads, raw.splitlines()):
            if item.get("comparison") != "gemma_shared_logit_storage" or item.get("match") != "uniform_only":
                raise ValueError(f"Expected Gemma storage comparison: {path}")
            n, q, total = (item[k] for k in ("n", "nominal_q", "S"))
            common = dict(**source, n=n, q=q, planned_S=total, prefix=item["prefix"], gpu_uuid=item["gpu_uuid"],
                          expert_backend=item.get("expert_backend", "hf_grouped"))
            for key, arm in item["arms"].items():
                label, kind = key.rsplit("/", 1)
                route, _, storage = label.partition("~")
                if kind != "uniform" or n*q != total or storage not in ("", "shared"):
                    raise ValueError(f"Invalid storage comparison geometry: {path} {key}")
                if arm["status"] == "measured" and (arm["actual_logit_rows"] != total or not arm["logits_sha256"]):
                    raise ValueError(f"Measured storage arm missing full logit evidence: {path} {key}")
                observed = {field: arm.get(field) for field in fields if field in arm}
                writer.writerow(dict(**common, route=route, storage=storage or "baseline", **observed,
                                     actual_S=arm.get("actual_logit_rows"), kv_sha256=arm.get("selected_kv_sha256")))


def export_exploratory_grid(files, output):
    """Map A3 targets per observed decoder cohort and tier, with no formal S_ref claim."""
    from bdlm_serving.runtime.mixedq_capacity import audit_target_grid

    strata = defaultdict(dict)
    for path in files:
        with path.open() as f:
            for row in csv.DictReader(f):
                model = row["model"]
                route = row["route"]
                if route not in DECODER_ROUTES[model]:
                    continue
                q, n = int(row["q"]), int(row["n"])
                scope = (model, row["gpu_uuid"], row["run"], row["source_sha256"],
                         int(row["prefix"]), q, row["snapshot_enabled"] == "True")
                if (n, route) in strata[scope]:
                    raise ValueError(f"duplicate route observation: {scope} n={n}, {route}")
                if row["status"] == "measured" and int(row["actual_S"]) != n*q:
                    raise ValueError(f"unproven physical Q rows: {scope} n={n}")
                strata[scope][n, route] = row

    for scope, observations in sorted(strata.items()):
        model, gpu, run, digest, prefix, q, snapshots = scope
        routes = DECODER_ROUTES[model]
        counts = sorted({n for n, _ in observations})
        joint = [n for n in counts if all(observations.get((n, route), {}).get("status") == "measured"
                                         for route in routes)]
        if not joint:
            continue
        route_peaks = {}
        for route in routes:
            peak = max(joint, key=lambda n: float(observations[n, route]["rows_per_s"]))
            route_peaks[route] = dict(n=peak, S=peak*q, rows_per_s=float(observations[peak, route]["rows_per_s"]))
        # The ratio mapper needs only validated row counts; these timing receipts
        # have finite logits and residency checks, with no independent model oracle at this shape.
        grid = [{"n": n, "measurement": {"s": n*q}} for n in joint]
        mapping = audit_target_grid(dict(curves=[dict(nominal_q=q, grid=grid, s_max_feasible_upper=None)]),
                                    joint[-1]*q)
        report = dict(model=model, scope="T_fwd", gpu_uuid=gpu, run=run, sha256=digest, prefix=prefix, q=q,
                      snapshot_enabled=snapshots, reference_kind="largest_common_measured_shape_exploratory",
                      formal_s_ref_fwd=None, route_peaks_on_common_support=route_peaks,
                      without_common_timing=[n for n in counts if n not in joint], **mapping)
        print(json.dumps(report, allow_nan=False, separators=(",", ":")), file=output)


def summarize_attention_path(files, output):
    fields = ("run", "receipt", "sha256", "gpu_uuid", "layer", "shape", "n", "actual_S",
              "visible_prefix_min", "visible_prefix_max", "tail_groups", "reverse_q",
              "backend", "status", "scope", "wall_p50_us", "wall_p95_us",
              "cuda_p50_us", "cuda_p95_us", "oracle_max_row_rel_l2", "writes_exact", "baseline_bitwise",
              "match", "distribution", "own_uniform_paired_ratio", "fastest_uniform_paired_ratio",
              "direct_triton_paired_ratio", "error")
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for path in files:
        body = path.read_bytes()
        source = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(body).hexdigest(),
                      gpu_uuid=(path.parent / "gpu.uuid").read_text().strip())
        cases = [json.loads(line) for line in body.splitlines()]
        references = {row["shape"]: row["arms"] for row in cases if row.get("distribution") == "uniform"}
        for r in cases:
            case = dict(layer=r["layer"], shape=r["shape"], n=r["n"], actual_S=r["work"]["S"],
                        visible_prefix_min=min(r["visible_prefix"]), visible_prefix_max=max(r["visible_prefix"]),
                        tail_groups=len(r["groups"])-r["n"], reverse_q=r["reverse_q"],
                        match=r.get("match"), distribution=r.get("distribution"))
            for name, arm in r["arms"].items():
                entry = dict(**source, **case, backend=name, status=arm["status"])
                if arm["status"] != "measured":
                    writer.writerow(dict(**entry, error=arm["error"]))
                    continue
                for scope in ("attn", "reuse", "rebuild", "baseline_rebuild"):
                    if scope not in arm:
                        continue
                    phase = arm[scope]
                    times = {f"{unit}_{key}": value for unit in ("wall", "cuda")
                             for key, value in phase[unit].items()}
                    ratios = {}
                    column = 0 if scope == "attn" else 1

                    def share(ref):
                        samples = phase["observations_us"]
                        other = ref["observations_us"]
                        if len(samples) != len(other):
                            raise ValueError("unpaired attention path measurements")
                        return median(a[column]/b[column] for a, b in zip(samples, other))

                    if name == "sglang_triton_bucketed":
                        direct = r["arms"]["sglang_triton"].get(scope)
                        if direct:
                            ratios["direct_triton_paired_ratio"] = share(direct)
                    if r.get("distribution") in ("broad", "skew") and scope in ("attn", "reuse", "rebuild"):
                        unit = ("cuda", "wall")[column]
                        unif = {backend: cell[scope] for backend, cell in references[r["shape"]].items()
                                if scope in cell}
                        if name in unif:
                            ratios["own_uniform_paired_ratio"] = share(unif[name])
                        if unif:
                            best = min(unif.values(), key=lambda u: u[unit]["p50_us"])
                            ratios["fastest_uniform_paired_ratio"] = share(best)
                    writer.writerow(dict(**entry, **times, **ratios, scope=scope,
                                         oracle_max_row_rel_l2=arm["max_row_rel_l2"], writes_exact=arm["writes_exact"],
                                         baseline_bitwise=arm.get("baseline_bitwise")))


def summarize_optimus_source(files, output):
    phases = ("source_audit", "source_bytes_and_callable", "physical_pages", "metadata_tensorize")
    fields = ("run", "receipt", "sha256", "gpu_uuid", "shape", "distribution", "n", "S", "status", "error",
              "bitwise", "legacy_rebuild_us", "loaded_rebuild_us", "triton_rebuild_us",
              "paired_saved_us", "paired_loaded_over_legacy", "legacy_prepare_ready_us", "loaded_prepare_ready_us",
              *(f"{arm}_{phase}_{unit}" for arm in ("legacy", "loaded")
                for phase in phases for unit in ("us", "calls")))
    writer = csv.DictWriter(output, fields, lineterminator="\n")
    writer.writeheader()
    for path in files:
        raw = path.read_bytes()
        source = dict(run=path.parent.parent.name, receipt=f"{path.parent.name}/{path.name}",
                      sha256=hashlib.sha256(raw).hexdigest(), gpu_uuid=(path.parent / "gpu.uuid").read_text().strip())
        for line in raw.splitlines():
            item = json.loads(line)
            arm = item["arms"]["optimus_native_ragged_paged"]
            row = dict(source, shape=item["shape"], distribution=item.get("distribution"),
                       n=item["n"], S=item["work"]["S"], status=arm["status"], error=arm.get("error"))
            if arm["status"] == "measured":
                old, new = arm["baseline_rebuild"], arm["rebuild"]
                if len(old["observations_us"]) != len(new["observations_us"]) or not old["observations_us"]:
                    raise ValueError(f"unpaired Optimus source measurements in {path}")
                a, b = (v for _, v in old["observations_us"]), (v for _, v in new["observations_us"])
                pairs = list(zip(a, b))
                row.update(bitwise=arm["baseline_bitwise"], legacy_rebuild_us=old["wall"]["p50_us"],
                           loaded_rebuild_us=new["wall"]["p50_us"],
                           paired_saved_us=median(x-y for x, y in pairs),
                           paired_loaded_over_legacy=median(y/x for x, y in pairs))
                triton = item["arms"]["sglang_triton"].get("rebuild")
                if triton:
                    row["triton_rebuild_us"] = triton["wall"]["p50_us"]
                for variant, observations in arm["prepare_phases"].items():
                    row[f"{variant}_prepare_ready_us"] = median(v["ready_us"] for v in observations)
                    for phase in phases:
                        row[f"{variant}_{phase}_us"] = median(v["phase_host_us"][phase] for v in observations)
                        row[f"{variant}_{phase}_calls"] = median(v["calls"][phase] for v in observations)
            writer.writerow(row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts", nargs="+",type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--decoder-uniform", action="store_true")
    mode.add_argument("--decoder-serial", action="store_true")
    mode.add_argument("--kv-partition", action="store_true")
    mode.add_argument("--gemma-logit-storage", action="store_true")
    mode.add_argument("--uniform-coverage", action="store_true")
    mode.add_argument("--exploratory-grid", action="store_true")
    mode.add_argument("--attention-path", action="store_true")
    mode.add_argument("--optimus-source-ab", action="store_true")
    a = p.parse_args()
    if a.optimus_source_ab:
        method = summarize_optimus_source
    elif a.attention_path:
        method = summarize_attention_path
    elif a.exploratory_grid:
        method = export_exploratory_grid
    elif a.uniform_coverage:
        method = summarize_uniform_coverage
    elif a.decoder_serial:
        method = summarize_decoder_serial
    elif a.kv_partition:
        method = summarize_kv_partition
    elif a.gemma_logit_storage:
        method = summarize_gemma_logit_storage
    else:
        method = summarize_decoder_uniform if a.decoder_uniform else summarize
    method(a.receipts, sys.stdout)

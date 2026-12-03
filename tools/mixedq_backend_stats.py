"""Reduce the pinned H800 receipts in place; export only aggregate statistics."""
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

FIELDS = ("suite model scope backend layer prefix n S visible_K Q_hist shape order pair_id "
          "qk_pairs heads_kv_bytes strict_mix_over_uniform warm repeat median_us p95_us "
          "physical_Q_per_s run receipt sha256").split()


def hist(qs):
    return " ".join(f"{q}x{count}" for q, count in sorted(Counter(qs).items()))


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def reduce(root):
    rows = []

    def source(pattern, *, lines=False):
        for path in sorted(root.glob(pattern)):
            raw = path.read_bytes()
            data = [json.loads(s) for s in raw.splitlines()] if lines else json.loads(raw)
            yield dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest()), data

    def add(src, suite, backend, qs, times=None, **kw):
        row = dict(src, suite=suite, model="LLaDA2.1-mini", layer="decoder",
                   scope="resident_operator", backend=backend)
        if qs is not None:
            row.update(n=len(qs), S=sum(qs), Q_hist=hist(qs))
        row.update(kw)
        if times is not None:
            row.update(repeat=len(times), median_us=median(times), p95_us=p95(times))
        if row.get("S") and row.get("median_us") and row["scope"] != "request_wall":
            row["physical_Q_per_s"] = round(row["S"]*1e6/row["median_us"], 1)
        rows.append(row)

    for src, x in source("layer-1796137559/*.json"):
        for c in x["cases"]:
            for shape in ("uniform", "mixed"):
                r = c[shape]
                add(src, "srt-layer", x["backend"], r["budgets"], r["us"], shape=shape, warm=x["warmup"],
                    scope="layer_with_kv_write", prefix=r["prefix"], visible_K=r["K"][0], qk_pairs=r["P"])
    for src, x in source("optimus-matched-1796142034/matched.json"):
        for c in x["pairs"]:
            assert c["matched"]["strict_match"] and c["status"] == "measured"
            for b, pair in c["times"].items():
                for sh in ("uniform", "mixed"):
                    add(src, "five-backend", b, c["arms"][sh]["request_q"], pair[sh]["raw_us"], shape=sh,
                        prefix=c["prefix"], visible_K=c["prefix"]+32, warm=x["warmup"],
                        qk_pairs=c["matched"]["visible_qk_pairs_all_heads"], heads_kv_bytes=c["matched"]["unique_kv_bytes"],
                        strict_mix_over_uniform=pair["median_paired_ratio"] if sh == "mixed" else "")
    manifest = {p["pair_id"]: p for p in json.loads((root/"shape-head-h4-1796145131-plan.json").read_text())["pairs"]}
    for folder in ("shape-head-h4-1796145131", "shape-skew-h4-1796188068", "shape-2048-skews-h4-1796197434",
                   "shape-five-open-h4-1796199043"):
        for src, group in source(f"{folder}/*.jsonl", lines=True):
            head, *cases = group
            for c in cases:
                spec = manifest[c["pair_id"]]
                for sh, r in c["arms"].items():
                    assert r["actual_q"] == spec[sh+"_q"] and c["status"] == "ok"
                    add(src, "skew-grid", head["backend"], r["actual_q"], [1000*t for t in r["samples_ms"]],
                        shape=sh, order=spec["permutation"], pair_id=c["pair_id"], prefix=spec["prefix"],
                        visible_K="/".join(str(k) for k, _ in r["rows_by_visible_k"]), warm=head["warmup"],
                        qk_pairs=r["visible_pairs"], heads_kv_bytes=r["unique_kv_bytes"],
                        strict_mix_over_uniform=(c["comparison"]["strict_ratio"] if sh == "mixed" else ""))
    for src, x in source("paired-speed-h4-1796145300/paired-speed.json"):
        for b in x["timed_backends"]:
            for sh, qs in (("uniform", [16]*4), ("mixed", [32,16,8,8])):
                ts = [e["ms"]*1000 for e in x["samples"] if e["backend"]==b and e["shape"]==sh]
                add(src, "full-forward", b, qs, ts, scope="model_forward", prefix=0,
                    visible_K=x["K_per_request"], shape=sh, warm=x["warmup_per_shape"],
                    strict_mix_over_uniform=x["summary"][b]["median_paired_ratio"] if sh == "mixed" else "")
    for src, x in source("request-backends-h4-1796182105/transport-paired.json"):
        for b, arm in x["audited_arms"].items():
            ts = [1000*t["ms"] for t in x["timed_cohorts"] if t["backend"]==b]
            add(src, "short-requests", b, None, ts, n=2, S=88, Q_hist="budget:8x1 16x1", scope="request_wall",
                warm=1, shape="2 requests / 8 waves", prefix="/".join(str(r["prompt_tokens"]) for r in arm["requests"].values()))
    for src, x in source("gemma-real-op-finite-1796143101/gemma.json"):
        for q, c in x["cases"].items():
            for layer, r in c["operators"].items():
                for b, m in r["backends"].items():
                    add(src, "gemma-cold-input", b, [int(q)], median_us=m["median_us"], repeat=21, warm=7,
                        model="DiffusionGemma", layer={"0":"sliding","5":"full"}[layer], shape="cold_canvas",
                        prefix=x["prompt_length"], visible_K=r["kv"], qk_pairs=int(q)*16*r["kv"])
    for name, layer in (("h0","sliding"), ("h4","full")):
        for src, x in source(f"gemma-attn-grid-{name}-1796203883/{layer}.json"):
            assert x["layer"] == layer and len(x["cases"]) == 27
            for c in x["cases"]:
                for b, ts in c["samples_us"].items():
                    assert len(ts) == x["repeats"] and c["max_row_rel_l2"][b] < .02
                    add(src, "gemma-resident", b, c["q_per_request"], ts, warm=x["warm"], prefix=c["prefix"],
                        model="DiffusionGemma", layer=layer, shape=c["name"], visible_K=c["visible_k"],
                        qk_pairs=c["pairs_all_heads"])
    for src, x in source("gemma-live-speed-h0-1796201862/cohort-speed.json"):
        for arm in ("serial", "mixed"):
            records = [t for t in x["observations"] if t["arm"] == arm and not t["warmup"]]
            assert len(records) == 2 and records[0]["request_Q"] == records[1]["request_Q"]
            add(src, "live-cohort", x["packed_attention"], None, model="DiffusionGemma", scope="request_wall",
                shape=arm, n=5, S=sum(records[0]["request_Q"]), Q_hist="budget:32/64/128/256/512", warm=1,
                repeat=2, median_us=median(t["seconds"] for t in records)*1e6)
    counts = Counter(r["suite"] for r in rows)
    if counts != {"srt-layer":72, "five-backend":70, "skew-grid":76, "full-forward":8, "short-requests":2,
                  "gemma-cold-input":16, "gemma-resident":108, "live-cohort":2}:
        raise ValueError(f"partial, duplicate or unexpected receipts: {counts}")
    return rows


def candidate_rows(folder):
    """Keep failures at the attempted shape; don't count later omitted cells as failures."""
    rows = []
    for layer in ("sliding", "full"):
        for candidate in ("sgl_fa3", "flashinfer_fa2", "flashinfer_unified"):
            path = folder/f"{layer}:{candidate}.json"
            raw = path.read_bytes()
            x = json.loads(raw)
            identity = dict(run=folder.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                            layer=layer, candidate=candidate, gpu=x["gpu"])
            if x["layer"] != layer or x["backends"][-1] != candidate:
                raise ValueError(f"wrong geometry or backend in {path}")
            for c in x["cases"]:
                for b, ts in c["samples_us"].items():
                    if len(ts) != x["repeats"] or not 0 <= c["max_row_rel_l2"][b] < .02:
                        raise ValueError(f"invalid timing or oracle: {path}")
                    rows.append(dict(identity, status="measured", backend=b, shape=c["name"], prefix=c["prefix"],
                                     n=c["n"], S=c["S"], Q_hist=hist(c["q_per_request"]), visible_K=c["visible_k"],
                                     pairs=c["pairs_all_heads"], warm=x["warm"], repeat=len(ts),
                                     median_us=round(median(ts),4), p95_us=round(p95(ts),4),
                                     max_row_rel_l2=c["max_row_rel_l2"][b]))
            if "failure" in x:
                f = x["failure"]
                rows.append(dict(identity, backend=f["backend"], prefix=f["prefix"], shape=f["shape"],
                                 status="failed_"+f["stage"], error=f["error"]))
            elif len(x["cases"]) != 27:
                raise ValueError(f"incomplete run: {path}")
    return rows


def uniform_rows(paths):
    rows = []
    for path in sorted(paths):
        raw = path.read_bytes()
        result = json.loads(raw)
        backend = result["capacity_backend"]
        identity = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                        layer=result["layer"], backend=backend, gpu=result["gpu"])
        for case in result["cases"]:
            budgets = case["q_per_request"]
            q = budgets[0]
            samples = case["samples_us"][backend]
            assert budgets == [q] * case["n"] and sum(budgets) == case["S"]
            assert len(samples) == result["repeats"] and 0 <= case["max_row_rel_l2"][backend] < .02
            assert q != 512 or case["group_q"] == [256, 256] * len(budgets)
            latency_us = median(samples)
            rows.append(dict(identity, status="measured", shape=case["name"], prefix=case["prefix"],
                             n=case["n"], q=q, S=case["S"], visible_K=case["visible_k"],
                             tail_open_requests=case["tail_open_requests"], pairs=case["pairs_all_heads"],
                             warm=result["warm"], repeat=len(samples), median_us=round(latency_us, 4),
                             p95_us=round(p95(samples), 4),
                             gqk_pairs_per_s=round(case["pairs_all_heads"] / latency_us / 1000, 4),
                             max_row_rel_l2=case["max_row_rel_l2"][backend]))
        if "failure" in result:
            fail = result["failure"]
            n, q = (int(s[1:]) for s in fail["shape"].split("_"))
            rows.append(dict(identity, status="failed_"+fail["stage"], shape=fail["shape"],
                             prefix=fail["prefix"], n=n, q=q, S=n*q, error=fail["error"]))
    if not rows:
        raise ValueError("no complete uniform sweep receipts")
    return rows


def gemma_paired_rows(paths):
    rows = []
    for path in sorted(paths):
        raw = path.read_bytes()
        result = json.loads(raw)
        if not result["cases"] or "failure" in result:
            raise ValueError(f"failed or empty paired sweep: {path}")
        identity = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest(),
                        layer=result["layer"], prefix=result["prefix"], gpu=result["gpu"], warm=result["warm"])
        for case in result["cases"]:
            measured = case["samples_us"]
            best = min(measured, key=lambda b: median(measured[b]["uniform"]))
            uniform, mixed = (case["actual_q"][arm] for arm in ("uniform", "mixed"))
            strict = case["match"] == "strict_match"
            assert len(uniform) == len(mixed) and sum(uniform) == sum(mixed)
            assert strict == (case["work"]["uniform"] == case["work"]["mixed"] and 512 not in mixed)
            for backend, timings in measured.items():
                assert all(len(ts) == result["repeats"] and min(ts) > 0 for ts in timings.values())
                row = dict(identity, backend=backend, best_uniform=best, shape=case["name"],
                           match=case["match"], n=len(uniform), S=sum(uniform),
                           uniform_hist=hist(uniform), mixed_hist=hist(mixed), repeat=result["repeats"],
                           uniform_p50_us=round(median(timings["uniform"]), 4),
                           uniform_p95_us=round(p95(timings["uniform"]), 4),
                           mixed_p50_us=round(median(timings["mixed"]), 4),
                           mixed_p95_us=round(p95(timings["mixed"]), 4))
                for arm, work in case["work"].items():
                    row.update({f"{arm}_{key}": work[key] for key in ("pairs", "unique_kv_bytes", "rows_by_visible_k")})
                if strict:
                    row["strict_mix_over_uniform"] = round(median(m/u for m, u in zip(timings["mixed"], timings["uniform"])), 6)
                    row["strict_mix_over_best_uniform"] = round(
                        median(m/u for m, u in zip(timings["mixed"], measured[best]["uniform"])), 6)
                rows.append(row)
    if not rows:
        raise ValueError("no Gemma mixed pair receipts")
    return rows


def decoder_rows(paths):
    rows = []
    for path in sorted(paths):
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        for line in raw.splitlines():
            x = json.loads(line)
            info = dict(run=path.parent.name, receipt=path.name, sha256=sha, gpu=x.get("gpu_uuid"),
                        model=x["model"], suite=x["suite"], prefix=x["prefix"], case=x.get("case"),
                        match=x.get("match"), rounds=x["rounds"], warmup_per_round=x["warmup"],
                        planner_row_limit=x.get("max_rows", 8192))
            if x.get("status") == "failed":
                rows.append(dict(info, status="run_failed", error=x["error"]))
                continue
            compare_tiles = x.get("comparison") in ("gemma_full_triton_q_buckets", "gemma_full_triton_compact_q_tiles")
            if compare_tiles:
                evidence = {}
                for key, value in x["arms"].items():
                    if value["status"] != "measured":
                        continue
                    kind = key.rsplit("/", 1)[1]
                    digests = value["logits_sha256"], value["selected_kv_sha256"]
                    if digests != evidence.setdefault(kind, digests):
                        raise ValueError(f"Triton tile receipt has inconsistent logits or KV: {path} {kind}")
            uniform = {key.rsplit("/", 1)[0]: value["samples_ms"] for key, value in x["arms"].items()
                       if key.endswith("/uniform") and value["status"] == "measured"}
            best = min(uniform, key=lambda route: median(uniform[route])) if uniform else None
            for key, value in x["arms"].items():
                route, kind = key.rsplit("/", 1)
                work = x["geometry"][kind]
                if work["S"] != sum(work["actual_q"]) or work["n"] != len(work["actual_q"]):
                    raise ValueError(f"invalid physical work: {path} {key}")
                match = x["shape_matches"][kind] if "shape_matches" in x else x["match"]
                row = dict(info, route=route, arm=kind, Q_hist=hist(work["actual_q"]), n=work["n"], S=work["S"],
                           match=match, status=value["status"], best_uniform_route=best if match == "strict" else None,
                           work=work["work"], error=value.get("error"))
                if value["status"] == "measured":
                    ts = value["samples_ms"]
                    if len(ts) != x["rounds"] * x["repeats"] or min(ts) <= 0:
                        raise ValueError(f"unsealed timing series: {path} {key}")
                    row.update(repeat=len(ts), median_ms=round(median(ts), 6), p95_ms=round(p95(ts), 6),
                               mean_ms=value["mean_ms"], std_ms=value["std_ms"],
                               prepare_wall_ms=value["prepare_wall_ms"],
                               top1_different_from_first_route=value["top1_different_from_first_route"])
                    if match == "strict" and kind != "uniform":
                        if route in uniform:
                            row["over_own_uniform"] = round(median(t/u for t, u in zip(ts, uniform[route])), 6)
                        if best:
                            row["over_fastest_uniform"] = round(median(t/u for t, u in zip(ts, uniform[best])), 6)
                    if compare_tiles:
                        direct_route = route.replace("sglang_triton_bucketed", "sglang_triton")
                        direct_route = direct_route.replace("sglang_triton_compact", "sglang_triton")
                        direct = x["arms"].get(f"{direct_route}/{kind}")
                        if direct and direct["status"] == "measured":
                            row["over_direct_triton"] = round(median(t/u for t, u in zip(ts, direct["samples_ms"])), 6)
                rows.append(row)
    if not rows:
        raise ValueError("no decoder receipts")
    return rows


def metadata_rows(paths):
    """Reduce paired complete-forward timing without copying logits or traces."""
    rows = []
    for path in sorted(paths):
        raw = path.read_bytes()
        source = dict(run=path.parent.parent.name, receipt=f"{path.parent.name}/{path.name}",
                      sha256=hashlib.sha256(raw).hexdigest())
        for line in raw.splitlines():
            r = json.loads(line)
            base = dict(source, model=r["model"], gpu=r.get("gpu_uuid"), draw=r.get("draw"),
                        case=r.get("case"), distribution=r.get("distribution"), match=r.get("match"),
                        n=r.get("n"), S=r.get("S"), status=r["status"], error=r.get("error"))
            if r["status"] != "measured":
                rows.append(base)
                continue
            if "source_states" in r:
                states = r["source_states"]
                base.update(prefix_min=min(x["prefix"] for x in states), prefix_max=max(x["prefix"] for x in states),
                            tail_requests=sum(len(x["q"]) > 1 for x in states),
                            trace_sha256=r["source"]["trace_sha256"])
            else:
                base.update(prefix_min=r["prefix_min"], prefix_max=r["prefix_max"],
                            tail_requests=r["tail_requests"], same_kv_backing=r["same_kv_backing"])
            base.update(layout_sha256=r["layout_sha256"], metadata_legacy_sha256=r["metadata_legacy_sha256"])
            for route, timings in r["metadata_samples"].items():
                old = {x["repeat"]: x for x in timings["legacy"]}
                new = {x["repeat"]: x for x in timings["backend_owned"]}
                if old.keys() != new.keys() or len(old) != r["rounds"] * r["repeats"]:
                    raise ValueError(f"incomplete metadata pairs: {path} {route}")
                digests, prepares = (r[k][route] for k in ("metadata_logit_sha256", "metadata_prepare_calls"))
                if len(set(digests.values())) != 1 or len(set(prepares.values())) != 1:
                    raise ValueError(f"metadata witness disagreement: {path} {route}")
                writes = r.get("metadata_writes_sha256", {}).get(route, {})
                if len(set(writes.values())) > 1:
                    raise ValueError(f"KV write mismatch: {path} {route}")
                for unit, field in (("wall", "iteration_wall_ms"), ("forward", "forward_cuda_ms"),
                                    ("bind", "bind_wall_ms"), ("plan", "plan_wall_ms")):
                    before = [x[field] for x in old.values()]
                    after = [new[i][field] for i in old]
                    deltas = [a-b for a, b in zip(before, after)]
                    rows.append(dict(base, route=route, metric=unit, repeats=len(before),
                                     prepare_calls=prepares["legacy"], logits_sha256=digests["legacy"],
                                     kv_writes_sha256=writes.get("legacy"),
                                     legacy_p50_ms=median(before), backend_owned_p50_ms=median(after),
                                     legacy_p95_ms=p95(before), backend_owned_p95_ms=p95(after),
                                     paired_saved_p50_ms=median(deltas),
                                     paired_new_over_old_p50=median(b/a for a, b in zip(before, after)),
                                     pairs_faster=sum(x > 0 for x in deltas)))
    if not rows:
        raise ValueError("no paired metadata receipts")
    return rows


def gemma_host_rows(paths):
    """Join each host-metadata candidate to its exact same-backend control."""
    variants = {"gemma_canonical_plan_validation": "reuse-canonical",
                "gemma_encoder_requirements": "share-encoder",
                "gemma_combined_host": "reuse-and-share"}
    rows = []
    for path in sorted(paths):
        raw = path.read_bytes()
        source = dict(run=path.parent.name, receipt=path.name, sha256=hashlib.sha256(raw).hexdigest())
        for record in map(json.loads, raw.splitlines()):
            comparison = record.get("comparison")
            common = dict(source, comparison=comparison, gpu=record["gpu_uuid"], case=record.get("case"))
            if record.get("status") == "failed":
                rows.append(dict(common, candidate_status="run_failed", error=record["error"]))
                continue
            variant = variants[comparison]
            for label, candidate in record["arms"].items():
                route, arm = label.rsplit("/", 1)
                if not route.endswith("#"+variant):
                    continue
                backend = route.rsplit("#", 1)[0]
                control = record["arms"][f"{backend}/{arm}"]
                work = record["geometry"][arm]
                row = dict(common, route=backend, arm=arm, match=record["shape_matches"][arm],
                           n=work["n"], S=work["S"], control_status=control["status"],
                           candidate_status=candidate["status"], error=candidate.get("error") or control.get("error"))
                if control["status"] == candidate["status"] == "measured":
                    base, changed = control["samples_ms"], candidate["samples_ms"]
                    if (len(base) != record["repeats"] * record["rounds"] or len(changed) != len(base)
                            or min(base) <= 0 or min(changed) <= 0 or work["S"] != sum(work["actual_q"])):
                        raise ValueError(f"unsealed Gemma host timing: {path} {label}")
                    for field in ("logits_sha256", "selected_kv_sha256"):
                        if not control.get(field) or control[field] != candidate.get(field):
                            raise ValueError(f"Gemma host A/B changed {field}: {path} {label}")
                    row.update(repeats=len(base), bitwise_logits_and_kv=True, control_p50_ms=median(base),
                               control_p95_ms=p95(base), candidate_p50_ms=median(changed),
                               candidate_p95_ms=p95(changed),
                               paired_median_speedup=median(a/b for a, b in zip(base, changed)),
                               candidate_faster=sum(b<a for a, b in zip(base, changed)))
                rows.append(row)
    if not rows:
        raise ValueError("no Gemma host A/B receipts")
    return rows


def gemma_layout_audit(path):
    raw = path.read_bytes()
    seal = json.loads(path.with_suffix(".json").read_text())
    sha = hashlib.sha256(raw).hexdigest()
    if seal.get("status") != "pass" or seal.get("family") != "gemma" or seal.get("trace_sha256") != sha:
        raise ValueError("need a sealed Gemma HTTP trace")
    waves = [row for row in map(json.loads, raw.splitlines()) if row["kind"] == "decoder"]
    if (not waves or len(waves) != seal["stats"]["waves"]
            or waves[-1]["pool"] != {"request_rows": seal["max_active"], "kv_slots": seal["kv_slots"]}):
        raise ValueError("incomplete decoder trace")
    wave_counts, groups, blockers, request_ids = Counter(), defaultdict(Counter), Counter(), set()
    open_waves = eligible_q = total_q = 0
    for wave in waves:
        parts = [part for req in wave["groups"] for part in req["parts"]]
        if not parts or sum(p["q"] for p in parts) != sum(req["q"] for req in wave["groups"]):
            raise ValueError("layout audit physical Q did not reconcile")
        eligible = all(p["optimus_layout_blocker"] is None for p in parts)
        wave_q = sum(p["q"] for p in parts)
        total_q += wave_q
        eligible_q += wave_q if eligible else 0
        wave_counts["representable" if eligible else "blocked"] += 1
        open_waves += any(p["kind"] == "tail" for p in parts)
        for req in wave["groups"]:
            request_ids.add(req["rid"])
            for p in req["parts"]:
                reason = p["optimus_layout_blocker"]
                groups[req["offer"], p["kind"]]["representable" if reason is None else "blocked"] += 1
                if reason is None:
                    continue
                if "not block-aligned" in reason:
                    reason = "physical page base is unaligned"
                elif "valid slots must be the prefix" in reason:
                    reason = "slots inside the logical page are not a contiguous physical-page prefix"
                blockers[reason] += 1
    return dict(run=path.parent.name, receipt=path.name, trace_sha256=sha,
                server_route=waves[0]["backend"], requests=len(request_ids), decoder_waves=dict(wave_counts),
                open_tail_waves=open_waves, actual_total_q=total_q, representable_wave_q=eligible_q,
                groups=[dict(offer=q, kind=kind, **counts) for (q, kind), counts in sorted(groups.items())],
                group_blockers=dict(blockers), pool=waves[-1]["pool"],
                offered_by_budget=seal["stats"]["by_budget"], ended=seal["stats"]["finished"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--candidate-sweep", action="store_true", help="read the given six-receipt run directory")
    mode.add_argument("--uniform-glob", nargs="+", help="read these capacity-receipt patterns relative to root")
    mode.add_argument("--gemma-paired-glob", nargs="+", help="read Gemma uniform/mixed receipt patterns relative to root")
    mode.add_argument("--decoder-glob", nargs="+", help="read full-model decoder grid JSONL receipts")
    mode.add_argument("--metadata-glob", nargs="+", help="read full-model attention metadata A/B receipts")
    mode.add_argument("--gemma-host-glob", nargs="+", help="read bitwise Gemma host-metadata A/B receipts")
    mode.add_argument("--gemma-layout-audit", type=Path, help="reduce the actual full-layer address check")
    args = parser.parse_args()
    if args.gemma_layout_audit:
        print(json.dumps(gemma_layout_audit(args.root / args.gemma_layout_audit), indent=2, allow_nan=False))
        sys.exit(0)
    if args.metadata_glob:
        result = metadata_rows({path for pattern in args.metadata_glob for path in args.root.glob(pattern)})
        fields = ("run receipt sha256 model gpu draw case distribution match n S status error route metric repeats prefix_min prefix_max "
                  "tail_requests layout_sha256 trace_sha256 metadata_legacy_sha256 logits_sha256 prepare_calls "
                  "same_kv_backing kv_writes_sha256 "
                  "legacy_p50_ms backend_owned_p50_ms legacy_p95_ms backend_owned_p95_ms "
                  "paired_saved_p50_ms paired_new_over_old_p50 pairs_faster").split()
    elif args.gemma_host_glob:
        result = gemma_host_rows({path for pattern in args.gemma_host_glob for path in args.root.glob(pattern)})
        fields = ("run receipt sha256 comparison gpu case arm match route n S control_status candidate_status "
                  "repeats bitwise_logits_and_kv control_p50_ms control_p95_ms candidate_p50_ms candidate_p95_ms "
                  "paired_median_speedup candidate_faster error").split()
    elif args.decoder_glob:
        result = decoder_rows({path for pattern in args.decoder_glob for path in args.root.glob(pattern)})
        fields = ("model gpu run receipt sha256 suite prefix case match arm route n S Q_hist work status planner_row_limit "
                  "rounds warmup_per_round repeat median_ms p95_ms mean_ms std_ms prepare_wall_ms "
                  "top1_different_from_first_route best_uniform_route over_own_uniform over_fastest_uniform over_direct_triton error").split()
    elif args.uniform_glob:
        result = uniform_rows({path for pattern in args.uniform_glob for path in args.root.glob(pattern)})
        fields = ("run receipt sha256 gpu layer backend status prefix n q S shape visible_K tail_open_requests "
                  "pairs warm repeat median_us p95_us gqk_pairs_per_s max_row_rel_l2 error").split()
    elif args.gemma_paired_glob:
        result = gemma_paired_rows({path for pattern in args.gemma_paired_glob for path in args.root.glob(pattern)})
        fields = ("run receipt sha256 gpu layer backend best_uniform prefix n S shape match warm repeat "
                  "uniform_hist mixed_hist uniform_pairs mixed_pairs uniform_unique_kv_bytes mixed_unique_kv_bytes "
                  "uniform_rows_by_visible_k mixed_rows_by_visible_k uniform_p50_us uniform_p95_us mixed_p50_us "
                  "mixed_p95_us strict_mix_over_uniform strict_mix_over_best_uniform").split()
    elif args.candidate_sweep:
        result = candidate_rows(args.root)
        fields = ("run receipt sha256 gpu layer candidate backend status prefix n S Q_hist shape visible_K pairs "
                  "warm repeat median_us p95_us max_row_rel_l2 error").split()
    else:
        result, fields = reduce(args.root), FIELDS
    writer = csv.DictWriter(sys.stdout, fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)

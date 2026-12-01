"""Read-only CPU reconciliation of frozen Gemma Q32, p=1/4, stock S.

Pass RESULTS [--index I] to verify the archive and print a compact receipt.
RESULTS --candidate PATH compares a separately measured S observation:
{arm:"S",q:32,p:[1,4],gpu:<UUID>,identity:{index,seed,dataset,task_id},
out:{...},trace:{...}}. Use the archived run.arm out/trace schema and preserve
step key order for its legacy hashes. A match describes recorded observables,
not the provenance of a run, unrecorded logits or RNG state. No GPU or writes.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


FREEZE = "bb7afbbc0d4ebcf22a17434704428d0cbf5b7a3cbe15feedd451a4b428f54ed9"
REUSE = "8f7c8f9b0e40bf8a2b271c29ff2e47e207dad47c63045b9d2a6190bb9a82033d"
GRID = "fd62a2421093ff8aca3a7d95e3b0ccf2153c1457262d9c5346eb1bdcb2c72f5e"
FOLDER = "gemma-live-q32-close-off-prefix-dose-grid90-v1"
BILLS = ("correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")
TAPES = ("steps", "positions", "physical_argmax", "encoder", "physical", "notes")
EOS = {1, 50, 106}


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def signature(obj, *, sort=True):
    return sha256(json.dumps(obj, sort_keys=sort, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sealed(path, expected):
    raw = path.read_bytes()
    need(sha256(raw).hexdigest() == expected, f"source SHA mismatch: {path}")
    return raw


def check_tapes(out, trace):
    steps, pos, tops, encoder, physical, notes = (trace[k] for k in TAPES)
    ticks = out["decoder_F"]
    need(ticks > 0 and all(len(x) == ticks for x in (steps, pos, tops, out["tape"])), "decoder tape length")
    need(trace["n_projection_sites"] == 85 and encoder and physical and isinstance(notes, list), "physical hooks")
    prompt, positions = encoder[0]
    origin = len(prompt)
    need(origin > 0 and positions == list(range(origin)), "prefill payload")
    ledger = [["encoder", origin]]
    ids, block, expected_encoder = [], [], [encoder[0]]
    rf, rq, hit = Counter(), Counter(), None
    for i, (e, pp, top, hashed) in enumerate(zip(steps, pos, tops, out["tape"])):
        ordinal = len(expected_encoder) - 1
        base = origin + 256*ordinal
        need(e["tick"] == i and e["offer"] == 32 and e["opened"] is e["promoted"] is None
             and len(e["parts"]) == 1 and e["ordinal"] == e["parts"][0]["ordinal"] == ordinal,
             f"not a single head at tick {i}")
        need(pp == e["positions"] == sorted(set(pp)) and 0 < len(pp) == e["q"] == len(top) <= 32,
             f"bad projection at tick {i}")
        need(pp == [base+j for j in e["parts"][0]["rows"]] and e["decoder_F"] == 1
             and e["decoder_Q"] == len(pp) and e["encoder_F"] == int(e["encoded"])
             and e["encoder_Q"] == 256*e["encoder_F"], f"tick bill/rows at {i}")
        # Historical tape uses insertion order and intentionally EXCLUDES the EOS end.
        # The comparison below separately includes the unmodified steps and full IDs.
        need(signature([{k:v for k,v in e.items() if k != "verified_eos_end"}, top], sort=False) == hashed,
             f"legacy tape mismatch at tick {i}")
        route = e["route"]
        rf[route] += 1
        rq[route] += len(pp)
        ledger.append(["decoder", len(pp)])
        need(route in ("sparse", "drain", "verify", "verify_paid"), f"not a stock route at tick {i}")
        if route in ("verify", "verify_paid"):
            start = len(block)
            end = start + 32
            need(pp == list(range(base+start, base+end)), f"verify rows at tick {i}")
            block.extend(top)
            eos = next((j for j, token in enumerate(block) if token in EOS), None)
            early = eos is not None and end < 256
            need(("verified_eos_end" in e) == early and (not early or e["verified_eos_end"] == eos+1),
                 f"verified EOS at tick {i}")
            if eos is not None:
                hit = dict(tick=i, ordinal=ordinal, eos_row=eos, chunk_start=start, chunk_end=end,
                           theoretical_F=(256-end)//32, theoretical_Q=256-end)
            if early or end == 256:
                ids.extend(block if eos is None else block[:eos+1])
                terminal = eos is not None or len(ids) == 2048
                need(terminal == (i == ticks-1) and e["encoded"] != terminal, f"close at tick {i}")
                if e["encoded"]:
                    expected_encoder.append([block, list(range(base, base+256))])
                block = []
            else:
                need(not e["encoded"], f"premature encode at tick {i}")
        else:
            need(not block and not e["encoded"] and "verified_eos_end" not in e, f"nonverify at tick {i}")
        if e["encoded"]:
            ledger.append(["encoder", 256])
    need(dict(rf) == out["route_F"] and dict(rq) == out["route_Q"], "per-route work")
    need(ledger == physical and encoder == expected_encoder
         and signature(encoder, sort=False) == out["encoder_digest"], "physical/encoder payload")
    need(sum(len(p) for p in pos) == out["decoder_Q"] and out["encoder_F"] == len(encoder)-1
         == sum(e["encoded"] for e in steps) and out["encoder_Q"] == 256*out["encoder_F"]
         and out["F"] == ticks+out["encoder_F"], "paid work")
    need(not block and 0 < len(ids) <= 2048 and (ids[-1] in EOS or len(ids) == 2048)
         and ids == out["output_ids"] and hit == out["hit"], "physical output/EOS")


def compare(base, candidate):
    need(isinstance(candidate, dict) and candidate.get("arm") == "S" and candidate.get("p") == [1, 4]
         and candidate.get("q") == 32 and candidate.get("identity") == base["identity"]
         and isinstance(candidate.get("out"), dict), "not the paired frozen S request")
    old, new = base["out"], candidate["out"]
    keys = ("input_sha256", "N", "F", "decoder_Q", "correct")  # The actual reused compact schema.
    changed = [k for k in keys if k not in new or signature(old[k]) != signature(new[k])]
    compact = not changed
    ids_equal = "output_ids" in new and signature(new["output_ids"]) == signature(old["output_ids"])
    bills_equal = all(k in new and signature(new[k]) == signature(old[k]) for k in BILLS)
    result = dict(compact_equal=compact, compact_differences=changed, recorded_trajectory_equal=False,
                  full_ids_equal=ids_equal, full_bills_equal=bills_equal,
                  same_registered_gpu=candidate.get("gpu") == base["gpu"], formal_authorized=False)
    trace = candidate.get("trace", {})
    if not isinstance(trace, dict) or any(k not in trace for k in (*TAPES, "n_projection_sites")) or any(
            k not in new for k in old):
        return dict(result, status="missing_trajectory")
    differences = {}
    for key in TAPES:
        a, b = base["trace"][key], trace[key]
        if not isinstance(b, list):
            return dict(result, status="invalid_trajectory", error=f"invalid array: {key}")
        if signature(a) != signature(b):
            differences[key] = next((i for i, (x, y) in enumerate(zip(a, b)) if signature(x) != signature(y)),
                                    min(len(a), len(b)))
    if signature(base["trace"]["n_projection_sites"]) != signature(trace["n_projection_sites"]):
        differences["n_projection_sites"] = True
    for key in ("hit", "tape", "encoder_digest", "route_F", "route_Q"):
        if signature(old[key]) != signature(new[key]):
            differences["out."+key] = True
    try:
        check_tapes(new, trace)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return dict(result, status="invalid_trajectory", first_difference=differences, error=str(exc))
    equal = compact and ids_equal and bills_equal and not differences
    return dict(result, recorded_trajectory_equal=equal, first_difference=differences,
                status="recorded_match" if equal else "mismatch")


def inventory(results, candidate=None, index=None, *, visitor=None):
    """Call visitor(i, identity, out, trace) once per validated stock S arm, in index order.

    The callback borrows the decoded objects for read-only use; its return value is
    ignored. index/candidate select the reference to report, not the arms visited.
    Exceptions propagate; only a successful inventory return certifies all 90.
    """
    if candidate is not None:
        need(isinstance(candidate, dict) and isinstance(candidate.get("identity"), dict),
             "missing S candidate identity")
        index = candidate["identity"].get("index")
        need(type(index) is int, "invalid S candidate index")
    need(index is None or 0 <= index < 90, "index outside frozen90")
    root = results / "ordered-mask-right-prefix-1130-v1"
    f = json.loads(sealed(root/"gemma-frozen-p.json", FREEZE))
    need(f["p"] == [1, 4] and f["selection_arms"] == ["S"], "incorrect freeze")
    evidence = json.loads(sealed(root/"gemma-S-evidence.json", f["p_only_evidence_sha256"]))
    reuse = json.loads(sealed(root/"gemma-q32-S-reused.json", REUSE))
    need(reuse["sources"]["grid"] == [FOLDER+"/verified90-grid.json", GRID], "wrong Q32 mother")
    folder = results / FOLDER
    grid = json.loads(sealed(folder/"verified90-grid.json", GRID))
    reg = json.loads(sealed(folder/"registration.json", grid["registration_sha256"]))
    for name in ("grid.py", "run.py", "factor.py"):
        sealed(folder/name, reg["files"][name])
    need(grid["physical_verified"] and not grid["closing_enabled"] and grid["q"] == 32, "wrong grid")
    # Read the sealed archive's authoritative source for each index; a partial
    # arm in an interrupted log must not override the completed recovery case.
    routes, totals, kinds, rows = Counter(), Counter(), Counter(), []
    log_rows = {}
    comparison = None
    reference = None
    fused_cases = {}
    for i in range(90):
        key = str(i)
        g, compact = grid["rows"][key], reuse["rows"][key]
        row_hash = sha256((json.dumps(compact, sort_keys=True, separators=(",", ":"))+"\n").encode()).hexdigest()
        need(row_hash == evidence["source_rows"][f"{i}:32:1/4"], "compact evidence link")
        identity = g["identity"]
        need(identity["index"] == i and all(compact[k] == v for k, v in identity.items()), "identity")
        lane = g["lane"]
        gpu = reg["uuids"][lane]
        source = grid["sources"][lane]
        # Rebase the archived path for a relocated results directory.
        rel = Path(g["raw_path"]).parts
        rel = Path(*rel[rel.index(FOLDER)+1:])
        if rel == Path(lane, "raw.log"):
            digest = source["original"]["sha256"]
            if lane not in log_rows:
                log_rows[lane] = {}
                pending = []
                seen_gpu = False
                for line in sealed(folder/rel, digest).splitlines():
                    if not line.startswith(b'{"kind":'):
                        continue
                    rec = json.loads(line)
                    if rec["kind"] == "gpu":
                        need(not seen_gpu and rec["gpu"] == gpu and rec["registration"] == grid["registration_sha256"],
                             "wrong original lane or registration")
                        seen_gpu = True
                    elif rec["kind"] == "arm":
                        need(seen_gpu, "arm before GPU header")
                        pending.append(rec)
                    elif rec["kind"] == "triplet":
                        idx = rec["index"]
                        need(idx not in log_rows[lane] and len(pending) == 3 and
                             all(a["index"] == idx for a in pending), "incomplete log triplet")
                        log_rows[lane][idx] = pending
                        pending = []
                # Discard the incomplete final triplet as in checkpoint/01.
            arms = log_rows[lane][i]
            kind = "original_log"
        else:
            need(rel == Path("checkpoint", "01", lane, f"case-{i:02d}.json"), "unregistered recovery path")
            attempt = source["attempts"]["01"]
            digest = attempt["seal"][rel.name]
            case = json.loads(sealed(folder/rel, digest))
            header = case["gpu"]
            need(header == attempt["gpu"] and header["gpu"] == gpu and header["lane"] == lane
                 and header["registration"] == grid["registration_sha256"] and case["triplet"]["index"] == i,
                 "wrong recovery receipt")
            arms, kind = case["arms"], "checkpoint"
        need(i in reg["shards"][lane] and len(arms) == 3 and {a["dose"] for a in arms} == set(reg["doses"])
             and all(a["index"] == i and a["closing_enabled"] is False for a in arms), "bad source identity")
        arm, = [a for a in arms if a["dose"] == "1/4"]
        out, trace = arm["out"], arm["trace"]
        check_tapes(out, trace)
        need(compact["input_sha256"] == out["input_sha256"] and
             all(out[k] == v for k,v in compact["S"]["1/4"].items()) and
             all(out[k] == v for k,v in g["metrics"]["1/4"].items()), "raw/compact discrepancy")
        routes.update(e["route"] for e in trace["steps"])
        if out["route_F"].get("verify_paid"):
            fused_cases[i] = lane
        totals.update({k: int(out[k]) for k in BILLS})
        totals["early_eos_cases"] += any("verified_eos_end" in e for e in trace["steps"])
        kinds[lane+"_"+kind] += 1
        rows.append(dict(index=i, raw_sha256=digest, path=str(rel), arm_sha256=signature(arm)))
        if index == i:
            reference = dict(rows[-1], identity=identity, lane=lane, gpu=gpu, bills={k: out[k] for k in BILLS},
                             input_sha256=out["input_sha256"], hit=out["hit"], output_length=len(out["output_ids"]),
                             output_ids_sha256=signature(out["output_ids"]), trace_sha256=signature(trace))
            if candidate is not None:
                comparison = compare(dict(identity=identity, gpu=gpu, out=out, trace=trace), candidate)
        if visitor is not None:
            visitor(i, identity, out, trace)
    return dict(schema="gemma-q32-mother-cpu-v1", p=[1,4], q=32, cases=len(rows), freeze_sha256=FREEZE,
                evidence_sha256=f["p_only_evidence_sha256"], reused_sha256=REUSE, grid_sha256=GRID,
                ordered_sources_sha256=signature(rows), sources=kinds, totals=totals, routes=routes,
                verify_paid_cases=fused_cases, reference=reference, candidate=comparison, formal_authorized=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--candidate", type=Path, help="independent S receipt on the archive host")
    group.add_argument("--index", type=int, help="print hashes and counters only for this reference")
    args = ap.parse_args()
    candidate = None
    if args.candidate is not None:
        candidate = json.loads(args.candidate.read_bytes())
        need(isinstance(candidate, dict), "missing S candidate")
    r = inventory(args.results, candidate, args.index)
    print(json.dumps(r, sort_keys=True, indent=2))
    return int(candidate is not None and not (r["candidate"]["recorded_trajectory_equal"]
                                              and r["candidate"]["same_registered_gpu"]))


if __name__ == "__main__":
    raise SystemExit(main())

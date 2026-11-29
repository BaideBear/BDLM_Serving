"""Run on the results host. Export summaries, not prompts, completions or traces."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from rank_request_grid import rank


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def export_ordinary(root):
    out = {"scope": "Fixed-budget public ordinary selection vs its pinned parent; not a switch test."}
    for model, name, file, qs in (
        ("llada21", "llada-small-ordinary-shared-h0h4-frozen90-v2", "compact-verified.json", (4, 8, 16)),
        ("gemma", "gemma-shared-ordinary-a1a3-fixed90-v1", "summary.json", (32, 64, 128)),
    ):
        path = root/name/file
        seal = load(path)
        data = {}
        if model == "gemma":
            expected = {f"{i}/{q}" for q in qs for i in range(90)}
            if not (seal["pass"] and seal["accepted"] == len(expected)
                    and set(seal["receipts"]) == expected
                    and seal["registration"] == sha(path.parent/"registration.json")):
                raise ValueError("incomplete Gemma public selection")
        for q in qs:
            if model == "llada21":
                rec = seal["results"][str(q)]
                if (len(rec["rows"]) != 90 or {r["index"] for r in rec["rows"]} != set(range(90))
                        or not all(r["q"] == q and r["trace_same"] and r["same_ids"]
                                   and r["actual"] == r["stock"] and r["actual"]["max_decoder_Q"] <= q
                                   for r in rec["rows"])):
                    raise ValueError("LLaDA public selection differs")
            groups = {}
            for label, n in (("all90", 90), ("original30", 30), ("new60", 60)):
                if model == "llada21":
                    k = {"all90":"frozen90", "new60":"additional60"}.get(label, label)
                    c = rec["cohorts"][k]
                    if not (c["full_exact"] == c["ids_exact"] == c["trace_exact"] == n
                            and c["actual"] == c["stock"] and c["actual"]["failures"] == 0):
                        raise ValueError("LLaDA cohort differs")
                    r = c["actual"]
                    dq = r["Q"]
                else:
                    r = seal["arms"][str(q)]["all" if label == "all90" else label]
                    if r["count"] != n or r["F"] != r["encoder_F"] + r["decoder_F"]:
                        raise ValueError("Gemma cohort size or forward bill differs")
                    dq = r["decoder_Q"]
                if abs(r["N"]/dq-r["pooled_TE"]) > 1e-10:
                    raise ValueError("denominator is not physical decoder Q")
                groups[label] = dict(n=n, decoder_Q=dq, **{k:r[k] for k in ("correct","N","F","macro_TPF","pooled_TE")})
            data[str(q)] = groups
        out[model] = dict(source=f"{name}/{file}", source_sha256=sha(path), tiers=data)
    return out


def export256(root):
    source = root / "verified90.json"
    s = load(source)
    rows = s["compared"]
    if (s["pairs"] != 90 or len(rows) != 90 or {r["index"] for r in rows} != set(range(90))
            or not s["equivalent_to_same_board_native"] or s["exact_same_device"] != 90
            or load(root/"registration.json")["q"] != 256):
        raise ValueError("not a complete same-device Q256 equivalence result")
    for r in rows:
        if (not r["same_device_exact"] or not r["same_device"]["physical_equal"]
                or r["output_sha256"]["fit"] != r["output_sha256"]["native"]):
            raise ValueError("paired physical or output mismatch")
    for group in s["cohorts"].values():
        if group["fit"] != group["native"]:
            raise ValueError("paired aggregate mismatch")
        for a in group.values():
            if a["D_Q"] != 256*a["D"] or a["F"] != a["D"]+a["E"] or abs(a["pooled_decoder_TE"]-a["N"]/a["D_Q"]) > 1e-12:
                raise ValueError("wrong Q256 bill")
    return dict(q=256, kind="paired_equivalence", source=root.name, verified_sha256=sha(source),
                registration_sha256=sha(root/"registration.json"), exact_same_device=s["exact_same_device"],
                exact_historical_native=s["exact_historical_native"], recovered=len(s["recovered_without_rerun"]),
                cohorts=s["cohorts"])


def export512(root, manifest):
    summary = root / "compact-verified.json"
    seal = load(summary)
    regs = {k: load(root / k / "registration.json") for k in ("H0", "H4")}
    rows = []
    for case in seal["rows"]:
        i, gpu = case["index"], case["gpu"]
        lane, = [k for k, r in regs.items() if r["gpu"] == gpu and i in r["indices"]]
        raw = root / lane / f"case-{i:02d}.json"
        if sha(raw) != case["raw_sha"]:
            raise ValueError(f"unsealed case {i}")
        source = load(raw)
        if source["input_sha"] != case["input_sha"] or source["task"]["index"] != i:
            raise ValueError(f"wrong input {i}")
        for arm, a in case["arms"].items():
            x = a["metrics"]
            rows.append(dict(source["task"], model="gemma", q=512, arm=arm, device=gpu,
                             executor_sha256=regs[lane]["runner"], input_sha256=source["input_sha"],
                             verified=True, correct=x["correct"], N=x["N"], F=x["F"],
                             encoder_F=x["E"], decoder_F=x["D"], decoder_Q=x["D_Q"],
                             peak_q=x["peak_D_Q"]))
    result = rank(rows, manifest, model="gemma", q=512, arms=["75", "80", "85"], anchor="80")
    if result["winner"] != seal["winner"]:
        raise ValueError("independent rank disagrees with grid seal")
    for name, key in (("all90", "frozen90"), ("original30", "original30"), ("new60", "additional60")):
        for arm, stats in result["cohorts"][name].items():
            source = seal["cohorts"][key][arm]
            if not (all(source[k] == stats[k] for k in ("correct", "n", "N", "F"))
                    and source["D_Q"] == stats["decoder_Q"]
                    and all(abs(source[k]-stats[k]) < 1e-10 for k in ("pooled_TE", "macro_TPF"))):
                raise ValueError(f"reduction mismatch: {name}/{arm}")
    result.update(source=root.name, verified_sha256=sha(summary),
                  registrations={k: sha(root / k / "registration.json") for k in regs},
                  runner=regs["H0"]["runner"], adapter=regs["H0"]["adapter"])
    return result


def export_close(root):
    source = root / "verified90-both.json"
    seal = load(source)
    result = {}
    for lane, rec in seal["lanes"].items():
        if not rec["physical_verified"] or set(map(int, rec["pairs"])) != set(range(90)):
            raise ValueError(f"incomplete close study {lane}")
        keep = ("pairs", "losses", "rescues", "historical_mismatches", "triggered",
                "control", "treatment", "native_q256")
        result[str(rec["q"])] = {
            group: {k: rec["cohorts"][group][k] for k in keep}
            for group in ("all90", "original30", "new60")}
    return dict(source=root.name, verified_sha256=sha(source), cohorts=result)


def export_dose(root):
    source = root / "verified90-grid.json"
    seal = load(source)
    reg = root / "registration.json"
    if not (seal["physical_verified"] and seal["registration_sha256"] == sha(reg)
            and set(map(int, seal["rows"])) == set(range(90))):
        raise ValueError("unverified dose grid")
    spec = load(reg)
    arms = list(spec["doses"])
    selected = {g: seal["groups"][g] for g in ("all90", "original30", "new60")}
    scores = selected["all90"]
    if any(set(seal["rows"][str(i)]["metrics"]) != set(arms) for i in range(90)):
        raise ValueError("dose arm missing")
    anchor = seal.get("anchor", "1/4")
    order = sorted(arms, key=lambda a: (scores[a]["correct"], scores[a]["macro_TPF"],
                                        scores[a]["pooled_TE"], a == anchor), reverse=True)
    return dict(source=root.name, verified_sha256=sha(source), registration_sha256=sha(reg),
                q=spec["q"], closing_enabled=spec["closing_enabled"], selection_is_in_sample=True,
                anchor=anchor, order=order, winner=order[0], cohorts=selected)


def dose_roles(root):
    """Read the exact archive receipts accepted by the grid, including recovered triplets."""
    grid = export_dose(root)
    seal = load(root / "verified90-grid.json")
    by_file = defaultdict(list)
    for row in seal["rows"].values():
        p = Path(row["raw_path"]) if "raw_path" in row else root / row["lane"] / "raw.log"
        by_file[p].append(row["index"])
    groups = {a: Counter() for a in grid["order"]}
    forks = Counter()
    def check(cond, what):
        if not cond:
            raise ValueError(f"{root.name}: {what}")
    for p, indices in by_file.items():
        lane = seal["rows"][str(indices[0])]["lane"]
        src = seal["sources"][lane]
        if p.suffix == ".json":
            check(len(indices) == 1 and sha(p) == src["attempts"][p.parent.parent.name]["seal"][p.name],
                  f"case digest: {p}")
            records = load(p)["arms"]
        else:
            digest = (src.get("original") or src)["sha256"]
            check(sha(p) == digest, f"lane digest: {p}")
            with p.open() as f:
                records = [json.loads(line) for line in f if line.startswith('{"kind":"arm"')]
        paired = defaultdict(dict)
        for r in records:
            i, d = r["index"], r["dose"]
            if i not in indices:
                continue
            out = r["out"]
            rr = seal["rows"][str(i)]["metrics"][d]
            check(all(out[k] == v for k,v in rr.items()), f"aggregate mismatch: {i}/{d}")
            check(d not in paired[i], "duplicate arm")
            if "raw" in r:
                trace = r["raw"]
                es, physical = trace["events"], trace["physical_positions"]
            else:
                trace = r["trace"]
                es, physical = trace["steps"], trace["positions"]
            check(len(es) == len(physical) == out["decoder_F"], "decoder calls")
            counts = Counter()
            for e,pos in zip(es,physical):
                part, = e["parts"]
                rows = set(part["rows"])
                dirty, prefix = rows & set(part["dirty_before"]), set(part["prefix"])
                check(pos == e["positions"] and len(pos) == len(rows) == e["decoder_Q"] and
                      prefix <= rows and not prefix & dirty, "role geometry")
                # Count paid writeback once, even when it overlaps verification or sampling.
                sample = (rows & set(part["sampled"])) - dirty - prefix
                other = rows - dirty - prefix - sample
                counts.update(dict(decoder_Q=len(rows),paid_dirty=len(dirty),clean_prefix=len(prefix),
                                   other_sampled=len(sample),other_unsampled=len(other),
                                   prefix_T2T=len(prefix & set(part["edited"])),
                                   prefix_revoked=len(prefix & set(part["revoked"]))))
            check(counts["decoder_Q"] == rr["decoder_Q"] ==
                  sum(counts[k] for k in ("paid_dirty","clean_prefix","other_sampled","other_unsampled")),
                  "role total")
            groups[d].update(counts)
            paired[i][d] = (es,out)
        check(set(paired) == set(indices), "missing cases")
        for i, pairs in paired.items():
            check(set(pairs) == set(groups), "incomplete triplet")
            a,oa = pairs["1/8"]
            b,ob = pairs["1/4"]
            accepted = set()
            for x,y in zip(a,b):
                ap,bp = x["parts"][0], y["parts"][0]
                if x["positions"] == y["positions"] and x["sampled_absolute"] == y["sampled_absolute"]:
                    check(ap == bp and x["route"] == y["route"], "divergence before first changed rows")
                    accepted.difference_update(ap["revoked"])
                    accepted.update(ap["admitted"])
                    if x["encoded"]:
                        accepted.clear()
                    continue
                ax,bx = set(ap["rows"]), set(bp["rows"])
                added,removed = bx-ax,ax-bx
                check(added and added <= set(bp["prefix"]) and not (removed & set(ap["prefix"])) and
                      removed <= set(ap["sampled"])-accepted and not (removed & set(ap["dirty_before"])) and
                      len(added) >= len(removed), f"first fork not a prefix-for-MASK/slack exchange: {i}")
                forks["first_forks"] += 1
                forks["forks_with_displacement"] += bool(removed)
                forks["first_added_prefix_Q"] += len(added)
                forks["first_displaced_sample_Q"] += len(removed)
                forks["first_filled_idle_Q"] += len(added)-len(removed)
                break
            else:
                check(len(a) == len(b) and {k:v for k,v in oa.items() if k != "tape"} ==
                      {k:v for k,v in ob.items() if k != "tape"}, "unexplained output or billing drift")
                forks["unchanged_rows_and_output"] += 1
                forks["different_tape_without_row_or_output_change"] += oa["tape"] != ob["tape"]
    check(forks["first_forks"] + forks["unchanged_rows_and_output"] == 90, "fork counts")
    for d,c in groups.items():
        check(c["decoder_Q"] == grid["cohorts"]["all90"][d]["decoder_Q"], "grid bill")
    return dict(q=grid["q"],source=grid["source"],verified_sha256=grid["verified_sha256"],
                rows=groups,first_eighth_to_quarter=forks)


def export_llada(root, q):
    source = root / ("compact-verified.json" if q <= 16 else "summary.json")
    s = load(source)
    if q <= 16:
        if len(s["rows"]) != 90 or {r["index"] for r in s["rows"]} != set(range(90)):
            raise ValueError("incomplete frontier grid")
        if q < 16:
            reg = load(root/"registration.json")
            if (q != s["q"] or reg["offer"] != q or reg["frontier_width"] != q or
                    not all(r["q"] == q and set(r["arms"]) == {"80", "85", "90"} for r in s["rows"])):
                raise ValueError("wrong frontier offer or arms")
            for r in s["rows"]:
                path = root/f"case-{r['index']:02d}.json"
                if sha(path) != r["raw_sha"]:
                    raise ValueError(f"case digest mismatch at {path}")
        cohorts = {k: s["cohorts"][v] for k, v in (
            ("all90", "frozen90"), ("original30", "original30"), ("new60", "additional60"))}
        for c in cohorts.values():
            for r in c.values():
                if r["peak_Q"] > q or r["failures"]:
                    raise ValueError("physical overflow or execution failure")
        winner = s["winner"]
    elif q == 32:
        if (not s["complete"] or (s["accepted"], s["matched"]) != (270, 90)
                or s["endpoint"] != "stock Flow W1 only" or s["registration_sha256"] != sha(root/"registration.json")
                or set(s["arms"]) != {"0.45", "0.5", "0.55"}):
            raise ValueError("incomplete or incorrect W1 endpoint")
        cohorts = {}
        for group, n in (("all90", 90), ("original30", 30), ("new60", 60)):
            cohorts[group] = {}
            for arm, data in s["arms"].items():
                r = data[group]
                if (r["count"] != n or r["Q"] != q*r["F"] or
                        abs(r["N"]/r["Q"] - r["TE"]) > 1e-12):
                    raise ValueError("incorrect W1 physical bill")
                row = dict(n=n, correct=r["correct"], macro_TPF=r["macro_TPF"], pooled_TE=r["TE"],
                           N=r["N"], F=r["F"], Q=r["Q"])
                for k in ("gains", "losses"):
                    row[k] = [i for i in s["pairs_vs_050"][arm][k] if group == "all90"
                              or ((i < 30) == (group == "original30"))]
                cohorts[group][arm] = row
        winner = max(cohorts["all90"], key=lambda k: tuple(cohorts["all90"][k][m]
                     for m in ("correct", "macro_TPF", "pooled_TE"))+(k == "0.5",))
        if s["ranked"][0] != winner:
            raise ValueError("independent W1 rank disagrees")
    else:
        if not s["complete"] or (s["accepted_arms"], s["paired_tasks"]) != (270, 90):
            raise ValueError("incomplete opening grid")
        cohorts = {}
        for group, n in (("all90", 90), ("original30", 30), ("new60", 60)):
            cohorts[group] = {}
            for arm, data in s["arms"].items():
                r = data if group == "all90" else data[group]
                if r["count"] != n or 32 * r["one"] + 64 * r["two"] != r["Q"]:
                    raise ValueError("bad compact W2 row bill")
                cohort = dict(n=n, correct=r["correct"], macro_TPF=r["macro_TPF"],
                              pooled_TE=r["TE"], N=r["N"], F=r["F"], Q=r["Q"])
                for k in ("gains", "losses"):
                    cohort[k] = [i for i in s["pairs_vs_080"][arm][k] if
                                 group == "all90" or ((i < 30) == (group == "original30"))]
                cohorts[group][arm] = cohort
        winner = s["ranking"][0]
    return dict(source=(root.parent.name+"/"+root.name if q < 16 else root.name), verified_sha256=sha(source), q=q, winner=winner,
                selection_is_in_sample=True, cohorts=cohorts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["ordinary", "gemma256", "gemma512", "close", "dose", "dose-roles", "llada4", "llada8", "llada16", "llada32", "llada64"])
    p.add_argument("directory", type=Path)
    p.add_argument("--manifest", type=Path)
    a = p.parse_args()
    if a.kind == "gemma512" and not a.manifest:
        p.error("--manifest is required for the Q512 comparison")
    if a.kind.startswith("llada"):
        result = export_llada(a.directory, int(a.kind[5:]))
    elif a.kind == "ordinary":
        result = export_ordinary(a.directory)
    elif a.kind == "gemma256":
        result = export256(a.directory)
    elif a.kind == "gemma512":
        result = export512(a.directory, load(a.manifest))
    elif a.kind == "dose-roles":
        result = dose_roles(a.directory)
    else:
        result = (export_close if a.kind == "close" else export_dose)(a.directory)
    print(json.dumps(result, indent=2))

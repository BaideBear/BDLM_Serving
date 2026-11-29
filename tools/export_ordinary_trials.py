"""Reduce sealed fixed-request trials on the results host without exporting answers."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from pathlib import Path

from export_coverage_grid import load, sha
import json


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


GROUPS = {"all90": range(90), "original30": range(30), "new60": range(30, 90)}


def metrics(rows, arm, qkey):
    x = [r[arm] for r in rows]
    n, f, q = (sum(a[k] for a in x) for k in ("N", "F", qkey))
    return dict(n=len(x), correct=sum(a["correct"] for a in x), N=n, F=f, decoder_Q=q,
                macro_TPF=float(sum(Fraction(a["N"], a["F"]) for a in x)/len(x)),
                pooled_TE=n/q)


def compare(rows, arm, reference):
    return {k: [r["index"] for r in rows if bool(r[arm]["correct"]) == good and
                bool(r[reference]["correct"]) != good] for k, good in (("gained", True), ("lost", False))}


def sealed_counts(agg, sealed, te_key):
    require(all(agg[k] == sealed[k] for k in ("correct", "N", "F")) and
            abs(agg["macro_TPF"]-sealed["macro_TPF"]) < 1e-11 and
            abs(agg["pooled_TE"]-sealed[te_key]) < 1e-12, "cohort aggregate drift")


def tpf_accounting(rows, arm, reference):
    """Symmetric identity for N/F on paired requests; not a causal attribution."""
    from agreement_fixed90_comparison import decompose
    changes = [decompose(r[reference],r[arm]) for r in rows]
    length, calls = [sum(v)/len(rows) for v in zip(*changes)]
    df = [r[arm]["F"]-r[reference]["F"] for r in rows]
    observed = sum(r[arm]["N"]/r[arm]["F"]-r[reference]["N"]/r[reference]["F"] for r in rows)/len(rows)
    require(abs(length+calls-observed) < 1e-10, "paired TPF identity")
    return dict(from_delivered_length=length,from_forward_count=calls,total=observed,
                fewer_F=sum(v<0 for v in df),same_F=df.count(0),more_F=sum(v>0 for v in df))


def llada(root):
    p = root/"compact-verified.json"
    s = load(p)
    regs = {lane: load(root/lane/"registration.json") for lane in ("H0", "H4")}
    data = {}
    for q in (32, 64):
        tier = s["tiers"][str(q)]
        rows = sorted(tier["rows"], key=lambda r: r["index"])
        require([r["index"] for r in rows] == list(range(90)), "missing or duplicate case")
        datasets = {}
        for r in rows:
            i = r["index"]
            lane, = (k for k, reg in regs.items() if r["gpu"] == reg["gpu"] and
                     [q, i] in reg["gates"] + reg["confirm"])
            raw = root/lane/f"q{q}-{i:02d}.json"
            require(sha(raw) == r["sha"], "raw case digest drift")
            case = load(raw)
            x, trace = case["actual"], case["actual"]["trace"]
            datasets.setdefault(x["dataset"], []).append(r)
            require(case["native_sha"] == regs[lane]["baselines"]["native"][str(i)] and
                    all(x[k] == v for k, v in r["actual"].items()) and
                    x["index"] == i and x["q"] == q and
                    [e["actual_q"] for e in trace] == [len(e["absolute_positions"]) for e in trace] and
                    x["F"] == len(trace) and 0 < x["max_decoder_Q"] <= q and
                    x["decoder_Q"] == x["Q"] == sum(e["actual_q"] for e in trace) and
                    r["dual_F"] == sum(e["head_q"] > 0 and e["tail_q"] > 0 for e in trace),
                    "case identity or forward bill drift")
        groups = {}
        for label, ids in GROUPS.items():
            subset = [rows[i] for i in ids]
            arms = {a: metrics(subset, a, "Q") for a in ("actual", "flow", "native")}
            for a, v in arms.items():
                sealed = tier["cohorts"][label][a]
                sealed_counts(v, sealed, "pooled_TE")
                require(v["decoder_Q"] == sealed["Q"], "wrong decoder Q")
            groups[label] = dict(arms=arms,
                                 vs={a:compare(subset, "actual", a) for a in ("flow", "native")},
                                 trials_with_dual=sum(r["dual_F"] > 0 for r in subset),
                                 dual_F=sum(r["dual_F"] for r in subset),
                                 openings=sum(r["openings"] for r in subset),
                                 drains=sum(r["drains"] for r in subset),
                                 failures=[r["index"] for r in subset if r["actual"]["failure"]])
        require((groups["all90"]["dual_F"] > 0) == (q == 64), "incorrect joint exposure")
        require(set(datasets) == {"gsm8k", "math500", "humaneval"} and
                all(len(v) == 30 for v in datasets.values()), "dataset coverage drift")
        groups["by_dataset"] = {k:{a:metrics(v, a, "Q") for a in ("actual", "flow", "native")}
                                for k, v in datasets.items()}
        data[str(q)] = groups
    return dict(source=root.name, source_sha256=sha(p), fixed_budget_only=True,
                registrations={k:sha(root/k/"registration.json") for k in regs}, tiers=data)


def gemma_rng(root):
    p = root/"verified90.json"
    s = load(p)
    rows = sorted(s["rows"], key=lambda r: r["index"])
    require(s["physical_verified"] and s["registration"] == sha(root/"registration.json")
            and s["pairs"] == 90 and [r["index"] for r in rows] == list(range(90))
            and load(root/"registration.json")["q"] == 128, "incomplete RNG result")
    for r in rows:
        require(sha(root/r["raw"]) == r["raw_sha256"], "corrupt RNG pair")
        for a in ("seeded", "continuous"):
            v = r[a]
            require(v["F"] == v["decoder_F"] + v["encoder_F"] and
                    0 < v["decoder_Q"] <= 128*v["decoder_F"], "inconsistent RNG bill")
    groups = {}
    for label, ids in GROUPS.items():
        subset = [rows[i] for i in ids]
        sealed = s["cohorts"]["added60" if label == "new60" else label]
        arms = {a:metrics(subset, a, "decoder_Q") for a in ("seeded", "continuous")}
        for a, v in arms.items():
            sealed_counts(v, sealed[a], "TE")
        gains = compare(subset, "continuous", "seeded")
        require(gains == {"gained": sealed["rescued"], "lost": sealed["lost"]}, "RNG pair drift")
        groups[label] = dict(arms=arms, vs_seeded=gains, exposed=sealed["exposed"],
                             different_outputs=len(sealed["id_diff"]))
    return dict(source=root.name, source_sha256=sha(p), registration=s["registration"],
                selected=s["selected"], historical_exact=s["historical_exact"], cohorts=groups)


def gemma_dense(root):
    p = root/"summary90.json"
    s = load(p)
    for key, name in (("registration", "registration.json"), ("extension", "extension.json"),
                      ("qualification_sha", "six-summary.json")):
        require(s[key] == sha(root/name), f"{key} digest drift")
    reg, ext = load(root/"registration.json"), load(root/"extension.json")
    require(ext["registration_sha256"] == s["registration"] and
            ext["six_summary_sha256"] == s["qualification_sha"], "extension drift")
    tiers, pairs = {}, {}
    for q, arm in s["arms"].items():
        rows = sorted(arm["rows"], key=lambda r:r["index"])
        require([r["index"] for r in rows] == list(range(90)), "incomplete dense arm")
        for r in rows:
            packet = Path(r["path"]).read_bytes()
            require(sha256(packet).hexdigest() == r["sha256"], "dense packet drift")
            raw = json.loads(gzip.decompress(packet))
            i, m = r["index"], r["metrics"]
            widths = Counter(map(len, raw["physical_positions"]))
            ids = json.dumps(raw["ids"], separators=(",",":")).encode()
            require(raw["q"] == int(q) and raw["metrics"] == m and
                    all(raw[k] == r[k] for k in ("index", "input", "original30", "seed")) and
                    raw["registration"] == s["registration"] and raw["uuid"] == arm["board"] and
                    r["original30"] == (i < 30) and sha256(ids).hexdigest() == r["ids_sha"] and
                    widths == {int(k):v for k,v in r["physical_widths"].items()} and
                    set(widths) <= {256,512} and 0 < max(widths) <= int(q) and
                    sum(widths.values()) == m["D"] and sum(k*v for k,v in widths.items()) == m["D_Q"]
                    and m["F"] == m["D"] + m["E"], "dense case or physical bill drift")
            pairs.setdefault(i, {})[q] = r
        cohorts = {}
        for group, indices in dict(GROUPS, six=reg["panel"]).items():
            out = metrics([rows[i] for i in indices], "metrics", "D_Q")
            sealed = arm["cohorts"][group]
            sealed_counts(out, sealed, "pooled_decoder_TE")
            require(out["decoder_Q"] == sealed["D_Q"], "dense Q drift")
            cohorts[group] = out
        ref = s["cross_board_90"][q]
        require(sha(Path(ref["file"])) == ref["sha256"], "reference drift")
        tiers[q] = dict(cohorts=cohorts, historical90={k:ref[k] for k in ("label","metrics","scope","sha256")},
                        same_board_six=s["same_board_six"][q], routes=arm["routes"],
                        openings=len(arm["opens"]), paid_verifications=arm["paid_verifications"])
    require(set(tiers) == {"256","512"}, "missing dense tier")
    groups = {"with_joint_projection":[], "no_joint_projection":[]}
    for i, pair in sorted(pairs.items()):
        lo, hi = pair["256"], pair["512"]
        require(all(lo[k] == hi[k] for k in ("input","seed","index")), "unpaired inputs")
        hit = hi["physical_widths"].get("512", 0) > 0
        groups["with_joint_projection" if hit else "no_joint_projection"].append(
            {"index":i, "256":lo["metrics"], "512":hi["metrics"],
             "same_ids":lo["ids_sha"] == hi["ids_sha"], "same_bill":lo["metrics"] == hi["metrics"]})
    exposure = {k:dict(cases=len(rs), same_ids=sum(r["same_ids"] for r in rs),
                       same_metrics=sum(r["same_bill"] for r in rs), correctness=compare(rs, "512", "256"),
                       arms={a:metrics(rs, a, "D_Q") for a in ("256","512")})
                for k,rs in groups.items() if rs}
    return dict(source=root.name, source_sha256=sha(p), registration=s["registration"], extension=s["extension"],
                qualification_sha=s["qualification_sha"], arm=s["arm"], opening=s["opening"], delivery=s["delivery"],
                tiers=tiers, exposure=exposure)


def gemma_feedback(root):
    p = root/"feedback-six.json"
    s, regfile = load(p), root/"feedback-registration.json"
    reg = load(regfile)
    require(s["physical_audit_passed"] and s["registration"] == sha(regfile) and
            s["module"] == sha(root/"previous_mask_feedback.py"), "unverified feedback experiment")
    out = {}
    for q in (64,128):
        rows = [r for r in s["pairs"] if r["q"] == q]
        expected = sorted(i for panel in reg["schedule"].values() for i in panel)
        require(len(set(expected)) == 6 and sorted(r["index"] for r in rows) == expected, "wrong panel")
        reasons = Counter()
        for r in rows:
            for k in ("packet", "parent"):
                f = Path(r[k])
                require(sha(f) == f.stem.split("-")[1], "feedback case digest drift")
            raw = json.loads(gzip.decompress(Path(r["packet"]).read_bytes()))
            for tick, decision in raw["policy"].items():
                prev = decision["previous"]
                if decision["room"] < 2:
                    why = "insufficient_room"
                elif prev is None:
                    why = "no_observation"
                elif prev["scope"] != decision["scope"]:
                    why = "changed_scope"
                elif prev["tick"] != int(tick)-1:
                    why = "older_same_scope"
                else:
                    why = "fresh_with_room"
                reasons[why] += 1
        seal = s["arms"][str(q)]
        for arm in ("candidate","control"):
            v = metrics(rows,arm,"D_Q")
            sealed_counts(v,seal[arm],"pooled_decoder_TE")
            require(v["decoder_Q"] == seal[arm]["D_Q"] and seal[arm]["optional_prefix_Q"] ==
                    sum(r[arm]["optional_prefix_Q"] for r in rows), "prefix bill drift")
        require(sum(reasons.values()) == seal["observation"]["ordinary"] and
                reasons["fresh_with_room"] == seal["observation"]["fresh_quota"], "invalid freshness counts")
        out[str(q)] = dict(**seal, indices=expected, vs_control=compare(rows,"candidate","control"),
                           observation_availability=reasons)
    return dict(source=root.name, source_sha256=sha(p), registration=s["registration"], module=s["module"],
                seeding=s["seeding"], scope="qualification only; same cases for both budgets", arms=out)


def llada_opening(root):
    p = root/"compact-verified.json"
    s = load(p)
    rows = sorted(s["rows"], key=lambda r:r["index"])
    require([r["index"] for r in rows] == list(range(90)), "incomplete opening trial")
    for r in rows:
        packet, = root.glob(f"H*/q64-{r['index']:02d}.json")
        require(sha(packet) == r["raw_sha"], "opening packet drift")
        case = load(packet)
        x = case["actual"]
        require(x["index"] == r["index"] and case["stock_sha"] == r["stock_sha"] and
                all(x[k] == r["candidate"][k] for k in ("N","Q","F","correct","max_decoder_Q")) and
                x["F"] == len(x["trace"]) and x["Q"] == sum(len(e["absolute_positions"]) for e in x["trace"])
                and 0 < x["max_decoder_Q"] <= 64, "opening case drift")
    for name, ids in GROUPS.items():
        rs = [rows[i] for i in ids]
        seal = s["cohorts"][name]
        for a in ("candidate","cumulative"):
            v = metrics(rs,a,"Q")
            sealed_counts(v, seal[a],"pooled_TE")
            require(v["decoder_Q"] == seal[a]["Q"], "opening cost drift")
        diff = compare(rs, "candidate", "cumulative")
        require((diff["gained"],diff["lost"]) == (seal["gains"],seal["losses"]), "opening pair drift")
    return dict(source=root.name, source_sha256=sha(p), cumulative=s["cumulative"], cohorts=s["cohorts"])


def llada_feedback(root):
    plan = root/"plan.json"
    reg = load(plan)
    rows, sources = [], {}
    for lane, indices in reg["panel"].items():
        folder = root/lane
        seal = load(folder/"complete.json")
        rp = folder/"registration.json"
        require(seal["registration"] == sha(rp) and load(rp)["plan"] == sha(plan), "feedback plan drift")
        require(sorted(r["index"] for r in seal["rows"]) == sorted(indices), "incomplete lane")
        sources[lane] = sha(folder/"complete.json")
        for r in seal["rows"]:
            i = r["index"]
            f = folder/f"q16-{i:02}.json"
            require(sha(f) == r["raw_sha"], "LLaDA feedback digest drift")
            raw = load(f)
            require(raw["task"]["index"] == i, "LLaDA feedback identity drift")
            arms = {}
            for a in ("feedback","zero"):
                x = raw["arms"][a]["actual"]
                require(x["q"] == 16 and x["index"] == i and x["failure"] is None and
                        all(x[k] == r[a][k] for k in ("N","F","Q","correct")) and x["F"] == len(x["trace"]) and
                        x["Q"] == sum(len(e["absolute_positions"]) for e in x["trace"]) and
                        all(0 < e["actual_q"] == len(e["absolute_positions"]) <= 16 for e in x["trace"]),
                        "LLaDA feedback physical bill drift")
                v = x["row_visits"]
                pref = sum(len(e["prefix"]) for e in x["trace"])
                require(pref == v["prefix"], "wrong optional prefix Q")
                arms[a] = dict(**r[a], prefix_Q=pref, prefix_edits=v["prefix_edits"])
            rows.append(dict(index=i, **arms))
    require(len(rows) == 6 and len({r["index"] for r in rows}) == 6, "invalid LLaDA panel")
    costs = {a:dict(**metrics(rows,a,"Q"), optional_prefix_Q=sum(r[a]["prefix_Q"] for r in rows),
                    prefix_edits=sum(r[a]["prefix_edits"] for r in rows)) for a in ("zero","feedback")}
    return dict(source=root.name, registration=sha(plan), module=reg["modules"]["previous_mask_feedback"],
                lane_seals=sources, indices=sorted(r["index"] for r in rows), q=16, mask=reg["mask"],
                editing=reg["editing"], arms=costs, vs_zero=compare(rows,"feedback","zero"))


def _replay_carry(raw):
    from bdlm_serving.methods.t2t.active_coverage import ordinary_call
    from bdlm_serving.methods.t2t.previous_mask_feedback import MaskConfidence, PendingMaskFeedback
    from bdlm_serving.methods.t2t.unified_rows import Block

    def observation(x):
        if x is not None:
            return MaskConfidence(x["tick"], tuple(x["scope"]), x["count"], x["mean"])

    state = PendingMaskFeedback()
    accepted, resident = set(), set()
    origin, ordinal = len(raw["trace"]["encoder"][0][0]), 0
    counts = Counter()
    steps = raw["trace"]["steps"]
    for j, e in enumerate(steps):
        base = origin+256*ordinal
        scope = (ordinal,base)
        part, = e["parts"]
        require(e["tick"] == j and e["ordinal"] == ordinal, "carry tick or block mismatch")
        if str(j) in raw["policy"]:
            pol = raw["policy"][str(j)]
            masks = set(range(256))-accepted
            dirty = set(part["dirty_before"])
            warm = bool(len(resident) == 256 and masks and any(i < min(masks) for i in resident-dirty))
            law, source = state.select(raw["q"],256,len(dirty),tick=j,scope=scope,warm=warm)
            require(source == observation(pol["source"]) and [law.num,law.den] == pol["law"],
                    "carry source or quota mismatch")
            absolute = lambda s: {base+i for i in s}
            block = Block(base,256,absolute(masks),absolute(dirty),absolute(resident))
            dec = ordinary_call(raw["q"],256,[block],sampling_open=True,law=law,frontier_width=0,
                                separate_first_visits=True,resample_paid=True)
            require(list(dec.rows) == e["positions"] and list(dec.sampled) == e["sampled_absolute"] and
                    list(dec.optional_prefix) == pol["actual"] and list(dec.paid_dirty) == pol["paid"],
                    "carry projection, prefix, paid or sampling mismatch")
            counts["ordinary_decisions"] += 1
            counts["optional_prefix_Q"] += len(dec.optional_prefix)
            if source is not None and j-source.tick > 1:
                counts["bridged"] += 1
                counts["bridged_prefix_rows"] += len(dec.optional_prefix)
        if e["sampled_absolute"]:
            state.observed(observation(raw["observations"][str(j)]["obs"]),tick=j,scope=scope)
        if e["route"].startswith("verify") or e["encoded"] or j+1 == len(steps):
            state.invalidate(tick=j)
        resident.update(part["rows"])
        accepted.difference_update(part["revoked"])
        accepted.update(part["admitted"])
        if e["encoded"]:
            ordinal += 1
            resident.clear()
            accepted.clear()
    return counts


def gemma_carry(root):
    p = root/"carry-six.json"
    s, reg = load(p), load(root/"carry-registration.json")
    require(s["registration"] == sha(root/"carry-registration.json") and
            sha(root/"plan.json") == reg["code"]["plan.json"] and load(root/"plan.json") == reg["plan"] and
            s["parent"] == reg["strict_summary"], "carry plan drift")
    out = {}
    quarter_root = Path(load(root/"feedback-registration.json")["parent_root"])
    for q in (64,128):
        rows = [dict(v,index=v["case"]) for v in s["pairs"] if v["q"] == q]
        require(sorted(v["index"] for v in rows) == sorted(i for x in reg["schedule"].values() for i in x)
                and len({v["index"] for v in rows}) == 6, "missing paired carry case")
        replay = Counter()
        prefixes = {a:Counter() for a in ("carry","strict","quarter")}
        for row in rows:
            for a, f in (("carry",Path(row["packet"])), ("strict",Path(row["strict_packet"])),
                         ("quarter",quarter_root/row["quarter_packet"])):
                require(sha(f) == f.stem.split("-")[1], "paired feedback packet drift")
                raw = json.loads(gzip.decompress(f.read_bytes()))
                require(raw["kind"] == "case" and raw["index"] == row["index"] and raw["q"] == q and
                        raw["uuid"] == row["uuid"] and raw["identity"]["seed"] == row["seed"],
                        "invalid feedback receipt")
                if a == "carry":
                    require(raw["registration"] == s["registration"], "invalid carry registration")
                    replay.update(_replay_carry(raw))
                for e in raw["trace"]["steps"]:
                    for part in e["parts"]:
                        pref = set(part["prefix"])
                        for k in ("sampled","edited","revoked","input_changed"):
                            prefixes[a][k] += len(pref.intersection(part[k]))
        seal = s["arms"][str(q)]
        for a in ("carry","strict","quarter"):
            v = metrics(rows,a,"D_Q")
            sealed_counts(v,seal[a],"pooled_decoder_TE")
            require(v["decoder_Q"] == seal[a]["D_Q"] and prefixes[a]["sampled"] == seal[a]["optional_prefix_Q"],
                    "carry decoder/prefix Q drift")
        require(all(replay[k] == seal["lifecycle"][k] for k in ("bridged","bridged_prefix_rows"))
                and replay["optional_prefix_Q"] == seal["carry"]["optional_prefix_Q"], "carry replay exposure drift")
        out[str(q)] = dict(**seal,replay=replay,prefix_outcomes=prefixes,
                           vs={a:compare(rows,"carry",a) for a in ("strict","quarter")})
    return dict(source=root.name,source_sha256=sha(p),registration=s["registration"],parent=s["parent"],
                scope="qualification panel only; reference controls from same board per case",tiers=out)


def feedback90(root, *, model):
    """Reduce only a sealed 90-case extension. Retain original, added and nonpilot groups."""
    from agreement_fixed90_comparison import decompose, paired_intervals
    gemma = model.startswith("gemma")
    eighth = model == "gemma32"
    p = root/("summary.json" if gemma else "compact-verified.json")
    s = load(p)
    reg = root/("q32-registration.json" if eighth else "extension.json" if gemma else "plan.json")
    require(sha(reg) == s["registration" if gemma else "plan"], "extension digest mismatch")
    tiers = {}
    for q in ((32,) if eighth else (64,128) if gemma else (16,)):
        if eighth:
            qual = root/"q32-six.json"
            require(sha(qual) == s["pilot_sha256"], "pilot digest mismatch")
            pilot_result = load(qual)
            rows = [dict(v,eighth=v["parent"]) for v in s["pairs"].values()]
            sealed = {k:s[k] for k in GROUPS}
            sealed["six"] = pilot_result["six"]
            arms, qkey, tekey = ("carry","eighth"), "D_Q", "pooled_decoder_TE"
            pilot = sorted(int(i) for i in pilot_result["pairs"])
        elif gemma:
            rows = [v for v in s["receipts"].values() if v["q"] == q]
            sealed = s["tiers"][str(q)]
            arms, qkey, tekey = ("carry","quarter"), "D_Q", "pooled_decoder_TE"
            pilot = [r["index"] for r in rows if r["source_stage"] == "six"]
        else:
            rows = s["rows"]
            sealed = s["cohorts"]
            arms, qkey, tekey = ("feedback","zero"), "Q", "pooled_TE"
            pilot = load(reg)["six"]
        rows = sorted(rows, key=lambda r:r["index"])
        require([r["index"] for r in rows] == list(range(90)) and len(set(pilot)) == 6, "wrong cohort")
        stats, samples = {}, []
        for r in rows:
            i = r["index"]
            if gemma:
                f = Path(r["carry_packet"])
                require(sha(f) == f.stem.split("-")[1], "corrupt carry receipt")
                raw = json.loads(gzip.decompress(f.read_bytes()))
                require(raw["index"] == i and raw["q"] == q and raw["uuid"] == r["uuid"], "case drift")
                samples.append({"dataset":r["identity" if eighth else "task"]["dataset"],"index":i})
                stats[i] = _replay_carry(raw)
                for e in raw["trace"]["steps"]:
                    for part in e["parts"]:
                        for field in ("edited","revoked"):
                            stats[i][field] += len(set(part["prefix"]).intersection(part[field]))
            else:
                packet_root = root if r["stage"] != "six" else root.parent/"llada-q16-ordinary-feedback-h0h4-six-v1"
                f, = packet_root.glob(f"H*/q16-{i:02d}.json")
                require(sha(f) == r["raw_sha"], "corrupt feedback receipt")
                raw = load(f)["arms"]["feedback"]["actual"]
                samples.append({"dataset":raw["dataset"],"index":i})
                require(0 < raw["max_decoder_Q"] <= q and raw["F"] == len(raw["trace"]) and
                        raw["Q"] == sum(len(e["absolute_positions"]) for e in raw["trace"]), "feedback bill drift")
                stats[i] = Counter(optional_prefix_Q=raw["row_visits"]["prefix"],
                                   edited=raw["row_visits"]["prefix_edits"],
                                   revoked=sum(len(set(e["prefix"]) & set(e["revoked"])) for e in raw["trace"]))
                require(stats[i]["optional_prefix_Q"] == r["mechanism"]["stats"]["feedback"]["refresh_Q"] and
                        stats[i]["edited"] == r["mechanism"]["stats"]["feedback"]["refresh_t2t"],
                        "LLaDA edit attribution drift")
        groups = {}
        for label, ids in dict(GROUPS,six=pilot,rest84=sorted(set(range(90))-set(pilot))).items():
            sub = [rows[i] for i in sorted(ids)]
            costs = {a:metrics(sub,a,qkey) for a in arms}
            if label in sealed:
                for a,v in costs.items():
                    arm = "parent" if a == "eighth" else a
                    sealed_counts(v,sealed[label][arm],tekey)
                    require(v["decoder_Q"] == sealed[label][arm][qkey], "aggregate Q drift")
            changes = compare(sub,*arms)
            if label in sealed:
                z = sealed[label]
                paired = ((z["vs_quarter"]["gain"],z["vs_quarter"]["loss"])
                          if gemma and not eighth else (z["gains"],z["losses"]))
                require((changes["gained"],changes["lost"]) == paired, "correctness pairing drift")
            counts = Counter()
            for i in ids:
                counts.update(stats[i])
            d = [decompose(r[arms[1]],r[arms[0]]) for r in sub]
            length, forwards = [sum(values)/len(d) for values in zip(*d)]
            require(abs(length+forwards-costs[arms[0]]["macro_TPF"]+costs[arms[1]]["macro_TPF"]) < 1e-10,
                    "paired TPF decomposition drift")
            groups[label] = dict(arms=costs,paired=changes,mechanism=counts,
                                 tpf_delta_from_N=length,tpf_delta_from_F=forwards)
        mapping = {r["index"]:{k:dict(r[a],Q=r[a][qkey]) for k,a in zip(("apply","stock"),arms)}
                   for r in rows}
        groups["all90"]["paired_intervals"] = paired_intervals(mapping,samples)
        tiers[str(q)] = groups
    return dict(source=root.name,source_sha256=sha(p),registration=sha(reg),tiers=tiers)


def first_feedback_fork(carry, fixed):
    """Compare observed decisions only while both runs still have the same history."""
    for k in ("q", "index", "input_sha256", "identity", "uuid", "lane"):
        require(carry[k] == fixed[k], f"unmatched {k}")
    a, b = [r["trace"]["steps"] for r in (carry, fixed)]
    accepted = set()
    for j, (x, y) in enumerate(zip(a, b)):
        p, = x["parts"]
        z, = y["parts"]
        require(x["tick"] == y["tick"] == j, "unmatched tick")
        for k in ("ordinal", "head_mask_before", "head_initialized_before", "dirty_before_absolute"):
            require(x[k] == y[k], f"pre-decision mismatch {k}")
        sx, sy = [set(t["sampled"]) for t in (p, z)]
        if (x["positions"], sx, p["prefix"]) != (y["positions"], sy, z["prefix"]):
            pol = carry["policy"][str(j)]
            src = pol["source"]
            def counts(part, sampled):
                pref = set(part["prefix"])
                require(pref <= accepted and set(part["admitted"]) <= sampled-accepted,
                        "sample state mismatch")
                return dict(prefix=len(pref), sampled_mask=len(sampled-accepted),
                            admitted=len(part["admitted"]), prefix_edits=len(pref & set(part["edited"])),
                            prefix_revokes=len(pref & set(part["revoked"])))
            return dict(tick=j, ordinal=x["ordinal"], masks=x["head_mask_before"], room=pol["room"],
                        confidence=src["mean"] if src else None,
                        signal_age=j-src["tick"] if src else None,
                        carry=counts(p,sx), quarter=counts(z,sy))
        # Confidence and requested quota may already differ; model inputs, actual
        # samples, and token decisions must not differ before the physical fork.
        require(x == y and carry["consumes"].get(str(j)) == fixed["consumes"].get(str(j)),
                f"earlier nonselection divergence: case {carry['index']} tick {j}")
        accepted.difference_update(p["revoked"])
        accepted.update(p["admitted"])
        if x["encoded"]:
            accepted.clear()
    require(len(a) == len(b) and carry["out"] == fixed["out"], "unexplained no-fork mismatch")
    return None


def feedback_forks(root):
    s = load(root/"summary.json")
    require(sha(root/"extension.json") == s["registration"], "extension digest mismatch")
    tiers = {}
    for q in (64, 128):
        groups = {k: Counter() for k in ("gained","lost","unchanged")}
        changed = []
        for i in range(90):
            v = s["receipts"][f"{i}/{q}"]
            raw = []
            for k in ("carry","quarter"):
                f = Path(v[k+"_packet"])
                require(sha(f) == f.stem.split("-")[1], "unverified case")
                r = json.loads(gzip.decompress(f.read_bytes()))
                require((r["index"],r["q"],r["out"]["correct"],r["out"]["F"]) ==
                        (i,q,v[k]["correct"],v[k]["F"]), "incorrect receipt mapping")
                raw.append(r)
            fork = first_feedback_fork(*raw)
            delta = int(v["carry"]["correct"])-int(v["quarter"]["correct"])
            g = groups[{1:"gained",0:"unchanged",-1:"lost"}[delta]]
            g["cases"] += 1
            if fork:
                d = fork["carry"]["prefix"]-fork["quarter"]["prefix"]
                g["more_prefix" if d>0 else "less_prefix" if d<0 else "equal_prefix"] += 1
                g["missing_signal"] += fork["confidence"] is None
                g["fewer_sampled_masks"] += fork["carry"]["sampled_mask"] < fork["quarter"]["sampled_mask"]
            else:
                g["no_fork"] += 1
            if delta:
                require(fork is not None, "outcome changed without physical change")
                changed.append(dict(index=i,correct_delta=delta,delta_F=v["carry"]["F"]-v["quarter"]["F"],
                                    delta_N=v["carry"]["N"]-v["quarter"]["N"],first_fork=fork))
        tiers[str(q)] = dict(by_quality=groups,outcome_changes=changed)
    return dict(source_sha256=sha(root/"summary.json"),tiers=tiers)


def fixed_gemma(root, edge_root=None):
    """Join the new same-board zero pairs to three historical sealed dose grids."""
    path = root/"summary.json"
    seal, reg = load(path), load(root/"registration.json")
    require(seal["physical_verified"] and seal["registration"] == sha(root/"registration.json")
            and set(seal["pairs"]) == {f"{i}/{q}" for i in range(90) for q in (32,64,128)}
            and seal["parent_summary_sha"] == reg["parent_summary_sha"] ==
            sha(Path(reg["parent_root"])/"summary.json"), "incomplete zero study or parent drift")
    out = {}
    if edge_root:
        ext, extreg = load(edge_root/"summary.json"), load(edge_root/"registration.json")
        require(ext["physical_verified"] and ext["registration"] == sha(edge_root/"registration.json")
                and extreg["zero_summary_sha"] == sha(path) and
                ext["parent_summary_sha"] == seal["parent_summary_sha"] and extreg["tiers"] == [64,128] and
                set(ext["pairs"]) == {f"{i}/{q}" for q in extreg["tiers"] for i in range(90)},
                "different grid or missing neighbor")
    for q in (32,64,128):
        old_path = Path(reg["existing_grids"][str(q)]["path"])
        old = load(old_path)
        require(sha(old_path) == reg["existing_grids"][str(q)]["sha256"] and old["physical_verified"]
                and set(map(int,old["rows"])) == set(range(90))
                and sha(old_path.parent/"registration.json") == old["registration_sha256"],
                "historical grid changed")
        registered = load(old_path.parent/"registration.json")
        anchor = "1/8" if q == 32 else "1/4"
        require(registered["q"] == q and old.get("q",q) == q and old.get("anchor", "1/4") == anchor and reg["arms"][str(q)] ==
                dict(r=[0,1],parent=[1,8 if q == 32 else 4],close=q!=32)
                and registered["closing_enabled"] == (q != 32), "different ratio or close rule")
        rows, exact_tapes = [], 0
        for i in range(90):
            v, h = seal["pairs"][f"{i}/{q}"], old["rows"][str(i)]
            reference = registered["refs"][str(i)]["anchor"]
            values = []
            for p in (root/v["packet"],Path(v["parent_packet"])):
                require(sha(p) == p.name[4:-3], f"corrupt {i}/{q} packet")
                values.append(json.loads(gzip.decompress(p.read_bytes())))
            new, parent = values
            require(v["index"] == i and v["q"] == q and h["index"] == i and h["anchor_exact"] and
                    new["identity"] == parent["identity"] == v["identity"] == h["identity"] and
                    new["lane"] == parent["lane"] == v["lane"] and new["uuid"] == parent["uuid"] == v["uuid"]
                    and new["input_sha256"] == parent["input_sha256"] == reference["input_sha256"] == v["input_sha256"]
                    and reference["output_ids"] == parent["out"]["output_ids"]
                    and all(parent["out"][k] == reference[k] == u for k,u in h["metrics"][anchor].items()),
                    f"unmatched anchor or task: {i}/{q}")
            exact_tapes += parent["out"]["tape"] == reference["tape"]
            o, tr = new["out"], new["trace"]
            z = dict(N=o["N"], F=o["F"], decoder_Q=o["decoder_Q"], correct=o["correct"])
            require(z["decoder_Q"] == sum(map(len,tr["positions"])) == v["candidate"]["D_Q"] and
                    len(tr["positions"]) == o["decoder_F"] and o["decoder_F"]+o["encoder_F"] == o["F"] and
                    v["candidate"]["optional_prefix_Q"] == 0 and all(0<len(p)<=q for p in tr["positions"]) and
                    all(v["candidate"][k] == z[k] for k in ("N","F","correct")), f"direct zero bill: {i}/{q}")
            row = dict(index=i, **{"0":z}, **h["metrics"])
            if edge_root and q in extreg["tiers"]:
                w = ext["pairs"][f"{i}/{q}"]
                ep = edge_root/w["packet"]
                require(extreg["arms"][str(q)] == dict(close=True,parent=[1,4],r=[5,16])
                        and all(w[k]==v[k] for k in ("index","q","lane","uuid","parent_packet","input_sha256","identity"))
                        and sha(ep) == ep.name[4:-3], "edge not paired to the zero grid")
                e = json.loads(gzip.decompress(ep.read_bytes()))
                require(e["law"]==[5,16] and w["candidate"]["optional_prefix_Q"]==w["replay"]["prefix_Q"] and
                        e["out"]["decoder_Q"] == sum(map(len,e["trace"]["positions"])) == w["candidate"]["D_Q"]
                        and all(0<len(p)<=q for p in e["trace"]["positions"]) and
                        e["out"]["F"] == w["candidate"]["F"] == e["out"]["decoder_F"] + e["out"]["encoder_F"] and
                        all(e["out"][k]==w["candidate"][k] for k in ("N","correct")), "edge bill drift")
                row["5/16"] = {k:e["out"][k] for k in z}
                prefix = Counter()
                for ev in e["trace"]["steps"]:
                    part, = ev["parts"]
                    seats = set(part["prefix"])
                    require(seats <= set(part["rows"]) and not seats.intersection(part["dirty_before"]),
                            "optional seats overlap mandatory or unprojected rows")
                    prefix.update(optional_Q=len(seats), optional_T2T=len(seats.intersection(part["edited"])),
                                  optional_revoked=len(seats.intersection(part["revoked"])))
                require(prefix["optional_Q"] == w["candidate"]["optional_prefix_Q"], "edge prefix dose drift")
                row["edge_roles"] = prefix
            rows.append(row)
        ratios = ("0","1/8","3/16","1/4")
        if edge_root and q in extreg["tiers"]:
            ratios += ("5/16",)
        groups = {}
        for label, ii in GROUPS.items():
            sub = [rows[i] for i in ii]
            scores = {a:metrics(sub,a,"decoder_Q") for a in ratios}
            for a in ("1/8","3/16","1/4"):
                sealed_counts(scores[a],old["groups"][label][a],"pooled_TE")
            sealed_counts(scores["0"],seal["arms"][str(q)][label]["candidate"],"pooled_decoder_TE")
            paired = {a:compare(sub,a,"0") for a in ratios[1:]}
            zero = seal["arms"][str(q)][label]
            require(paired[anchor] == {"gained":zero["losses"],"lost":zero["gains"]}, "anchor pairing drift")
            groups[label] = dict(arms=scores,vs_zero=paired,
                                 tpf_accounting_vs_zero={a:tpf_accounting(sub,a,"0") for a in ratios[1:]})
            if "5/16" in ratios:
                other = ext["arms"][str(q)][label]
                sealed_counts(scores["5/16"],other["candidate"],"pooled_decoder_TE")
                changes = compare(sub,"5/16",anchor)
                require(changes == dict(gained=other["gains"],lost=other["losses"]), "neighbor pair drift")
                groups[label]["neighbor_vs_quarter"] = changes
                groups[label]["neighbor_roles"] = {
                    k:sum(r["edge_roles"][k] for r in sub) for k in ("optional_Q","optional_T2T","optional_revoked")}
        out[str(q)] = dict(cohorts=groups,positive_grid=old_path.parent.name,positive_sha256=sha(old_path),
                           same_board_zero_vs=anchor,anchor_equal_output_and_bill=90,anchor_equal_tape=exact_tapes)
    result = dict(model="gemma", source=root.name, source_sha256=sha(path), registration=seal["registration"],tiers=out)
    if edge_root:
        result.update(neighbor=edge_root.name,neighbor_sha256=sha(edge_root/"summary.json"))
    return result


def fixed_llada(root):
    """Accept either H0/H4's Q16 paired seal or A0/A2's two fresh triplet grids."""
    plan_file = root/"plan.json"
    plan = load(plan_file)
    standard = {"zero":[0,1],"eighth":[1,8],"quarter":[1,4]}
    edge = plan["arms"] == {"zero":[0,1],"sixteenth":[1,16]}
    named = {k:str(Fraction(*v)) for k,v in plan["arms"].items()}
    require(plan["mask"] == plan["t2t"] == .5 and plan["block"] == 32 and plan["cap"] == 2048 and
            (plan["arms"] == standard or edge), "LLaDA protocol drift")
    fresh = "lanes" in plan
    path = root/("verified90.json" if fresh else "compact-verified.json")
    seal = load(path)
    require(sha(plan_file) == seal["plan"], "plan does not match seal")
    parent_rows = {}
    if edge:
        parent_path = root.parent/"llada-q16-ordinary-fixed-prefix-h0h4-grid90-v1"/"compact-verified.json"
        require(sha(parent_path) == plan["grid"], "unverified Q16 parent")
        parent_rows = {r["index"]:r for r in load(parent_path)["rows"]}
        require(set(parent_rows) == set(range(90)), "incomplete Q16 parent")
    if fresh:
        require({a[0] for a in plan["lanes"].values()} == {4,8} and
                set(seal["lanes"]) == set(plan["lanes"]), "not both small budgets")
        shards = {}
        for lane, sub in seal["lanes"].items():
            q, gpu = plan["lanes"][lane]
            require(sub["gpu"] == gpu and sub["q"] == q, "wrong lane")
            shards[q] = sub
    else:
        require(plan["offer"] == plan["frontier_width"] == 16 and set(seal["handoff"]) == {"H0","H4"},
                "not the split Q16 study")
        shards = {16:seal}
    tiers = {}
    for q, tier in sorted(shards.items()):
        rows = sorted(tier["rows"],key=lambda r:r["index"])
        require([r["index"] for r in rows] == list(range(90)), "missing or duplicate LLaDA case")
        for r in rows:
            i = r["index"]
            require(set(r["arms"]) == set(named), "incomplete LLaDA triplet")
            if fresh:
                lane = r["lane"]
                p = root/"attempts"/"02"/lane/f"raw-{i:02}.json"
                require(r["gpu"] == tier["gpu"] and r["pid"] == tier["pid"] and r["q"] == q,
                        "unmatched small-budget worker")
            else:
                lane, = (name for name,h in seal["handoff"].items() if h["holder"]["gpu_uuid"] == r["gpu"])
                p = root/lane/f"q16-{i:02}.json"
                require(r["zero_fresh"] == (not edge and i in plan["panel"]), "misidentified zero replay")
                if edge:
                    old = parent_rows[i]
                    require(r["gpu"] == old["gpu"] and r["arms"]["zero"] == old["arms"]["zero"] and
                            r["zero_sha"] in (old["zero_sha"],old["raw_sha"]),
                            f"Q16 case {i}: mismatched shared zero control")
            require(sha(p) == r["raw_sha"], "unverified LLaDA case evidence")
            for name,a in r["arms"].items():
                require(0 < a["max_decoder_Q"] <= q and 0 < a["Q"] <= a["F"]*q and
                        0 <= a["refresh_t2t"]+a["refresh_revoked"] <= a["refresh_Q"] <= a["Q"] and
                        (name != "zero" or a["refresh_Q"] == 0), "inconsistent LLaDA effort bill")
        groups = {}
        for label,indices in GROUPS.items():
            selected = [rows[i] for i in indices]
            metrics_by_arm, vs, roles = {}, {}, {}
            sealed = tier["cohorts"][label]
            for name,a in named.items():
                record = metrics([r["arms"] for r in selected],name,"Q")
                sealed_counts(record,sealed[name],"pooled_TE")
                require(record["decoder_Q"] == sealed[name]["Q"], "wrong decoder denominator")
                metrics_by_arm[a] = record
                roles[a] = {k:sum(r["arms"][name][k] for r in selected) for k in (
                    "refresh_Q","refresh_calls","refresh_t2t","refresh_revoked","mask_sampled","mask_admitted")}
                roles[a]["failures"] = [r["index"] for r in selected if r["arms"][name]["failure"]]
                if name == "zero":
                    continue
                vs[a] = compare([dict(index=r["index"],**r["arms"]) for r in selected],name,"zero")
                require(vs[a] == {"gained":sealed[name]["gains"],"lost":sealed[name]["losses"]},
                        "paired LLaDA correctness drift")
                firsts = [r["pairs"][name]["first"] for r in selected if r["pairs"][name]["first"] is not None]
                roles[a].update(exposed=len(firsts),same_output_ids=sum(r["pairs"][name]["same_ids"] for r in selected),
                                first_added=sum(len(f["added"]) for f in firsts),
                                first_displaced_mask=sum(len(f["removed_masks"]) for f in firsts))
            groups[label] = dict(arms=metrics_by_arm,vs_zero=vs,role_counts=roles,tpf_accounting_vs_zero={
                a:tpf_accounting([r["arms"] for r in selected],k,"zero") for k,a in named.items() if k!="zero"})
        tiers[str(q)] = dict(cohorts=groups,fresh_zero=90 if fresh else sum(r["zero_fresh"] for r in rows))
    return dict(model="llada21",source=root.name,source_sha256=sha(path),registration=seal["plan"],tiers=tiers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    trials = {"llada":llada, "gemma_rng":gemma_rng, "gemma_dense":gemma_dense,
              "gemma_feedback":gemma_feedback, "llada_opening":llada_opening, "llada_feedback":llada_feedback,
              "gemma_carry":gemma_carry,"gemma_feedback90":lambda r:feedback90(r,model="gemma"),
              "llada_feedback90":lambda r:feedback90(r,model="llada"),"gemma_feedback_forks":feedback_forks,
              "gemma_q32_feedback90":lambda r:feedback90(r,model="gemma32"), "gemma_fixed_shares":fixed_gemma,
              "llada_fixed_shares":fixed_llada}
    p.add_argument("trial", choices=trials)
    p.add_argument("root", type=Path)
    p.add_argument("--neighbor",type=Path,help="Include the sealed Gemma 5/16 grid paired to this zero study")
    args = p.parse_args()
    if args.neighbor and args.trial != "gemma_fixed_shares":
        p.error("--neighbor only applies to gemma_fixed_shares")
    print(json.dumps(fixed_gemma(args.root,args.neighbor) if args.neighbor else trials[args.trial](args.root), indent=2))

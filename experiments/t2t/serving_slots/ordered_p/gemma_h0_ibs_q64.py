"""Reuse the measured H0 capped IBS Q64 ledger; no CUDA or inference."""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from bdlm_serving.evaluation import frozen90
from bdlm_serving.runtime.optimus_limits import validate_trace
from experiments.t2t.serving_slots.external_report import check_first_cut

if __package__:
    from .gemma_ordinary_factor_receipt import read as verify_ordered
else:
    from gemma_ordinary_factor_receipt import read as verify_ordered

BASE = Path("/data1/project_data/gx-erqw-20261123")
RUNTIME = BASE / "runtime"
OLD = RUNTIME / "t2t-native-1125"
DATA = OLD / "prefix90"
IBS = DATA / "gemma-fixed-caps-q32q64-v1"
UNCAPPED = DATA / "gemma-optimus-primary90"
ORDERED = BASE / "results/gemma_q32_closing_h.orderedpay64.AgX5oNlc"
GPU = "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb"
POLICY = "ibs_cap_64"
Q, BLOCK = 64, 256
PHASES = ("ordinary_sample", "ordinary_no_sample", "close", "encoder")
IDENTITY = ("index", "dataset", "task_id", "seed")
PINS = {
    OLD / "launch_prefix90.py": "ba80a293773326950738fd0d4ca0a8a04e6df4b86c6e9a7265bd2ba3a92e6e59",
    DATA / (IBS.name + ".log"): "4735a66a03d805a98a50fb1007876b8e0e3f283947235fb8a8c68a58ced1d453",
    DATA / "samples.json": "bc9e457ddebd1eb0062c495f13f31cfc86b18e3cebbd90c3da08674f7ab65aed",
    DATA / "fixed-family-reference-case-ledger-v1.json": "ff9caccbf776416f0237ddcc73af774fbe567c57929b359583f70fba128d64ce",
    IBS / "run.json": "c390d5e7c02ecc608592448e19cb9ab8d2125241be38d1ee59cd728716277855",
    IBS / "protected-complete.json": "22cd2149c6f4154a4169917e16e8e4e9335b59b23e2ad37f9a80bd79924b2f18",
    IBS / "qualified-logits.json": "228fc69735c909e25c9cab283764b7765db4ac975c718ccb2f980484f5b2ac47",
    IBS / f"complete-{POLICY}.json": "ef82053b6cf2eb5d606fcce4b6b052082053947ce5b53902f7039fc827b03825",
    UNCAPPED / "complete-ibs_64.json": "b9dbff9e759c043ec89a070c40d6e939711614d64e474e14f690c71fbdac65b7",
    RUNTIME / "t2t-experiments/bdlm_serving/runtime/diffusiongemma_optimus.py": "a09d04477361cb2a260dac85ce2195c0bfee9218306b7cfb96d7ddf4f1dba9af",
    RUNTIME / "t2t-experiments/bdlm_serving/runtime/optimus_limits.py": "842f078e06b5f79b336165b060d1212e947e01182e167379a1d1dbb9f62b5376",
}


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def spend(work, phase, calls, rows):
    need(calls <= rows and rows <= (BLOCK if phase == "encoder" else Q) * calls,
         f"impossible phase width: {phase}")
    need(phase != "encoder" or rows == BLOCK * calls, "wrong encoder width")
    work[phase + "_F"] += calls
    work[phase + "_Q"] += rows


def count_paid_admission(events, phase, n):
    events["admissions_paid"] += n
    if phase == "ordinary_no_sample":
        events["admissions_paid_in_ordinary_no_sample"] += n


def ibs_work(row):
    """Reconstruct only the monotone IBS state and actual pay-on-next-call rows."""
    validate_trace(row)
    need(row["policy"] == POLICY and row["status"] == "success", "not capped stock IBS")
    work, events, binds = Counter(), Counter(), Counter()
    events["admissions_paid_in_ordinary_no_sample"] = 0
    head, accepted, dirty, step = -1, set(), set(), 0
    trace = iter(row["trace"])
    prefix = row["events"][0]
    need(prefix[0] == "encoder" and prefix[1] > 0, "missing prefill")
    for tag, width in row["events"][1:]:
        if tag == "encoder":
            need(width == BLOCK and len(accepted) == BLOCK and not dirty
                 and work["encoder_F"] == head, "encoder before completion or repeated")
            spend(work, "encoder", 1, width)
            continue
        s = next(trace)
        if s["block"] != head:
            need((head == -1 or (len(accepted) == BLOCK and not dirty))
                 and s["block"] == head + 1 == work["encoder_F"], "invalid block transition")
            head, accepted, dirty, step = s["block"], set(), set(), 0
        picks, admits = set(s["positions"]), set(s["admitted"])
        sample = picks - accepted
        need(s["step"] == step and dirty <= picks and admits <= sample and
             bool(admits) == bool(sample) and not s["cross"], "IBS monotone/next-payment mismatch")
        phase = ("ordinary_sample" if sample else
                 "close" if len(accepted) == BLOCK else "ordinary_no_sample")
        spend(work, phase, 1, width)
        events["sampled_rows"] += len(sample)
        count_paid_admission(events, phase, len(dirty))
        events["admissions"] += len(admits)
        if s["proposed_q"] > Q:
            need(width == Q, "binding cap did not fill offer")
            binds["calls"] += 1
            binds["proposed_rows_removed"] += s["proposed_q"] - width
        accepted |= admits
        dirty = admits
        step += 1
    need(next(trace, None) is None and len(accepted) == BLOCK and not dirty
         and work["encoder_F"] == head and events["admissions"] == events["admissions_paid"]
         == (head + 1) * BLOCK, "incomplete IBS canvas or admissions ledger")
    # This pinned implementation writes only unresolved positions.
    events.update({"accepted_id_edits_paid": 0, "revocations_paid": 0})
    return work, events, binds


def ordered_work(row):
    work, events = Counter(), Counter()
    counts, bill = row["counts"], row["bill"]
    events["sampled_rows"] = 0
    events["admissions_paid_in_ordinary_no_sample"] = 0
    labels = {"edit": "accepted_id_edits_paid", "revoke": "revocations_paid"}
    for phase in {k.rsplit("/", 1)[0] for k in counts if k.count("/") == 2}:
        f, q, samples, ticks = (counts[f"{phase}/{k}"] for k in ("F", "Q", "sampled_Q", "clock"))
        family, route = phase.split("/")
        if family in ("cold", "warm"):
            need(route in ("sparse", "drain") and ticks == (f if route == "sparse" else 0),
                 f"mixed sampler clock: {phase}")
            bucket = "ordinary_sample" if ticks else "ordinary_no_sample"
        else:
            need(family in ("closing_drain", "verify", "fused_close") and ticks == 0,
                 f"unrecognized close route: {phase}")
            bucket = "close"
        need(ticks <= samples <= q and bool(samples) == bool(ticks), "bad ordered sampled rows")
        spend(work, bucket, f, q)
        events["sampled_rows"] += samples
        count_paid_admission(events, bucket, counts.get(f"{phase}/paid/admit/Q", 0))
        for cause, label in labels.items():
            events[label] += counts.get(f"{phase}/paid/{cause}/Q", 0)
    spend(work, "encoder", bill["encoder_F"], bill["encoder_Q"])
    # The pinned observer forbids unpaid debt at each encoder and terminal boundary.
    events["admissions"] = events["admissions_paid"]
    return work, events


def pair(index, ordered, ibs, ibs_sha, uncapped_sha, cap):
    """Symmetric within-request decomposition avoids choosing one arm's F or N."""
    no, ni, fo, fi = ordered["N"], ibs["N"], ordered["F"], ibs["F"]
    length = (no - ni) * (1 / fo + 1 / fi) / 2
    forwards = (1 / fo - 1 / fi) * (no + ni) / 2
    return dict(index=index, ordered=ordered, ibs=ibs, ibs_sha256=ibs_sha,
                uncapped_sha256=uncapped_sha, cap=dict(cap),
                delta={k: ordered[k] - ibs[k] for k in ("N", "F", "decoder_Q", "total_Q")},
                TPF_delta=dict(delivered_N=length, forwards=forwards))


def arm(bill, work, events):
    for k, expected in (("F", bill["decoder_F"]), ("Q", bill["decoder_Q"])):
        need(sum(work[p + "_" + k] for p in PHASES[:-1]) == expected,
             f"decoder {k} does not reconcile")
    need(bill["F"] == bill["decoder_F"] + work["encoder_F"], "forward total does not reconcile")
    return dict(bill, total_Q=bill["decoder_Q"] + work["encoder_Q"],
                work={p + "_" + k: work[p + "_" + k] for p in PHASES for k in ("F", "Q")},
                common_events=dict(events))


def summarize(rows):
    result = dict(cases=len(rows))
    for name in ("ordered", "ibs"):
        arms = [p[name] for p in rows]
        totals = {k: sum(a[k] for a in arms)
                  for k in ("correct", "N", "F", "decoder_F", "decoder_Q", "total_Q")}
        totals.update(macro_TPF=mean(a["N"] / a["F"] for a in arms),
                      decoder_TE=totals["N"] / totals["decoder_Q"],
                      terminal=dict(Counter(a["terminal"] for a in arms)))
        for group in ("work", "common_events"):
            totals[group] = {k: sum(a[group][k] for a in arms) for k in arms[0][group]}
        result[name] = totals
    o, i = result["ordered"], result["ibs"]
    result["ordered_minus_ibs"] = {k: o[k] - i[k] for k in ("N", "F", "decoder_Q", "total_Q", "macro_TPF")}
    result["ordered_minus_ibs"]["work"] = {k: o["work"][k] - i["work"][k] for k in o["work"]}
    result["TPF_delta_parts"] = {k: mean(p["TPF_delta"][k] for p in rows)
                                 for k in ("delivered_N", "forwards")}
    result["correctness_pairs"] = dict(both=sum(p["ordered"]["correct"] and p["ibs"]["correct"] for p in rows),
        ordered_only=sum(p["ordered"]["correct"] and not p["ibs"]["correct"] for p in rows),
        ibs_only=sum(p["ibs"]["correct"] and not p["ordered"]["correct"] for p in rows),
        neither=sum(not p["ibs"]["correct"] and not p["ordered"]["correct"] for p in rows))
    result["hard_cap"] = dict(binding_cases=sum(p["cap"].get("calls", 0) > 0 for p in rows),
                             binding_calls=sum(p["cap"].get("calls", 0) for p in rows),
                             proposed_rows_removed=sum(p["cap"].get("proposed_rows_removed", 0) for p in rows),
                             max_executed_decoder_width=max(p["cap"]["max_width"] for p in rows),
                             max_uncapped_decoder_width=max(p["cap"]["uncapped_max_width"] for p in rows))
    return result


def run(historical_index):
    evidence = {p: p.read_bytes() for p in PINS}
    for p, raw in evidence.items():
        need(digest(raw) == PINS[p], f"sealed input drift: {p}")
    json_at = lambda p: json.loads(evidence[p])
    log_head, marker, log_end = evidence[DATA / (IBS.name + ".log")].rpartition(b"\n[\n")
    restored, = json.loads(b"[\n" + log_end)
    protected = json_at(IBS / "protected-complete.json")
    need(marker and restored["gpu"] == protected["gpu"] == 0 and
         restored["instance"]["gpu_uuid"] == restored["gpu_status"]["uuid"] == GPU
         and restored["running"] and protected["holder_restored"] and protected["run"] == IBS.name
         and protected["requests"] == 90 and protected["status"] == "complete"
         and log_head.count(b"\nibs_cap_64 ") == 90
         and b"fully on GPU" in log_head, "not the protected H0 IBS execution")
    meta = json_at(IBS / "run.json")
    need(meta["hard_q_cap"] and [Q] in meta["capped_plans"] and POLICY in meta["policies"]
         and meta["samples_sha256"] == protected["samples_sha256"] == PINS[DATA / "samples.json"]
         and meta["cap_clock"] == "all_decoder_forwards_request_local" and meta["cap_excludes"] == "encoder"
         and json_at(IBS / f"complete-{POLICY}.json") == dict(policy=POLICY, requests=90),
         "not a complete physical hard-Q64 control")
    tasks = frozen90.load_tasks(DATA / "samples.json")
    checked = verify_ordered(ORDERED, "h0-worker-complete")
    panel = json.loads((ORDERED / "H0/panel-compact.json").read_bytes())
    reg = panel["registration"]
    ledger = json_at(DATA / "fixed-family-reference-case-ledger-v1.json")
    scored = ledger["arms"]["gemma:" + POLICY]["items"]
    index_raw = historical_index.read_bytes()
    prior_rows = [x for x in json.loads(index_raw)["cases"] if x["q"] == Q]
    prior = {x["index"]: x for x in prior_rows}
    need(len(prior_rows) == len(prior) == 90 and sorted(prior) == list(range(90)) and
         ledger["samples"] == reg["samples"] == meta["samples_sha256"]
         and ledger["scorer"] == reg["scorer"] and reg["gpu"] == GPU
         and reg["backend"] == [meta["attention"], meta["experts"], meta["dtype"]]
         and (reg["torch"], reg["transformers"], reg["cap"]) == (meta["torch"], meta["transformers"], meta["cap"]),
         "different frozen panel/scorer/device/backend")
    registered = {c["index"]: c for c in reg["cases"]}
    pairs = []
    for j, (task, ref, live) in enumerate(zip(tasks, scored, panel["rows"], strict=True)):
        registration = frozen90.register(task)
        raw = (IBS / f"{j:02d}-{POLICY}.json").read_bytes()
        uncapped_raw = (UNCAPPED / f"{j:02d}-ibs_64.json").read_bytes()
        old, uncapped = json.loads(raw), json.loads(uncapped_raw)
        need(all(all(row[k] == registration[k] for k in IDENTITY)
                 for row in (old, uncapped, ref, registered[j])) and live["index"] == j and
             all(registered[j][k] == v for k, v in registration.items())
             and digest(raw) == prior[j]["ibs_receipt_sha256"], f"frozen case mismatch {j}")
        check_first_cut(uncapped, old, Q)
        iw, ie, binds = ibs_work(old)
        dec_q = sum(iw[p + "_Q"] for p in PHASES[:-1])
        need((ref["N"], ref["F"], ref["Q"]) ==
             (old["output_tokens"], old["generation_forwards"], old["generation_query_rows"])
             and ref["Q"] == dec_q + iw["encoder_Q"] and old["eos"] != old["truncated"]
             and prior[j]["IBS"] == {**{k: ref[k] for k in ("correct", "N", "F", "Q")}, "decoder_Q": dec_q},
             f"IBS score/bill drift {j}")
        ib = dict(correct=ref["correct"], N=ref["N"], F=ref["F"], decoder_Q=dec_q,
                  decoder_F=ref["F"] - iw["encoder_F"], terminal="eos" if old["eos"] else "cap")
        ob = {k: live["bill"][k] for k in ib}
        ow, oe = ordered_work(live)
        binds.update({"max_width": old["max_decoder_q"], "uncapped_max_width": uncapped["max_decoder_q"]})
        receipt = pair(j, arm(ob, ow, oe), arm(ib, iw, ie), digest(raw), digest(uncapped_raw), binds)
        pairs.append(dict(receipt, identity=registration))
    cohorts = {k: summarize(v) for k, v in (("all90", pairs), ("original30", pairs[:30]), ("new60", pairs[30:]))}
    need(cohorts["all90"]["hard_cap"]["binding_calls"] > 0, "cap never physically bound")
    return dict(protocol="gemma-h0-ibs-q64-attribution-v1", gpu=GPU,
                scope="measured historical H0 trajectories; same frozen requests/seeds; not a single-factor ablation",
                source_sha256=digest(Path(__file__).read_bytes()), historical_index_sha256=digest(index_raw),
                inputs_sha256={str(p): v for p, v in PINS.items()},
                ordered_source_manifest_sha256=checked["source_manifest_sha256"],
                ordered_panel_sha256=checked["panel_receipt_sha256"], ordered_exits=checked["exits"],
                cohorts=cohorts, pairs=pairs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("historical_index", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.historical_index), sort_keys=True, separators=(",", ":"), allow_nan=False))

"""Audit fixed-offer paid-row sampling and join the archived same-panel IBS."""
import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean


def check(flag, message):
    if not flag:
        raise ValueError(message)


def compact(merged, history):
    check(merged["status"] == "complete", "unsealed run")
    pairs = merged["pairs"]
    check([p["index"] for p in pairs] == list(range(90)), "panel mismatch")
    check(len({p["control"]["task_id"] for p in pairs}) == 90, "duplicate task")
    q = pairs[0]["control"]["offer"]
    check(q in (32, 64, 128), "unregistered budget")
    for p in pairs:
        a, b = (p[k] for k in ("control", "treatment"))
        check(all(a[k] == b[k] for k in ("index", "seed", "dataset", "task_id", "prompt_sha256")),
              "unpaired requests")
        check(a["index"] == p["index"] and p["extra_Q"] == 0, "wrong index or additional seats")
        for r in (a, b):
            check(r["offer"] == q and 0 < r["max_decoder_Q"] <= q and
                  r["F"] == r["decoder_F"] + r["encoder_F"] and r["F"] > 0
                  and r["decoder_Q"] > 0, "invalid generation bill")
    groups = {}
    screen = {7, 13, 25, 33, 55, 71}
    for cohort, key, hk, rows in (
            ("full", "all90", "full90", pairs), ("original30", "original30", "original30", pairs[:30]),
            ("new60", "new60", "new60", pairs[30:]),
            ("external84", "confirm84", "confirm84", [p for p in pairs if p["index"] not in screen]),
            ("screen6", "screen6", "screened6", [p for p in pairs if p["index"] in screen])):
        sealed = merged["cohorts"][key]
        arms = {}
        for arm in ("control", "treatment"):
            rs = [p[arm] for p in rows]
            s = sealed["arms"][arm]
            check(all(sum(r[k] for r in rs) == s[k] for k in
                      ("N", "F", "decoder_Q", "encoder_F", "decoder_F", "correct")), "sum mismatch")
            check(isclose(mean(r["N"] / r["F"] for r in rs), s["macro_TPF"]) and
                  isclose(s["N"] / s["decoder_Q"], s["pooled_TE"]), "ratio mismatch")
            arms[arm] = dict(s, requests=len(rows))
        ibs = history[str(q)]["groups"][hk]["arms"]["ibs"]
        check(ibs["requests"] == len(rows) and ibs["peak_Q"] <= q and
              isclose(ibs["pooled_TE"], ibs["N"] / ibs["Q"]), "incompatible IBS history")
        arms["ibs"] = ibs
        groups[cohort] = dict(arms, evidence=sealed["evidence"], improved=sealed["improved"],
                              regressed=sealed["regressed"])
    return dict(offer=q, cohorts=groups, registration_sha256=merged["registration_sha256"],
                boards={k: {fld: v[fld] for fld in ("complete_sha256", "raw_sha256", "carried", "fresh")}
                        for k, v in merged["boards"].items()})


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def physical(raw, reg, q):
    r = raw["result"]
    check(r["offer"] == q and r["model"] == "gemma" and
          all(r[k] == reg[k] for k in ("index", "task_id", "dataset", "seed", "prompt_sha256")),
          "registered identity mismatch")
    widths = []
    for c in raw["calls"]:
        e = c["event"]
        pos = e["physical_decoder_positions"]
        width = len(pos)
        check(0 < width <= q and pos == sorted(set(pos)) and c["measured"] == [pos]
              and e["decoder_Q"] == width and e["decoder_F"] == 1 and
              len(c["widths"]) == 85 and all(x == [width] for x in c["widths"].values()),
              "wrong physical projection")
        widths.append(width)
    enc = raw["encoder"]
    check(enc[0]["prefill"] and not any(e["prefill"] for e in enc[1:]), "ambiguous prefill")
    if r["status"] == "complete":
        ids = raw["ids"]
        check(isinstance(ids, list) and sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
              == r["output_ids_sha256"], "delivered token IDs do not match the scorer receipt")
    else:
        check(r["status"] == "valid_algorithm_failure" and r["N"] == 0
              and not r["correct"] and raw["ids"] is None, "unsupported failure accounting")
    check((len(widths), sum(widths), max(widths), sum(e["F"] for e in enc[1:])) ==
          (r["decoder_F"], r["decoder_Q"], r["max_decoder_Q"], r["encoder_F"]), "bill mismatch")
    return r


def audit_lane(directory, card, indices, q, *, replay=None):
    if replay is None or (directory/"pipeline.exit").exists():
        check((directory/"pipeline.exit").read_text().split() == ["0", "0"], "unsuccessful lane")
    else:
        r = read(replay)
        names = {"complete.json", "progress.ndjson", "started.json"}
        names.update(f"pair-{i:02}.json" for i in indices)
        names.update(f"{i:02}-{a}.json" for i in indices for a in ("control", "treatment"))
        check(r["schema"] == "paid-receiver-replay-v1" and r["original_pipeline_exit"] is None
              and r["receiver_replay_exit"] == 0 and set(r["files"]) == names
              and r["registration_sha256"] == digest(directory.parent/"registration.json")
              and r["receiver_sha256"] == digest(directory.parent/"receive_confirm.py")
              and all(digest(directory/name) == r["files"][name] for name in names),
              "receiver replay did not reproduce this complete lane")
    start = read(directory/"started.json")
    sealed = read(directory/"complete.json")
    check(sealed["registration"] == start and start["card"] == card and start["q"] == q
          and [r["index"] for r in start["panel"]] == indices
          and [r["index"] for r in sealed["pairs"]] == indices, "lane not registered and complete")
    raw_hashes = []
    for p, reg in zip(sealed["pairs"], start["panel"]):
        i = p["index"]
        arms = {}
        check(p == read(directory/f"pair-{i:02}.json"), "compact pair drift")
        for arm in ("control", "treatment"):
            path = directory/f"{i:02}-{arm}.json"
            raw = read(path)
            check(physical(raw, reg, q) == p[arm], "raw and receipt differ")
            raw_hashes.append((path.name, digest(path)))
            arms[arm] = raw
        check((arms["control"]["ids"] == arms["treatment"]["ids"]) == p["ids_equal"], "output identity")
    check({name for name, _ in raw_hashes} ==
          {x.name for arm in ("control", "treatment") for x in directory.glob(f"??-{arm}.json")},
          "off-panel raw")
    return sealed["pairs"], dict(complete_sha256=digest(directory/"complete.json"),
        raw_sha256=sha256(json.dumps(raw_hashes, separators=(",", ":")).encode()).hexdigest(),
        carried=0, fresh=len(indices))


def small_confirm(screen_dir, confirm_dir, q, *, replay=None):
    lanes = {32: ("A1", "A3"), 64: ("A2", "A0")}[q]
    rule = read(confirm_dir/"registration.json")
    six = [7, 13, 25, 33, 55, 71]
    L = [i for i in range(90) if i not in six]
    check(rule["six_excluded"] == six and rule["L"] == L, "wrong screening partition")
    pairs, boards = [], {}
    for d, c, indices in [(screen_dir/f"{lanes[0]}-main-v4", lanes[0], six),
                          *((confirm_dir/f"{c}-q{q}", c, L[j::2]) for j, c in enumerate(lanes))]:
        missing = not (d/"pipeline.exit").is_file()
        check((d/"complete.json").is_file() and (not missing or replay is not None), f"unsealed shard: {d.name}")
        if indices != six:
            check(rule["lanes"][c]["cases"] == indices and rule["lanes"][c]["offer"] == q,
                  "assigned case drift")
        p, proof = audit_lane(d, c, indices, q, replay=replay if missing else None)
        check(read(d/"started.json")["runner_sha256"] == rule["files"]["worker_pay.py"],
              "different policy code")
        pairs.extend(p)
        boards[d.name] = proof
    pairs.sort(key=lambda p: p["index"])
    groups = {}
    for k, ix in [("all90", list(range(90))), ("original30", list(range(30))),
                  ("new60", list(range(30, 90))), ("confirm84", L), ("screen6", six)]:
        rows = [pairs[i] for i in ix]
        arms = {}
        for a in ("control", "treatment"):
            rs = [p[a] for p in rows]
            sums = {x:sum(r[x] for r in rs) for x in ("N", "F", "correct", "decoder_Q", "encoder_F", "decoder_F")}
            arms[a] = dict(sums, macro_TPF=mean(r["N"]/r["F"] for r in rs),
                           pooled_TE=sums["N"]/sums["decoder_Q"],
                           valid_algorithm_failures=sum(r["status"] == "valid_algorithm_failure" for r in rs))
        evidence = {x:sum(p[x] for p in rows) for x in
                    ("triggers", "sampled", "changed", "admitted", "extra_Q", "ids_equal")}
        evidence["triggered_cases"] = sum(bool(p["triggers"]) for p in rows)
        groups[k] = dict(arms=arms, evidence=evidence,
            improved=[p["index"] for p in rows if p["treatment"]["correct"] and not p["control"]["correct"]],
            regressed=[p["index"] for p in rows if p["control"]["correct"] and not p["treatment"]["correct"]])
    return dict(status="complete", registration_sha256=digest(confirm_dir/"registration.json"),
                boards=boards, pairs=pairs, cohorts=groups)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sealed_merge", type=Path, help="Q128 merge file, or small-offer confirmation directory")
    ap.add_argument("archived_ibs", type=Path, help="frontier-window/gemma-quarantine90.json")
    ap.add_argument("--screen-dir", type=Path, help="Validated six-case source for small budgets")
    ap.add_argument("--offer", type=int, choices=(32, 64))
    ap.add_argument("--receiver-replay", type=Path, help="Audit data only when an original exit receipt is missing; not original transport confirmation")
    args = ap.parse_args()
    if bool(args.screen_dir) != bool(args.offer):
        ap.error("use --screen-dir and --offer together")
    if args.receiver_replay and not args.offer:
        ap.error("receiver replay applies only to small-offer raw lanes")
    raw = (json.dumps(small_confirm(args.screen_dir, args.sealed_merge, args.offer, replay=args.receiver_replay),
                      separators=(",", ":"), sort_keys=True).encode() if args.offer else args.sealed_merge.read_bytes())
    ref = args.archived_ibs.read_bytes()
    result = compact(json.loads(raw), json.loads(ref))
    if args.receiver_replay:
        result["transport"] = dict(status="data_verified_original_transport_unconfirmed",
            receiver_replay_sha256=digest(args.receiver_replay), original_pipeline_exit=None,
            lanes_without_original_exit=[name for name in result["boards"]
                if not ((args.screen_dir if "-main-" in name else args.sealed_merge)/name/"pipeline.exit").is_file()])
    print(json.dumps(dict(result, merge_sha256=sha256(raw).hexdigest(),
                          history_sha256=sha256(ref).hexdigest()), indent=2, sort_keys=True))

"""CPU-only reducer for the n164 fixed-B Gemma close-policy experiment."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from tools.response90_head_control import IDENTITY, need
from tools.response90_m0_pair import fold, tpf


B, CAP = 256, 1024
GPUS = {0, 4}
ARMS = ("stock", "verify_close", "draft_close")
COMPARISONS = (("stock", "verify_close"), ("stock", "draft_close"),
               ("verify_close", "draft_close"))
COHORTS = {"full90": range(90), "orig30": range(30), "new60": range(30, 90)}
PHYSICAL = ("decoder_f", "encoder_f", "decoder_q", "encoder_q")
COUNTERS = (*PHYSICAL, "m2t", "t2t")
REASONS = ("native_hit", "full_accept", "clock")
ADDED = {"close", "delivery_sha", "encoder_input_sha"}
PARENT_ONLY = {"opened", "tail_m2t"}
DELIVERY_FIELDS = {"dN", "encoded", "encoder_f", "encoder_q",
                   "delivery_sha", "encoder_input_sha"}
CLOSE_KEYS = {"draft_sha", "reason", "dirty", "post_canvas_sha", "accepted_sha", "rng_sha",
              "draft_len", "draft_eos", "draft_delivery_sha"}


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def ids_sha(ids):
    # gemma_formal.sha, without importing torch or the worker.
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def natural(value):
    return type(value) is int and value >= 0


def is_token_list(ids):
    return isinstance(ids, list) and all(natural(x) for x in ids)


def without(record, exclude):
    return {k: v for k, v in record.items() if k not in exclude}


def load_panel(roots, schema, arms, registered=None):
    need(len(roots) == 2, f"{schema}: expected two shards")
    rows, hashes, manifests = {}, {}, {}
    for root in map(Path, roots):
        meta, manifest_sha = read(root / "manifest.json")
        gpu = meta["gpu"]
        need(meta["schema"] == schema and meta["complete"] is True and meta["cap"] == CAP
             and type(gpu) is int and gpu in GPUS and gpu not in manifests
             and isinstance(meta["uuid"], str) and meta["uuid"]
             and isinstance(meta["checkpoint"], str) and meta["checkpoint"]
             and not (root / "INVALIDATED.json").exists()
             and not (root.parent / "INVALIDATED.json").exists(), f"{root}: wrong shard identity")
        need(is_sha(meta["source_manifest_sha256"]) and is_sha(meta["samples_sha256"]),
             f"{root}: invalid source or sample fingerprint")
        tasks = meta["tasks"]
        need(isinstance(tasks, list) and tasks and all(type(i) is int and i in COHORTS["full90"]
                                                     for i in tasks)
             and len(tasks) == len(set(tasks)) and not rows.keys() & set(tasks),
             f"{root}: invalid or duplicate shard tasks")
        files = {f"pair-{i:02d}.json" for i in tasks}
        need({p.name for p in root.glob("pair-*.json")} == files, f"{root}: wrong shard files")
        for i in tasks:
            path = root / f"pair-{i:02d}.json"
            row, sha = read(path)
            need(registered is None or sha == registered.get(str(i)), f"{path}: wrong parent receipt")
            order = row["order"]
            need(type(row["index"]) is int and row["index"] == i and type(row["gpu"]) is int
                 and row["gpu"] == gpu and set(row["arms"]) == set(arms)
                 and len(order) == len(arms) and set(order) == set(arms)
                 and is_sha(row["prompt_ids_sha256"]), f"{path}: wrong case identity or arms")
            rows[i], hashes[i] = row, sha
        manifests[gpu] = dict(meta, manifest_sha256=manifest_sha)
    need(set(rows) == set(COHORTS["full90"]) and set(manifests) == GPUS, f"{schema}: incomplete panel")
    for field in ("samples_sha256", "source_manifest_sha256", "checkpoint"):
        need(len({m[field] for m in manifests.values()}) == 1, f"{schema}: inconsistent {field}")
    need(len({m["uuid"].lower().removeprefix("gpu-") for m in manifests.values()}) == 2,
         f"{schema}: duplicate device UUID")
    return rows, hashes, manifests


def terminal(arm, name, where):
    ids, eos, n, bill = (arm[k] for k in ("output_ids", "eos_token_ids", "final_non_special",
                                         "mother_bill"))
    need(is_token_list(ids) and 0 < len(ids) <= CAP and is_token_list(eos)
         and len(eos) == len(set(eos)), f"{where}: invalid output or EOS IDs")
    eos = set(eos)
    need(arm["path"] == name and arm["terminal"] is True and type(arm["score"]) is bool
         and natural(n) and n <= sum(t not in eos for t in ids)
         and ids_sha(ids) == arm["output_ids_sha256"], f"{where}: bad terminal receipt")
    reason = "eos" if eos.intersection(ids) else "cap"
    need(arm["reason"] == reason and (reason == "eos" or len(ids) == CAP),
         f"{where}: inconsistent terminal reason")
    keys = PHYSICAL if name == "stock" else COUNTERS
    need(set(bill) == set(keys) and all(natural(bill[k]) for k in keys)
         and bill["decoder_f"] > 0 and bill["decoder_q"] == B * bill["decoder_f"]
         and bill["encoder_q"] == B * bill["encoder_f"], f"{where}: invalid terminal bill")
    return ids, eos


def validate_close(c, where):
    need(isinstance(c, dict) and CLOSE_KEYS <= set(c), f"{where}: malformed close receipt")
    need(c["reason"] in REASONS and natural(c["dirty"]) and c["dirty"] <= B
         and natural(c["draft_len"]) and 0 < c["draft_len"] <= B
         and type(c["draft_eos"]) is bool and (c["draft_eos"] or c["draft_len"] == B)
         and all(is_sha(c[k]) for k in ("draft_sha", "post_canvas_sha", "accepted_sha",
                                       "draft_delivery_sha", "rng_sha")), f"{where}: invalid close receipt")
    # An unshortened draft and its delivery use the same ID encoding.
    need((c["draft_sha"] == c["draft_delivery_sha"]) == (c["draft_len"] == B),
         f"{where}: inconsistent full and truncated draft hashes")


def audit_arm(arm, name, case):
    where = f"task {case}/{name}"
    ids, eos = terminal(arm, name, where)
    need(is_sha(arm["initial"]), f"{where}: invalid initial state")
    need(not eos.intersection(ids[:-1]), f"{where}: output not truncated at first EOS")
    steps, closures = arm["steps"], []
    cursor = 0
    paid = Counter()
    pending = None
    required = {*COUNTERS, *ADDED, "ordinal", "M", "mode", "q", "route", "tail_q",
                "tail_sample", "encoded", "promoted", "discarded", "epoch_refresh", "dN"}
    for tick, s in enumerate(steps):
        w = f"{where} step {tick}"
        need(required <= set(s) and not PARENT_ONLY & s.keys(), f"{w}: wrong step fields")
        need(cursor < len(ids) and natural(s["ordinal"]) and s["ordinal"] == cursor // B
             and s["mode"] in ("head", "can_open") and natural(s["M"]) and s["M"] <= B
             and natural(s["q"]) and s["q"] == B and s["promoted"] is None
             and s["discarded"] == [] and s["tail_q"] == s["tail_sample"] == 0,
             f"{w}: not a fixed-B single-head run")
        need(all(natural(s[k]) for k in (*COUNTERS, "dN"))
             and type(s["encoded"]) is bool and s["decoder_f"] == 1 and s["decoder_q"] == B
             and s["encoder_f"] == int(s["encoded"]) and s["encoder_q"] == B * s["encoder_f"],
             f"{w}: inconsistent step bill")
        paid.update({k: s[k] for k in (*COUNTERS, "dN")})

        c = s["close"]
        if c is not None:
            need(pending is None and s["route"] == "dense_single", f"{w}: close is not a sampling step")
            validate_close(c, w)
            pending = (tick, c)
        elif pending is not None:
            need(name == "verify_close" and s["route"] == ("verify_paid" if pending[1]["dirty"]
                                                         else "verify"),
                 f"{w}: wrong next-step verification route")
        else:
            need(s["route"] == "dense_single", f"{w}: verification without preceding close")

        delivers = pending is not None and (name == "draft_close" or c is None)
        if not delivers:
            need(s["delivery_sha"] is None and s["encoder_input_sha"] is None
                 and not s["dN"] and not s["encoded"], f"{w}: work or delivery before commit")
            continue

        close_tick, close = pending
        pending = None
        chunk = ids[cursor:cursor+B]
        cursor += len(chunk)
        continues = cursor < len(ids)
        delivery = s["delivery_sha"]
        need(is_sha(delivery) and delivery == ids_sha(chunk)
             and s["dN"] <= sum(t not in eos for t in chunk), f"{w}: incorrect actual delivery")
        need(s["encoded"] == continues and s["encoder_input_sha"] == (delivery if continues else None),
             f"{w}: encoder input does not match nonterminal delivery")
        actual_eos = bool(eos.intersection(chunk))
        same = close["draft_delivery_sha"] == delivery
        if same:
            need((close["draft_len"], close["draft_eos"]) == (len(chunk), actual_eos),
                 f"{w}: equal delivery hashes with different EOS/length metadata")
        if name == "draft_close":
            need(same, f"{w}: same-step delivery differs from truncated draft")
        draft_continues = not close["draft_eos"] and (s["ordinal"] + 1) * B < CAP
        if not continues:
            need(tick == len(steps) - 1, f"{w}: steps after terminal delivery")
        closures.append(dict(
            ordinal=s["ordinal"], close_step=close_tick, delivery_step=tick, **close,
            delivery_sha=delivery, delivery_len=len(chunk), delivery_eos=actual_eos,
            encoder_input_sha=s["encoder_input_sha"],
            same_delivery=same, same_block_len=close["draft_len"] == len(chunk),
            draft_would_encode=draft_continues, actual_encoded=continues,
        ))
    need(bool(closures) and pending is None and cursor == len(ids),
         f"{where}: incomplete close/delivery sequence")
    need(all(paid[k] == arm["mother_bill"][k] for k in COUNTERS)
         and paid["dN"] == arm["final_non_special"], f"{where}: step totals do not reconcile")
    return closures


def verify_parent(replay, parent, case):
    where = f"task {case}: verify_close differs from parent head_only"
    need(parent["path"] == "head_only" and
         without(replay, {"path", "steps"}) == without(parent, {"path", "steps"})
         and len(replay["steps"]) == len(parent["steps"]), f"{where} terminal or bill")
    for i, (new, old) in enumerate(zip(replay["steps"], parent["steps"])):
        need(old.get("opened") is False and old.get("tail_m2t") == 0
             and without(new, ADDED) == without(old, PARENT_ONLY), f"{where} step {i}")


def pair_first(verify, draft, a, b, case):
    tick = a["close_step"]
    where = f"task {case}: first close"
    need(tick == b["close_step"] and verify["initial"] == draft["initial"]
         and verify["steps"][:tick] == draft["steps"][:tick], f"{where}: unequal pre-close path")
    x, y = verify["steps"][tick], draft["steps"][tick]
    need(without(x, DELIVERY_FIELDS) == without(y, DELIVERY_FIELDS),
         f"{where}: unequal paired close state")
    # Both observations are against the same first closing state. Later
    # comparisons must use each verify receipt's own pre-verification draft.
    need(b["delivery_sha"] == a["draft_delivery_sha"], f"{where}: wrong paired draft")
    return dict(ordinal=a["ordinal"], steps_before_close=tick,
                close=x["close"], draft_delivery_sha=b["delivery_sha"],
                verify_delivery_sha=a["delivery_sha"], same_delivery=a["same_delivery"],
                draft_delivery_len=b["delivery_len"], verify_delivery_len=a["delivery_len"],
                draft_encoder_input_sha=b["encoder_input_sha"],
                verify_encoder_input_sha=a["encoder_input_sha"])


def close_counts(closes):
    groups = {reason: [c for c in closes if c["reason"] == reason] for reason in REASONS}
    return {reason: dict(blocks=len(group), dirty_rows=sum(c["dirty"] for c in group),
                         dirty_histogram=dict(Counter(c["dirty"] for c in group)))
            for reason, group in groups.items()}


def same_state_counts(closes):
    return dict(
        blocks=len(closes), different_delivery=sum(not c["same_delivery"] for c in closes),
        different_length=sum(not c["same_block_len"] for c in closes),
        draft_only_eos=sum(c["draft_eos"] and not c["delivery_eos"] for c in closes),
        verify_only_eos=sum(c["delivery_eos"] and not c["draft_eos"] for c in closes),
        both_eos=sum(c["draft_eos"] and c["delivery_eos"] for c in closes),
        both_eos_different_delivery=sum(c["draft_eos"] and c["delivery_eos"] and not c["same_delivery"]
                                        for c in closes),
        both_eos_different_length=sum(c["draft_eos"] and c["delivery_eos"] and not c["same_block_len"]
                                      for c in closes),
        both_encode=sum(c["draft_would_encode"] and c["actual_encoded"] for c in closes),
        both_encode_different_input=sum(c["draft_would_encode"] and c["actual_encoded"]
                                        and c["draft_delivery_sha"] != c["encoder_input_sha"]
                                        for c in closes),
        draft_only_encode=sum(c["draft_would_encode"] and not c["actual_encoded"] for c in closes),
        verify_only_encode=sum(c["actual_encoded"] and not c["draft_would_encode"] for c in closes),
    )


def comparison(rows, first, last):
    gained, lost, same = [], [], 0
    for row in rows:
        a, b = (row["arms"][k] for k in (first, last))
        if b["score"] != a["score"]:
            (gained if b["score"] else lost).append(row["index"])
        same += a["output_ids_sha256"] == b["output_ids_sha256"]
    return dict(gained=gained, lost=lost, net_correct=len(gained)-len(lost),
                same_output_ids=same, unchanged_score=len(rows)-len(gained)-len(lost))


def q_per_f(bill):
    return bill["decoder_q"] / bill["decoder_f"]


def section(rows):
    arms, routes = {}, {}
    for name in ARMS:
        arms[name] = fold([r["arms"][name] for r in rows])
        arms[name]["decoder_Q_per_F"] = q_per_f(arms[name])
        if name != "stock":
            routes[name] = dict(Counter(s["route"] for r in rows for s in r["arms"][name]["steps"]))
    verify = [c for r in rows for c in r["closes"]["verify_close"]]
    first = [r["closes"]["verify_close"][0] for r in rows]
    return dict(
        arms=arms, comparisons={f"{a}_to_{b}": comparison(rows, a, b) for a, b in COMPARISONS},
        decoder_f_by_route=routes,
        closes={k: close_counts([c for r in rows for c in r["closes"][k]]) for k in ARMS[1:]},
        same_state_draft_vs_verify=same_state_counts(verify),
        same_state_by_reason={k: same_state_counts([c for c in verify if c["reason"] == k])
                              for k in REASONS},
        first_close=same_state_counts(first),
        first_close_by_reason={k: same_state_counts([c for c in first if c["reason"] == k])
                               for k in REASONS},
    )


def case_summary(row):
    out = {k: row[k] for k in IDENTITY if k != "prompt_ids_sha256"}
    out.update(common_steps=row["common_steps"], first_close=row["first_close"],
               closes=row["closes"], arms={})
    for name, arm in row["arms"].items():
        bill = arm["mother_bill"]
        out["arms"][name] = dict(
            **{k: arm[k] for k in ("score", "reason", "final_non_special", "output_ids_sha256")},
            output_len=len(arm["output_ids"]), mother_bill=bill, TPF=tpf(arm),
            TE=arm["final_non_special"]/bill["decoder_q"], decoder_Q_per_F=q_per_f(bill),
        )
    out["quality_deltas"] = {f"{a}_to_{b}": int(row["arms"][b]["score"])-int(row["arms"][a]["score"])
                             for a, b in COMPARISONS}
    return out


def run(roots, parent_roots, parent_summary):
    registered, parent_sha = read(Path(parent_summary))
    official = registered["receipts"]
    need(registered["schema"] == "gemma-head-control-summary-v1"
         and set(official) == {str(i) for i in COHORTS["full90"]}
         and all(is_sha(v) for v in official.values()), "wrong parent summary")
    parent, parent_hashes, pm = load_panel(parent_roots, "gemma-head-triple-v1",
                                           ("stock", "head_only", "cap_m0"), official)
    rows, hashes, m = load_panel(roots, "gemma-close-pair-v1", ARMS[1:])
    for gpu in GPUS:
        need(pm[gpu]["source_manifest_sha256"] == registered["source"]
             and all(m[gpu][k] == pm[gpu][k] for k in ("uuid", "checkpoint", "samples_sha256")),
             f"GPU {gpu}: mismatched parent or run conditions")
    for i in COHORTS["full90"]:
        row, old = rows[i], parent[i]
        need(all(row[k] == old[k] for k in IDENTITY), f"task {i}: wrong same-card pair identity")
        verify, draft = (row["arms"][arm] for arm in ARMS[1:])
        stock = old["arms"]["stock"]
        terminal(stock, "stock", f"task {i}/stock")
        need(verify["eos_token_ids"] == draft["eos_token_ids"] == stock["eos_token_ids"],
             f"task {i}: different EOS conditions")
        closes = {name: audit_arm(row["arms"][name], name, i) for name in ARMS[1:]}
        verify_parent(verify, old["arms"]["head_only"], i)
        row["first_close"] = pair_first(verify, draft, closes["verify_close"][0],
                                       closes["draft_close"][0], i)
        need(natural(row["common_steps"])
             and row["common_steps"] == row["first_close"]["steps_before_close"],
             f"task {i}: common_steps does not match the first close")
        row["closes"] = closes
        row["arms"]["stock"] = stock
    return dict(
        schema="gemma-close-control-summary-v1", source=m[0]["source_manifest_sha256"],
        samples_sha256=m[0]["samples_sha256"], parent_summary_sha256=parent_sha,
        receipts=hashes, parent_receipts=parent_hashes,
        manifests={g: m[g]["manifest_sha256"] for g in sorted(GPUS)},
        parent_manifests={g: pm[g]["manifest_sha256"] for g in sorted(GPUS)},
        sections={name: section([rows[i] for i in ids]) for name, ids in COHORTS.items()},
        cases=[case_summary(rows[i]) for i in COHORTS["full90"]],
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", type=Path, required=True)
    p.add_argument("--parent-root", action="append", type=Path, required=True)
    p.add_argument("--parent-summary", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        report = run(a.root, a.parent_root, a.parent_summary)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

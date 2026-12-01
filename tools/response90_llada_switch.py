"""Accept the complete Response90 LLaDA switch experiment and emit summary JSON.

Run with ``python -m tools.response90_llada_switch H0_RAW H4_RAW``. Roots can
be supplied in either order. Invalid receipts never produce a partial report.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean

from tools import response90_summary
from experiments.t2t.serving_slots.response90.llada_switch_policy import SwitchPolicy


RAW_SCHEMA = "llada-switch-pairs-v1"
CAP = 512
BLOCK = 32
ARMS = ("fixed16", "fixed32", "blind", "debt")
IDENTITY = ("source", "samples", "checkpoint")
UUID = {0: "GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb",
        4: "GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e"}


def policy(master_mode, seed):
    """Build one producer policy instance per request, not per step."""
    return SwitchPolicy(master_mode, seed)


def require(ok, context, message):
    if not ok:
        raise ValueError(f"{context}: {message}")


def unique_object(items):
    obj = {}
    for key, value in items:
        require(key not in obj, "JSON", "duplicate object key")
        obj[key] = value
    return obj


def read_object(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read receipt ({type(exc).__name__})") from exc
    require(isinstance(obj, dict), path, "expected JSON object")
    return obj


def is_int(value, lo=0, hi=None):
    return type(value) is int and lo <= value and (hi is None or value <= hi)


def is_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def compact_sha(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode("utf-8")).hexdigest()


def task_matches(row, task):
    keys = ("index", "dataset", "task_id", "seed")
    return (is_int(row.get("index")) and is_int(row.get("seed"))
            and tuple(row.get(k) for k in keys) == task)


def load_manifest(root, panel, sample_sha):
    path = root / "manifest.json"
    meta = read_object(path)
    require(meta.get("schema") == RAW_SCHEMA and meta.get("complete") is True,
            path, "wrong schema or incomplete shard")
    gpu = meta.get("gpu")
    require(is_int(gpu) and gpu in (0, 4) and is_int(meta.get("cap"), CAP, CAP),
            path, "wrong GPU or generation cap")
    require(all(isinstance(meta.get(k), str) and meta[k].strip() for k in (*IDENTITY, "uuid")),
            path, "missing shard provenance")
    require(is_sha(meta["source"]) and meta["samples"] == sample_sha, path, "unregistered samples/source digest")
    tasks = meta.get("tasks")
    require(isinstance(tasks, list), path, "expected task assignment")
    indices = set()
    for task in tasks:
        index = task.get("index") if isinstance(task, dict) else task
        require(is_int(index) and index in panel and index not in indices,
                path, "unknown or duplicate task in manifest")
        if isinstance(task, dict):
            require(task_matches(task, panel[index]), path, f"wrong manifest task #{index:02d}")
        indices.add(index)
    require(indices == {i for i in panel if i % 2 == gpu // 4},
            path, "wrong or incomplete H0-even / H4-odd assignment")
    require(meta["uuid"] == UUID[gpu], path, "wrong physical GPU UUID")
    require({f.name for f in root.glob("pair-*.json")} == {f"pair-{i:02d}.json" for i in indices},
            path, "missing or unexpected pair receipts")
    return meta, indices


def check_arm(arm, name, seed, context):
    require(isinstance(arm, dict), context, "expected arm object")
    n, f, q = (arm.get(k) for k in ("N", "F", "Q"))
    require(is_int(n, 0, CAP) and is_int(f, 1) and is_int(q, 1), context, "invalid N/F/Q")
    require(type(arm.get("score")) is bool, context, "score must be boolean")
    steps = arm.get("steps")
    require(isinstance(steps, list) and len(steps) == f, context, "F != number of steps")
    replay = policy(name, seed)
    offers, eligible_offers = Counter(), Counter()
    actual = delivered = 0
    for i, step in enumerate(steps):
        where = f"{context} step {i}"
        require(isinstance(step, list) and len(step) == 6, where, "expected six step fields")
        m, d, eos_pending, offer, actual_q, dn = step
        require(is_int(m, 0, BLOCK) and is_int(d, 0, BLOCK) and type(eos_pending) is bool,
                where, "invalid head state")
        require(is_int(offer) and offer in (16, 32), where, "invalid nominal offer (no 2B)")
        require(is_int(actual_q, 1, offer), where, "actual_q outside 1..offer")
        require(is_int(dn, 0, BLOCK), where, "invalid delivered dN")
        require(offer == replay.offer(m, d, eos_pending), where, "policy replay offer mismatch")
        offers[offer] += 1
        if m == 0 and not eos_pending:
            eligible_offers[offer] += 1
        actual += actual_q
        delivered += dn
    require(q == actual, context, "Q != sum(actual_q)")
    require(n == delivered, context, "N != sum(dN)")

    ids, special, reason = (arm.get(k) for k in ("output_ids", "special", "reason"))
    require(isinstance(ids, list) and all(is_int(t) for t in ids) and 0 < len(ids) <= CAP,
            context, "invalid terminal output_ids")
    require(isinstance(special, list) and all(is_int(t) for t in special)
            and len(set(special)) == len(special), context, "invalid special token IDs")
    special = frozenset(special)
    require(arm.get("ids_sha") == compact_sha(ids), context, "ids_sha mismatch")
    require(sum(t not in special for t in ids) == n, context, "N != non-special output length")
    eos_id = arm.get("eos_id")
    require(is_int(eos_id) and eos_id in special and eos_id not in ids[:-1]
            and ((reason == "eos" and ids[-1] == eos_id)
                 or (reason == "cap" and ids[-1] != eos_id and len(ids) == CAP)),
            context, "terminal reason disagrees with output")
    return dict(N=n, F=f, Q=q, score=arm["score"], ids_sha=arm["ids_sha"], reason=reason,
                offers=offers, eligible_offers=eligible_offers), special


def load_pairs(roots):
    roots = [Path(p).resolve() for p in roots]
    require(len(roots) == len(set(roots)) == 2, "inputs", "expected two distinct raw roots")
    panel, old, sample_sha, _ = response90_summary.membership()
    rows, gpus, prompt_hashes = {}, set(), set()
    provenance = special = None
    for root in roots:
        meta, indices = load_manifest(root, panel, sample_sha)
        gpu = meta["gpu"]
        require(gpu not in gpus, root, "duplicate GPU shard")
        gpus.add(gpu)
        identity = {k: meta[k] for k in IDENTITY}
        require(provenance is None or identity == provenance, root, "shard provenance mismatch")
        provenance = identity
        for i in sorted(indices):
            path = root / f"pair-{i:02d}.json"
            row = read_object(path)
            require(i not in rows and task_matches(row, panel[i]) and is_int(row.get("gpu"))
                    and row["gpu"] == gpu, path, "duplicate or wrong frozen task/GPU")
            prompt = row.get("prompt_sha")
            require(is_sha(prompt) and prompt not in prompt_hashes, path, "invalid or duplicate prompt_sha")
            prompt_hashes.add(prompt)
            order, arms = row.get("order"), row.get("arms")
            require(isinstance(order, list) and all(isinstance(a, str) for a in order)
                    and len(order) == len(ARMS) and set(order) == set(ARMS),
                    path, "order must contain each arm exactly once")
            require(isinstance(arms, dict) and set(arms) == set(ARMS), path, "wrong arm inventory")
            rows[i] = {}
            for name in ARMS:
                where = f"{path} {name}"
                rows[i][name], arm_special = check_arm(arms[name], name, panel[i][3], where)
                require(special is None or arm_special == special, where, "special token IDs drift")
                special = arm_special
    require(gpus == {0, 4} and set(rows) == set(panel), "inputs", "not the complete frozen90 panel")
    return rows, {i for i, task in panel.items() if task in old}, provenance


def mix(offers):
    total = offers[16] + offers[32]
    return dict(q16=offers[16], q32=offers[32], share16=offers[16] / total if total else None)


def fold(arms):
    n, f, q = (sum(a[k] for a in arms) for k in ("N", "F", "Q"))
    correct = sum(a["score"] for a in arms)
    offers = sum((a["offers"] for a in arms), Counter())
    eligible = sum((a["eligible_offers"] for a in arms), Counter())
    return dict(
        questions=len(arms), correct=correct, accuracy=correct / len(arms),
        macro_TPF=mean(a["N"] / a["F"] for a in arms), TE=n / q,
        N=n, F=f, Q=q, Q_per_N=q / n if n else None,
        nominal_Q=16 * offers[16] + 32 * offers[32],
        nominal_mix=mix(offers), eligible_nominal_mix=mix(eligible),
        terminal=dict(Counter(a["reason"] for a in arms)),
    )


def compare(rows, base, candidate):
    tpf = dict(higher=0, equal=0, lower=0)
    gains, losses = [], []
    same = 0
    for i, row in rows.items():
        a, b = row[base], row[candidate]
        same += a["ids_sha"] == b["ids_sha"]
        diff = b["N"] * a["F"] - a["N"] * b["F"]
        tpf["higher" if diff > 0 else "lower" if diff < 0 else "equal"] += 1
        if a["score"] != b["score"]:
            (gains if b["score"] else losses).append(i)
    return dict(baseline=base, candidate=candidate, identical_output_ids=same,
                score_flips=dict(gains=len(gains), losses=len(losses),
                                 gain_indices=gains, loss_indices=losses),
                paired_TPF=tpf)


def within_five_percent(candidate, baseline):
    """Inclusive relative tolerance, with exact integer cross multiplication."""
    return 95 * baseline <= 100 * candidate <= 105 * baseline


def same_price(debt, blind):
    dq, bq, dn, bn = debt["Q"], blind["Q"], debt["N"], blind["N"]
    have_rates = dn > 0 and bn > 0
    return dict(
        baseline="blind", relative_tolerance=0.05,
        pooled_Q=within_five_percent(dq, bq),
        pooled_Q_relative_delta=(dq - bq) / bq,
        pooled_Q_per_N=within_five_percent(dq * bn, bq * dn) if have_rates else None,
        pooled_Q_per_N_relative_delta=(dq * bn - bq * dn) / (bq * dn) if have_rates else None,
    )


def run(roots):
    rows, old, provenance = load_pairs(roots)
    sections = {}
    for name, indices in (("original30", old), ("new60", rows.keys() - old), ("full90", rows)):
        subset = {i: rows[i] for i in sorted(indices)}
        arms = {a: fold([r[a] for r in subset.values()]) for a in ARMS}
        comparisons = {f"{b}_vs_{a}": compare(subset, a, b) for a, b in combinations(ARMS, 2)}
        comparisons["debt_vs_blind"]["same_price"] = same_price(arms["debt"], arms["blind"])
        sections[name] = dict(arms=arms, comparisons=comparisons)
    return dict(schema="llada-switch-summary-v1", provenance=provenance, sections=sections)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs=2, type=Path, metavar="RAW")
    args = parser.parse_args(argv)
    try:
        report = run(args.roots)
    except (ValueError, ModuleNotFoundError, response90_summary.ReceiptError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

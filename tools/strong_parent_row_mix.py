"""Classify each real decoder row of two sealed high-quality GPU parents."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

LLADA_SHA = "56bdb29cacd595c4ef0ee0fcaa7743c16860b29fffcf86874dbd32ebbe5fa9f5"
GEMMA_SHA = "a7d85ee3e36cdc59e100ca76794da35752cab1cebc059f693c64fb4d55542ae4"
ROLES = ("prompt", "closing_check", "debt", "unresolved", "open_prefix",
         "open_island", "settled")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def account(counts, rows, *, unsettled, debt, prompt, edits, closing=False):
    """Pre-call state defines disjoint roles; observed edits are outcomes only."""
    require(edits <= rows - unsettled - prompt and not (prompt & debt), "bad edit or prompt")
    require(debt <= rows, "missing paid write")
    counts["Q"] += len(rows)
    edge = min(unsettled, default=None)
    for p in rows:
        if p in prompt:
            role = "prompt"
        elif p in debt:
            role = "debt"
        elif closing:
            role = "closing_check"
        elif p in unsettled:
            role = "unresolved"
        elif edge is None:
            role = "settled"
        elif p < edge:
            role = "open_prefix"
        else:
            role = "open_island"
        counts[role] += 1
        counts[role + "_T2T"] += int(p in edits)
        if role == "open_prefix":
            distance = edge - p
            band = "1_2" if distance <= 2 else "3_8" if distance <= 8 else "9_plus"
            counts["prefix_q_" + band] += 1
            counts["prefix_edit_" + band] += int(p in edits)
    counts["T2T"] += len(edits)


def llada(r):
    c = Counter()
    previous = {}
    widths = [e["q_tokens"] for e in r["events"]]
    require(len(r["layers"]) == 20 and all(w == widths for w in r["layers"])
            and len(widths) == len(r["ticks"]) + 1, "LLaDA physical streams")
    for t, e in zip(r["ticks"], r["events"][1:]):
        h = t["head"]
        require(e["absolute_positions"] == list(range(h, h + 32*t["open"]))
                and e["q_tokens"] == t["physical_width"] == len(e["absolute_positions"]),
                "LLaDA paid positions")
        next_previous = {}
        for j, s in enumerate(t["slots"]):
            lo = h + 32*j
            old, new = s["ids"], s["new"]
            require(len(old) == len(new) == len(s["prompt"]) == 32, "bad slot")
            ids = set(range(32))
            prompt = {p for p in ids if s["prompt"][p]}
            unresolved = {p for p in ids if old[p] == 156895}
            writes = {p for p in ids if old[p] != new[p]}
            require(not writes & prompt and not any(new[p] == 156895 for p in writes), "bad write")
            debt = {p for p in ids if lo+p in previous}
            require(all(previous[lo+p] == old[p] for p in debt), "wrong input version")
            account(c, ids, unsettled=unresolved, debt=debt, prompt=prompt, edits=writes-unresolved)
            next_previous.update({lo+p: new[p] for p in writes})
        previous = next_previous
    c.update(D=len(r["ticks"]), F=len(r["ticks"]), N=r["N"])
    return c


def gemma(r):
    live = r["live"]
    c, accepted, debt = Counter(), set(), set()
    full = set(range(256))
    origin = live["physical"][0][1]
    ordinal = 0
    require(not live["error"] and live["projection_widths_verified"] == 85 and
            len(live["events"]) == len(live["physical_positions"]) == live["D"], "Gemma streams")
    for e, actual in zip(live["events"], live["physical_positions"]):
        part, = e["parts"]
        rows, sampled, prefix, paid = map(set, (part["rows"], part["sampled"],
                                                part["prefix"], part["dirty_before"]))
        admitted, revoked, edited, changed = map(set, (part["admitted"], part["revoked"],
                                                       part["edited"], part["input_changed"]))
        require(e["ordinal"] == part["ordinal"] == ordinal and
                actual == e["positions"] == [origin + ordinal*256 + p for p in sorted(rows)]
                and len(rows) == e["history_Q"] == e["decoder_Q"] <= 128 and
                paid == debt and paid <= rows <= full and e["head_mask_before"] == 256-len(accepted),
                "Gemma row identity or pre-state")
        pending = full-accepted
        require(admitted <= pending and edited <= accepted-revoked and revoked <= accepted
                and edited <= changed and (admitted|edited|revoked|changed) <= sampled <= rows
                and all(p < min(pending, default=256) for p in prefix), "Gemma outcomes")
        closing = part["phase"] == "verify"
        account(c, rows, unsettled=pending, debt=paid, prompt=set(), edits=edited, closing=closing)
        c["revokes"] += len(revoked)
        c["explicit_prefix"] += len(prefix)
        c["explicit_prefix_T2T"] += len(prefix & edited)
        c["explicit_prefix_revoked"] += len(prefix & revoked)
        accepted = (accepted | admitted) - revoked
        debt = (debt - rows) | admitted | revoked | changed
        require(debt == set(part["dirty_after"]), "Gemma writeback")
        if e["encoded"]:
            require(not debt, "dirty at encoder")
            accepted, debt, ordinal = set(), set(), ordinal+1
    require(c["Q"] == live["Q"] and ordinal == live["E"] and live["F"] == live["D"] + ordinal,
            "Gemma total bill")
    c.update(D=live["D"], F=live["F"], N=live["N"])
    return c


def sealed_mix(llada_dir, gemma_log, manifest):
    meta = json.loads(manifest.read_bytes())["samples"]
    require([m["index"] for m in meta] == list(range(90)), "bad manifest")
    groups = defaultdict(lambda: defaultdict(Counter))

    def add(model, data, tally):
        i = data["index"]
        require(all(data[k] == meta[i][k] for k in ("task_id", "seed", "dataset")), "identity")
        require(sum(tally[k] for k in ROLES) == tally["Q"] and
                sum(tally[k+"_T2T"] for k in ROLES) == tally["T2T"], "non-disjoint roles")
        for cohort in ("all90", "original30" if i < 30 else "new60"):
            groups[model][cohort].update(tally)
            groups[model][cohort]["requests"] += 1

    seal = hashlib.sha256()
    for i in range(90):
        raw = (llada_dir/f"{i:02d}-active_w2.json").read_bytes()
        seal.update(hashlib.sha256(raw).digest())
        r = json.loads(raw)
        require((r["index"], r["arm"]) == (i, "active_w2"), "wrong LLaDA source")
        add("llada_compact_q64", r, llada(r))
    require(seal.hexdigest() == LLADA_SHA, "wrong W2 tape")
    seal = hashlib.sha256()
    seen = set()
    with gemma_log.open("rb") as f:
        for line in f:
            seal.update(line)
            if line.startswith(b"RECEIPT "):
                r = json.loads(line[8:])
                if r["kind"] == "case":
                    require(r["index"] not in seen, "duplicate index")
                    seen.add(r["index"])
                    add("gemma_live_q128", r, gemma(r))
    require(seen == set(range(90)) and seal.hexdigest() == GEMMA_SHA, "wrong Live tape")
    return dict(schema="strong-parent-row-mix-v1", llada_sha256=LLADA_SHA,
                gemma_sha256=GEMMA_SHA, cohorts=groups)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("llada_dir", "gemma_log", "manifest"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    print(json.dumps(sealed_mix(a.llada_dir, a.gemma_log, a.manifest), indent=2, sort_keys=True))

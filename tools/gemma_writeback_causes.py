"""Classify sampled writes and actual payments on sealed strict Gemma traces."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy


READER = "gemma-strict-pair-capacity.y0vC7gF9/audit.py"
READER_SHA = "31f6d857215613ce4dc8d58482bf90833bc7c14b589ab387b39428689233ed34"
CAUSES = ("admit", "edit", "revoke", "cold_noise", "warm_noise")


def require(condition, why):
    if not condition:
        raise ValueError(why)


def tally(events, *, offer=None, block_size=256):
    c = Counter()
    seen, accepted, due = set(), set(), {}
    initialized, previous_noise = set(), set()
    ordinal = None
    for e in events:
        p, = e["parts"]  # These three strict tiers have no concurrent successor.
        if ordinal != p["ordinal"]:
            require(not due and (ordinal is None or ordinal + 1 == p["ordinal"]), "block handoff")
            seen, accepted, ordinal = set(), set(), p["ordinal"]
            initialized, previous_noise = set(), set()
        selected, sample = set(p["rows"]), set(p["sampled"])
        require(set(due) == set(p["dirty_before"]) and sample <= selected, "unmatched input debt")
        if offer is not None:
            require(e["head_initialized_before"] == len(initialized) and e["head_mask_before"] == block_size - len(accepted)
                    and len(selected) <= offer and all(0 <= i < block_size for i in selected), "bad exposure state")
            if (e["route"] == p["phase"] == "drain" and not sample and not p["prefix"]
                    and selected == due.keys() and len(selected) == offer and len(initialized) < block_size):
                c["full_cold_drains"] += 1
                if previous_noise & selected:
                    c["one_tick_candidate_F"] += 1
        paid = [due.pop(i) for i in selected & due.keys()]
        if p["phase"] == "drain":
            require(len(paid) == len(selected) and not sample, "drain is not pure repayment")
            c["drain_F"] += 1
            c["drain_Q"] += len(paid)
            c["drain_noise_Q"] += sum(x.endswith("_noise") for x in paid)
            c["noise_only_drain_F"] += all(x.endswith("_noise") for x in paid)
            c["mixed_drain_F"] += (any(x.endswith("_noise") for x in paid)
                                    and any(not x.endswith("_noise") for x in paid))
        for cause in paid:
            c["paid_" + cause] += 1
        admit, edit, revoke, changed = (set(p[k]) for k in ("admitted", "edited", "revoked", "input_changed"))
        require((admit | edit | revoke | changed) <= sample and not admit & accepted
                and (edit | revoke) <= accepted and not edit & revoke and edit <= changed, "bad transition")
        noise = changed - admit - edit - revoke
        require(not noise & accepted, "uncategorized accepted edit")
        for name, rows in zip(CAUSES, (admit, edit, revoke, noise - seen, noise & seen)):
            due.update(dict.fromkeys(rows, name))
            c["created_" + name] += len(rows)
        accepted = (accepted | admit) - revoke
        seen |= sample
        initialized |= selected
        previous_noise = noise
        require(set(due) == set(p["dirty_after"]), "unmatched output debt")
        c["decoder_F"] += 1
        c["decoder_Q"] += len(selected)
        c["encoder_F"] += e["encoder_F"]
    require(not due and all(c["created_" + x] == c["paid_" + x] for x in CAUSES), "unpaid terminal debt")
    if offer is not None:
        c["one_tick_candidate_requests"] = int(c["one_tick_candidate_F"] > 0)
    return c


def run(root):
    reader = root / READER
    require(hashlib.sha256(reader.read_bytes()).hexdigest() == READER_SHA, "wrong evidence loader")
    r = runpy.run_path(str(reader))
    data = r["Inputs"](root)
    out, ordered = {}, {}
    for q in (32, 64, 128):
        cohorts = {key: Counter() for key in ("original30", "new60", "frozen90")}
        tapes, ids = [], {}
        for i, path, sha, summary in getattr(data, f"q{q}")():
            raw = json.loads(data.read(path, sha, metadata=False))
            es, _, _, has_layers = r["events_and_bill"](raw, q, summary)
            identity = r["identity"](raw)
            require(identity[0] == i and i not in ids, "duplicate or swapped case")
            ids[i] = identity
            stats = tally(es, offer=q)
            stats.update(requests=1, with_layer_widths=int(has_layers))
            for key in ("original30" if i < 30 else "new60", "frozen90"):
                cohorts[key].update(stats)
            tapes.append((i, sha))
        require(sorted(ids) == list(range(90)) and (not ordered or ids == ordered), "cohort drift")
        ordered = ids
        out[q] = dict(cohorts=cohorts, tape_set_sha256=r["digest"](json.dumps(sorted(tapes)).encode()))
    return dict(strict_panels=out, reader_sha256=READER_SHA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="n164 results root containing the sealed input loader and tapes")
    print(json.dumps(run(parser.parse_args().results.resolve()), sort_keys=True, indent=2))

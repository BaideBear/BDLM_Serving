"""Read-only audit of a complete A0 Q64 stream on n164."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys


B, Q, OPEN = 256, 64, 32
COHORTS = {"all90": (0, 90), "original30": (0, 30), "new60": (30, 90)}


def check_rebuild(trace):
    groups = []
    for i, event in enumerate(trace):
        if event["route"] != "rebuild":
            continue
        if i == 0 or trace[i - 1]["route"] != "rebuild":
            groups.append([])
        groups[-1].append(event)
    reordered = 0
    for group in groups:
        missing = set(p for e in group for p in e["positions"])
        dirty = set(group[0]["dirty_before_absolute"])
        assert len(missing) == sum(e["q"] for e in group)
        for e in group:
            assert set(e["dirty_before_absolute"]) == dirty <= missing
            want = sorted((sorted(dirty) + sorted(missing - dirty))[:Q])
            assert e["positions"] == want and not e["encoded"] and not e["sampled_absolute"]
            reordered += want != sorted(missing)[:Q]
            missing.difference_update(want)
            dirty.difference_update(want)
            assert e["dirty_after_absolute"] == sorted(dirty)
        assert not missing and not dirty
    return reordered


def check_l(l):
    trace = l["trace"]
    opened = []
    sampled = expert_calls = 0
    for tick, e in enumerate(trace):
        w = e["q"]
        assert e["tick"] == tick and 0 < w <= Q
        assert len(e["positions"]) == w and e["positions"] == sorted(set(e["positions"]))
        assert (e["decoder_F"], e["decoder_Q"]) == (1, w)
        assert e["encoder_F"] == int(e["encoded"]) and e["encoder_Q"] == B * e["encoder_F"]
        if e["route"] == "open32":
            p, = e["parts"]
            assert e["offer"] == w == OPEN and e["mask_layers"] == 30 and not e["encoded"]
            assert p["rows"] == p["sampled"] == list(range(OPEN))
            assert p["ordinal"] == e["opened"] == e["ordinal"] + 1
            assert p["age_before"] == 0 and p["age_after"] == 1
            assert tick and trace[tick - 1]["sampled_absolute"]
            opened.append(e["opened"])
        else:
            assert e["offer"] == Q
        if "tail_Q" in e:
            a, c = e["parts"]
            assert c["ordinal"] == a["ordinal"] + 1 and c["ordinal"] in opened
            assert e["mask_layers"] == 30 and 0 < e["tail_Q"] == len(c["rows"]) < w
            assert e["tail_sampled_Q"] == len(c["sampled"])
            if e["route"] == "drain":
                offer = e["drain_offer"]
                assert offer["rows"] == e["tail_Q"] and offer["sampled"] == e["tail_sampled_Q"]
                assert not any(offer[k] for k in ("head_accepted_eos", "tail_accepted_eos",
                                                  "upstream_invalid", "tail_incomplete"))
                assert not a["sampled"] and a["dirty_before"] == a["rows"] and not a["dirty_after"]
            sampled += e["tail_sampled_Q"]
            expert_calls += 60
    assert opened == l["opened"] == sorted(set(opened))
    assert opened == sorted(l["promoted"] + l["discarded"])
    assert sampled == l["post_open_sampled_Q"] and expert_calls == l["isolated_expert_calls"]
    assert not l["witness"]
    assert check_rebuild(trace) == l.get("rebuild_priority_reorders", 0)
    out = l["out"]
    assert out["decoder_F"] == len(trace) and out["decoder_Q"] == sum(e["q"] for e in trace)
    assert out["encoder_F"] == sum(e["encoder_F"] for e in trace)
    assert out["encoder_Q"] == B * out["encoder_F"] and out["F"] == len(trace) + out["encoder_F"]


def cohort(records, start, end):
    cases = [records[i] for i in range(start, end)]
    s = [case["S"] for case in cases]
    l = [case["L"]["out"] for case in cases]

    def arm(rows):
        totals = {k: sum(r[k] for r in rows) for k in ("correct", "N", "F", "decoder_Q")}
        return dict(cases=len(rows), **totals, macro_TPF=mean(r["N"] / r["F"] for r in rows),
                    pooled_TE=totals["N"] / totals["decoder_Q"])

    wins = sum(not a["correct"] and b["correct"] for a, b in zip(s, l))
    losses = sum(a["correct"] and not b["correct"] for a, b in zip(s, l))
    result = dict(S=arm(s), L=arm(l), quality=dict(wins=wins, losses=losses))
    assert result["L"]["correct"] - result["S"]["correct"] == wins - losses
    return result


def audit(path, refs_path):
    records = {}
    done = None
    start = None
    exit_ok = False
    refs = json.loads(refs_path.read_bytes())["cases"]
    with path.open() as f:
        for line in f:
            if line.startswith('{"kind":"case",'):
                case = json.loads(line)
                i = case["index"]
                assert i == len(records) == refs[i]["i"]
                s, l, ref = case["S"], case["L"], refs[i]
                for key in ("input_sha256", "F", "decoder_F", "encoder_F", "decoder_Q",
                            "N", "correct", "tape"):
                    assert s[key] == ref[key], (i, key)
                assert case["seed"] == ref["seed"] and s["output_ids"] == ref["ids"]
                assert case["S_projections"] == ref["projections"] and all(case["S_mother_checks"].values())
                assert case["S_optional_prefix_Q"] == ref["optional_prefix_Q"]
                assert s["input_sha256"] == l["out"]["input_sha256"]
                check_l(l)
                if not l["opened"]:
                    assert s == l["out"]
                records[i] = case
            elif line.startswith('{"kind":"done",'):
                assert done is None
                done = json.loads(line)
            elif line.startswith('{"kind":"formal_start",'):
                assert start is None
                start = json.loads(line)
            elif line.rstrip() == "A0_PIPE_EXIT=0":
                exit_ok = True
    assert exit_ok and len(records) == len(refs) == 90
    assert done["cases"] == 90 and done["status"] == "complete"
    sums = {"S": Counter(), "L": Counter()}
    pairs = Counter()
    for case in records.values():
        s, l = case["S"], case["L"]
        for arm, out in (("S", s), ("L", l["out"])):
            sums[arm].update({k: out[k] for k in (
                "correct", "N", "F", "decoder_F", "decoder_Q", "encoder_F", "encoder_Q")})
            sums[arm]["Q"] += out["decoder_Q"] + out["encoder_Q"]
        pairs.update(open_F=len(l["opened"]), OPEN_Q=OPEN * len(l["opened"]),
                     promoted=len(l["promoted"]), discarded=len(l["discarded"]),
                     post_open_sampled_Q=l["post_open_sampled_Q"], exposed_tasks=int(bool(l["opened"])),
                     sampled_after_open_tasks=int(l["post_open_sampled_Q"] > 0),
                     isolated_expert_calls=l["isolated_expert_calls"],
                     rebuild_priority_reorders=l.get("rebuild_priority_reorders", 0),
                     rescued=int(not s["correct"] and l["out"]["correct"]),
                     regressed=int(s["correct"] and not l["out"]["correct"]),
                     changed_ids=int(s["output_ids"] != l["out"]["output_ids"]))
    assert dict(pairs) == done["paired"]
    for arm, a in sums.items():
        assert dict(a, TPF=a["N"] / a["F"], TE=a["N"] / a["Q"]) == done[arm]
    cohorts = {name: cohort(records, *bounds) for name, bounds in COHORTS.items()}
    assert cohorts["all90"]["quality"] == dict(wins=pairs["rescued"], losses=pairs["regressed"])
    drain_stats = Counter(mixed_calls=0, borrowed_Q=0, sampled_Q=0, refresh_Q=0)
    for case in records.values():
        for e in case["L"]["trace"]:
            if e["route"] == "drain" and "tail_Q" in e:
                drain_stats.update(mixed_calls=1, borrowed_Q=e["tail_Q"], sampled_Q=e["tail_sampled_Q"],
                                   refresh_Q=e["tail_Q"] - e["tail_sampled_Q"])
    policy = start.get("opening_policy", "sparse-only")
    assert bool(drain_stats["mixed_calls"]) == (policy == "sparse-plus-eligible-drain")
    return dict(
        schema="gemma-q64-parent-open32-verified-v1", status="verified", model="gemma",
        q=Q, p=[1, 4], cases=90, sha256=sha256(path.read_bytes()).hexdigest(),
        opening_policy=policy, drain_actual=dict(drain_stats),
        primary_metrics=dict(macro_TPF="mean_i(N_i/F_i)", pooled_TE="sum_i(N_i)/sum_i(decoder_Q_i)",
                             quality="wins: L correct and S incorrect; losses: S correct and L incorrect"),
        cohorts=cohorts, paired=done["paired"],
        legacy_ledger=dict(definitions=dict(TPF="sum_i(N_i)/sum_i(F_i)",
                                            TE="sum_i(N_i)/sum_i(decoder_Q_i+encoder_Q_i)"),
                           S=done["S"], L=done["L"]),
    )


if __name__ == "__main__":
    assert __debug__
    print(json.dumps(audit(*(Path(p) for p in sys.argv[1:])), indent=2, allow_nan=False))

"""Combine the two A800 halves of one Q8/Q16 tier into a Q4-style compact seal.

Self-contained stdlib-only seal for n164.  It writes a compact per-tier JSON
with the same ``rows`` / ``all90`` / ``original30`` / ``new60`` field names as
the released Q4 seal, plus ``S``/``paid`` bills and tpf directions.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

PROTOCOL = "llada-paid-eos-small-q8q16-v1"
TIER_LANES = {"Q8": ("A0", "A1"), "Q16": ("A2", "A3")}
TIER_OFFER = {"Q8": 8, "Q16": 16}
A800_DEVICES = {
    "A0": "GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1",
    "A1": "GPU-861c9b5d-1e73-2550-f832-b73988bc64ff",
    "A2": "GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5",
    "A3": "GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c",
}


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def summary(rows):
    """Same shape as the released Q4 seal summary."""
    def arm(name):
        data = [r[name] for r in rows]
        n, f, q = (sum(item[k] for item in data) for k in ("N", "F", "Q"))
        return dict(correct=sum(item["correct"] for item in data), N=n, F=f, Q=q,
                    macro_TPF=mean(item["N"] / item["F"] for item in data),
                    decoder_TE=n / q,
                    failures=sum(item["failure"] is not None for item in data))

    directions = [r["paid"]["N"] * r["S"]["F"] - r["S"]["N"] * r["paid"]["F"]
                  for r in rows]
    return dict(cases=len(rows), S=arm("S"), paid=arm("paid"),
                same_ids=sum(r["checks"]["same_ids"] for r in rows),
                tpf_higher=sum(d > 0 for d in directions),
                tpf_tied=directions.count(0),
                tpf_lower=sum(d < 0 for d in directions),
                S_only=sum(r["S"]["correct"] and not r["paid"]["correct"] for r in rows),
                paid_only=sum(r["paid"]["correct"] and not r["S"]["correct"] for r in rows),
                triggered=sum(r["checks"]["triggered"] for r in rows),
                pay_F=sum(r["checks"]["pay_F"] for r in rows),
                pay_Q=sum(r["checks"]["pay_Q"] for r in rows))


def _arm_ok(arm, offer):
    return (0 < arm["F"] <= arm["Q"] <= offer * arm["F"] and arm["N"] >= 0
            and isinstance(arm["correct"], bool))


def seal_tier(archive, tier, samples_manifest):
    require(tier in TIER_LANES, "tier must be Q8 or Q16")
    lanes, offer = TIER_LANES[tier], TIER_OFFER[tier]
    manifest = json.loads(Path(samples_manifest).read_text())
    tasks = manifest["samples"]
    by_index = {r["index"]: r for r in tasks}
    require(len(by_index) == 90 and set(by_index) == set(range(90)), "frozen90 panel")
    rows, receipts, metas, fingerprints = [], {}, [], set()
    for lane in lanes:
        folder = Path(archive) / lane
        exit_text = (folder / "exit").read_text().strip()
        require(exit_text == "0 0", "%s: exit %r" % (lane, exit_text))
        raw = (folder / "stdout.jsonl").read_bytes()
        require(raw.endswith(b"\n"), "%s: truncated stream" % lane)
        data = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        kinds = [r.pop("kind") for r in data]
        require(kinds == ["registration", "start"] + ["case"] * 45 + ["complete"],
                "%s: unexpected records %r" % (lane, kinds))
        reg, start, *cases, end = data
        require(reg["lane"] == start["lane"] == end["lane"] == lane, "%s: lane drift" % lane)
        require(reg["tier"] == tier and reg["offer"] == offer, "%s: tier/offer drift" % lane)
        require(reg["protocol"] == PROTOCOL, "%s: protocol drift" % lane)
        require(reg["p"] == [1, 8] and reg["thresholds"] == [.85, .50]
                and reg["cap"] == 2048, "%s: profile drift" % lane)
        require(reg["samples_sha256"] == manifest["samples_sha256"],
                "%s: wrong frozen panel" % lane)
        require(digest(reg["files"]) == reg["source"], "%s: source digest drift" % lane)
        require(reg["cases"] == len(reg["indices"]) == 45, "%s: not 45 indices" % lane)
        composition = reg["composition"]
        require(all(v == {"cases": 15, "original": 5, "new": 10}
                    for v in composition.values()), "%s: half not balanced" % lane)
        require(start["gpu"] == A800_DEVICES[lane], "%s: wrong device" % lane)
        hashes = [r.pop("hash") for r in cases]
        require(end["cases"] == hashes and end["passed"] is True and not end["failures"],
                "%s: terminal ledger drift" % lane)
        # Re-walk with the popped hashes for a strict byte check.
        for r, h in zip(cases, hashes):
            require(digest(r) == h, "%s #%s: case hash drift" % (lane, r["index"]))
            ref = by_index[r["index"]]
            require(all(r[k] == ref[k] for k in ("index", "task_id", "dataset", "seed")),
                    "%s #%s: identity drift" % (lane, r["index"]))
            s, p, c = r["S"], r["paid"], r["checks"]
            require(_arm_ok(s, offer) and _arm_ok(p, offer),
                    "%s #%s: invalid bill" % (lane, r["index"]))
            require(c["same_ids"] == (s["ids_sha256"] == p["ids_sha256"]),
                    "%s #%s: same_ids mismatch" % (lane, r["index"]))
            if c["same_ids"] and s["failure"] == p["failure"]:
                require((s["N"], s["correct"]) == (p["N"], p["correct"]),
                        "%s #%s: same output/different score" % (lane, r["index"]))
            if c["triggered"]:
                require(p["F"] == c["signal_F"] + c["pay_F"],
                        "%s #%s: unpaid signal" % (lane, r["index"]))
                require(c["pay_F"] == (c["pay_Q"] + offer - 1) // offer,
                        "%s #%s: settlement not billed at offer" % (lane, r["index"]))
            else:
                require(c["signal_F"] is None and c["pay_F"] == c["pay_Q"] == 0
                        and s == p, "%s #%s: unexpected no-trigger divergence"
                        % (lane, r["index"]))
            rows.append(dict(r, lane=lane))
        receipts[lane] = dict(path=str(folder / "stdout.jsonl"),
                              sha256=sha256(raw).hexdigest(), gpu=start["gpu"],
                              source_sha256=reg["source"], exit=exit_text,
                              scorer=start["scorer"],
                              weights_sha256=digest(start["weights"]))
        metas.append(reg)
        fingerprints.add((reg["source"], start["scorer"], digest(start["weights"])))
    require(len(fingerprints) == 1, "lanes disagree on source/scorer/weights")
    rows.sort(key=lambda r: r["index"])
    require([r["index"] for r in rows] == list(range(90)), "broken 90 partition")
    comp90 = {}
    for r in rows:
        c = comp90.setdefault(r["dataset"], dict(cases=0, original=0, new=0))
        c["cases"] += 1
        c["original" if r["index"] < 30 else "new"] += 1
    require(all(v == {"cases": 30, "original": 10, "new": 20}
                for v in comp90.values()), "tier is not 90-balanced")
    first = metas[0]
    return dict(protocol=first["protocol"], tier=tier, offer=offer,
                samples_sha256=first["samples_sha256"],
                source_sha256=first["source"],
                scorer_sha256=receipts[lanes[0]]["scorer"],
                weights_manifest_sha256=receipts[lanes[0]]["weights_sha256"],
                devices={lane: A800_DEVICES[lane] for lane in lanes},
                receipts=receipts, all90=summary(rows),
                original30=summary(rows[:30]), new60=summary(rows[30:]),
                by_device={lane: summary([r for r in rows if r["lane"] == lane])
                           for lane in lanes},
                rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tier", required=True, choices=tuple(TIER_LANES))
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--samples", type=Path, required=True,
                    help="frozen90 manifest with the samples list")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    doc = seal_tier(a.archive, a.tier, a.samples)
    a.out.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: doc[k] for k in ("protocol", "tier", "offer",
                                         "samples_sha256", "source_sha256")}, indent=2))
    print("WROTE", a.out, a.out.stat().st_size)


if __name__ == "__main__":
    main()

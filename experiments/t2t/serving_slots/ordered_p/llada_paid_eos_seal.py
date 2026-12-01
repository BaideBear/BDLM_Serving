"""Verify and combine the six n164-hosted Q4 paired worker streams."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .llada_paid_eos_formal import LANES, PROTOCOL
from .llada_paid_eos_probe import digest, require
from .llada_successor_writes import SAMPLES_SHA
from ..shared_fixed_shard import DEVICES
from ..shared_llada_worker import SCORER_SHA, weight_manifest
from tools.frozen90_six_shards import MANIFEST, split

FORMAL_SOURCE_SHA = "c7d08c1a50d1b5b96ddf8df864241f1c09215a8c3bd1c514849bec42bf392c37"


def summary(rows):
    def arm(name):
        data = [r[name] for r in rows]
        n, f, q = (sum(item[k] for item in data) for k in ("N", "F", "Q"))
        return dict(correct=sum(item["correct"] for item in data), N=n, F=f, Q=q,
                    macro_TPF=mean(item["N"]/item["F"] for item in data), decoder_TE=n/q,
                    failures=sum(item["failure"] is not None for item in data))
    directions = [r["paid"]["N"]*r["S"]["F"]-r["S"]["N"]*r["paid"]["F"] for r in rows]
    return dict(cases=len(rows), S=arm("S"), paid=arm("paid"),
                same_ids=sum(r["checks"]["same_ids"] for r in rows),
                tpf_higher=sum(d>0 for d in directions), tpf_tied=directions.count(0),
                tpf_lower=sum(d<0 for d in directions),
                S_only=sum(r["S"]["correct"] and not r["paid"]["correct"] for r in rows),
                paid_only=sum(r["paid"]["correct"] and not r["S"]["correct"] for r in rows),
                triggered=sum(r["checks"]["triggered"] for r in rows),
                pay_F=sum(r["checks"]["pay_F"] for r in rows),
                pay_Q=sum(r["checks"]["pay_Q"] for r in rows))


def seal(paths):
    require(set(paths) == set(LANES), "Must supply all six lanes exactly once")
    shards = split(json.loads(MANIFEST.read_bytes())["samples"])
    rows, manifests, fingerprints = [], {}, set()
    for lane, board in LANES.items():
        path = paths[lane]
        exits = (("worker.exit",["0"]),("launcher.exit",["0"])) if lane.startswith("H") else (
            ("exit",["0","0"]),)
        require(all(path.with_name(name).read_text().split() == ok for name,ok in exits),
                f"{lane}: worker/relay did not exit cleanly")
        holder = None
        if lane.startswith("H"):
            holder = json.loads(path.with_name("holder-verified.json").read_bytes())
            require(holder["gpu_uuid"] == DEVICES[board]
                    and holder["after_pid"] == holder["sole_compute_pid"] > 0
                    and holder["before_pid"] != holder["after_pid"], f"{lane}: holder not restored")
        raw = path.read_bytes()
        require(raw.endswith(b"\n"), f"{lane}: truncated stream")
        # Only parse structured stdout; stderr is not proof of completion.
        data = [json.loads(line) for line in raw.splitlines() if line.startswith(b"{")]
        require([r.pop("kind") for r in data] == ["registration","start"]+["case"]*15+["complete"],
                f"{lane}: unexpected or incomplete records")
        reg, start, *cases, end = data
        expected = shards[board]
        indices = [r["index"] for r in expected]
        require(reg["indices"] == end["indices"] == indices and reg["lane"] == start["lane"] ==
                end["lane"] == lane and start["gpu"] == DEVICES[board]
                and reg["protocol"] == PROTOCOL and reg["p"] == [1,8] and reg["offer"] == 4
                and reg["thresholds"] == [.85,.50] and reg["cap"] == 2048
                and reg["samples_sha256"] == SAMPLES_SHA and digest(reg["sources"]) == reg["source_sha256"],
                f"{lane}: inputs, device or protocol mismatch")
        fingerprints.add((reg["source_sha256"],start["scorer"],digest(start["weights"])))
        hashes = []
        for r, ref in zip(cases, expected, strict=True):
            h = r.pop("hash")
            require(digest(r) == h and all(r[k] == ref[k] for k in ("index","task_id","dataset","seed")),
                    f"{lane}: case bytes or identity drift")
            s, p, c = r["S"], r["paid"], r["checks"]
            require(c["same_ids"] == (s["ids_sha256"] == p["ids_sha256"])
                    and all(0 < a["F"] <= a["Q"] <= 4*a["F"] and a["N"] >= 0
                            and isinstance(a["correct"],bool) for a in (s,p)),
                    f"{lane} #{r['index']}: invalid bill or delivery")
            if c["same_ids"] and s["failure"] == p["failure"]:
                require((s["N"],s["correct"]) == (p["N"],p["correct"]), "Same output/different score")
            if c["triggered"]:
                require(p["F"] == c["signal_F"] + c["pay_F"] and
                        c["pay_F"] == (c["pay_Q"]+3)//4, "Unpaid final debt")
            else:
                require(c["signal_F"] is None and c["pay_F"] == c["pay_Q"] == 0 and s == p,
                        "Unexpected no-trigger divergence")
            hashes.append(h)
            rows.append(dict(lane=lane, **r))
        require(end["cases"] == hashes, f"{lane}: terminal ledger drift")
        manifests[lane] = dict(path=str(path), sha256=sha256(raw).hexdigest(), gpu=start["gpu"],
                               source_sha256=reg["source_sha256"], holder=holder)
    require(fingerprints == {(FORMAL_SOURCE_SHA, SCORER_SHA, digest(weight_manifest()))},
            "Unregistered source, scorer or weights across six lanes")
    rows.sort(key=lambda r:r["index"])
    require([r["index"] for r in rows] == list(range(90)), "Wrong/broken six-board partition")
    return dict(protocol=PROTOCOL, samples_sha256=SAMPLES_SHA, source_sha256=FORMAL_SOURCE_SHA,
                scorer_sha256=SCORER_SHA, weights_manifest_sha256=digest(weight_manifest()),
                receipts=manifests, all90=summary(rows),
                original30=summary(rows[:30]), new60=summary(rows[30:]),
                by_device={k:summary([r for r in rows if r["lane"].startswith(k[0])])
                           for k in ("H800","A800")}, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("streams", nargs=6, metavar="LANE=PATH")
    a = ap.parse_args()
    print(json.dumps(seal({lane:Path(path) for lane,path in
                           (arg.split("=",1) for arg in a.streams)}), indent=2, allow_nan=False))

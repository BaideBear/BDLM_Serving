"""Validate six immutable lane streams from the eight-case Q64 pilot."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .llada_successor_fork import PROTOCOL, digest, require
from .llada_open32_run import SAMPLES_SHA


LANES = {
    "H0": ("GPU-ceadb3cd-e63f-1446-a2d5-a291144f8efb", [0, 30]),
    "H4": ("GPU-d3bdc2bc-d19d-e98f-ac79-ab9c6e887e0e", [1, 31]),
    "A0": ("GPU-d3c3fc9c-b15d-9776-9094-7d3b85b705c1", [2]),
    "A1": ("GPU-861c9b5d-1e73-2550-f832-b73988bc64ff", [3]),
    "A2": ("GPU-1d5b27ea-c99d-15a4-af2b-fd82c414a0c5", [32]),
    "A3": ("GPU-94c61e79-d80b-cae2-d85f-6bd2a2c99a1c", [33]),
}


def read_lane(lane, raw):
    events = [json.loads(line) for line in raw.splitlines() if line.lstrip().startswith(b"{")]
    require(len(events) >= 2 and all(ev["protocol"] == PROTOCOL for ev in events), "Unknown stream")
    reg, *cases, end = events
    uuid, indices = LANES[lane]
    require(reg["kind"] == "registration" and reg["stack"]["gpu"] == uuid and
            reg["stack"]["q"] == 64 and reg["stack"]["p"] == [1,8] and reg["stack"]["m2t"] == .85
            and reg["stack"]["t2t"] == .5 and reg["gate"]["status"] == "pass"
            and reg["panel"] == SAMPLES_SHA and end["kind"] == "complete" and
            end["indices"] == reg["indices"] == [r["index"] for r in cases] == indices,
            "Bad registration, incomplete stream or wrong shard")
    require(all(r["kind"] == "case" and r["legacy_parent_checked"] == lane.startswith("H")
                for r in cases), "Incorrect parent provenance")
    for r in cases:
        for k in ("kind","protocol"):
            r.pop(k)
    require([digest(r) for r in cases] == end["cases"], "Case digest mismatch")
    return reg, cases


def collect(paths):
    require(set(paths) == set(LANES), "Requires six lanes")
    cases, manifest, common = [], {}, None
    for lane in LANES:
        path = paths[lane]
        require((path.parent/"exit").read_text().split() == (["0"] if lane.startswith("H") else ["0","0"]),
                "Worker or relay did not exit cleanly")
        raw = path.read_bytes()
        if lane.startswith("A"):
            require((path.parent/"verified.sha256").read_text().split()[0] == sha256(raw).hexdigest(),
                    "Relay receipt changed")
        reg, rows = read_lane(lane, raw)
        identity = (reg["source"], reg["panel"], *(reg["stack"][k] for k in ("weights","scorer","files")))
        require(common is None or common == identity, "Mixed executable, weights, scorer or panel")
        common = identity
        manifest[lane] = dict(stream_sha256=sha256(raw).hexdigest(), gpu=reg["stack"]["gpu"],
                              runtime=[reg["stack"][k] for k in ("torch","transformers","cuda")])
        cases.extend(dict(lane=lane, **r) for r in rows)
    forks = [r["fork"] for r in cases if r["fork"]]
    measured = [f for f in forks if f["measured"]]
    arms = {}
    for k in ("base","defer"):
        arms[k] = dict(correct=sum(r[k]["correct"] for r in cases),
                       failures=sum(bool(r[k]["failure"]) for r in cases),
                       macro_TPF=mean(r[k]["N"]/r[k]["F"] for r in cases),
                       decoder_TE=sum(r[k]["N"] for r in cases)/sum(r[k]["Q"] for r in cases))
    return dict(protocol=PROTOCOL, source_sha256=common[0], panel=common[1], manifest=manifest,
                cases=sorted(cases,key=lambda r:r["index"]), pilot_only=True, arms=arms,
                opportunities=len(forks), second_measured=len(measured),
                next_same=sum(f["measured"]["same_token"] for f in measured),
                next_same_and_pass=sum(f["measured"]["same_token"] and f["measured"]["passes"]
                                       for f in measured),
                after_head_payment=sum(f["paid_head_writes"]>0 for f in measured),
                defer_only=sum(r["defer"]["correct"] and not r["base"]["correct"] for r in cases),
                base_only=sum(r["base"]["correct"] and not r["defer"]["correct"] for r in cases))


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    for name in LANES:
        parser.add_argument("--"+name, type=Path, required=True)
    print(json.dumps(collect(vars(parser.parse_args())),indent=2,allow_nan=False))

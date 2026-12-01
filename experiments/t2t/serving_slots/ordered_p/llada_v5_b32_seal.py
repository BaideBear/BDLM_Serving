"""CPU-only verifier for the A1 v5 Q=B relay; never writes without --seal."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .llada_v5_b32 import A1, B, CAP, FROZEN_P_SHA, PROTOCOL, SAMPLES_SHA
from .llada_v5_b32 import account, digest, pair_gate, require, summarize

MASK = 156895


def audit(root, source_root):
    cases, hashes = [], {}
    preflight, qualification, terminal = None, None, None
    starts, ends, physical = [], [], []
    log = root/"run.log"
    exit_file = root/"exit"
    exit_codes = exit_file.read_text().split() if exit_file.is_file() else None
    raw_hash = sha256()

    def check_case(case):
        s, l = (account(case["arms"][arm], case["origin"], CAP, MASK, arm) for arm in ("S", "L"))
        require(case["exposed"] is pair_gate(s, l) and not s["opened"]
                and re.fullmatch(r"[0-9a-f]{64}", case["same_device_parent_sha256"]),
                f"Invalid pair or missing same-device parent at #{case['index']}")
        for r in (s, l):
            require(not r["failure"] or (not r["output_ids"] and not r["correct"] and r["N"] == 0),
                    "A failed request was credited")
            require(r["OPEN_Q"] == B*r["OPEN_F"] and r["OPEN_F"] ==
                    r["early_OPEN_F"]+r["boundary_OPEN_F"], "Inconsistent tagged OPEN costs")

    with log.open("rb") as stream:
        for line in stream:
            raw_hash.update(line)
            if not line.endswith(b"\n"):
                require(exit_codes is None, "Truncated terminal log")
                break
            if line.startswith(b"START "):
                starts.append(line.decode().strip())
            elif line.startswith(b"END "):
                ends.append(line.decode().strip())
            if not line.startswith(b"{"):
                continue
            row = json.loads(line)
            kind = row.pop("kind", None)
            if kind is None:
                continue
            require(terminal is None, "Receipt after terminal")
            if kind == "preflight":
                require(row["protocol"] == PROTOCOL and row["samples"] == SAMPLES_SHA
                        and row["frozen_p"] == FROZEN_P_SHA and row["q"] == B
                        and row["threshold"] == [.85, .50] and row["p"] == [1, 8]
                        and row["source"] == digest(row["files"]) and
                        (preflight is None or row == preflight), "Preflight drift")
                preflight = row
            elif kind == "physical_gate":
                require(not physical and row == dict(full_shape=B, mixed_shape=3, masked_dirty_exact=True,
                         legal_parent_effect=True, successor_in_block_effect=True,
                         successor_invisible_to_head=True), "Missing strict causal gate")
                physical.append(row)
            elif kind == "qualification_ineligible":
                require(qualification is None and not cases, "Late qualification attempt")
            elif kind == "qualification":
                require(qualification is None and preflight and physical == [row["probe"]],
                        "Qualification order")
                qsha = row.pop("sha256")
                require(qsha == digest(row), "Qualification seal drift")
                stack = row["stack"]
                require(stack["protocol"] == PROTOCOL and stack["gpu"] == A1 and stack["cap"] == CAP
                        and stack["q"] == B and stack["p"] == [1, 8]
                        and stack["source"] == preflight["source"] and stack["files"] == preflight["files"],
                        "Qualification stack drift")
                check_case(row["case"])
                arm = row["case"]["arms"]["L"]
                require(not arm["failure"] and any(e.get("open", {}).get("kind") == "tail"
                        and e["updates"] and e["open"]["block_start"] in arm["promoted"]
                        for e in arm["trace"]), "Unqualified actual tail")
                qualification = dict(sha256=qsha, **row)
            elif kind == "case":
                require(qualification and row.pop("qualification_sha256") == qsha
                        and row["index"] == len(cases) < 90, "Unqualified or duplicate case")
                h = row.pop("case_sha256")
                require(h == digest(row), "Case seal drift")
                check_case(row)
                cases.append(row)
                hashes[str(row["index"])] = h
            elif kind == "complete":
                require(len(cases) == 90 and row["cases"] == hashes
                        and row["qualification_sha256"] == qsha and any(c["exposed"] for c in cases),
                        "Invalid terminal case map")
                terminal = row
            else:
                raise ValueError(f"Unexpected record: {kind}")
    if preflight:
        for name, h in preflight["files"].items():
            require(sha256((source_root/name).read_bytes()).hexdigest() == h, f"Source drift: {name}")
    complete = bool(terminal and exit_codes == ["0", "0"])
    result = dict(protocol=PROTOCOL, status="complete" if complete else (
                  "terminated_partial" if exit_codes is not None else "running"),
                  verified_count=len(cases), missing=list(range(len(cases), 90)), exit=exit_codes)
    if exit_codes == ["0", "0"]:
        require(complete and len(starts) == len(ends) == 1 and "worker_rc=0" in ends[0]
                and re.search(r"worker_pid=(\d+)", starts[0]).group(1)
                == re.search(r"worker_pid=(\d+)", ends[0]).group(1)
                and A1 in starts[0], "Clean worker and relay exit not established")
        cohorts = summarize(cases)
        require(terminal["cohorts"] == cohorts, "Aggregate drift")
        counts = Counter()
        for c in cases:
            l = c["arms"]["L"]
            for e in l["trace"]:
                if e["head_dense"]:
                    counts["L_dense_full" if len(e["head_rows"]) == B else "L_dense_ragged"] += 1
                if e["phase"] == "open32":
                    counts[e["open"]["kind"]+"_Q"] += e["q"]
                    if e["open"]["kind"] == "tail":
                        counts["tail_accepted"] += len(e["updates"])
                        counts["tail_calls_with_acceptance"] += bool(e["updates"])
            counts["L_discard_Q"] += l["discarded_tail_Q"]
        result.update(cohorts=cohorts, attribution=dict(counts), case_hashes=hashes,
                      archive_sha256=raw_hash.hexdigest(), preflight=preflight, start=starts[0],
                      end=ends[0], qualification_sha256=qsha,
                      qualification_index=qualification["case"]["index"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seal", action="store_true")
    args = p.parse_args()
    result = audit(args.root, args.root/"source")
    if args.seal:
        require(result["status"] == "complete", "Refusing a formal seal for a partial relay")
        payload = (json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
        dst = args.root/"formal-v5-b32-frozen90.json"
        if dst.exists():
            require(dst.read_bytes() == payload, "Existing seal differs")
        else:
            with dst.open("xb") as f:
                f.write(payload)
        result["seal"] = str(dst)
        result["seal_sha256"] = sha256(payload).hexdigest()
    print(json.dumps({k: v for k, v in result.items() if k not in ("preflight", "case_hashes")},
                     separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()

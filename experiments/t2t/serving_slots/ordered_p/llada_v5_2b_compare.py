"""Read-only paired comparison of sealed v5 Q64 and the established endpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.t2t.serving_slots.ordered_p.llada_v5_2b import (
    CAP, FROZEN_P_SHA, PROTOCOL, digest, require,
)
from experiments.t2t.serving_slots.ordered_p.llada_open32_run import SAMPLES_SHA
from experiments.t2t.serving_slots.ordered_p.paired_s import ID, summarize

W2_SHA = "3569a3fc7485afd4659dc63c5456e0a5b03b15ed775abc862f5617a3debac8ce"
DIRECT_SHA = "7a7af2af437ec07116c1020510a42fe11aa647dbcf33167e46eafbf2de2c69e2"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    require(expected is None or sha256(raw).hexdigest() == expected, f"Hash mismatch: {path}")
    return json.loads(raw)


def bill(row):
    require(type(row["correct"]) is bool and row["F"] > 0 and row["Q"] > 0 and row["N"] >= 0,
            "Invalid comparison bill")
    return dict(correct=row["correct"], N=row["N"], F=row["F"], decoder_Q=row["Q"])


def join(ref, row, prompt_field=None):
    require(all(ref[k] == row[k] for k in ID), "Frozen task identity mismatch")
    if prompt_field is not None:
        require(ref["input_sha256"] == row[prompt_field], "Prompt hash mismatch")


def new_rows(root):
    compact = read(root/"compact-verified.json")
    log = root/"run.log"
    require(compact["status"] == "complete" and compact["verified_count"] == 90
            and compact["protocol"] == PROTOCOL and compact["frozen_samples"] == SAMPLES_SHA
            and compact["run_log_sha256"] == file_hash(log)
            and (root/"exit").read_text().split() == ["0", "0"], "Q64 not sealed")
    out = []
    with log.open() as stream:
        for line in stream:
            if not line.startswith('{"kind":"case",'):
                continue
            row = json.loads(line)
            require(row["index"] == len(out)
                    and row["qualification_sha256"] == compact["qualification_sha256"],
                    "Out-of-order or foreign case")
            out.append({**{k: row[k] for k in (*ID, "input_sha256")}, **bill(row)})
    require(len(out) == 90, "Incomplete Q64")
    return out


def small_arms(root, new):
    out = {}
    seals = {}
    for q in (4, 8, 16):
        for arm in ("S", "L"):
            out[f"v5_Q{q}_{arm}"] = {}
        for seat in ("H0", "H4"):
            shard = root/seat/f"q{q}"
            reg_hash = file_hash(shard/"registration.json")
            reg = read(shard/"registration.json", reg_hash)
            done = read(shard/"complete.json")
            stack = reg["stack"]
            require(done["registration_sha256"] == reg_hash and reg["cap"] == CAP
                    and reg["samples_sha256"] == SAMPLES_SHA and reg["frozen_p_sha256"] == FROZEN_P_SHA
                    and stack["protocol"] == "llada21-tail-open32-v5-no-E"
                    and (stack["q"], stack["p"], stack["m2t"], stack["t2t"]) == (q, [1, 8], .85, .50),
                    f"Nonmatching small-Q shard {shard}")
            seals[f"Q{q}_{seat}"] = file_hash(shard/"complete.json")
            for i in reg["indices"]:
                for arm in ("S", "L"):
                    name = f"{i:02}-{arm}.json"
                    row = read(shard/name, done["cases"][name])
                    join(new[i], row, "input_sha256")
                    dst = out[f"v5_Q{q}_{arm}"]
                    require(i not in dst and row["arm"] == arm
                            and row["registration_sha256"] == reg_hash
                            and row["decoder_Q"] == row["Q"] and row["decoder_F"] == row["F"],
                            "Small-Q arm or bill mismatch")
                    dst[i] = bill(row)
    require(all(set(group) == set(range(90)) for group in out.values()), "Incomplete small-Q arm")
    return out, seals


def w2_arms(root, new):
    source = root/"compact.ndjson"
    require(file_hash(source) == W2_SHA, "Unexpected W2 control")
    out = {arm: {} for arm in ("flow_w2", "active_w2")}
    for line in source.read_text().splitlines():
        row = json.loads(line)
        i = row["index"]
        join(new[i], row, "prompt_sha256")
        for arm, rows in out.items():
            m = row[arm]
            require(i not in rows and row["fresh_matches_archive"]
                    and m["F"] == m["one"]+m["two"]
                    and m["Q"] == (64*m["F"] if arm == "flow_w2" else 32*m["one"]+64*m["two"]),
                    "W2 physical bill mismatch")
            rows[i] = bill(m)
    require(all(set(group) == set(range(90)) for group in out.values()), "Incomplete W2")
    return out


def old_arm(root, new):
    done = read(root/"complete.json", DIRECT_SHA)
    meta = read(root/"run.json", done["run_sha256"])
    require(done["status"] == "complete" and meta["samples_sha256"] == SAMPLES_SHA
            and (meta["offer"], meta["max_new_tokens"], meta["route"]) == (64, CAP, "dense_joint")
            and meta["moe_isolation"]["enabled"] and meta["indices"] == list(range(90)),
            "Unexpected .90 direct endpoint")
    out = {}
    for i in range(90):
        name = f"{i:02}.json"
        row = read(root/name, done["cases"][name])
        join(new[i], row)
        # The old source checked the same canonical native prompt files at run
        # time, but its case receipt stores the reference path, not the hash.
        require(row["reference"] == f"{meta['reference']}/{i:02}-native32.json"
                and row["prompt_encoding"] == "chat_template"
                and row["F"] == row["decoder_F"] and row["Q"] == row["decoder_Q"],
                "Old direct input reference or bill mismatch")
        out[i] = bill(row)
    return out


def compare(root):
    new = new_rows(root)
    base = root.parent.parent
    arms, seals = small_arms(base/"ordered-open32-paired-h-v1", new)
    arms.update(w2_arms(base/"llada-flow-active-w2-h4-v1", new))
    arms["direct64_90_isolated"] = old_arm(root.parent/"full2b-llada-q64-a2-moe-r1/run", new)
    cohorts = dict(all90=range(90), original30=range(30), new60=range(30, 90))
    return dict(protocol=PROTOCOL, frozen_samples=SAMPLES_SHA,
                compact_sha256=file_hash(root/"compact-verified.json"),
                references=dict(small=seals, w2=W2_SHA, direct64_90_isolated=DIRECT_SHA),
                contrasts={name: {k: summarize([(new[i], ref[i]) for i in ids])
                                  for k, ids in cohorts.items()} for name, ref in arms.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(compare(cli.parse_args().root), indent=2, allow_nan=False))

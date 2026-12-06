"""Seal complete SDAR sampling shards into an estimator-only numeric export."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path


MENU = [4, 8, 16, 32]
PATHS = ("native", "uniform", "flow2")
INPUT_SHA = "78eb5cb4bb009f2fc188ed5386aa4bc6abe75d4aba1c0a769e60b1f06ee0a493"
CONFIG_SHA = "41cd57f096e860c654353d7aa6f4e19285159879e30d0bb984c3434d803e2f74"
ENTRIES_SHA = "6fb0521ee2417ab3f09ec406dc3e839311ae9a33cd92fb13ab66762d7804a210"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def compact(file, entry, path, eos):
    counts = Counter()
    hashed = sha256()
    states = []
    last = None
    ended = False
    with file.open("rb") as src:
        for raw in src:
            hashed.update(raw)
            r = json.loads(raw)
            kind = r["kind"]
            require(not ended and (last is not None or kind == "start"), "unexpected record")
            if kind == "start":
                require(last is None and r["path"] == path and all(
                    r[k] == entry[k] for k in ("index", "cohort", "task_id", "seed", "input_sha256")
                ), "wrong trajectory or prompt")
            elif kind == "source":
                require(path == "flow2" and last == "start", "unexpected W2 provenance")
            elif kind in ("decision", "bootstrap_mother"):
                m, s, scan = r["mother"], r["state"], r["scan"]
                require(r["path"] == path and not counts["terminal"], "trajectory continued after stop")
                if path == "flow2":
                    require(kind == "decision" and r["variant"] == "stock_w2_sdar"
                            and m["Q"] == 64 and last in ("source", "decision")
                            and (s is None) == r["terminal"] == m["done"],
                            "not a stock W2 mother")
                else:
                    require(s is not None and (last == "start") == (kind == "bootstrap_mother"),
                            "invalid bootstrap boundary")
                if s is not None:
                    require(s["head"] == m["head_after" if path == "flow2" else "head_before"],
                            "state belongs to the wrong physical block")
                for k in ("F", "Q", "M2T", "M2T_in_cap", "padding_M2T"):
                    counts[k] += m[k]
                counts["terminal"] += int(m["done"])
                if kind == "bootstrap_mother" or s is None:
                    require(not scan and (s is not None or path == "flow2" and m["done"]),
                            "invalid unscanned state")
                else:
                    menu = s["menu"]
                    require(menu in (MENU, MENU + [64]) and [a["offer"] for a in scan] == menu,
                            "missing, illegal or out-of-order probe")
                    h = [s[k] for k in ("valid", "M", "U", "D")]
                    v, masks, cold, dirty = h
                    require(0 < v <= 32 and 0 <= masks <= v and min(cold, dirty) >= 0
                            and cold + dirty <= v, "invalid head state")
                    arms = []
                    for a in scan:
                        f, q, y = (a[k] for k in ("F", "Q", "M2T"))
                        require(f == 1 and 0 < q <= a["offer"] and 0 <= y <= q
                                and y == a["M2T_in_cap"] + a["padding_M2T"] == len(a["updates"])
                                and a["T2T"] == 0 and (a["offer"] != 64 or q == 64),
                                "probe counters disagree")
                        arms.append([y, f, 0, q, a["dN"]])
                        counts["probe_F"] += f
                        counts["probe_Q"] += q
                    # Positions 2 and 7 are the estimator contract. Do not invent
                    # tail or mother metadata; raw traces remain the audit source.
                    states.append([len(states), s["head"], h, None, None, None, None, arms])
            elif kind == "summary":
                require(counts["terminal"] == 1 and r["status"] == "complete" and r["path"] == path
                        and all(r[k] == counts[k] for k in (
                            "F", "Q", "M2T", "M2T_in_cap", "padding_M2T", "probe_F", "probe_Q")),
                        "incomplete trajectory or receipt mismatch")
                ids = r["output_ids"]
                require(0 < len(ids) <= 512 and not any(t in eos for t in ids[:-1])
                        and (ids[-1] in eos or len(ids) == 512), "missing EOS or output cap")
                reason = "eos" if ids[-1] in eos else "cap"
                ended = True
            else:
                raise ValueError("unexpected trajectory record: " + kind)
            last = kind
    require(ended, "missing final summary")
    return ([entry["index"], "flow_w2" if path == "flow2" else path,
             entry["dataset"], entry["cohort"], reason, states], hashed.hexdigest())


def export(shards, out):
    paths, index = {}, {}
    fingerprint = None
    for shard in shards:
        raw = (shard / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        inputs = manifest["inputs"]
        require(manifest["schema"] == "sdar-atlas-sampler-v1" and manifest["status"] == "complete"
                and manifest["gpu_executed"] is True and manifest["cap"] == 512
                and manifest["menu"] == MENU and manifest["conditional_budget"] == 64
                and inputs["ordered_ids_sha256"] == INPUT_SHA and inputs["config_sha256"] == CONFIG_SHA,
                "wrong or unfinished shard")
        current = [inputs, manifest["protocol"], manifest["code_sha256"]]
        require(fingerprint is None or fingerprint == current, "incompatible shard provenance")
        fingerprint = current
        entries = inputs["entries"]
        canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        require(sha256(canonical).hexdigest() == ENTRIES_SHA
                and [e["index"] for e in entries] == list(range(180)), "wrong input registry")
        pairs = [tuple(p) for p in manifest["completed_trajectories"]]
        require(len(pairs) == len(set(pairs)) and set(pairs) == set(product(
            manifest["requested_indices"], manifest["paths"])), "inconsistent shard matrix")
        for i, path in pairs:
            require(path in PATHS and 0 <= i < 180 and (i, path) not in paths, "duplicate or invalid path")
            require(path != "flow2" or (manifest["flow2_variant"] == "stock"
                    and manifest["stock_w2_source_verified"] is True), "unverified W2 source")
            row, digest = compact(shard / f"{i:03d}-{path}.jsonl", entries[i], path,
                                  manifest["protocol"]["eos_ids"])
            paths[i, path] = row
            index[i, path] = [i, path, digest, sha256(raw).hexdigest()]
    require(set(paths) == set(product(range(180), PATHS)), "need 540 distinct trajectories")
    order = sorted(paths)
    sources = [index[k] for k in order]
    index_sha = sha256(json.dumps(sources, separators=(",", ":")).encode()).hexdigest()
    with out.open("x") as dst:
        json.dump(dict(schema="sdar-b32-estimator-export-v1", model="sdar", B=32,
                       index_sha256=index_sha, sources=sources, paths=[paths[k] for k in order]),
                  dst, separators=(",", ":"), allow_nan=False)
    return index_sha


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("shards", type=Path, nargs="+")
    args = p.parse_args()
    print(export(args.shards, args.out))
